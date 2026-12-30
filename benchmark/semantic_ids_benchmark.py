#  Copyright 2026 MTS (Mobile Telesystems)
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""Compare SASRec with and without semantic IDs of items on MTS KION dataset.

Split, metrics and SASRec parameters are the same as in `benchmark/kion_benchmark.py`.
Semantic IDs are built from item text embeddings: computing them requires `sentence-transformers`,
GPU is recommended, embeddings are cached in the data directory.

Usage (from the repository root):
    python -m benchmark.semantic_ids_benchmark --data-dir /path/to/kion
    python -m benchmark.semantic_ids_benchmark --models sasrec_ids sasrec_ids_sid_prefix --max-users 20000
    python -m benchmark.semantic_ids_benchmark --self-check
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import typing as tp
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from benchmark.kion_benchmark import (
    BENCHMARK_DIR,
    DEFAULT_DATA_DIR,
    SASREC_PARAMS,
    SEED,
    Params,
    evaluate_model,
    load_kion,
    make_model,
    make_report,
    make_sasrec,
    sample_users,
    split_last_week,
)
from rectools import Columns
from rectools.dataset import Dataset, SparseFeatures
from rectools.models.nn.item_net import CatFeaturesItemNet, IdEmbeddingsItemNet, ItemNetBase
from rectools.models.semantic_ids import ResidualKMeansQuantizer, semantic_ids_to_item_features

DEFAULT_REPORT_PATH = BENCHMARK_DIR / "semantic_ids_report.md"
FULL_RUN_COMMAND = "python -m benchmark.semantic_ids_benchmark"

TEXT_ENCODER = "Qwen/Qwen3-Embedding-0.6B"
TEXT_ENCODER_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
TEXT_FIELDS = ("title", "genres", "keywords", "description")
TEXT_EMBEDDINGS_FILE = "item_text_embeddings.npz"
QUANTIZER_PARAMS: Params = {"n_levels": 3, "codebook_size": 256, "random_state": SEED}
SID_FEATURES = [f"sid_{level}" for level in range(1, QUANTIZER_PARAMS["n_levels"] + 1)]

BASELINES = ("popular", "sasrec_ids")
# Model name -> item net blocks and item features
SASREC_VARIANTS: tp.Dict[str, tp.Tuple[tp.Tuple[tp.Type[ItemNetBase], ...], str]] = {
    "sasrec_ids_genres": ((IdEmbeddingsItemNet, CatFeaturesItemNet), "genre"),
    "sasrec_ids_sid_prefix": ((IdEmbeddingsItemNet, CatFeaturesItemNet), "sid_prefix"),
    "sasrec_ids_sid_unigram": ((IdEmbeddingsItemNet, CatFeaturesItemNet), "sid_unigram"),
    "sasrec_sid_prefix": ((CatFeaturesItemNet,), "sid_prefix"),
}
MODELS = (*BASELINES, *SASREC_VARIANTS)


# ####  --------------  Item features  --------------  #### #


def build_item_texts(items: pd.DataFrame) -> pd.Series:
    """Item text `title. genres. keywords. description`, empty fields are skipped."""
    fields = items[list(TEXT_FIELDS)].fillna("").astype(str).apply(lambda col: col.str.strip())
    return fields.apply(lambda row: ". ".join(value for value in row if value), axis=1)


def text_embeddings_cache_key(item_ids: np.ndarray, texts: pd.Series) -> str:
    payload = json.dumps([TEXT_ENCODER, TEXT_ENCODER_REVISION, item_ids.tolist(), texts.tolist()], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def load_item_text_embeddings(items: pd.DataFrame, data_dir: Path, device: str) -> tp.Tuple[np.ndarray, np.ndarray]:
    """Item ids and L2-normalized text embeddings of all items, cached while ids, texts and encoder are the same."""
    item_ids = items[Columns.Item].to_numpy()
    texts = build_item_texts(items)
    key = text_embeddings_cache_key(item_ids, texts)
    path = data_dir / TEXT_EMBEDDINGS_FILE
    if path.exists():
        with np.load(path) as cache:
            # files without the key (e.g. written by older code) are a cache miss
            if "key" in cache.files and str(cache["key"]) == key:
                print(f"Using item text embeddings from {path}")
                return cache["item_ids"], cache["embeddings"]

    print(f"Computing item text embeddings with {TEXT_ENCODER} ...")
    embeddings = encode_texts(texts.tolist(), device).astype(np.float32)
    np.savez(path, item_ids=item_ids, embeddings=embeddings, key=key)
    return item_ids, embeddings


def encode_texts(texts: tp.List[str], device: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer  # pylint: disable=import-outside-toplevel,import-error

    encoder = SentenceTransformer(
        TEXT_ENCODER, revision=TEXT_ENCODER_REVISION, device="cuda" if device == "gpu" else device
    )
    return encoder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)


def build_semantic_ids(
    items: pd.DataFrame, train: pd.DataFrame, data_dir: Path, device: str
) -> tp.Tuple[np.ndarray, np.ndarray]:
    """Train item ids and their semantic IDs."""
    item_ids, embeddings = load_item_text_embeddings(items, data_dir, device)
    # features of items absent in train would add them to the dataset as warm items
    is_train_item = np.isin(item_ids, train[Columns.Item].unique())
    quantizer = ResidualKMeansQuantizer(**QUANTIZER_PARAMS).fit(embeddings[is_train_item])
    return item_ids[is_train_item], quantizer.transform(embeddings[is_train_item])


def genre_features(items: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Genre features as in `examples/tutorials/transformers_tutorial.ipynb`, for train items only."""
    items = items.loc[items[Columns.Item].isin(train[Columns.Item])]
    genres = items["genres"].str.lower().str.replace(", ", ",", regex=False).str.split(",")
    features = pd.DataFrame({"id": items[Columns.Item], "value": genres}).explode("value")
    features["feature"] = "genre"
    return features


def make_dataset(train: pd.DataFrame, features: pd.DataFrame, cat_features: tp.List[str]) -> Dataset:
    """Dataset with train interactions and only `cat_features` item features."""
    dataset = Dataset.construct(train, item_features_df=features, cat_item_features=cat_features)
    # every variant is trained on the same interactions and sees only its own features
    assert isinstance(dataset.item_features, SparseFeatures)
    assert {name for name, _ in dataset.item_features.names} == set(cat_features)
    assert len(dataset.interactions.df) == len(train)
    assert dataset.item_id_map.size == train[Columns.Item].nunique()
    return dataset


# ####  --------------  Report  --------------  #### #


def make_semantic_ids_section(codes: np.ndarray) -> str:
    collisions = pd.DataFrame(codes).duplicated(keep=False).mean()
    return (
        "\n## Semantic IDs\n\n"
        f"Item text `{'. '.join(TEXT_FIELDS)}` (empty fields skipped) is encoded by `{TEXT_ENCODER}` "
        f"(revision `{TEXT_ENCODER_REVISION[:8]}`, `normalize_embeddings=True`).\n"
        f"`ResidualKMeansQuantizer({QUANTIZER_PARAMS})` is fitted on {len(codes)} train items.\n"
        "Features: `prefix` - code prefixes of levels `1..l`, `unigram` - code of level `l`.\n\n"
        f"Share of items whose full code collides with another item: {collisions:.4f}\n"
    )


# ####  --------------  Self-check  --------------  #### #


def self_check() -> None:
    """Check invalidation of the text embeddings cache with a mocked encoder and semantic IDs of train items."""
    items = pd.DataFrame({Columns.Item: [1, 2, 3], "title": ["a", "b", "c"]})
    for text_field in TEXT_FIELDS[1:]:
        items[text_field] = None
    module = sys.modules[__name__]
    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        mock.patch.object(module, "encode_texts", side_effect=lambda texts, device: np.eye(len(texts))) as encode,
    ):
        data_dir = Path(tmp_dir)
        load_item_text_embeddings(items, data_dir, "cpu")
        load_item_text_embeddings(items, data_dir, "cpu")
        assert encode.call_count == 1
        load_item_text_embeddings(items.assign(title=["a", "b", "changed"]), data_dir, "cpu")
        assert encode.call_count == 2
        np.savez(data_dir / TEXT_EMBEDDINGS_FILE, item_ids=items[Columns.Item], embeddings=np.ones((3, 2)))
        load_item_text_embeddings(items, data_dir, "cpu")  # file without cache key
        assert encode.call_count == 3

        train = pd.DataFrame({Columns.User: [1, 1], Columns.Item: [1, 3]})
        with mock.patch.dict(QUANTIZER_PARAMS, {"codebook_size": 2}):
            item_ids, codes = build_semantic_ids(items, train, data_dir, "cpu")
        assert item_ids.tolist() == [1, 3] and codes.shape == (2, QUANTIZER_PARAMS["n_levels"])
    print("Self-check passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="KION data directory")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS, help="Models to run")
    parser.add_argument(
        "--device", choices=("gpu", "cpu"), default="gpu" if torch.cuda.is_available() else "cpu", help="gpu or cpu"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH, help="Markdown report path")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for models and user sampling")
    parser.add_argument(
        "--max-users", type=int, default=None, help="Keep only N random users before the split (smoke run)"
    )
    parser.add_argument("--self-check", action="store_true", help="Run self-checks and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_check:
        self_check()
        return

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # for deterministic SASRec on GPU
    interactions = sample_users(load_kion(args.data_dir), args.max_users, args.seed)
    items = pd.read_csv(args.data_dir / "items.csv")
    split = split_last_week(interactions)
    print(f"Split: {split.info}")

    item_ids, codes = np.array([]), np.array([])
    if any("_sid_" in name for name in args.models):
        item_ids, codes = build_semantic_ids(items, split.train, args.data_dir, args.device)

    results, params = [], {}
    for name in args.models:
        if name in BASELINES:
            model, params[name] = make_model(name, args.device, args.seed)
            dataset = None
        else:
            blocks, features_name = SASREC_VARIANTS[name]
            model = make_sasrec(args.device, blocks)
            block_names = ", ".join(block.__name__ for block in blocks)
            params[name] = {**SASREC_PARAMS, "item_net_block_types": block_names, "features": features_name}
            if features_name == "genre":
                dataset = make_dataset(split.train, genre_features(items, split.train), ["genre"])
            else:
                mode = tp.cast(tp.Literal["prefix", "unigram"], features_name.split("_")[1])
                features = semantic_ids_to_item_features(item_ids.tolist(), codes, mode=mode)
                dataset = make_dataset(split.train, features, SID_FEATURES)
        results.append(evaluate_model(name, model, split.train, split.test, args.seed, dataset))

    report = make_report(args, split, results, params, full_run_command=FULL_RUN_COMMAND)
    args.output.write_text(report + (make_semantic_ids_section(codes) if codes.size > 0 else ""))
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
