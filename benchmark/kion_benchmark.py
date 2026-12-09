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

"""Compare RecTools models on MTS KION dataset.

Split: the last 7 full days go to test, everything before goes to train.
Test is filtered from cold users, cold items and pairs already seen in train.
Users without recommendations stay in test with zero metrics.
LightGCN `epochs` and `batch_size` are tuned on the previous week inside train (`--tune`),
final test is never used for tuning.
SASRec variants with semantic IDs (`sasrec_*sid*`) need item text embeddings (`--with-text-embeddings`,
requires `sentence-transformers`, GPU is recommended), embeddings are cached in the data directory.

Usage:
    python benchmark/kion_benchmark.py --data-dir /path/to/kion --tune
    python benchmark/kion_benchmark.py --models popular ease --output /tmp/kion.md
    python benchmark/kion_benchmark.py --max-users 20000 --tune --output /tmp/kion_smoke.md
    python benchmark/kion_benchmark.py --self-check
    python benchmark/kion_benchmark.py --with-text-embeddings --models sasrec_ids sasrec_ids_sid_prefix

Data is downloaded automatically if not present.
`--max-users N` keeps N random users (by `--seed`) before the split for a quick smoke run.
"""

# pylint: disable=too-many-locals

import argparse
import contextlib
import functools
import hashlib
import io
import itertools
import json
import os
import sys
import tempfile
import time
import typing as tp
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import requests  # type: ignore[import-untyped]
import torch
from implicit.als import AlternatingLeastSquares
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.accelerators import CPUAccelerator
from threadpoolctl import threadpool_limits

import rectools
from rectools import Columns
from rectools.dataset import Dataset, Interactions, SparseFeatures
from rectools.metrics import MAP, NDCG, CatalogCoverage, MeanInvUserFreq, Recall, Serendipity
from rectools.model_selection import TimeRangeSplitter
from rectools.models import EASEModel, ImplicitALSWrapperModel, LightGCNModel, PopularModel, SASRecModel
from rectools.models.base import ModelBase
from rectools.models.nn.item_net import CatFeaturesItemNet, IdEmbeddingsItemNet, ItemNetBase
from rectools.models.semantic_ids import ResidualKMeansQuantizer, semantic_ids_to_item_features

BENCHMARK_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BENCHMARK_DIR / "data" / "kion"
DEFAULT_REPORT_PATH = BENCHMARK_DIR / "kion_report.md"
FULL_RUN_COMMAND = "python benchmark/kion_benchmark.py --tune"

KION_URL = "https://github.com/irsafilo/KION_DATASET/raw/f69775be31fa5779907cf0a92ddedb70037fb5ae/data_original.zip"
KION_FILES = ("interactions.csv", "items.csv")

SEED = 42
K = 10
TEST_SIZE = "7D"

# SASRec ID-only with softmax loss from `examples/tutorials/transformers_tutorial.ipynb`, other params are defaults
SASREC_PARAMS: tp.Dict[str, tp.Any] = {
    "loss": "softmax",
    "item_net_block_types": (IdEmbeddingsItemNet,),
    "deterministic": True,
    "epochs": 3,
}

# Selected on the validation week with `--max-users 20000 --tune` (see "LightGCN tuning" section of the report)
LIGHTGCN_PARAMS: tp.Dict[str, tp.Any] = {
    "n_factors": 64,
    "lr": 1e-3,
    "regularization": 1e-4,
    "epochs": 40,
    "batch_size": 8192,
}
LIGHTGCN_TUNE_LAYERS = 3
LIGHTGCN_TUNE_GRID: tp.Dict[str, tp.Sequence[int]] = {
    "epochs": (10, 20, 40),
    "batch_size": (8192, 32768),  # smaller batches take hours on full KION
}


# ####  --------------  Contract for model registry, hooks and report  --------------  #### #


@dataclass
class BenchmarkContext:
    """Everything a model factory needs to build a model and its dataset."""

    train: pd.DataFrame
    items: pd.DataFrame
    data_dir: Path
    device: str
    seed: int
    extras: tp.Dict[str, tp.Any] = field(default_factory=dict)


@dataclass
class ModelRun:
    """Model with its own dataset, params for the report and extra `recommend` kwargs."""

    model: ModelBase
    dataset: Dataset
    params: tp.Dict[str, tp.Any]
    recommend_kwargs: tp.Dict[str, tp.Any] = field(default_factory=dict)


ModelFactory = tp.Callable[[BenchmarkContext], ModelRun]
PrepareHook = tp.Callable[[BenchmarkContext, argparse.Namespace], None]
ReportSection = tp.Callable[[BenchmarkContext], str]


def make_trainer(device: str, epochs: int, deterministic: bool = False) -> Trainer:
    """Lightning trainer for torch models without logging and checkpoints."""
    return Trainer(
        max_epochs=epochs,
        min_epochs=epochs,
        deterministic=deterministic,
        accelerator=device,
        devices=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )


def make_popular(ctx: BenchmarkContext) -> ModelRun:
    return ModelRun(PopularModel(), Dataset.construct(ctx.train), {})


def make_ease(ctx: BenchmarkContext) -> ModelRun:
    model = EASEModel(regularization=500, recommend_use_gpu_ranking=ctx.device == "gpu")
    return ModelRun(model, Dataset.construct(ctx.train), {"regularization": 500})


def make_als(ctx: BenchmarkContext) -> ModelRun:
    params = {"factors": 64, "iterations": 10, "random_state": ctx.seed}
    model = ImplicitALSWrapperModel(AlternatingLeastSquares(**params, use_gpu=ctx.device == "gpu"))
    return ModelRun(model, Dataset.construct(ctx.train), params)


def sasrec_cpu_trainer() -> Trainer:
    return make_trainer("cpu", SASREC_PARAMS["epochs"], deterministic=True)


def make_sasrec_model(
    ctx: BenchmarkContext, item_net_block_types: tp.Sequence[tp.Type[ItemNetBase]] = (IdEmbeddingsItemNet,)
) -> SASRecModel:
    """Create SASRec with `SASREC_PARAMS` on the benchmark device."""
    # SASRec serializes `get_trainer_func` during fit, so only functions with `__qualname__` are allowed here
    on_gpu = ctx.device == "gpu"
    return SASRecModel(
        **{**SASREC_PARAMS, "item_net_block_types": tuple(item_net_block_types)},
        recommend_torch_device="cuda" if on_gpu else ctx.device,
        get_trainer_func=None if on_gpu else sasrec_cpu_trainer,  # default trainer uses GPU
    )


def make_sasrec_ids(ctx: BenchmarkContext) -> ModelRun:
    params = {**SASREC_PARAMS, "item_net_block_types": "IdEmbeddingsItemNet"}
    return ModelRun(make_sasrec_model(ctx), Dataset.construct(ctx.train), params, {"on_unsupported_targets": "warn"})


def make_lightgcn(n_layers: int, ctx: BenchmarkContext) -> ModelRun:
    params = {**LIGHTGCN_PARAMS, **ctx.extras.get("lightgcn_params", {}), "n_layers": n_layers}
    on_gpu = ctx.device == "gpu"

    def cpu_trainer() -> Trainer:
        return make_trainer("cpu", params["epochs"])

    # Default trainer uses GPU and `params["epochs"]`, so the config round-trips.
    # shortcut: on CPU the tuned `epochs` need a closure, its config path is not importable;
    # add an accelerator parameter to LightGCN if CPU configs have to be reloaded.
    model = LightGCNModel(**params, get_trainer_func=None if on_gpu else cpu_trainer, recommend_use_gpu_ranking=on_gpu)
    return ModelRun(model, Dataset.construct(ctx.train), params)


MODEL_FACTORIES: tp.Dict[str, ModelFactory] = {
    "popular": make_popular,
    "ease": make_ease,
    "als": make_als,
    "sasrec_ids": make_sasrec_ids,
    **{f"lightgcn_{n_layers}": functools.partial(make_lightgcn, n_layers) for n_layers in range(4)},
}

# Called for every context (validation and final) after split and before training
PREPARE_HOOKS: tp.List[PrepareHook] = []

# Extra markdown sections appended to the report
REPORT_SECTIONS: tp.List[ReportSection] = []


def add_cli_args(parser: argparse.ArgumentParser) -> None:
    """Add benchmark CLI arguments. Extensions add their own flags here."""
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="KION data directory")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_FACTORIES),
        default=[name for name in MODEL_FACTORIES if name not in SID_MODEL_FACTORIES],
        help="Models to run, semantic IDs variants run only when listed explicitly",
    )
    parser.add_argument(
        "--device", choices=("gpu", "cpu"), default="gpu" if torch.cuda.is_available() else "cpu", help="gpu or cpu"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH, help="Markdown report path")
    parser.add_argument("--tune", action="store_true", help="Tune LightGCN on the validation week before the test")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for models and user sampling")
    parser.add_argument(
        "--max-users", type=int, default=None, help="Keep only N random users before the split (smoke run)"
    )
    parser.add_argument("--self-check", action="store_true", help="Run split and metrics self-checks and exit")
    parser.add_argument(
        "--with-text-embeddings", action="store_true", help="Compute item text embeddings and semantic IDs"
    )


# ####  --------------  Data and split  --------------  #### #


def download_kion(data_dir: Path) -> None:
    """Download and extract KION if not present."""
    if all((data_dir / name).exists() for name in KION_FILES):
        print(f"Using KION from {data_dir}")
        return
    print(f"Downloading KION from {KION_URL} ...")
    data_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(KION_URL, timeout=600)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for member in zf.namelist():
            # data_original/interactions.csv -> data_dir/interactions.csv
            if Path(member).name in KION_FILES:
                (data_dir / Path(member).name).write_bytes(zf.read(member))
    print(f"Extracted to {data_dir}")


def load_kion(data_dir: Path) -> tp.Tuple[pd.DataFrame, pd.DataFrame]:
    download_kion(data_dir)
    interactions = pd.read_csv(data_dir / "interactions.csv", parse_dates=["last_watch_dt"]).rename(
        columns={"last_watch_dt": Columns.Datetime}
    )
    interactions[Columns.Weight] = 1
    items = pd.read_csv(data_dir / "items.csv")
    return interactions[Columns.Interactions], items


def sample_users(interactions: pd.DataFrame, max_users: tp.Optional[int], seed: int) -> pd.DataFrame:
    """Keep interactions of `max_users` random users, deterministic for the seed. `None` keeps everybody."""
    users = np.sort(interactions[Columns.User].unique())
    if max_users is None or max_users >= len(users):
        return interactions
    sampled = np.random.default_rng(seed).choice(users, size=max_users, replace=False)
    return interactions[interactions[Columns.User].isin(sampled)]


@dataclass
class Split:
    train: pd.DataFrame
    test: pd.DataFrame
    info: tp.Dict[str, tp.Any]


def split_last_week(interactions: pd.DataFrame) -> Split:
    """Split by time: test is the last 7 full days, filtered from cold users and items and seen pairs."""
    splitter = TimeRangeSplitter(
        TEST_SIZE, n_splits=1, filter_already_seen=True, filter_cold_users=True, filter_cold_items=True
    )
    interactions = interactions.reset_index(drop=True)
    start, end = splitter.get_test_fold_borders(Interactions(interactions))[0]
    train_ids, test_ids, _ = next(iter(splitter.split(Interactions(interactions))))
    train, test = interactions.iloc[train_ids], interactions.iloc[test_ids]

    # split_info contains only users left after filtering, so raw numbers are counted here
    raw_test = interactions[(interactions[Columns.Datetime] >= start) & (interactions[Columns.Datetime] < end)]
    raw_test_users = raw_test[Columns.User].unique()
    n_cold_users = int((~np.isin(raw_test_users, train[Columns.User].unique())).sum())
    info = {
        "test_start": start,
        "test_end": end,
        "train_interactions": len(train),
        "train_users": train[Columns.User].nunique(),
        "train_items": train[Columns.Item].nunique(),
        "test_interactions": len(test),
        "test_users_before_filtering": len(raw_test_users),
        "cold_test_users": n_cold_users,
        "test_users": test[Columns.User].nunique(),
    }
    return Split(train, test, info)


# ####  --------------  Training and evaluation  --------------  #### #


def calc_benchmark_metrics(
    reco: pd.DataFrame, test: pd.DataFrame, train: pd.DataFrame, catalog: np.ndarray
) -> tp.Dict[str, float]:
    """Metrics averaged over all test users: users without recommendations get zeros."""
    test_users = test[Columns.User].unique()

    def mean_over_test_users(per_user: pd.Series) -> float:
        return float(per_user.reindex(test_users, fill_value=0).mean())

    return {
        f"MAP@{K}": mean_over_test_users(MAP(k=K).calc_per_user(reco, test)),
        f"Recall@{K}": mean_over_test_users(Recall(k=K).calc_per_user(reco, test)),
        f"NDCG@{K}": mean_over_test_users(NDCG(k=K).calc_per_user(reco, test)),
        f"MeanInvUserFreq@{K}": mean_over_test_users(MeanInvUserFreq(k=K).calc_per_user(reco, train)),
        f"Serendipity@{K}": mean_over_test_users(Serendipity(k=K).calc_per_user(reco, test, train, catalog)),
        f"CatalogCoverage@{K}": float(CatalogCoverage(k=K, normalize=True).calc(reco, catalog)),
    }


def make_context(train: pd.DataFrame, items: pd.DataFrame, args: argparse.Namespace) -> BenchmarkContext:
    ctx = BenchmarkContext(train=train, items=items, data_dir=args.data_dir, device=args.device, seed=args.seed)
    for hook in PREPARE_HOOKS:
        hook(ctx, args)
    return ctx


def evaluate_model(name: str, factory: ModelFactory, ctx: BenchmarkContext, test: pd.DataFrame) -> tp.Dict[str, tp.Any]:
    """Fit the model on context train, recommend to test users and calculate metrics."""
    seed_everything(ctx.seed, workers=True)
    run = factory(ctx)
    print(f"[{name}] fit, params: {run.params}")
    start = time.perf_counter()
    # Multithreaded BLAS slows down implicit CPU ALS; env variables are too late after numpy import
    is_als = isinstance(run.model, ImplicitALSWrapperModel)
    with threadpool_limits(limits=1, user_api="blas") if is_als else contextlib.nullcontext():
        run.model.fit(run.dataset)
    fit_time = time.perf_counter() - start

    test_users = test[Columns.User].unique()
    start = time.perf_counter()
    reco = run.model.recommend(test_users, run.dataset, k=K, filter_viewed=True, **run.recommend_kwargs)
    reco_time = time.perf_counter() - start

    metrics = calc_benchmark_metrics(reco, test, ctx.train, ctx.train[Columns.Item].unique())
    result = {
        "model": name,
        **metrics,
        "fit_time_s": fit_time,
        "reco_time_s": reco_time,
        "target_users": len(test_users),
        "users_with_reco": reco[Columns.User].nunique(),
        "params": run.params,
    }
    print(f"[{name}] {metrics}, fit {fit_time:.1f}s, reco {reco_time:.1f}s")
    return result


def evaluate_on_validation(
    name: str, factory: ModelFactory, train: pd.DataFrame, items: pd.DataFrame, args: argparse.Namespace
) -> tp.Dict[str, tp.Any]:
    """Evaluate any registry model on the validation week: the same split applied to train."""
    val_split = split_last_week(train)
    ctx = make_context(val_split.train, items, args)
    return evaluate_model(name, factory, ctx, val_split.test)


def tune_lightgcn(train: pd.DataFrame, items: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Grid search over LightGCN `epochs` and `batch_size` on the validation week."""
    val_split = split_last_week(train)
    ctx = make_context(val_split.train, items, args)
    results = []
    for epochs, batch_size in itertools.product(*LIGHTGCN_TUNE_GRID.values()):
        ctx.extras["lightgcn_params"] = {"epochs": epochs, "batch_size": batch_size}
        factory = functools.partial(make_lightgcn, LIGHTGCN_TUNE_LAYERS)
        result = evaluate_model(f"lightgcn_{LIGHTGCN_TUNE_LAYERS}", factory, ctx, val_split.test)
        results.append({"epochs": epochs, "batch_size": batch_size, **result})
    return pd.DataFrame(results)


# ####  --------------  Report  --------------  #### #


def format_table(df: pd.DataFrame) -> str:
    """Markdown table without extra dependencies: floats with 4 significant digits."""

    def fmt(value: tp.Any) -> str:
        return f"{value:.4g}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(fmt, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def lightgcn_tuning_section(ctx: BenchmarkContext) -> str:
    tuning = ctx.extras.get("lightgcn_tuning")
    if tuning is None:
        return ""
    columns = ["epochs", "batch_size", f"MAP@{K}", f"Recall@{K}", f"NDCG@{K}", "fit_time_s"]
    return (
        "## LightGCN tuning (validation week)\n\n"
        f"Grid over `epochs` and `batch_size` for `n_layers={LIGHTGCN_TUNE_LAYERS}`, "
        f"the best by MAP@{K} is used for all `n_layers`.\n"
        f"Validation: the same split applied to train, {ctx.extras['validation_info']}.\n\n"
        f"{format_table(tuning[columns])}\n\n"
        f"Popular on the same validation week: MAP@{K} = {ctx.extras['validation_popular'][f'MAP@{K}']:.4g}.\n\n"
        f"Selected: `{ctx.extras['lightgcn_params']}`\n"
    )


REPORT_SECTIONS.append(lightgcn_tuning_section)


def device_name(device: str) -> str:
    if device == "gpu" and torch.cuda.is_available():
        return torch.cuda.get_device_name()
    return "CPU"


def make_report(
    ctx: BenchmarkContext, split: Split, results: tp.List[tp.Dict[str, tp.Any]], max_users: tp.Optional[int] = None
) -> str:
    smoke_note = (
        f"> **Smoke run on {max_users} sampled users (`--max-users {max_users} --seed {ctx.seed}`), "
        "not a full benchmark result.**\n"
        f"> Full benchmark: `{FULL_RUN_COMMAND}`\n\n"
        if max_users is not None
        else ""
    )
    metrics = pd.DataFrame(results).drop(columns="params")
    split_table = pd.DataFrame({"": list(split.info), "Value": [str(v) for v in split.info.values()]})
    params = "\n".join(f"| {r['model']} | `{r['params']}` |" for r in results)
    sections = "\n".join(section(ctx) for section in REPORT_SECTIONS)
    return f"""# KION benchmark

{smoke_note}- **Date:** {datetime.now():%Y-%m-%d %H:%M}
- **rectools:** {rectools.__version__}, **torch:** {torch.__version__}
- **Device:** {device_name(ctx.device)}
- **Seed:** {ctx.seed}

Dataset: MTS KION (`data_original.zip`, commit `f69775be`), implicit feedback (`weight = 1`).
Split: `TimeRangeSplitter("{TEST_SIZE}", n_splits=1)`, test is `[test_start, test_end)`,
cold users, cold items and already seen pairs are removed from test.
Every user from filtered test is a target user, users without recommendations get zero metrics.
`NDCG` uses `divide_by_achievable=False` (library default). Recommendations: `k={K}`, `filter_viewed=True`.

## Split

{format_table(split_table)}

## Results (test week)

{format_table(metrics)}

## Hyperparameters

| Model | Params |
|---|---|
{params}

{sections}"""


# ####  --------------  Semantic IDs  --------------  #### #

TEXT_ENCODER = "Qwen/Qwen3-Embedding-0.6B"
TEXT_ENCODER_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
TEXT_FIELDS = ("title", "genres", "keywords", "description")
TEXT_EMBEDDINGS_FILE = "item_text_embeddings.npz"
QUANTIZER_PARAMS: tp.Dict[str, tp.Any] = {"n_levels": 3, "codebook_size": 256, "random_state": SEED}
SID_FEATURES = [f"sid_{level}" for level in range(1, QUANTIZER_PARAMS["n_levels"] + 1)]


def torch_device(device: str) -> str:
    """Lightning accelerator name to torch device name."""
    return "cuda" if device == "gpu" else device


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

    encoder = SentenceTransformer(TEXT_ENCODER, revision=TEXT_ENCODER_REVISION, device=torch_device(device))
    return encoder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)


def prepare_semantic_ids(ctx: BenchmarkContext, args: argparse.Namespace) -> None:
    """Check that semantic IDs models are run with text embeddings, IDs themselves are built on first use."""
    sid_models = [name for name in args.models if name in SID_MODEL_FACTORIES]
    if sid_models and not args.with_text_embeddings:
        raise ValueError(f"Models {sid_models} require `--with-text-embeddings`")


def get_semantic_ids(ctx: BenchmarkContext) -> tp.Tuple[np.ndarray, np.ndarray]:
    """Train item ids and their semantic IDs, the quantizer is fitted once per context when first needed."""
    if "sid_codes" not in ctx.extras:
        item_ids, embeddings = load_item_text_embeddings(ctx.items, ctx.data_dir, ctx.device)
        # features of items absent in train would add them to the dataset as warm items
        is_train_item = np.isin(item_ids, ctx.train[Columns.Item].unique())
        quantizer = ResidualKMeansQuantizer(**QUANTIZER_PARAMS).fit(embeddings[is_train_item])
        ctx.extras["sid_item_ids"] = item_ids[is_train_item]
        ctx.extras["sid_codes"] = quantizer.transform(embeddings[is_train_item])
    return ctx.extras["sid_item_ids"], ctx.extras["sid_codes"]


def genre_features(ctx: BenchmarkContext) -> pd.DataFrame:
    """Genre features as in `examples/tutorials/transformers_tutorial.ipynb`, for train items only."""
    items = ctx.items.loc[ctx.items[Columns.Item].isin(ctx.train[Columns.Item])]
    genres = items["genres"].str.lower().str.replace(", ", ",", regex=False).str.split(",")
    features = pd.DataFrame({"id": items[Columns.Item], "value": genres}).explode("value")
    features["feature"] = "genre"
    return features


def make_sasrec_with_features(
    block_types: tp.Sequence[tp.Type[ItemNetBase]],
    features_name: str,
    ctx: BenchmarkContext,
) -> ModelRun:
    """Build SASRec with `SASREC_PARAMS` and its own dataset with only `features_name` categorical features."""
    if features_name == "genre":
        features, cat_features = genre_features(ctx), ["genre"]
    else:
        mode = tp.cast(tp.Literal["prefix", "unigram"], features_name.removeprefix("sid_"))
        item_ids, codes = get_semantic_ids(ctx)
        features = semantic_ids_to_item_features(item_ids.tolist(), codes, mode=mode)
        cat_features = SID_FEATURES
    dataset = Dataset.construct(ctx.train, item_features_df=features, cat_item_features=cat_features)

    # every variant is trained on the same interactions and sees only its own features
    assert isinstance(dataset.item_features, SparseFeatures)
    assert {name for name, _ in dataset.item_features.names} == set(cat_features)
    assert len(dataset.interactions.df) == len(ctx.train)
    assert dataset.item_id_map.size == ctx.train[Columns.Item].nunique()

    params = {
        **SASREC_PARAMS,
        "item_net_block_types": ", ".join(block.__name__ for block in block_types),
        "features": features_name,
    }
    return ModelRun(make_sasrec_model(ctx, block_types), dataset, params, {"on_unsupported_targets": "warn"})


SID_MODEL_FACTORIES: tp.Dict[str, ModelFactory] = {
    "sasrec_ids_sid_prefix": functools.partial(
        make_sasrec_with_features, (IdEmbeddingsItemNet, CatFeaturesItemNet), "sid_prefix"
    ),
    "sasrec_ids_sid_unigram": functools.partial(
        make_sasrec_with_features, (IdEmbeddingsItemNet, CatFeaturesItemNet), "sid_unigram"
    ),
    "sasrec_sid_prefix": functools.partial(make_sasrec_with_features, (CatFeaturesItemNet,), "sid_prefix"),
}
MODEL_FACTORIES["sasrec_ids_genres"] = functools.partial(
    make_sasrec_with_features, (IdEmbeddingsItemNet, CatFeaturesItemNet), "genre"
)
MODEL_FACTORIES.update(SID_MODEL_FACTORIES)
PREPARE_HOOKS.append(prepare_semantic_ids)
FULL_RUN_COMMAND = f"{FULL_RUN_COMMAND} --with-text-embeddings --models {' '.join(MODEL_FACTORIES)}"


def semantic_ids_section(ctx: BenchmarkContext) -> str:
    codes = ctx.extras.get("sid_codes")
    if codes is None:
        return ""
    collisions = pd.DataFrame(codes).duplicated(keep=False).mean()
    return (
        "## Semantic IDs\n\n"
        f"Item text `{'. '.join(TEXT_FIELDS)}` (empty fields skipped) is encoded by `{TEXT_ENCODER}` "
        f"(revision `{TEXT_ENCODER_REVISION[:8]}`, `normalize_embeddings=True`).\n"
        f"`ResidualKMeansQuantizer({QUANTIZER_PARAMS})` is fitted on {len(codes)} train items: "
        f"`n_levels={QUANTIZER_PARAMS['n_levels']}`, `codebook_size={QUANTIZER_PARAMS['codebook_size']}`.\n"
        "Features: `prefix` - code prefixes of levels `1..l`, `unigram` - code of level `l`.\n\n"
        f"Share of items whose full code collides with another item: {collisions:.4f}\n"
    )


REPORT_SECTIONS.append(semantic_ids_section)


# ####  --------------  Self-check  --------------  #### #


def self_check() -> None:
    """Check split borders and zero metrics for users without recommendations on synthetic data."""
    events = pd.DataFrame(
        {
            Columns.User: [1, 1, 2, 2, 3],
            Columns.Item: [1, 2, 1, 2, 2],
            Columns.Weight: 1,
            Columns.Datetime: pd.to_datetime(
                ["2021-09-01 00:00", "2021-09-23 00:00", "2021-09-10 00:00", "2021-09-24 00:00", "2021-09-30 12:00"]
            ),
        }
    )
    split = split_last_week(events)
    assert split.info["test_start"] == pd.Timestamp("2021-09-24")
    assert split.info["test_end"] == pd.Timestamp("2021-10-01")
    assert pd.Timestamp("2021-09-23") in set(split.train[Columns.Datetime])
    assert pd.Timestamp("2021-09-24") in set(split.test[Columns.Datetime])
    assert split.info["test_users_before_filtering"] == 2 and split.info["cold_test_users"] == 1

    test = pd.DataFrame({Columns.User: [1, 2], Columns.Item: [1, 2]})
    reco = pd.DataFrame({Columns.User: [1], Columns.Item: [1], Columns.Rank: [1]})
    metrics = calc_benchmark_metrics(reco, test, events, np.array([1, 2, 3]))
    assert metrics[f"MAP@{K}"] == 0.5 and metrics[f"Recall@{K}"] == 0.5

    sampled = sample_users(events, 2, seed=0)
    assert sampled[Columns.User].nunique() == 2
    assert sampled.equals(sample_users(events.iloc[::-1], 2, seed=0).iloc[::-1])  # row order does not matter
    assert sample_users(events, None, seed=0) is events

    ctx = BenchmarkContext(train=events, items=pd.DataFrame(), data_dir=Path(), device="cpu", seed=0)
    # ALS ranking flag is True only for GPU implicit model
    assert not tp.cast(ImplicitALSWrapperModel, make_als(ctx).model).recommend_use_gpu_ranking
    assert not tp.cast(EASEModel, make_ease(ctx).model).recommend_use_gpu_ranking
    lightgcn = tp.cast(LightGCNModel, make_lightgcn(1, ctx).model)
    assert not lightgcn.recommend_use_gpu_ranking
    assert lightgcn.get_trainer_func is not None
    assert isinstance(lightgcn.get_trainer_func().accelerator, CPUAccelerator)
    lightgcn.get_config(simple_types=True)
    gpu_lightgcn = make_lightgcn(1, BenchmarkContext(**{**vars(ctx), "device": "gpu"})).model
    gpu_config = gpu_lightgcn.get_config(simple_types=True)
    assert LightGCNModel.from_config(gpu_config).get_config(simple_types=True) == gpu_config

    self_check_semantic_ids(events)
    print("Self-check passed")


def self_check_semantic_ids(events: pd.DataFrame) -> None:
    """Check text embeddings cache invalidation and lazy semantic IDs with mocked encoder and quantizer."""
    items = pd.DataFrame({Columns.Item: [1, 2, 3], "title": ["a", "b", "c"]})
    for text_field in TEXT_FIELDS[1:]:
        items[text_field] = None
    module = sys.modules[__name__]
    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        mock.patch.object(module, "encode_texts", side_effect=lambda texts, device: np.ones((len(texts), 2))) as encode,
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

    args = argparse.Namespace(
        data_dir=Path("unused"), device="cpu", seed=0, with_text_embeddings=True, models=list(SID_MODEL_FACTORIES)
    )
    embeddings = (np.arange(3), np.zeros((3, 2)))
    with (
        mock.patch.object(module, "load_item_text_embeddings", return_value=embeddings),
        mock.patch.object(module, "ResidualKMeansQuantizer") as quantizer,
    ):
        quantizer.return_value.fit.return_value.transform.return_value = np.zeros((2, 3), dtype=int)
        ctx = make_context(events, items, args)
        assert quantizer.call_count == 0  # contexts without semantic IDs models don't fit the quantizer
        get_semantic_ids(ctx)
        item_ids, _ = get_semantic_ids(ctx)
        assert quantizer.call_count == 1 and item_ids.tolist() == [1, 2]
    try:
        make_context(events, items, argparse.Namespace(**{**vars(args), "with_text_embeddings": False}))
    except ValueError:
        pass
    else:
        raise AssertionError("Semantic IDs models without `--with-text-embeddings` must fail")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_args(parser)
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # for deterministic SASRec on GPU
    interactions, items = load_kion(args.data_dir)
    interactions = sample_users(interactions, args.max_users, args.seed)
    split = split_last_week(interactions)
    print(f"Split: {split.info}")

    extras: tp.Dict[str, tp.Any] = {}
    if args.tune:
        tuning = tune_lightgcn(split.train, items, args)
        best = tuning.sort_values(f"MAP@{K}", ascending=False).iloc[0]
        extras["lightgcn_params"] = {"epochs": int(best["epochs"]), "batch_size": int(best["batch_size"])}
        extras["lightgcn_tuning"] = tuning
        extras["validation_info"] = split_last_week(split.train).info
        extras["validation_popular"] = evaluate_on_validation("popular", make_popular, split.train, items, args)
        print(f"LightGCN tuning:\n{tuning[['epochs', 'batch_size', f'MAP@{K}']]}")

    ctx = make_context(split.train, items, args)
    ctx.extras.update(extras)
    results = [evaluate_model(name, MODEL_FACTORIES[name], ctx, split.test) for name in args.models]

    args.output.write_text(make_report(ctx, split, results, args.max_users))
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
