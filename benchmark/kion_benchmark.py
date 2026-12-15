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
With `--tune` LightGCN ablation runs on the previous week inside train: the base config and one-parameter
changes, each evaluated after every epoch. The best epoch per `n_layers` is used on the test week,
final test is never used for tuning.

Usage:
    python benchmark/kion_benchmark.py --data-dir /path/to/kion --tune
    python benchmark/kion_benchmark.py --models popular ease --output /tmp/kion.md
    python benchmark/kion_benchmark.py --max-users 20000 --tune --output /tmp/kion_smoke.md
    python benchmark/kion_benchmark.py --self-check

Data is downloaded automatically if not present.
`--max-users N` keeps N random users (by `--seed`) before the split for a quick smoke run.
"""

# pylint: disable=too-many-locals

import argparse
import contextlib
import functools
import gc
import io
import os
import time
import typing as tp
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests  # type: ignore[import-untyped]
import torch
from implicit.als import AlternatingLeastSquares
from pytorch_lightning import Callback, LightningModule, Trainer, seed_everything
from pytorch_lightning.accelerators import CPUAccelerator
from threadpoolctl import threadpool_limits

import rectools
from rectools import Columns
from rectools.dataset import Dataset, Interactions
from rectools.metrics import MAP, NDCG, CatalogCoverage, MeanInvUserFreq, Recall, Serendipity
from rectools.model_selection import TimeRangeSplitter
from rectools.models import EASEModel, ImplicitALSWrapperModel, LightGCNModel, PopularModel, SASRecModel
from rectools.models.base import ModelBase
from rectools.models.nn.item_net import IdEmbeddingsItemNet, ItemNetBase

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

# Selected on the validation week of full KION (see "LightGCN ablation" section of the report)
LIGHTGCN_PARAMS: tp.Dict[str, tp.Any] = {
    "n_factors": 64,
    "lr": 1e-2,
    "regularization": 3e-2,
    "epochs": 20,
    "batch_size": 32768,
}
LIGHTGCN_TUNE_LAYERS = 2
LIGHTGCN_TUNE_MAX_EPOCHS = 20
# Changes of the base config, one parameter at a time
LIGHTGCN_ABLATION: tp.Dict[str, tp.Sequence[tp.Any]] = {
    "n_layers": (0, 1, 3, 4),
    "n_factors": (32, 128),
    "regularization": (1e-4, 1e-2, 1e-1),
    "lr": (1e-3, 3e-3),
    "batch_size": (16384, 65536),
    "seed": (43,),  # the same base config, shows the noise level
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


def make_trainer(
    device: str, epochs: int, deterministic: bool = False, callbacks: tp.Optional[tp.List[Callback]] = None
) -> Trainer:
    """Lightning trainer for torch models without logging and checkpoints."""
    return Trainer(
        callbacks=callbacks,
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
    # GPU ranking converts the sparse users x items matrix to dense: more than 16 GB of RAM for full KION test users
    model = EASEModel(regularization=500, recommend_use_gpu_ranking=False)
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
    epochs = ctx.extras.get("lightgcn_epochs", {}).get(n_layers, LIGHTGCN_PARAMS["epochs"])
    params = {**LIGHTGCN_PARAMS, "n_layers": n_layers, "epochs": epochs}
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
        "--models", nargs="+", choices=list(MODEL_FACTORIES), default=list(MODEL_FACTORIES), help="Models to run"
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


class ValidationCallback(Callback):
    """Evaluate LightGCN on the validation week after every training epoch."""

    def __init__(self, model: LightGCNModel, dataset: Dataset, test: pd.DataFrame, train: pd.DataFrame) -> None:
        self.model = model
        self.dataset = dataset
        self.test = test
        self.train = train
        self.history: tp.List[tp.Dict[str, float]] = []

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        with torch.no_grad():
            user_embeddings, item_embeddings = pl_module()
        # `fit` sets embeddings only at the end, setting them here lets `recommend` be reused
        self.model.user_embeddings = user_embeddings.detach().cpu().numpy()
        self.model.item_embeddings = item_embeddings.detach().cpu().numpy()
        self.model.is_fitted = True
        test_users = self.test[Columns.User].unique()
        reco = self.model.recommend(test_users, self.dataset, k=K, filter_viewed=True)
        metrics = calc_benchmark_metrics(reco, self.test, self.train, self.train[Columns.Item].unique())
        self.history.append({"epoch": trainer.current_epoch + 1, **metrics})


def tune_lightgcn(train: pd.DataFrame, items: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Ablation of LightGCN on the validation week: base config and one-parameter changes, best epoch by MAP."""
    val_split = split_last_week(train)
    ctx = make_context(val_split.train, items, args)
    variants: tp.List[tp.Dict[str, tp.Any]] = [{}]
    variants += [{name: value} for name, values in LIGHTGCN_ABLATION.items() for value in values]
    metric_names = [f"MAP@{K}", f"Recall@{K}", f"NDCG@{K}", f"CatalogCoverage@{K}"]
    dataset = Dataset.construct(ctx.train)
    results = []
    for changes in variants:
        changed = ", ".join(f"{name}={value}" for name, value in changes.items()) or "base"
        changes = dict(changes)
        seed_everything(changes.pop("seed", ctx.seed), workers=True)
        params = {**LIGHTGCN_PARAMS, "n_layers": LIGHTGCN_TUNE_LAYERS, **changes, "epochs": LIGHTGCN_TUNE_MAX_EPOCHS}
        callbacks: tp.List[Callback] = []  # filled after the model is created, the trainer is built in `fit`
        model = LightGCNModel(
            **params,
            recommend_use_gpu_ranking=ctx.device == "gpu",
            get_trainer_func=functools.partial(make_trainer, ctx.device, LIGHTGCN_TUNE_MAX_EPOCHS, callbacks=callbacks),
        )
        callback = ValidationCallback(model, dataset, val_split.test, ctx.train)
        callbacks.append(callback)
        print(f"[lightgcn ablation] {changed}, params: {params}")
        model.fit(dataset)

        history = pd.DataFrame(callback.history)
        best = history.loc[history[f"MAP@{K}"].idxmax()]
        result = {
            "changed": changed,
            **{name: params[name] for name in ("n_layers", "n_factors", "lr", "regularization", "batch_size")},
            "best_epoch": int(best["epoch"]),
            **{name: float(best[name]) for name in metric_names},
            f"MAP@{K}_last": float(history[f"MAP@{K}"].iloc[-1]),
        }
        print(f"[lightgcn ablation] {changed}: {result}")
        results.append(result)
        # Model, callback and trainer reference each other: without this every variant keeps about 1 GB of RAM
        gc.collect()
    return pd.DataFrame(results)


# ####  --------------  Report  --------------  #### #


def format_table(df: pd.DataFrame) -> str:
    """Markdown table without extra dependencies: floats with 4 significant digits."""

    def fmt(value: tp.Any) -> str:
        return f"{value:.4g}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(fmt, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def lightgcn_ablation_section(ctx: BenchmarkContext) -> str:
    ablation = ctx.extras.get("lightgcn_ablation")
    if ablation is None:
        return ""
    base = {**LIGHTGCN_PARAMS, "n_layers": LIGHTGCN_TUNE_LAYERS}
    base.pop("epochs")
    return (
        "## LightGCN ablation (validation week)\n\n"
        f"Base config `{base}`, every other row changes one parameter. "
        f"Each variant is trained for {LIGHTGCN_TUNE_MAX_EPOCHS} epochs and evaluated after every epoch, "
        f"metrics are shown for the best epoch by MAP@{K}.\n"
        f"Validation: the same split applied to train, {ctx.extras['validation_info']}.\n\n"
        f"{format_table(ablation)}\n\n"
        f"Popular on the same validation week: MAP@{K} = {ctx.extras['validation_popular'][f'MAP@{K}']:.4g}.\n\n"
        f"Epochs used on the test week: `{ctx.extras['lightgcn_epochs']}`\n"
    )


REPORT_SECTIONS.append(lightgcn_ablation_section)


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
    print("Self-check passed")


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
        ablation = tune_lightgcn(split.train, items, args)
        layers_rows = ablation[(ablation["changed"] == "base") | ablation["changed"].str.startswith("n_layers=")]
        extras["lightgcn_ablation"] = ablation
        extras["lightgcn_epochs"] = {int(row.n_layers): int(row.best_epoch) for row in layers_rows.itertuples()}
        extras["validation_info"] = split_last_week(split.train).info
        extras["validation_popular"] = evaluate_on_validation("popular", make_popular, split.train, items, args)
        print(f"LightGCN ablation:\n{ablation[['changed', 'best_epoch', f'MAP@{K}', f'MAP@{K}_last']]}")

    ctx = make_context(split.train, items, args)
    ctx.extras.update(extras)
    results = [evaluate_model(name, MODEL_FACTORIES[name], ctx, split.test) for name in args.models]

    args.output.write_text(make_report(ctx, split, results, args.max_users))
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
