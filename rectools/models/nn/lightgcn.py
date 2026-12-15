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

"""LightGCN model."""

# pylint: disable=abstract-method

import typing as tp
import warnings

import numpy as np
import torch
import typing_extensions as tpe
from scipy import sparse

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from pytorch_lightning import LightningModule, Trainer

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from rectools.dataset import Dataset

from ..base import ModelConfig
from ..rank import Distance
from ..vector import Factors, VectorModel
from .utils import TrainerCallable, TrainerCallableSerialized


def build_normalized_adjacency(ui_csr: sparse.csr_matrix) -> sparse.csr_matrix:
    """
    Build symmetrically normalized adjacency matrix ``D^-1/2 A D^-1/2`` of a bipartite user-item graph.

    Duplicated user-item pairs and interaction weights are ignored: every unique pair is an edge with weight 1.

    Parameters
    ----------
    ui_csr : csr_matrix
        User-item matrix of shape ``(n_users, n_items)``.

    Returns
    -------
    csr_matrix
        Symmetric matrix of shape ``(n_users + n_items, n_users + n_items)``: users go first, then items.
    """
    graph = sparse.csr_matrix(ui_csr, dtype=np.float32, copy=True)
    graph.sum_duplicates()
    graph.data.fill(1)
    adjacency = sparse.bmat([[None, graph], [graph.T, None]], format="csr", dtype=np.float32)
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    degrees[degrees == 0] = 1  # isolated nodes keep zero rows instead of division by zero
    d_inv_sqrt = sparse.diags(1 / np.sqrt(degrees)).astype(np.float32)
    normalized = (d_inv_sqrt @ adjacency @ d_inv_sqrt).tocsr()
    normalized.sort_indices()
    return normalized


def to_torch_sparse(matrix: sparse.csr_matrix) -> torch.Tensor:
    """Convert scipy CSR matrix to torch CSR tensor or to COO tensor if CSR is unavailable (old torch)."""
    if hasattr(torch, "sparse_csr_tensor"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
            return torch.sparse_csr_tensor(
                torch.from_numpy(matrix.indptr.astype(np.int64)),
                torch.from_numpy(matrix.indices.astype(np.int64)),
                torch.from_numpy(matrix.data),
                matrix.shape,
            )
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(coo.data), coo.shape).coalesce()


class _SymmetricSparseMM(torch.autograd.Function):  # pylint: disable=abstract-method
    """Product of a symmetric sparse matrix and a dense one: gradient is the same product, no transpose needed."""

    @staticmethod
    def forward(ctx: tp.Any, matrix: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        ctx.matrix = matrix
        return matrix @ dense

    @staticmethod
    def backward(ctx: tp.Any, grad: torch.Tensor) -> tp.Tuple[None, torch.Tensor]:  # type: ignore[override]
        return None, ctx.matrix @ grad


class LightGCNLightningModule(LightningModule):
    """
    Lightning module for LightGCN training with BPR loss.

    Parameters
    ----------
    ui_csr : csr_matrix
        Binary user-item matrix of training interactions.
    n_factors : int
        Embedding dimension.
    n_layers : int
        Number of propagation layers.
    lr : float
        Learning rate for Adam optimizer.
    regularization : float
        L2 regularization coefficient for layer 0 embeddings of batch users, positives and negatives.
    """

    def __init__(
        self,
        ui_csr: sparse.csr_matrix,
        n_factors: int,
        n_layers: int,
        lr: float,
        regularization: float,
    ) -> None:
        super().__init__()
        self.n_users, self.n_items = ui_csr.shape
        self.n_layers = n_layers
        self.lr = lr
        self.regularization = regularization

        self.embeddings = nn.Embedding(self.n_users + self.n_items, n_factors)
        nn.init.normal_(self.embeddings.weight, std=0.1)

        self.adjacency: torch.Tensor
        self.positive_keys: torch.Tensor
        if n_layers > 0:
            adjacency = to_torch_sparse(build_normalized_adjacency(ui_csr))
            self.register_buffer("adjacency", adjacency, persistent=False)

        ui_coo = ui_csr.tocoo()
        keys = np.unique(ui_coo.row.astype(np.int64) * self.n_items + ui_coo.col)
        self.register_buffer("positive_keys", torch.from_numpy(keys), persistent=False)

        # Users with no interactions or with the whole catalog (no valid negatives) are not sampled
        degrees = np.diff(ui_csr.indptr)
        trainable_users = np.flatnonzero((degrees > 0) & (degrees < self.n_items))
        self.indptr: torch.Tensor
        self.indices: torch.Tensor
        self.trainable_users: torch.Tensor
        self.register_buffer("indptr", torch.from_numpy(ui_csr.indptr.astype(np.int64)), persistent=False)
        self.register_buffer("indices", torch.from_numpy(ui_csr.indices.astype(np.int64)), persistent=False)
        self.register_buffer("trainable_users", torch.from_numpy(trainable_users.astype(np.int64)), persistent=False)

    def forward(self) -> tp.Tuple[torch.Tensor, torch.Tensor]:  # pylint: disable=arguments-differ
        """Return final user and item embeddings: mean of embeddings of layers ``0..n_layers``."""
        layer = self.embeddings.weight
        if self.n_layers == 0:
            return layer[: self.n_users], layer[self.n_users :]
        total = layer
        for _ in range(self.n_layers):
            layer = _SymmetricSparseMM.apply(self.adjacency, layer)
            total = total + layer
        final = total / (self.n_layers + 1)
        return final[: self.n_users], final[self.n_users :]

    def sample_positives(self, n: int) -> tp.Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample `n` user-item pairs: user uniformly with replacement among trainable users,
        then positive item uniformly among items of this user.
        """
        device = self.trainable_users.device
        users = self.trainable_users[torch.randint(0, self.trainable_users.numel(), (n,), device=device)]
        starts = self.indptr[users]
        # Integer modulo keeps offsets strictly below degree, its bias is at most degree / 2^62
        offsets = torch.randint(0, 2**62, (n,), device=device) % (self.indptr[users + 1] - starts)
        return users, self.indices[starts + offsets]

    def sample_negatives(self, users: torch.Tensor) -> torch.Tensor:
        """Sample one item per user uniformly among items the user did not interact with."""
        negatives = torch.randint(0, self.n_items, users.shape, device=users.device)
        to_resample = self._is_positive(users, negatives)
        while to_resample.any():
            negatives[to_resample] = torch.randint(0, self.n_items, (int(to_resample.sum()),), device=users.device)
            to_resample[to_resample.clone()] = self._is_positive(users[to_resample], negatives[to_resample])
        return negatives

    def _is_positive(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        keys = users * self.n_items + items
        positions = torch.searchsorted(self.positive_keys, keys).clamp(max=self.positive_keys.numel() - 1)
        return self.positive_keys[positions] == keys

    def compute_loss(self, users: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        """BPR loss on final embeddings plus L2 regularization on layer 0 embeddings."""
        user_embs, item_embs = self()
        pos_scores = (user_embs[users] * item_embs[positives]).sum(dim=1)
        neg_scores = (user_embs[users] * item_embs[negatives]).sum(dim=1)
        bpr = -nn.functional.logsigmoid(pos_scores - neg_scores).mean()  # pylint: disable=not-callable

        weight = self.embeddings.weight
        reg = (
            weight[users].pow(2).sum()
            + weight[self.n_users + positives].pow(2).sum()
            + weight[self.n_users + negatives].pow(2).sum()
        ) / (2 * users.shape[0])
        return bpr + self.regularization * reg

    def training_step(self, batch: tp.List[torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step: `batch` holds the number of user-item pairs to sample."""
        batch_size = int(batch[0])
        users, positives = self.sample_positives(batch_size)
        loss = self.compute_loss(users, positives, self.sample_negatives(users))
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        return loss

    def configure_optimizers(self) -> torch.optim.Adam:
        """Choose what optimizers and learning-rate schedulers to use in optimization"""
        return torch.optim.Adam(self.parameters(), lr=self.lr)


class LightGCNModelConfig(ModelConfig):
    """Config for `LightGCN` model."""

    n_factors: int = 64
    n_layers: int = 3
    lr: float = 1e-3
    regularization: float = 1e-4
    batch_size: int = 2048
    epochs: int = 20
    deterministic: bool = False
    get_trainer_func: tp.Optional[TrainerCallableSerialized] = None
    recommend_n_threads: int = 0
    recommend_use_gpu_ranking: bool = True


class LightGCNModel(VectorModel[LightGCNModelConfig]):
    """
    LightGCN model: graph collaborative filtering for implicit feedback.

    Layer 0 embeddings of users and items are propagated over the symmetrically normalized
    user-item graph ``D^-1/2 A D^-1/2``. Final embeddings are the mean of layers ``0..n_layers``.
    Training uses BPR loss with one negative per positive pair, sampled uniformly among items
    the user did not interact with, and L2 regularization of layer 0 embeddings.
    As in the official implementation, a positive pair is sampled by choosing a user uniformly
    with replacement and then one of the user's items uniformly. Users who interacted with
    the whole catalog are not sampled. An epoch has as many sampled pairs as there are unique
    user-item pairs of the other users.
    Recommendations use dot product for u2i and cosine similarity for i2i.

    The graph is built from unique user-item pairs: repeated interactions, weights,
    user and item features are ignored. Warm and cold users and items are not supported.

    See https://arxiv.org/abs/2002.02126.

    Full graph propagation is performed on every training step, so the embedding matrix
    of shape ``(n_users + n_items, n_factors)`` and its copies for every layer must fit into
    the device memory.

    Parameters
    ----------
    n_factors : int, default 64
        Embedding dimension.
    n_layers : int, default 3
        Number of graph propagation layers. With ``0`` the model is matrix factorization with BPR loss.
    lr : float, default 1e-3
        Learning rate for Adam optimizer.
    regularization : float, default 1e-4
        L2 regularization coefficient for layer 0 embeddings.
    batch_size : int, default 2048
        Number of sampled positive user-item pairs in a batch. The last batch of an epoch may be smaller.
    epochs : int, default 20
        Number of epochs. Every epoch has as many sampled pairs as there are unique user-item pairs
        in the training data (excluding users with the whole catalog), so it takes
        ``ceil(n_pairs / batch_size)`` optimization steps.
        Used only if `get_trainer_func` is not set.
    deterministic : bool, default ``False``
        `deterministic` flag passed to lightning trainer. Used only if `get_trainer_func` is not set.
        Sparse matrix multiplication may be unavailable in deterministic mode on GPU.
    get_trainer_func : Callable[[], Trainer], optional, default ``None``
        Function that returns a custom lightning trainer. It is called in the beginning of every `fit`,
        so it can also be used to fix random seeds. If ``None``, a trainer is created with
        `epochs` and `deterministic` parameters, without logging and checkpoints.
        In config the function is stored as an importable path.
    recommend_n_threads : int, default 0
        Number of threads to use for recommendation ranking on CPU.
        Specifying ``0`` means to default to the number of cores on the machine.
        If you want to change this parameter after model is initialized,
        you can manually assign new value to model `recommend_n_threads` attribute.
    recommend_use_gpu_ranking : bool, default ``True``
        Flag to use GPU for recommendation ranking. Please note that GPU and CPU ranking may provide
        different ordering of items with identical scores in recommendation table.
        If ``True``, `implicit.gpu.HAS_CUDA` will also be checked before ranking.
        If you want to change this parameter after model is initialized,
        you can manually assign new value to model `recommend_use_gpu_ranking` attribute.
    verbose : int, default 0
        Degree of verbose output. If 0, no output will be provided.

    Examples
    --------
    >>> import pandas as pd
    >>> from rectools import Columns
    >>> from rectools.dataset import Dataset
    >>> from rectools.models import LightGCNModel
    >>> interactions = pd.DataFrame(
    ...     [[10, 1], [10, 2], [20, 2], [20, 3], [30, 1], [30, 3]],
    ...     columns=Columns.UserItem,
    ... ).assign(**{Columns.Weight: 1, Columns.Datetime: "2026-01-01"})
    >>> dataset = Dataset.construct(interactions)
    >>> model = LightGCNModel(n_factors=8, n_layers=2, epochs=2).fit(dataset)  # doctest: +SKIP
    >>> model.recommend([10, 20], dataset, k=1, filter_viewed=True)  # doctest: +SKIP
    """

    recommends_for_warm = False
    recommends_for_cold = False

    u2i_dist = Distance.DOT
    i2i_dist = Distance.COSINE

    config_class = LightGCNModelConfig

    def __init__(
        self,
        n_factors: int = 64,
        n_layers: int = 3,
        lr: float = 1e-3,
        regularization: float = 1e-4,
        batch_size: int = 2048,
        epochs: int = 20,
        deterministic: bool = False,
        get_trainer_func: tp.Optional[TrainerCallable] = None,
        recommend_n_threads: int = 0,
        recommend_use_gpu_ranking: bool = True,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        invalid_params = {
            "n_factors": n_factors <= 0,
            "n_layers": n_layers < 0,
            "batch_size": batch_size <= 0,
            "epochs": epochs <= 0,
            "lr": not np.isfinite(lr) or lr <= 0,
            "regularization": not np.isfinite(regularization) or regularization < 0,
        }
        for name, is_invalid in invalid_params.items():
            if is_invalid:
                raise ValueError(f"Invalid `{name}` value: {locals()[name]}")

        self.n_factors = n_factors
        self.n_layers = n_layers
        self.lr = lr
        self.regularization = regularization
        self.batch_size = batch_size
        self.epochs = epochs
        self.deterministic = deterministic
        self.get_trainer_func = get_trainer_func
        self.recommend_n_threads = recommend_n_threads
        self.recommend_use_gpu_ranking = recommend_use_gpu_ranking

        self.user_embeddings: np.ndarray
        self.item_embeddings: np.ndarray

    def _get_config(self) -> LightGCNModelConfig:
        return LightGCNModelConfig(
            cls=self.__class__,
            n_factors=self.n_factors,
            n_layers=self.n_layers,
            lr=self.lr,
            regularization=self.regularization,
            batch_size=self.batch_size,
            epochs=self.epochs,
            deterministic=self.deterministic,
            get_trainer_func=self.get_trainer_func,
            recommend_n_threads=self.recommend_n_threads,
            recommend_use_gpu_ranking=self.recommend_use_gpu_ranking,
            verbose=self.verbose,
        )

    @classmethod
    def _from_config(cls, config: LightGCNModelConfig) -> tpe.Self:
        return cls(
            n_factors=config.n_factors,
            n_layers=config.n_layers,
            lr=config.lr,
            regularization=config.regularization,
            batch_size=config.batch_size,
            epochs=config.epochs,
            deterministic=config.deterministic,
            get_trainer_func=config.get_trainer_func,
            recommend_n_threads=config.recommend_n_threads,
            recommend_use_gpu_ranking=config.recommend_use_gpu_ranking,
            verbose=config.verbose,
        )

    def _init_trainer(self) -> Trainer:
        if self.get_trainer_func is not None:
            return self.get_trainer_func()
        return Trainer(
            max_epochs=self.epochs,
            min_epochs=self.epochs,
            deterministic=self.deterministic,
            enable_progress_bar=self.verbose > 0,
            enable_model_summary=self.verbose > 0,
            logger=self.verbose > 0,
            enable_checkpointing=False,
            devices=1,
        )

    def _fit(self, dataset: Dataset) -> None:  # type: ignore
        # Trainer goes first: `get_trainer_func` may fix seeds for embeddings init and sampling
        trainer = self._init_trainer()

        ui_csr = dataset.get_user_item_matrix(include_weights=False).copy()
        ui_csr.sum_duplicates()
        ui_csr.data.fill(1)
        # Users who interacted with the whole catalog have no valid negatives
        degrees = np.diff(ui_csr.indptr)
        n_pairs = int(degrees[degrees < ui_csr.shape[1]].sum())
        if n_pairs == 0:
            raise ValueError("No user-item pairs for training: every user interacted with all items")
        # Pairs are sampled inside `training_step`, the loader only yields batch sizes
        n_batches = -(-n_pairs // self.batch_size)
        batch_sizes = torch.full((n_batches,), self.batch_size, dtype=torch.int64)
        batch_sizes[-1] = n_pairs - (n_batches - 1) * self.batch_size
        dataloader = DataLoader(TensorDataset(batch_sizes), batch_size=None)

        lightning_model = LightGCNLightningModule(ui_csr, self.n_factors, self.n_layers, self.lr, self.regularization)
        trainer.fit(lightning_model, dataloader)

        lightning_model.eval()
        with torch.no_grad():
            user_embeddings, item_embeddings = lightning_model()
        # With `n_layers=0` embeddings are views of the parameter and keep `requires_grad`
        self.user_embeddings = user_embeddings.detach().cpu().numpy()
        self.item_embeddings = item_embeddings.detach().cpu().numpy()

    def _get_users_factors(self, dataset: Dataset) -> Factors:
        return Factors(self.user_embeddings)

    def _get_items_factors(self, dataset: Dataset) -> Factors:
        return Factors(self.item_embeddings)
