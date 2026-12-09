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

"""Semantic IDs: residual quantization of item content embeddings into hierarchical codes."""

import typing as tp

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

from rectools.exceptions import NotFittedError

_TRANSFORM_BATCH_SIZE = 10_000


def _check_embeddings(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be a 2D array, got array with {embeddings.ndim} dimensions")
    embeddings = embeddings.astype(np.float64)
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings must not contain NaN or infinite values")
    return embeddings


def _nearest_centroids(vectors: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    codes = np.empty(len(vectors), dtype=np.int64)
    for start in range(0, len(vectors), _TRANSFORM_BATCH_SIZE):
        # distances from coordinate differences: the expanded `‖x‖² - 2xc + ‖c‖²` loses precision for large offsets
        distances = cdist(vectors[start : start + _TRANSFORM_BATCH_SIZE], codebook, metric="sqeuclidean")
        codes[start : start + _TRANSFORM_BATCH_SIZE] = distances.argmin(axis=1)
    return codes


def _kmeans_pp_init(data: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    # scipy `minit="++"` recomputes distances to all chosen centroids on each step, here they are updated incrementally
    centroids = np.empty((n_clusters, data.shape[1]))
    centroids[0] = data[rng.integers(len(data))]
    min_dist = cdist(data, centroids[:1], metric="sqeuclidean").ravel()
    for i in range(1, n_clusters):
        total = min_dist.sum()
        # all points coincide with chosen centroids: fall back to uniform choice
        probs = min_dist / total if total > 0 else None
        centroids[i] = data[rng.choice(len(data), p=probs)]
        min_dist = np.minimum(min_dist, cdist(data, centroids[i : i + 1], metric="sqeuclidean").ravel())
    return centroids


class ResidualKMeansQuantizer:
    """
    Residual k-means quantizer that turns item embeddings into hierarchical semantic IDs.

    On the first level item embeddings are clustered with k-means, on each next level
    the residuals left after subtracting the centroids of the previous levels are clustered.
    The code of an item is the sequence of its nearest centroid indices on all levels,
    so similar items share code prefixes.
    See "Better Generalization with Semantic IDs" (Singh et al., RecSys 2024).

    Embeddings are not normalized inside, normalize them beforehand if needed.
    k-means is single-threaded, so for big catalogs the quantizer can be fitted on a sample of items
    and then `transform` can be called for all items.

    Parameters
    ----------
    n_levels : int, default 3
        Number of code levels (codebooks).
    codebook_size : int, default 256
        Number of centroids in each codebook.
    n_iter : int, default 20
        Number of k-means iterations on each level.
    random_state : int, optional, default ``None``
        Seed for k-means++ initialization.

    Attributes
    ----------
    codebooks : list(np.ndarray)
        Codebooks of shape ``(codebook_size, dim)`` for each level. Available after `fit`.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> embeddings = rng.normal(size=(100, 8))
    >>> quantizer = ResidualKMeansQuantizer(n_levels=2, codebook_size=4, random_state=42).fit(embeddings)
    >>> codes = quantizer.transform(embeddings)
    >>> codes.shape
    (100, 2)
    >>> bool(((codes >= 0) & (codes < 4)).all())
    True
    """

    def __init__(
        self,
        n_levels: int = 3,
        codebook_size: int = 256,
        n_iter: int = 20,
        random_state: tp.Optional[int] = None,
    ) -> None:
        if n_levels < 1:
            raise ValueError(f"`n_levels` must be at least 1, got {n_levels}")
        if codebook_size < 2:
            raise ValueError(f"`codebook_size` must be at least 2, got {codebook_size}")
        if n_iter < 1:
            raise ValueError(f"`n_iter` must be at least 1, got {n_iter}")
        self.n_levels = n_levels
        self.codebook_size = codebook_size
        self.n_iter = n_iter
        self.random_state = random_state
        self.codebooks: tp.List[np.ndarray] = []

    def fit(self, embeddings: np.ndarray) -> "ResidualKMeansQuantizer":
        """
        Fit codebooks on item embeddings.

        Parameters
        ----------
        embeddings : np.ndarray
            Item embeddings of shape ``(n_items, dim)``.

        Returns
        -------
        ResidualKMeansQuantizer
            Fitted quantizer.
        """
        residuals = _check_embeddings(embeddings)
        if len(residuals) < self.codebook_size:
            raise ValueError(
                f"Number of items ({len(residuals)}) must be at least `codebook_size` ({self.codebook_size})"
            )
        rng = np.random.default_rng(self.random_state)
        codebooks = []
        for _ in range(self.n_levels):
            init = _kmeans_pp_init(residuals, self.codebook_size, rng)
            codebook, _ = kmeans2(residuals, init, iter=self.n_iter, minit="matrix", seed=rng)
            # kmeans2 labels are assigned before the last centroids update, so recompute nearest centroids
            residuals = residuals - codebook[_nearest_centroids(residuals, codebook)]
            codebooks.append(codebook)
        self.codebooks = codebooks
        return self

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Convert embeddings to semantic ID codes.

        Parameters
        ----------
        embeddings : np.ndarray
            Embeddings of shape ``(n, dim)`` with the same ``dim`` as in `fit`.

        Returns
        -------
        np.ndarray
            Integer codes of shape ``(n, n_levels)`` with values in ``[0, codebook_size)``.
        """
        if not self.codebooks:
            raise NotFittedError(self.__class__.__name__)
        residuals = _check_embeddings(embeddings)
        dim = self.codebooks[0].shape[1]
        if residuals.shape[1] != dim:
            raise ValueError(f"Embeddings dimension must be {dim} as in `fit`, got {residuals.shape[1]}")
        codes = np.empty((len(residuals), self.n_levels), dtype=np.int64)
        for level, codebook in enumerate(self.codebooks):
            codes[:, level] = _nearest_centroids(residuals, codebook)
            residuals = residuals - codebook[codes[:, level]]
        return codes


def semantic_ids_to_item_features(
    item_ids: tp.Sequence[tp.Any],
    codes: np.ndarray,
    mode: tp.Literal["prefix", "unigram"] = "prefix",
    feature_prefix: str = "sid",
) -> pd.DataFrame:
    """
    Convert semantic ID codes to categorical item features table for `Dataset.construct`.

    Feature names are ``f"{feature_prefix}_{level}"`` for levels ``1..n_levels``,
    pass them as `cat_item_features` to `Dataset.construct`.
    In ``"prefix"`` mode the value of level ``l`` is the code prefix of levels ``1..l``
    (codes ``(17, 203, 5)`` give values ``"17"``, ``"17_203"``, ``"17_203_5"``),
    in ``"unigram"`` mode it is the code of level ``l`` only (``"17"``, ``"203"``, ``"5"``).

    Items from the features table that are absent in interactions are added to the dataset as warm items,
    so filter the table by items of the training interactions before `Dataset.construct`.

    Parameters
    ----------
    item_ids : sequence
        External item ids, unique.
    codes : np.ndarray
        Codes of shape ``(n_items, n_levels)``, e.g. from `ResidualKMeansQuantizer.transform`.
    mode : {"prefix", "unigram"}, default "prefix"
        How to build feature values from codes.
    feature_prefix : str, default "sid"
        Prefix of feature names.

    Returns
    -------
    pd.DataFrame
        Table with columns ``id``, ``feature``, ``value``, values are strings.
        Rows follow the order of `item_ids`, levels increase within each item.

    Examples
    --------
    >>> features = semantic_ids_to_item_features(["a", "b"], np.array([[17, 203, 5], [17, 4, 1]]))
    >>> features
      id feature     value
    0  a   sid_1        17
    1  a   sid_2    17_203
    2  a   sid_3  17_203_5
    3  b   sid_1        17
    4  b   sid_2      17_4
    5  b   sid_3    17_4_1
    >>> cat_item_features = [f"sid_{level}" for level in range(1, 4)]
    """
    if mode not in ("prefix", "unigram"):
        raise ValueError(f"Unknown mode `{mode}`, expected 'prefix' or 'unigram'")
    codes = np.asarray(codes)
    if codes.ndim != 2:
        raise ValueError(f"Codes must be a 2D array, got array with {codes.ndim} dimensions")
    ids = pd.Series(item_ids)
    if len(ids) != len(codes):
        raise ValueError(f"Lengths of `item_ids` ({len(ids)}) and `codes` ({len(codes)}) don't match")
    if ids.duplicated().any():
        raise ValueError("`item_ids` must be unique")

    n_levels = codes.shape[1]
    values = pd.DataFrame(codes).astype(str)
    if mode == "prefix":
        for level in range(1, n_levels):
            values[level] = values[level - 1] + "_" + values[level]
    return pd.DataFrame(
        {
            "id": np.repeat(ids.to_numpy(), n_levels),
            "feature": np.tile([f"{feature_prefix}_{level}" for level in range(1, n_levels + 1)], len(codes)),
            "value": values.to_numpy().ravel(),
        }
    )
