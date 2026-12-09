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

import subprocess  # nosec
import sys
import typing as tp

import numpy as np
import pandas as pd
import pytest
from pytorch_lightning import Trainer
from scipy.cluster.vq import kmeans2

from rectools import Columns
from rectools.dataset import Dataset, SparseFeatures
from rectools.exceptions import NotFittedError
from rectools.models import BERT4RecModel, SASRecModel
from rectools.models.nn.item_net import CatFeaturesItemNet, IdEmbeddingsItemNet
from rectools.models.semantic_ids import ResidualKMeansQuantizer, semantic_ids_to_item_features

from .utils import assert_save_load_do_not_change_model

SID_FEATURES = ["sid_1", "sid_2", "sid_3"]


def reconstruct(quantizer: ResidualKMeansQuantizer, codes: np.ndarray, n_levels: int) -> np.ndarray:
    return sum(quantizer.codebooks[level][codes[:, level]] for level in range(n_levels))


def get_trainer() -> Trainer:
    return Trainer(
        max_epochs=2,
        min_epochs=2,
        deterministic=True,
        accelerator="cpu",
        enable_checkpointing=False,
        logger=False,
        devices=1,
    )


class TestResidualKMeansQuantizer:
    @pytest.fixture
    def embeddings(self) -> np.ndarray:
        return np.random.default_rng(0).normal(size=(200, 8))

    def test_quantizer_codes_shape_and_range(self, embeddings: np.ndarray) -> None:
        quantizer = ResidualKMeansQuantizer(n_levels=3, codebook_size=16, random_state=1).fit(embeddings)
        codes = quantizer.transform(embeddings)
        assert codes.shape == (200, 3)
        assert np.issubdtype(codes.dtype, np.integer)
        assert codes.min() >= 0 and codes.max() < 16
        assert len(quantizer.codebooks) == 3
        assert all(codebook.shape == (16, 8) for codebook in quantizer.codebooks)

    def test_quantizer_separable_clusters(self) -> None:
        rng = np.random.default_rng(0)
        centers = np.eye(4) * 100
        cluster = np.repeat(np.arange(4), 20)
        embeddings = centers[cluster] + rng.normal(scale=0.1, size=(80, 4))
        codes = (
            ResidualKMeansQuantizer(n_levels=2, codebook_size=4, random_state=0).fit(embeddings).transform(embeddings)
        )
        first_level = pd.Series(codes[:, 0]).groupby(cluster)
        assert (first_level.nunique() == 1).all()
        assert first_level.first().nunique() == 4

    def test_quantizer_fit_and_transform_are_consistent(self) -> None:
        embeddings = np.arange(8, dtype=float).reshape(-1, 1)
        # kmeans2 itself assigns point 5 to the non-nearest final centroid here
        centroids, labels = kmeans2(embeddings, 2, iter=1, minit="++", seed=np.random.default_rng(1))
        assert labels[5] != np.abs(embeddings - centroids.ravel()).argmin(axis=1)[5]

        quantizer = ResidualKMeansQuantizer(n_levels=2, codebook_size=2, n_iter=1, random_state=1).fit(embeddings)
        codes = quantizer.transform(embeddings)
        np.testing.assert_array_equal(quantizer.codebooks[0], centroids)
        residuals = embeddings
        for level, codebook in enumerate(quantizer.codebooks):
            np.testing.assert_array_equal(codes[:, level], np.abs(residuals - codebook.ravel()).argmin(axis=1))
            residuals = residuals - codebook[codes[:, level]]
        # second codebook was fitted on residuals from the nearest first level centroids
        expected_second, _ = kmeans2(
            embeddings - centroids[codes[:, 0]],
            2,
            iter=1,
            minit="++",
            seed=_rng_after_first_level(embeddings),
        )
        np.testing.assert_array_equal(quantizer.codebooks[1], expected_second)

    def test_quantizer_codes_with_large_common_offset(self) -> None:
        embeddings = (1e9 + np.arange(8, dtype=float)).reshape(-1, 1)
        quantizer = ResidualKMeansQuantizer(n_levels=1, codebook_size=2, random_state=42).fit(embeddings)
        codes = quantizer.transform(embeddings)
        np.testing.assert_array_equal(codes[:, 0], np.abs(embeddings - quantizer.codebooks[0].ravel()).argmin(axis=1))
        assert codes[:4, 0].tolist() == [codes[0, 0]] * 4
        assert codes[4:, 0].tolist() == [1 - codes[0, 0]] * 4

    def test_quantizer_reconstruction_error_does_not_grow(self, embeddings: np.ndarray) -> None:
        quantizer = ResidualKMeansQuantizer(n_levels=4, codebook_size=16, random_state=1).fit(embeddings)
        codes = quantizer.transform(embeddings)
        errors = [
            ((embeddings - reconstruct(quantizer, codes, n_levels)) ** 2).sum(axis=1).mean() for n_levels in range(1, 5)
        ]
        assert all(prev >= cur for prev, cur in zip(errors, errors[1:]))

    def test_quantizer_transforms_new_embeddings(self, embeddings: np.ndarray) -> None:
        quantizer = ResidualKMeansQuantizer(n_levels=2, codebook_size=8, random_state=1).fit(embeddings)
        codebooks = [codebook.copy() for codebook in quantizer.codebooks]
        new_embeddings = np.random.default_rng(1).normal(size=(30, 8))
        codes = quantizer.transform(new_embeddings)
        assert codes.shape == (30, 2)
        for before, after in zip(codebooks, quantizer.codebooks):
            np.testing.assert_array_equal(before, after)
        expected_first = ((new_embeddings[:, None, :] - codebooks[0][None]) ** 2).sum(axis=2).argmin(axis=1)
        np.testing.assert_array_equal(codes[:, 0], expected_first)

    def test_quantizer_transform_before_fit_raises(self, embeddings: np.ndarray) -> None:
        with pytest.raises(NotFittedError):
            ResidualKMeansQuantizer().transform(embeddings)

    def test_quantizer_transform_other_dim_raises(self, embeddings: np.ndarray) -> None:
        quantizer = ResidualKMeansQuantizer(n_levels=1, codebook_size=4, random_state=1).fit(embeddings)
        with pytest.raises(ValueError, match="dimension"):
            quantizer.transform(embeddings[:, :4])

    @pytest.mark.parametrize(
        "bad_embeddings,match",
        (
            (np.ones(20), "2D"),
            (np.ones((2, 10, 2)), "2D"),
            (np.where(np.eye(20) == 1, np.nan, 1.0), "NaN"),
            (np.where(np.eye(20) == 1, np.inf, 1.0), "NaN"),
        ),
    )
    @pytest.mark.parametrize("method", ("fit", "transform"))
    def test_quantizer_invalid_embeddings_raise(
        self, embeddings: np.ndarray, bad_embeddings: np.ndarray, match: str, method: str
    ) -> None:
        quantizer = ResidualKMeansQuantizer(n_levels=1, codebook_size=4, random_state=1)
        if method == "transform":
            quantizer.fit(np.random.default_rng(0).normal(size=(20, 20)))
        with pytest.raises(ValueError, match=match):
            getattr(quantizer, method)(bad_embeddings)

    def test_quantizer_too_few_items_raises(self) -> None:
        with pytest.raises(ValueError, match="codebook_size"):
            ResidualKMeansQuantizer(codebook_size=16).fit(np.ones((10, 4)))

    @pytest.mark.parametrize(
        "kwargs",
        ({"n_levels": 0}, {"codebook_size": 1}, {"n_iter": 0}),
    )
    def test_quantizer_invalid_params_raise(self, kwargs: tp.Dict[str, int]) -> None:
        with pytest.raises(ValueError, match=next(iter(kwargs))):
            ResidualKMeansQuantizer(**kwargs)

    def test_quantizer_same_random_state_gives_same_codes(self, embeddings: np.ndarray) -> None:
        codes = [
            ResidualKMeansQuantizer(n_levels=3, codebook_size=16, random_state=7).fit(embeddings).transform(embeddings)
            for _ in range(2)
        ]
        np.testing.assert_array_equal(codes[0], codes[1])

    def test_quantizer_duplicate_embeddings(self) -> None:
        # residuals on the second level are all zero
        embeddings = np.repeat(np.random.default_rng(0).normal(size=(4, 8)), 5, axis=0)
        quantizer = ResidualKMeansQuantizer(n_levels=2, codebook_size=4, random_state=1).fit(embeddings)
        codes = quantizer.transform(embeddings)
        assert codes.min() >= 0 and codes.max() < 4
        assert all(np.isfinite(codebook).all() for codebook in quantizer.codebooks)


def _rng_after_first_level(embeddings: np.ndarray) -> np.random.Generator:
    rng = np.random.default_rng(1)
    kmeans2(embeddings, 2, iter=1, minit="++", seed=rng)
    return rng


class TestSemanticIdsToItemFeatures:
    @pytest.mark.parametrize(
        "mode,expected_values",
        (
            ("prefix", ["17", "17_203", "17_203_5", "1", "1_2", "1_2_3"]),
            ("unigram", ["17", "203", "5", "1", "2", "3"]),
        ),
    )
    def test_features_modes(self, mode: tp.Literal["prefix", "unigram"], expected_values: tp.List[str]) -> None:
        actual = semantic_ids_to_item_features(["a", "b"], np.array([[17, 203, 5], [1, 2, 3]]), mode=mode)
        expected = pd.DataFrame(
            {
                "id": ["a", "a", "a", "b", "b", "b"],
                "feature": SID_FEATURES * 2,
                "value": expected_values,
            }
        )
        pd.testing.assert_frame_equal(actual, expected)

    def test_features_custom_prefix(self) -> None:
        actual = semantic_ids_to_item_features([10], np.array([[1, 2]]), feature_prefix="code")
        assert actual["feature"].tolist() == ["code_1", "code_2"]

    @pytest.mark.parametrize(
        "item_ids,codes,mode,match",
        (
            ([1, 2], np.array([[1, 2]]), "prefix", "Lengths"),
            ([1, 1], np.array([[1, 2], [3, 4]]), "prefix", "unique"),
            ([1], np.array([1, 2]), "prefix", "2D"),
            ([1], np.array([[1, 2]]), "bigram", "Unknown mode"),
        ),
    )
    def test_features_invalid_input_raises(
        self, item_ids: tp.List[int], codes: np.ndarray, mode: tp.Any, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            semantic_ids_to_item_features(item_ids, codes, mode=mode)


class TestSemanticIdsInSequentialModels:
    @pytest.fixture
    def interactions(self) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        n_users, n_items, n_per_user = 20, 30, 6
        users = np.repeat(np.arange(n_users), n_per_user)
        items = np.concatenate([rng.choice(n_items, size=n_per_user, replace=False) for _ in range(n_users)])
        return pd.DataFrame(
            {
                Columns.User: users,
                Columns.Item: items,
                Columns.Weight: 1,
                Columns.Datetime: pd.Timestamp("2021-11-01")
                + pd.to_timedelta(np.tile(np.arange(n_per_user), n_users), "D"),
            }
        )

    @pytest.fixture
    def dataset(self, interactions: pd.DataFrame) -> Dataset:
        item_ids = np.unique(interactions[Columns.Item])
        embeddings = np.random.default_rng(1).normal(size=(len(item_ids), 8))
        codes = (
            ResidualKMeansQuantizer(n_levels=3, codebook_size=4, random_state=1).fit(embeddings).transform(embeddings)
        )
        features = semantic_ids_to_item_features(item_ids, codes)
        return Dataset.construct(interactions, item_features_df=features, cat_item_features=SID_FEATURES)

    def _fit_recommend(self, model: tp.Union[SASRecModel, BERT4RecModel], dataset: Dataset) -> pd.DataFrame:
        model.fit(dataset)
        users = dataset.user_id_map.external_ids
        reco = model.recommend(users=users, dataset=dataset, k=3, filter_viewed=True)
        assert set(reco[Columns.User]) == set(users)
        assert (reco.groupby(Columns.User).size() == 3).all()
        return reco

    def test_dataset_contains_sid_features(self, dataset: Dataset, interactions: pd.DataFrame) -> None:
        assert isinstance(dataset.item_features, SparseFeatures)
        names = {name for name, _ in dataset.item_features.names}
        assert names == set(SID_FEATURES)
        assert dataset.item_id_map.size == interactions[Columns.Item].nunique()

    def test_sasrec_with_ids_and_semantic_ids(self, dataset: Dataset) -> None:
        model = SASRecModel(
            n_factors=16,
            n_blocks=1,
            n_heads=1,
            session_max_len=4,
            batch_size=8,
            deterministic=True,
            item_net_block_types=(IdEmbeddingsItemNet, CatFeaturesItemNet),
            get_trainer_func=get_trainer,
        )
        self._fit_recommend(model, dataset)
        item_net_blocks = model.torch_model.item_model.item_net_blocks
        assert any(isinstance(block, CatFeaturesItemNet) for block in item_net_blocks)  # type: ignore[union-attr]
        assert_save_load_do_not_change_model(model, dataset)

    def test_sasrec_with_semantic_ids_only(self, dataset: Dataset) -> None:
        model = SASRecModel(
            n_factors=16,
            n_blocks=1,
            n_heads=1,
            session_max_len=4,
            batch_size=8,
            deterministic=True,
            item_net_block_types=(CatFeaturesItemNet,),
            get_trainer_func=get_trainer,
        )
        self._fit_recommend(model, dataset)

    def test_bert4rec_with_ids_and_semantic_ids(self, dataset: Dataset) -> None:
        model = BERT4RecModel(
            n_factors=16,
            n_blocks=1,
            n_heads=1,
            session_max_len=4,
            batch_size=8,
            deterministic=True,
            item_net_block_types=(IdEmbeddingsItemNet, CatFeaturesItemNet),
            get_trainer_func=get_trainer,
        )
        self._fit_recommend(model, dataset)


def test_semantic_ids_work_without_torch() -> None:
    code = """
import sys
sys.modules["torch"] = None
import numpy as np
from rectools.models.semantic_ids import ResidualKMeansQuantizer, semantic_ids_to_item_features
embeddings = np.random.default_rng(0).normal(size=(50, 4))
codes = ResidualKMeansQuantizer(n_levels=2, codebook_size=4, random_state=0).fit(embeddings).transform(embeddings)
features = semantic_ids_to_item_features(np.arange(50), codes, mode="unigram")
assert features.shape == (100, 3)
assert not any(name == "torch" or name.startswith("torch.") for name in sys.modules if sys.modules[name] is not None)
"""
    subprocess.run([sys.executable, "-c", code], check=True)  # nosec
