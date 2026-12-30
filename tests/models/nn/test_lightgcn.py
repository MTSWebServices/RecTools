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

import io
import json
import os
import pickle
import subprocess  # nosec
import sys
import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError
from pytorch_lightning import Callback, LightningModule, Trainer, seed_everything
from scipy import sparse

from rectools import Columns
from rectools.dataset import Dataset
from rectools.exceptions import NotFittedError
from rectools.models import LightGCNModel, load_model
from rectools.models.nn.lightgcn import LightGCNLightningModule, build_normalized_adjacency
from tests.models.data import DATASET, INTERACTIONS
from tests.models.utils import (
    assert_default_config_and_default_model_params_are_the_same,
    assert_dumps_loads_do_not_change_model,
    assert_get_config_and_from_config_compatibility,
    assert_save_load_do_not_change_model,
    assert_second_fit_refits_model,
)

SEED = 32


def seeded_cpu_trainer() -> Trainer:
    seed_everything(SEED, workers=True)
    return Trainer(
        max_epochs=3,
        min_epochs=3,
        deterministic=True,
        accelerator="cpu",
        devices=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )


class SeedEpochCallback(Callback):
    """Lightning uses random numbers when `Trainer.fit` starts, so seed is fixed for every epoch."""

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        seed_everything(SEED + trainer.current_epoch)


def make_trainer(accelerator: str, epochs: int, seed_epochs: bool = False) -> Trainer:
    return Trainer(
        callbacks=[SeedEpochCallback()] if seed_epochs else None,
        max_epochs=epochs,
        accelerator=accelerator,
        devices=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )


def make_model(**kwargs: tp.Any) -> LightGCNModel:
    params: tp.Dict[str, tp.Any] = {"n_factors": 8, "n_layers": 2, "batch_size": 4, "lr": 0.01}
    params.update(kwargs)
    return LightGCNModel(get_trainer_func=seeded_cpu_trainer, **params)


def to_dense(matrix: sparse.spmatrix) -> np.ndarray:
    return np.asarray(matrix.todense())


class TestAdjacency:
    def test_adjacency_values(self) -> None:
        # u0 - i0, u0 - i1, u1 - i0: d_u0 = 2, d_u1 = 1, d_i0 = 2, d_i1 = 1
        ui_csr = sparse.csr_matrix(np.array([[1, 1], [1, 0]], dtype=np.float32))
        expected_ui = np.array([[1 / np.sqrt(2 * 2), 1 / np.sqrt(2 * 1)], [1 / np.sqrt(1 * 2), 0]])
        expected = np.block([[np.zeros((2, 2)), expected_ui], [expected_ui.T, np.zeros((2, 2))]])

        actual = build_normalized_adjacency(ui_csr)

        assert actual.shape == (4, 4)
        np.testing.assert_allclose(to_dense(actual), expected, rtol=1e-6)

    def test_adjacency_ignores_duplicates_and_weights(self) -> None:
        # Pair u0 - i0 is stored twice with weights 2 and 3, u0 also has i1
        duplicated = sparse.csr_matrix(
            (np.array([2, 3, 1, 1], dtype=np.float32), np.array([0, 0, 1, 0]), np.array([0, 3, 4])), shape=(2, 2)
        )
        assert not duplicated.has_canonical_format
        single = sparse.csr_matrix(np.array([[1, 1], [1, 0]], dtype=np.float32))

        np.testing.assert_allclose(
            to_dense(build_normalized_adjacency(duplicated)), to_dense(build_normalized_adjacency(single))
        )

    def test_adjacency_from_dataset_with_repeated_interactions(self) -> None:
        repeated = pd.concat([INTERACTIONS, INTERACTIONS.iloc[[0, 0]].assign(**{Columns.Weight: [5, 7]})])
        repeated_matrix = Dataset.construct(repeated).get_user_item_matrix(include_weights=True)
        single_matrix = DATASET.get_user_item_matrix(include_weights=False)

        np.testing.assert_allclose(
            to_dense(build_normalized_adjacency(repeated_matrix)), to_dense(build_normalized_adjacency(single_matrix))
        )

    def test_adjacency_with_isolated_node(self) -> None:
        ui_csr = sparse.csr_matrix(np.array([[1, 0], [0, 0]], dtype=np.float32))
        expected = np.zeros((4, 4))
        expected[0, 2] = expected[2, 0] = 1
        np.testing.assert_allclose(to_dense(build_normalized_adjacency(ui_csr)), expected)


class TestLightGCNLightningModule:
    @pytest.fixture
    def ui_csr(self) -> sparse.csr_matrix:
        return DATASET.get_user_item_matrix(include_weights=False)

    def make_module(
        self, ui_csr: sparse.csr_matrix, n_layers: int, regularization: float = 0.1
    ) -> LightGCNLightningModule:
        seed_everything(SEED)
        return LightGCNLightningModule(ui_csr, n_factors=4, n_layers=n_layers, lr=0.01, regularization=regularization)

    def test_zero_layers_equal_to_layer_0(self, ui_csr: sparse.csr_matrix) -> None:
        module = self.make_module(ui_csr, n_layers=0)
        users, items = module()
        weight = module.embeddings.weight
        np.testing.assert_array_equal(users.detach().numpy(), weight[: ui_csr.shape[0]].detach().numpy())
        np.testing.assert_array_equal(items.detach().numpy(), weight[ui_csr.shape[0] :].detach().numpy())

    def test_one_layer_is_mean_of_layers(self, ui_csr: sparse.csr_matrix) -> None:
        module = self.make_module(ui_csr, n_layers=1)
        users, items = module()

        e_0 = module.embeddings.weight.detach().numpy()  # pylint: disable=not-callable
        adjacency = to_dense(build_normalized_adjacency(ui_csr))
        expected = (e_0 + adjacency @ e_0) / 2
        np.testing.assert_allclose(torch.cat((users, items)).detach().numpy(), expected, rtol=1e-5, atol=1e-7)

    def test_zero_layers_have_no_adjacency(self, ui_csr: sparse.csr_matrix) -> None:
        module = self.make_module(ui_csr, n_layers=0)
        assert not hasattr(module, "adjacency")

    @pytest.mark.parametrize(
        "csr_available",
        (
            pytest.param(
                True, marks=pytest.mark.skipif(not hasattr(torch, "sparse_csr_tensor"), reason="old torch without CSR")
            ),
            False,
        ),
    )
    def test_layers_gradient_matches_dense_propagation(
        self, ui_csr: sparse.csr_matrix, csr_available: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not csr_available:
            monkeypatch.delattr(torch, "sparse_csr_tensor", raising=False)
        module = self.make_module(ui_csr, n_layers=2)
        assert module.adjacency.layout == (torch.sparse_csr if csr_available else torch.sparse_coo)
        users, items = module()
        (users.sum() + (items**2).sum()).backward()
        actual = module.embeddings.weight.grad

        e_0 = module.embeddings.weight.detach().clone().requires_grad_(True)  # pylint: disable=not-callable
        adjacency = torch.from_numpy(to_dense(build_normalized_adjacency(ui_csr)))
        final = (e_0 + adjacency @ e_0 + adjacency @ adjacency @ e_0) / 3
        n_users = ui_csr.shape[0]
        (final[:n_users].sum() + (final[n_users:] ** 2).sum()).backward()
        assert actual is not None and e_0.grad is not None
        np.testing.assert_allclose(actual.numpy(), e_0.grad.numpy(), rtol=1e-5, atol=1e-7)

    def test_loss_matches_manual_bpr_with_l2(self, ui_csr: sparse.csr_matrix) -> None:
        module = self.make_module(ui_csr, n_layers=2, regularization=0.1)
        users, positives, negatives = torch.tensor([0, 1, 1]), torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5])

        loss = module.compute_loss(users, positives, negatives)

        n_users = ui_csr.shape[0]
        e_0 = module.embeddings.weight.detach().numpy()  # pylint: disable=not-callable
        adjacency = to_dense(build_normalized_adjacency(ui_csr))
        final = (e_0 + adjacency @ e_0 + adjacency @ adjacency @ e_0) / 3
        u, i, j = users.numpy(), positives.numpy() + n_users, negatives.numpy() + n_users
        diff = (final[u] * final[i]).sum(axis=1) - (final[u] * final[j]).sum(axis=1)
        bpr = -np.log(1 / (1 + np.exp(-diff))).mean()
        reg = ((e_0[u] ** 2).sum() + (e_0[i] ** 2).sum() + (e_0[j] ** 2).sum()) / (2 * 3)
        assert loss.item() == pytest.approx(bpr + 0.1 * reg, rel=1e-5)

    def test_negatives_are_not_positives(self, ui_csr: sparse.csr_matrix) -> None:
        module = self.make_module(ui_csr, n_layers=1)
        users = np.repeat(np.arange(ui_csr.shape[0]), 1000)

        negatives = module.sample_negatives(torch.from_numpy(users)).numpy()

        dense = ui_csr.toarray()
        assert (dense[users, negatives] == 0).all()
        # every non-interacted item can be sampled
        for user in range(ui_csr.shape[0]):
            assert set(negatives[users == user]) == set(np.flatnonzero(dense[user] == 0))

    def test_negatives_for_user_with_one_available_item(self) -> None:
        ui_csr = sparse.csr_matrix(np.array([[1, 1, 1, 1, 0], [0, 1, 1, 1, 1], [1, 1, 0, 1, 1]], dtype=np.float32))
        module = self.make_module(ui_csr, n_layers=1)
        users = torch.arange(3).repeat(100)

        negatives = module.sample_negatives(users)

        assert (negatives == torch.tensor([4, 0, 2]).repeat(100)).all()

    def test_negatives_for_int32_users_and_big_matrix(self) -> None:
        n_items = 50000
        rows = np.full(n_items - 1, n_items)
        ui_csr = sparse.csr_matrix(
            (np.ones(n_items - 1, dtype=np.float32), (rows, np.arange(n_items - 1))), shape=(n_items + 1, n_items)
        )
        module = self.make_module(ui_csr, n_layers=0)
        negatives = module.sample_negatives(torch.tensor([n_items], dtype=torch.int32))
        assert negatives.tolist() == [n_items - 1]

    def test_negatives_are_sampled_uniformly(self) -> None:
        ui_csr = sparse.csr_matrix(np.array([[0, 1, 0, 1, 1, 0], [1, 0, 0, 0, 0, 1]], dtype=np.float32))
        module = self.make_module(ui_csr, n_layers=1)

        negatives = module.sample_negatives(torch.arange(2).repeat_interleave(100000)).numpy()

        for user, items in enumerate(([0, 2, 5], [1, 2, 3, 4])):
            frequencies = np.bincount(negatives[user * 100000 : (user + 1) * 100000], minlength=6) / 100000
            expected = np.zeros(6)
            expected[items] = 1 / len(items)
            np.testing.assert_allclose(frequencies, expected, atol=0.01)

    def test_positives_are_from_user_interactions(self, ui_csr: sparse.csr_matrix) -> None:
        module = self.make_module(ui_csr, n_layers=1)

        users, positives = (tensor.numpy() for tensor in module.sample_positives(10000))

        dense = ui_csr.toarray()
        assert (dense[users, positives] == 1).all()
        # every item of every user can be sampled
        for user in range(ui_csr.shape[0]):
            assert set(positives[users == user]) == set(np.flatnonzero(dense[user]))

    def test_users_are_sampled_uniformly(self) -> None:
        # u0 has 1 item, u1 has 3 items, u2 has the whole catalog, u3 has no interactions
        ui_csr = sparse.csr_matrix(np.array([[1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=np.float32))
        module = self.make_module(ui_csr, n_layers=1)

        users, _ = module.sample_positives(100000)

        assert set(users.tolist()) == {0, 1}
        assert (users == 0).float().mean().item() == pytest.approx(0.5, abs=0.01)


class TestLightGCNModel:
    @staticmethod
    def _seed_everything() -> None:
        seed_everything(SEED)

    @pytest.mark.parametrize("n_layers", (0, 2))
    def test_u2i(self, n_layers: int) -> None:
        model = make_model(n_layers=n_layers).fit(DATASET)
        users = np.array([10, 20, 30, 40])

        reco = model.recommend(users, DATASET, k=3, filter_viewed=False)

        assert list(reco.columns) == Columns.Recommendations
        assert (reco.groupby(Columns.User).size() == 3).all()
        assert (reco.groupby(Columns.User)[Columns.Score].diff().dropna() <= 0).all()
        user_ids = DATASET.user_id_map.convert_to_internal(reco[Columns.User])
        item_ids = DATASET.item_id_map.convert_to_internal(reco[Columns.Item])
        expected_scores = (model.user_embeddings[user_ids] * model.item_embeddings[item_ids]).sum(axis=1)
        np.testing.assert_allclose(reco[Columns.Score], expected_scores, rtol=1e-5)

    def test_u2i_filter_viewed_and_whitelist(self) -> None:
        model = make_model().fit(DATASET)
        users = np.array([10, 20, 30, 40])
        whitelist = np.array([11, 13, 15, 17])

        filtered = model.recommend(users, DATASET, k=10, filter_viewed=True)
        whitelisted = model.recommend(users, DATASET, k=10, filter_viewed=False, items_to_recommend=whitelist)

        viewed = INTERACTIONS[Columns.UserItem].merge(filtered, on=Columns.UserItem)
        assert viewed.empty
        assert len(filtered) == len(users) * DATASET.item_id_map.size - len(INTERACTIONS)
        assert set(whitelisted[Columns.Item]) == set(whitelist)

    def test_i2i(self) -> None:
        model = make_model().fit(DATASET)
        target_items = np.array([11, 12])

        reco = model.recommend_to_items(target_items, DATASET, k=5, filter_itself=False)

        assert (reco.groupby(Columns.TargetItem).size() == 5).all()
        assert (reco.groupby(Columns.TargetItem)[Columns.Score].diff().dropna() <= 0).all()
        embeddings = model.item_embeddings / np.linalg.norm(model.item_embeddings, axis=1, keepdims=True)
        target_ids = DATASET.item_id_map.convert_to_internal(reco[Columns.TargetItem])
        item_ids = DATASET.item_id_map.convert_to_internal(reco[Columns.Item])
        np.testing.assert_allclose(
            reco[Columns.Score], (embeddings[target_ids] * embeddings[item_ids]).sum(axis=1), rtol=1e-5
        )

    def test_cold_user_raises(self) -> None:
        model = make_model().fit(DATASET)
        with pytest.raises(ValueError):
            model.recommend(np.array([10, 50]), DATASET, k=2, filter_viewed=False, on_unsupported_targets="raise")

    def test_cold_user_ignored(self) -> None:
        model = make_model().fit(DATASET)
        reco = model.recommend(np.array([10, 50]), DATASET, k=2, filter_viewed=False, on_unsupported_targets="ignore")
        assert set(reco[Columns.User]) == {10}

    def test_not_fitted(self) -> None:
        model = make_model()
        with pytest.raises(NotFittedError):
            model.recommend(np.array([10]), DATASET, k=2, filter_viewed=False)
        with pytest.raises(NotFittedError):
            model.recommend_to_items(np.array([11]), DATASET, k=2)
        with pytest.raises(NotFittedError):
            model.get_vectors()

    def test_get_vectors(self) -> None:
        model = make_model().fit(DATASET)
        user_embeddings, item_embeddings = model.get_vectors()
        assert user_embeddings.shape == (4, 8)
        assert item_embeddings.shape == (6, 8)

        reco = model.recommend(np.array([20]), DATASET, k=6, filter_viewed=False)

        # rows are ordered by internal ids of the dataset
        scores = item_embeddings @ user_embeddings[DATASET.user_id_map.convert_to_internal([20])[0]]
        order = np.argsort(-scores)
        np.testing.assert_array_equal(reco[Columns.Item], DATASET.item_id_map.convert_to_external(order))
        np.testing.assert_allclose(reco[Columns.Score], scores[order], rtol=1e-5)

    @pytest.mark.parametrize("n_layers", (0, 2))
    @pytest.mark.parametrize("first_call", ("fit", "fit_partial"))
    def test_fit_partial_is_equal_to_fit(self, n_layers: int, first_call: str) -> None:
        def make_seeded_model(epochs: int) -> LightGCNModel:
            seed_everything(SEED)
            kwargs = {"accelerator": "cpu", "epochs": epochs, "seed_epochs": True}
            return LightGCNModel(
                n_factors=8,
                n_layers=n_layers,
                batch_size=4,
                lr=0.01,
                get_trainer_func=make_trainer,
                get_trainer_func_kwargs=kwargs,
            )

        expected = make_seeded_model(epochs=3).fit(DATASET).get_vectors()

        model = make_seeded_model(epochs=1)
        model = model.fit(DATASET) if first_call == "fit" else model.fit_partial(DATASET, epochs=1)
        first_vectors = model.get_vectors()
        first_vectors_copy = tuple(vectors.copy() for vectors in first_vectors)
        actual = model.fit_partial(DATASET, epochs=2).get_vectors()

        for actual_vectors, expected_vectors in zip(actual, expected):
            np.testing.assert_allclose(actual_vectors, expected_vectors, rtol=1e-5, atol=1e-7)
        # exported vectors are not changed by further training
        for vectors, vectors_copy in zip(first_vectors, first_vectors_copy):
            np.testing.assert_array_equal(vectors, vectors_copy)

    def test_fit_partial_raises_on_invalid_epochs(self) -> None:
        with pytest.raises(ValueError, match="epochs"):
            make_model().fit_partial(DATASET, epochs=0)

    def test_fit_partial_raises_on_another_dataset(self) -> None:
        model = make_model().fit(DATASET)
        with pytest.raises(ValueError, match="same dataset"):
            model.fit_partial(Dataset.construct(INTERACTIONS.iloc[:-1]), epochs=1)

    def test_fit_partial_raises_on_loaded_model(self) -> None:
        model = LightGCNModel.loads(make_model().fit(DATASET).dumps())
        with pytest.raises(RuntimeError, match="Training state is not saved"):
            model.fit_partial(DATASET, epochs=1)
        model.fit(DATASET).fit_partial(DATASET, epochs=1)

    @pytest.mark.parametrize(
        "param, value",
        (
            ("n_layers", -1),
            ("n_factors", 0),
            ("epochs", 0),
            ("batch_size", 0),
            ("lr", 0.0),
            ("lr", float("nan")),
            ("lr", float("inf")),
            ("regularization", -1.0),
            ("regularization", float("nan")),
            ("regularization", float("inf")),
        ),
    )
    def test_invalid_params(self, param: str, value: tp.Any) -> None:
        with pytest.raises(ValueError, match=param):
            LightGCNModel(**{param: value})

    def test_features_are_ignored(self) -> None:
        user_features = pd.DataFrame({"id": [10, 20, 30, 40], "feature": "f", "value": ["a", "b", "a", "b"]})
        item_features = pd.DataFrame({"id": [11, 12, 13, 14, 15, 17], "feature": "f", "value": [1, 1, 2, 2, 3, 3]})
        dataset_with_features = Dataset.construct(
            INTERACTIONS,
            user_features_df=user_features,
            cat_user_features=["f"],
            item_features_df=item_features,
            cat_item_features=["f"],
        )
        users = np.array([10, 20, 30, 40])

        reco = make_model().fit(DATASET).recommend(users, DATASET, k=3, filter_viewed=False)
        reco_with_features = (
            make_model().fit(dataset_with_features).recommend(users, dataset_with_features, k=3, filter_viewed=False)
        )

        pd.testing.assert_frame_equal(reco, reco_with_features)

    def test_user_with_whole_catalog_is_excluded(self) -> None:
        interactions = pd.concat(
            [
                INTERACTIONS,
                pd.DataFrame({Columns.User: 50, Columns.Item: [11, 12, 13, 14, 15, 17]}).assign(
                    **{Columns.Weight: 1, Columns.Datetime: "2021-09-09"}
                ),
            ]
        )
        dataset = Dataset.construct(interactions)
        model = make_model().fit(dataset)
        assert model.is_fitted
        assert model.user_embeddings.shape == (5, 8)

    def test_raises_when_all_users_have_whole_catalog(self) -> None:
        interactions = INTERACTIONS[INTERACTIONS[Columns.Item].isin([11, 12])]
        interactions = interactions[interactions[Columns.User].isin([10, 20])]
        with pytest.raises(ValueError, match="No user-item pairs"):
            make_model().fit(Dataset.construct(interactions))

    def test_epoch_has_ceil_of_pairs_by_batch_size_steps(self) -> None:
        n_pairs = DATASET.get_user_item_matrix(include_weights=False).nnz
        batch_size = 5
        trainers: tp.List[Trainer] = []

        def get_trainer() -> Trainer:
            trainers.append(make_trainer("cpu", epochs=1))
            return trainers[-1]

        LightGCNModel(n_factors=4, n_layers=1, batch_size=batch_size, get_trainer_func=get_trainer).fit(DATASET)

        assert trainers[0].global_step == int(np.ceil(n_pairs / batch_size))

    def test_default_trainer(self) -> None:
        # Must also work on Apple Silicon: MPS does not support sparse matrices
        model = LightGCNModel(n_factors=4, n_layers=1, epochs=1, recommend_use_gpu_ranking=False).fit(DATASET)
        assert model.is_fitted
        assert model.user_embeddings.shape == (4, 4)
        assert model.item_embeddings.shape == (6, 4)

    def test_saved_state_has_no_torch_objects(self) -> None:
        state = pickle.loads(make_model().fit(DATASET).dumps()).__dict__  # nosec
        for value in state.values():
            assert not isinstance(value, (torch.Tensor, torch.nn.Module, Trainer))
        assert isinstance(state["user_embeddings"], np.ndarray)
        assert isinstance(state["item_embeddings"], np.ndarray)

    def test_load_on_cpu_without_cuda(self, tmp_path: Path) -> None:
        # Default trainer uses GPU if it is available
        model = LightGCNModel(n_factors=4, n_layers=1, epochs=1).fit(DATASET)
        path = tmp_path / "model.pkl"
        model.save(path)
        expected = model.recommend(np.array([10, 20]), DATASET, k=3, filter_viewed=False)
        script = (
            "import torch, numpy as np; "
            "from rectools.models import load_model; "
            "from tests.models.data import DATASET; "
            "assert not torch.cuda.is_available(); "
            f"model = load_model({str(path)!r}); "
            "reco = model.recommend(np.array([10, 20]), DATASET, k=3, filter_viewed=False); "
            "print(reco.to_json())"
        )
        result = subprocess.run(  # nosec
            [sys.executable, "-c", script],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            check=True,
        )
        actual = pd.read_json(io.StringIO(result.stdout.strip().splitlines()[-1]))
        np.testing.assert_array_equal(actual[Columns.Item], expected[Columns.Item])
        np.testing.assert_allclose(actual[Columns.Score], expected[Columns.Score], rtol=1e-5)

    def test_second_fit_refits_model(self) -> None:
        assert_second_fit_refits_model(make_model(), DATASET, pre_fit_callback=self._seed_everything)

    def test_dumps_loads(self) -> None:
        model = make_model().fit(DATASET)
        assert_dumps_loads_do_not_change_model(model, DATASET)

    def test_save_load(self, tmp_path: Path) -> None:
        model = make_model().fit(DATASET)
        assert_save_load_do_not_change_model(model, DATASET)

        path = tmp_path / "model.pkl"
        model.save(path)
        loaded = load_model(path)
        items = DATASET.item_id_map.external_ids
        pd.testing.assert_frame_equal(
            loaded.recommend_to_items(items, DATASET, k=3), model.recommend_to_items(items, DATASET, k=3)
        )


class TestLightGCNModelConfiguration:
    @pytest.fixture
    def initial_config(self) -> tp.Dict[str, tp.Any]:
        return {
            "n_factors": 8,
            "n_layers": 2,
            "lr": 0.01,
            "regularization": 0.001,
            "batch_size": 4,
            "epochs": 3,
            "deterministic": True,
            "get_trainer_func": seeded_cpu_trainer,
            "get_trainer_func_kwargs": None,
            "recommend_n_threads": 1,
            "recommend_use_gpu_ranking": False,
            "verbose": 0,
        }

    def test_from_config(self, initial_config: tp.Dict[str, tp.Any]) -> None:
        model = LightGCNModel.from_config(initial_config)
        for key, value in initial_config.items():
            assert getattr(model, key) == value

    @pytest.mark.parametrize("simple_types", (False, True))
    def test_get_config(self, initial_config: tp.Dict[str, tp.Any], simple_types: bool) -> None:
        model = LightGCNModel(**initial_config)
        expected = {**initial_config, "cls": LightGCNModel}
        if simple_types:
            expected["cls"] = "LightGCNModel"
            expected["get_trainer_func"] = "tests.models.nn.test_lightgcn.seeded_cpu_trainer"
        assert model.get_config(simple_types=simple_types) == expected

    @pytest.mark.parametrize("simple_types", (False, True))
    def test_get_config_and_from_config_compatibility(
        self, initial_config: tp.Dict[str, tp.Any], simple_types: bool
    ) -> None:
        assert_get_config_and_from_config_compatibility(LightGCNModel, DATASET, initial_config, simple_types)

    def test_config_with_trainer_path(self, initial_config: tp.Dict[str, tp.Any]) -> None:
        initial_config["get_trainer_func"] = "tests.models.nn.test_lightgcn.seeded_cpu_trainer"
        model = LightGCNModel.from_config(initial_config)
        assert model.get_trainer_func is seeded_cpu_trainer

    @pytest.mark.parametrize("accelerator", ("cpu", "gpu"))
    def test_trainer_kwargs_are_recovered(self, accelerator: str, tmp_path: Path) -> None:
        kwargs = {"accelerator": accelerator, "epochs": 2}
        model = LightGCNModel(n_factors=4, get_trainer_func=make_trainer, get_trainer_func_kwargs=kwargs)
        path = tmp_path / "model.pkl"
        model.save(path)

        config = model.get_config(simple_types=True)
        params = model.get_params(simple_types=True)
        assert params["get_trainer_func"] == "tests.models.nn.test_lightgcn.make_trainer"
        for recovered in (LightGCNModel.from_config(config), load_model(path)):
            assert isinstance(recovered, LightGCNModel)
            assert recovered.get_trainer_func is make_trainer
            assert recovered.get_trainer_func_kwargs == kwargs
            assert recovered.get_config(simple_types=True) == config

    def test_trainer_class_is_recovered_in_another_process(self, tmp_path: Path) -> None:
        kwargs = {"accelerator": "cpu", "max_epochs": 1, "logger": False, "enable_checkpointing": False}
        model = LightGCNModel(n_factors=4, get_trainer_func=Trainer, get_trainer_func_kwargs=kwargs).fit(DATASET)
        path = tmp_path / "model.pkl"
        model.save(path)
        config = model.get_config(simple_types=True)
        script = (
            "import json, sys; "
            "from rectools.models import LightGCNModel, load_model; "
            "config = json.loads(sys.argv[2]); "
            "assert load_model(sys.argv[1]).get_config(simple_types=True) == config; "
            "assert LightGCNModel.from_config(config).get_config(simple_types=True) == config"
        )
        subprocess.run([sys.executable, "-c", script, str(path), json.dumps(config)], check=True)  # nosec

    @pytest.mark.parametrize(
        "accelerator",
        ("cpu", pytest.param("gpu", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))),
    )
    def test_fitted_model_with_trainer_kwargs_is_recovered(self, accelerator: str) -> None:
        kwargs = {"accelerator": accelerator, "epochs": 2}
        model = LightGCNModel(n_factors=4, get_trainer_func=make_trainer, get_trainer_func_kwargs=kwargs).fit(DATASET)
        assert_save_load_do_not_change_model(model, DATASET)
        assert LightGCNModel.from_config(model.get_config(simple_types=True)).fit(DATASET).is_fitted

    def test_default_config_and_default_model_params_are_the_same(self) -> None:
        assert_default_config_and_default_model_params_are_the_same(LightGCNModel(), {})

    def test_from_config_raises_on_extra_key(self) -> None:
        with pytest.raises(ValidationError):
            LightGCNModel.from_config({"extra_param": 1})
