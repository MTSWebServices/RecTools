#  Copyright 2022-2026 MTS (Mobile Telesystems)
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

import pytest

from rectools.compat import (
    BERT4RecModel,
    CatBoostReranker,
    DSSMModel,
    HSTUModel,
    ItemToItemAnnRecommender,
    ItemToItemVisualApp,
    LightFMWrapperModel,
    LightGCNModel,
    MetricsApp,
    SASRecModel,
    UserToItemAnnRecommender,
    VisualApp,
)
from rectools.models.rank.compat import TorchRanker


@pytest.mark.parametrize(
    "model",
    (
        HSTUModel,
        DSSMModel,
        LightGCNModel,
        SASRecModel,
        BERT4RecModel,
        ItemToItemAnnRecommender,
        UserToItemAnnRecommender,
        LightFMWrapperModel,
        VisualApp,
        ItemToItemVisualApp,
        MetricsApp,
        TorchRanker,
        CatBoostReranker,
    ),
)
def test_raise_when_model_not_available(
    model: tp.Any,
) -> None:
    with pytest.raises(ImportError):
        model()


def test_import_without_torch() -> None:
    script = (
        "import sys; sys.modules['torch'] = None; "
        "from rectools.models import LightGCNModel\n"
        "try:\n"
        "    LightGCNModel()\n"
        "except ImportError as e:\n"
        "    assert 'rectools[torch]' in str(e), str(e)\n"
        "else:\n"
        "    raise AssertionError('ImportError expected')\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)  # nosec
