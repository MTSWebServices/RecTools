#  Copyright 2022-2024 MTS (Mobile Telesystems)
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

from typing import List

import numpy as np
import pandas as pd
import pytest

from rectools.utils import get_element_ids, get_from_series_by_index


class TestGetElementIds:
    def test_when_elements_present(self) -> None:
        actual = get_element_ids(np.array([2, 5, 3, 8]), np.array([2, 3, 4, 8, 1, 5]))
        np.testing.assert_equal(actual, np.array([0, 5, 1, 3]))

    def test_raises_when_elements_not_present(self) -> None:
        with pytest.raises(ValueError):
            get_element_ids(np.array([2, 5, 3, 8]), np.array([3, 4, 8, 1, 5]))

    def test_when_elements_empty(self) -> None:
        actual = get_element_ids(np.array([]), np.array([2, 3, 4, 8, 1, 5]))
        np.testing.assert_equal(actual, np.array([]))

    def test_raises_when_test_elements_empty(self) -> None:
        with pytest.raises(ValueError):
            get_element_ids(np.array([2, 5, 3, 8]), np.array([]))


@pytest.mark.parametrize("index_type", ("int64", "str"))
@pytest.mark.parametrize("value_type", ("int64", "str"))
class TestGetFromSeriesByIndex:
    def test_normal(self, index_type: str, value_type: str) -> None:
        s = pd.Series([40, 20, 40, 10, 30], index=np.array([4, 2, 1, 3, 0], dtype=index_type), dtype=value_type)
        ids = np.array([1, 3, 4], dtype=index_type)
        actual = get_from_series_by_index(s, ids)
        expected = np.array([40, 10, 40], dtype=value_type)
        np.testing.assert_equal(actual, expected)

    @pytest.mark.parametrize("s_index, s_values", (([4, 2], [40, 20]), ([], [])))
    def test_raises_when_unknown_object(
        self, index_type: str, value_type: str, s_index: List[int], s_values: List[int]
    ) -> None:
        s = pd.Series(s_values, index=np.array(s_index, dtype=index_type), dtype=value_type)
        ids = np.array([1, 2, 4], dtype=index_type)
        with pytest.raises(KeyError):
            get_from_series_by_index(s, ids)

    def test_selects_known_objects(self, index_type: str, value_type: str) -> None:
        s = pd.Series([40, 20], index=np.array([4, 2], dtype=index_type), dtype=value_type)
        ids = np.array([2, 4, 1], dtype=index_type)
        actual = get_from_series_by_index(s, ids, strict=False)
        expected = np.array([20, 40], dtype=value_type)
        np.testing.assert_equal(actual, expected)

    def test_with_return_missing(self, index_type: str, value_type: str) -> None:
        s = pd.Series([40, 20], index=np.array([4, 2], dtype=index_type), dtype=value_type)
        ids = np.array([2, 4, 1], dtype=index_type)
        values, missing = get_from_series_by_index(s, ids, strict=False, return_missing=True)
        expected_values = np.array([20, 40], dtype=value_type)
        np.testing.assert_equal(values, expected_values)
        expected_missing = np.array([1], dtype=index_type)
        np.testing.assert_equal(missing, expected_missing)

    def test_raises_when_return_missing_and_strict(self, index_type: str, value_type: str) -> None:
        s = pd.Series([40, 20], index=np.array([4, 2], dtype=index_type), dtype=value_type)
        ids = np.array([2, 4, 1], dtype=index_type)
        with pytest.raises(ValueError):
            get_from_series_by_index(s, ids, return_missing=True)

    @pytest.mark.parametrize("s_index, s_values", (([4, 2], [40, 20]), ([], [])))
    def test_with_empty_ids(self, index_type: str, value_type: str, s_index: List[int], s_values: List[int]) -> None:
        s = pd.Series(s_values, index=np.array(s_index, dtype=index_type), dtype=value_type)
        ids = np.array([], dtype=index_type)
        actual = get_from_series_by_index(s, ids)
        expected = np.array([], dtype=value_type)
        np.testing.assert_equal(actual, expected)



class TestGetFromSeriesByIndexWithNanValues:
    """Stored NaN/None values are not missing indices (issue #269)."""

    def test_strict_returns_none_value(self) -> None:
        s = pd.Series([1, None, 3], index=[0, 1, 2], dtype=object)
        actual = get_from_series_by_index(s, [0, 1, 2])
        np.testing.assert_equal(actual, np.array([1, None, 3], dtype=object))

    def test_strict_returns_nan_value(self) -> None:
        s = pd.Series([1.0, np.nan, 3.0], index=[0, 1, 2])
        actual = get_from_series_by_index(s, [1, 0])
        np.testing.assert_equal(actual, np.array([np.nan, 1.0]))

    def test_strict_still_raises_for_missing_id(self) -> None:
        s = pd.Series([1, None], index=[0, 1], dtype=object)
        with pytest.raises(KeyError):
            get_from_series_by_index(s, [0, 5])

    def test_non_strict_keeps_none_and_drops_missing(self) -> None:
        s = pd.Series([1, None, 3], index=[0, 1, 2], dtype=object)
        actual, missing = get_from_series_by_index(s, [0, 1, 9, 2], strict=False, return_missing=True)
        np.testing.assert_equal(actual, np.array([1, None, 3], dtype=object))
        np.testing.assert_equal(missing, np.array([9]))
