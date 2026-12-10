from contextlib import nullcontext as does_not_raise
from unittest.mock import MagicMock

import pooch
import pytest
from requests.exceptions import RequestException

from neuralplayground.datasets import fetch_with_http_fallback

HTTPS = "https://example.org/data/"
HTTP = "http://example.org/data/"


@pytest.mark.parametrize(
    "start_url, side_effect, expectation, end_url",
    [
        pytest.param(HTTPS, ["file"], does_not_raise(), HTTPS, id="https_ok"),
        pytest.param(
            HTTPS,
            [RequestException, "file"],
            pytest.warns(UserWarning),
            HTTP,
            id="https_fails",
        ),
        pytest.param(
            HTTPS,
            [ValueError],
            pytest.raises(ValueError),
            HTTPS,
            id="hash_mismatch",
        ),
        pytest.param(
            HTTP,
            [RequestException],
            pytest.raises(RequestException),
            HTTP,
            id="already_http",
        ),
    ],
)
def test_fetch_with_http_fallback(
    tmp_path, start_url, side_effect, expectation, end_url
):
    manager = pooch.create(path=tmp_path, base_url=start_url, registry={})
    manager.fetch = MagicMock(side_effect=side_effect)
    with expectation:
        fetch_with_http_fallback(manager, "file.zip")
    assert manager.fetch.call_count == len(side_effect)
    assert manager.base_url == end_url
