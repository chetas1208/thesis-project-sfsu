"""D-R1-03: SKILLGRAPHLM_* env vars win; the pre-rename SKILLLM_* names still work with a DeprecationWarning."""
import os
import warnings

import pytest

from skillgraphlm._env import env
from skillgraphlm.cli import _env_adapters
from skillgraphlm.extract.gliner_extractor import resolve_gliner_device

ALL = ("SKILLGRAPHLM_BASE_MODEL", "SKILLLM_BASE_MODEL", "SKILLGRAPHLM_ADAPTERS", "SKILLLM_ADAPTERS",
       "SKILLGRAPHLM_GLINER_DEVICE", "SKILLLM_V2_GLINER_DEVICE")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ALL:
        monkeypatch.delenv(k, raising=False)


def test_new_name_no_warning(monkeypatch):
    monkeypatch.setenv("SKILLGRAPHLM_BASE_MODEL", "/new")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert env("SKILLGRAPHLM_BASE_MODEL") == "/new"


def test_legacy_name_falls_back_with_deprecation(monkeypatch):
    monkeypatch.setenv("SKILLLM_BASE_MODEL", "/old")
    with pytest.warns(DeprecationWarning, match="SKILLLM_BASE_MODEL"):
        assert env("SKILLGRAPHLM_BASE_MODEL") == "/old"


def test_new_name_wins_over_legacy(monkeypatch):
    monkeypatch.setenv("SKILLLM_BASE_MODEL", "/old")
    monkeypatch.setenv("SKILLGRAPHLM_BASE_MODEL", "/new")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert env("SKILLGRAPHLM_BASE_MODEL") == "/new"


def test_default_when_unset():
    assert env("SKILLGRAPHLM_BASE_MODEL") is None
    assert env("SKILLGRAPHLM_ADAPTERS", default="") == ""


def test_cli_adapters_and_gliner_device_fallbacks(monkeypatch):
    monkeypatch.setenv("SKILLLM_ADAPTERS", os.pathsep.join(["a", "b"]))
    with pytest.warns(DeprecationWarning):
        assert _env_adapters() == ["a", "b"]
    monkeypatch.setenv("SKILLLM_V2_GLINER_DEVICE", "cpu")
    with pytest.warns(DeprecationWarning):
        assert resolve_gliner_device() == "cpu"
    monkeypatch.setenv("SKILLGRAPHLM_GLINER_DEVICE", "cuda:1")
    assert resolve_gliner_device() == "cuda:1"
