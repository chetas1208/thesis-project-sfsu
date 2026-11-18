"""The deprecated `skillllm_v2` import name must keep resolving to the renamed package."""
import importlib
import warnings


def test_old_name_resolves_to_new_modules():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        old = importlib.import_module("skillllm_v2")
        new_schema = importlib.import_module("skillgraphlm.schema")
        old_schema = importlib.import_module("skillllm_v2.schema")
    assert old.__name__ == "skillllm_v2"
    assert old_schema is new_schema
