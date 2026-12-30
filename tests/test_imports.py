import importlib

import pytest


@pytest.mark.parametrize("name", ["config", "data", "embed", "store", "retrieval", "evaluate"])
def test_module_imports(name):
    importlib.import_module(f"casecite.{name}")
