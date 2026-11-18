"""Deprecated alias: SkillLLM_v2 was renamed SkillGraphLM (package ``skillgraphlm``).

``import skillllm_v2.x`` resolves to the same module object as ``import skillgraphlm.x``, so old scripts,
notebooks and pickled artefacts that name the old package keep loading. Remove after one release cycle.
"""

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

_OLD, _NEW = __name__, "skillgraphlm"
warnings.warn("`skillllm_v2` was renamed `skillgraphlm`; update your imports.", DeprecationWarning, stacklevel=2)


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(_OLD + "."):
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return importlib.import_module(_NEW + spec.name[len(_OLD):])

    def exec_module(self, module):  # the real module is already executed
        return None


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
