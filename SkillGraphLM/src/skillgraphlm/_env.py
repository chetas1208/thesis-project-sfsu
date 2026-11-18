"""Environment-variable lookup with a deprecated fallback to the pre-rename (SkillLLM_v2) variable names.

``env("SKILLGRAPHLM_BASE_MODEL", "SKILLLM_BASE_MODEL")`` returns the new variable when set; otherwise the legacy one
(with a :class:`DeprecationWarning`); otherwise ``default``. The new name always wins when both are set.
"""
from __future__ import annotations

import os
import warnings

#: new name -> legacy names (checked in order)
LEGACY_ENV: dict[str, tuple[str, ...]] = {
    "SKILLGRAPHLM_BASE_MODEL": ("SKILLLM_BASE_MODEL",),
    "SKILLGRAPHLM_ADAPTERS": ("SKILLLM_ADAPTERS",),
    "SKILLGRAPHLM_GLINER_DEVICE": ("SKILLLM_V2_GLINER_DEVICE",),
    "SKILLGRAPHLM_MISTRAL_ADAPTER": ("SKILLLM_V2_MISTRAL_ADAPTER",),
}


def env(new: str, *legacy: str, default: str | None = None) -> str | None:
    value = os.environ.get(new)
    if value is not None:
        return value
    for old in legacy or LEGACY_ENV.get(new, ()):
        value = os.environ.get(old)
        if value is not None:
            warnings.warn(f"environment variable {old} is deprecated (project renamed to SkillGraphLM); use {new}",
                          DeprecationWarning, stacklevel=2)
            return value
    return default
