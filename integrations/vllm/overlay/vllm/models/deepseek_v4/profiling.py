# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import torch

_PROFILE_ENABLED = os.getenv("VLLM_DSV4_PROFILE", "0").lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def profile_range(category: str, detail: str):
    if not _PROFILE_ENABLED:
        return nullcontext()
    return torch.profiler.record_function(f"dsv4::{category}::{detail}")


def profiled_call(
    category: str,
    detail: str,
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    with profile_range(category, detail):
        return fn(*args, **kwargs)
