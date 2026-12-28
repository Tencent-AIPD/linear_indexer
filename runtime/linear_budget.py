# SPDX-License-Identifier: Apache-2.0
"""Shared V4 budget policy for the service launcher and indexer workers."""

import json
import os
from pathlib import Path

# Use exact CSA while the number of visible entries is at most this threshold.
EXACT_MAX_ENTRIES = {512: 0, 1024: 2048, 2048: 4096}


def validate_budget(value, source="budget"):
    if type(value) is not int or value not in EXACT_MAX_ENTRIES:
        raise ValueError(f"{source} must be one of {tuple(EXACT_MAX_ENTRIES)}, got {value!r}")
    return value


class Budget:
    def __init__(self, path=None, default_budget=None):
        if path is None:
            path = os.getenv("DSV4_TWOSTAGE_BUDGET_JSON")
        if default_budget is None:
            default_budget = int(os.getenv("DSV4_TWOSTAGE_DEFAULT_B", "2048"))
        config = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        if not isinstance(config, dict):
            raise ValueError("budget JSON must contain an object")
        unknown = config.keys() - {"default", "per_layer"}
        if unknown:
            raise ValueError(f"unsupported budget fields: {sorted(unknown)}")
        self.default = validate_budget(config.get("default", default_budget), "default budget")
        layers = config.get("per_layer", {})
        if not isinstance(layers, dict):
            raise ValueError("per_layer must be an object")
        self.per_layer = {}
        for key, value in layers.items():
            if not key.isascii() or not key.isdecimal() or key != str(int(key)):
                raise ValueError(f"invalid layer index: {key!r}")
            self.per_layer[int(key)] = validate_budget(value, f"budget for layer {key}")

    def for_layer(self, layer):
        if layer is None and self.per_layer:
            raise ValueError("cannot apply per-layer budgets without a parsed layer index")
        return self.per_layer.get(layer, self.default)
