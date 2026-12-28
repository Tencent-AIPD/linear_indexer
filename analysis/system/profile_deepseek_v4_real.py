#!/usr/bin/env python3
"""Run profile_deepseek_v4.py with the real captured prompt bank.

The upstream profiler generates synthetic token IDs. This thin wrapper keeps
its profiling and trace parsing unchanged, but replaces prompt construction
with the same real-data selection policy used by benchmark_e2e_server.py.
"""

import importlib.util
import json
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

BASE_SCRIPT = Path(
    os.environ.get(
        "DSV4_PROFILE_BASE",
        str(REPO_ROOT / "third_party/vllm/benchmarks/profile_deepseek_v4.py"),
    )
)
DATA_FILES = [
    Path(path)
    for path in os.environ.get(
        "DSV4_PROFILE_DATA",
        str(REPO_ROOT / "data/dsv4_diverse_capture.jsonl"),
    ).split(":")
    if path
]
NONCE_VOCAB = Path(
    os.environ.get(
        "DSV4_PROFILE_NONCE_VOCAB",
        str(REPO_ROOT / "benchmarks/dsv4/nonce_vocab.json"),
    )
)

sys.path.insert(0, str(REPO_ROOT / "benchmarks/dsv4"))
from prompt_bank import PromptBank, make_nonce_ids


def load_profiler(path):
    if not path.is_file():
        raise FileNotFoundError("base profiler not found: {}".format(path))
    spec = importlib.util.spec_from_file_location("dsv4_component_profiler", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def requested_output_dir(argv):
    if "--output-dir" not in argv:
        return Path("dsv4_profile").resolve()
    index = argv.index("--output-dir")
    if index + 1 >= len(argv):
        raise ValueError("--output-dir requires a value")
    return Path(argv[index + 1]).resolve()


def main():
    profiler = load_profiler(BASE_SCRIPT)
    bank = PromptBank(DATA_FILES)
    prompt_records = []

    def make_real_prompts(workload, seed):
        prompts = []
        for batch_index in range(workload.batch_size):
            rng = random.Random(seed + workload.input_len * 1009 + batch_index)
            nonce_ids = make_nonce_ids(rng=rng, vocab=NONCE_VOCAB)
            real_ids, provenance = bank.get(workload.input_len - len(nonce_ids))
            ids = nonce_ids + real_ids
            prompts.append({"prompt_token_ids": ids})
            prompt_records.append(
                {
                    "input_len": workload.input_len,
                    "batch_size": workload.batch_size,
                    "batch_index": batch_index,
                    "provenance": provenance,
                    "nonce_tokens": len(nonce_ids),
                    "actual_tokens": len(ids),
                }
            )
        return prompts

    profiler._make_prompts = make_real_prompts
    profiler.main()

    output_dir = requested_output_dir(sys.argv)
    with (output_dir / "prompt_manifest.json").open("w") as handle:
        json.dump(
            {
                "policy": "12-token deterministic nonce plus real captured prompt; shortest covering document, then truncate",
                "data_files": [str(path.resolve()) for path in DATA_FILES],
                "nonce_vocab": str(NONCE_VOCAB.resolve()),
                "prompts": prompt_records,
            },
            handle,
            indent=2,
        )
        handle.write("\n")


if __name__ == "__main__":
    main()
