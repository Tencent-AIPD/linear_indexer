"""Real-document selection and fixed-length nonce sampling for V4 prefill."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import random
import re

_LEN_RE = re.compile(rb'"length":\s*(\d+)')
_PID_RE = re.compile(rb'"prompt_id":\s*"([^"]+)"')


class PromptBank:
    """Byte-offset index over JSONL records containing ``prompt_token_ids``."""

    def __init__(self, paths, *, skip_missing=False) -> None:
        self.entries = []
        for path in paths:
            if skip_missing and not Path(path).is_file():
                print(f"  [warn] data file missing, skipped: {path}")
                continue
            with open(path, "rb") as handle:
                offset = 0
                for line in handle:
                    match = _LEN_RE.search(line[:400])
                    if match:
                        prompt = _PID_RE.search(line[:400])
                        prompt_id = prompt.group(1).decode() if prompt else "?"
                        self.entries.append(
                            (int(match.group(1)), path, offset, prompt_id)
                        )
                    offset += len(line)
        self.entries.sort()
        if not self.entries:
            raise SystemExit(f"no prompts indexed from: {paths}")

    @staticmethod
    def _load(entry):
        _, path, offset, _ = entry
        with open(path, "rb") as handle:
            handle.seek(offset)
            return json.loads(handle.readline())

    def get(self, n_tokens: int) -> tuple[list[int], str]:
        candidate = next(
            (entry for entry in self.entries if entry[0] >= n_tokens), None
        )
        if candidate is not None:
            record = self._load(candidate)
            return (
                record["prompt_token_ids"][:n_tokens],
                f"{candidate[3]}[:{n_tokens}]",
            )

        token_ids = []
        provenance = []
        for entry in reversed(self.entries):
            record = self._load(entry)
            token_ids.extend(record["prompt_token_ids"])
            provenance.append(entry[3])
            if len(token_ids) >= n_tokens:
                break
        if len(token_ids) < n_tokens:
            raise ValueError(f"capture does not contain {n_tokens} tokens")
        return token_ids[:n_tokens], "+".join(provenance) + f"[:{n_tokens}]"


NONCE_LEN = 12


@lru_cache(maxsize=4)
def _pieces(path):
    with path.open(encoding="utf-8") as handle:
        table = json.load(handle)
    return list(table["words"].values()) + list(table["digits"].values())


def make_nonce_ids(target_len=NONCE_LEN, *, rng=random, vocab=Path(__file__).with_name("nonce_vocab.json")):
    pieces = _pieces(vocab)
    token_ids = []
    while len(token_ids) < target_len:
        token_ids.extend(rng.choice(pieces))
    return token_ids[:target_len]
