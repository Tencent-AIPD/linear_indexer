"""Build the capture inventory and compact baseline inputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def nonce(model):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    words = """alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi
omicron pi rho sigma tau upsilon phi chi psi omega red orange yellow green
blue purple black white gray silver gold request session token stream bench
mark measure test sample probe alpha2 node link mesh grid pulse vector matrix
scalar tensor kernel buffer cache queue stack heap table index cursor""".split()
    return {group: {word: tokenizer.encode(" " + word, add_special_tokens=False).ids
                    for word in vocab}
            for group, vocab in (("words", words), ("digits", "0123456789"))}


def suite(data, model):
    tiers = {}
    seen = set()
    for tier in ("le32k", "eq64k"):
        p = data / f"{model}_diverse_capture_{tier}.jsonl"
        lengths = set()
        count = 0
        with p.open() as stream:
            for line in stream:
                row = json.loads(line)
                length = int(row["length"])
                pair = row["provenance"]["domain"], length
                if pair in seen or (length == 65536) != (tier == "eq64k"):
                    raise ValueError(pair)
                seen.add(pair)
                count += 1
                lengths.add(length)
        digest = hashlib.sha256()
        with p.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1048576), b""):
                digest.update(chunk)
        tiers[tier] = dict(path=str(p), sha256=digest.hexdigest(),
                           prompt_count=count, context_lengths=sorted(lengths))
    grid = [4096, 8192, 16384, 32768, 65536]
    if len(seen) != 60 or len({d for d, _ in seen}) != 12 or sorted({l for _, l in seen}) != grid:
        raise ValueError("expected 12 domains x 5 lengths")
    return dict(schema_version=1, model="${V32_MODEL_PATH}" if model == "dsv32" else "${MODEL_PATH}", suite=model+"_diverse_mechanism",
                domains=12, context_lengths=grid, prompt_count=60, dataset_tiers=tiers,
                runtime_manifest="manifest.json", runtime_manifest_scope="eq64k")


def compact(source):
    raw = source.read_bytes()
    rows = json.loads(raw)["per_file"]
    if len({(r["prompt"], r["layer"]) for r in rows}) != 3660 or len(rows) != 3660:
        raise ValueError("expected 60 prompts x 61 unique layers")
    keys = "layer domain length file prompt n_rows".split()
    singles = "lin1 misa4 misa8 misa16 misaW8 misaR8".split()
    refined = [prefix+str(b) for prefix in ("misa2_h8_k", "lin2_k", "hisa_k")
               for b in (4096, 8192, 16384)]
    for arm in singles + refined:
        keys.extend(arm+"_"+s for s in "recall iou n cost nv ncand".split())
        if arm in refined:
            keys.extend([arm+"_sat_recall", arm+"_sat_n"])
    def clean(v):
        return None if isinstance(v, float) and not math.isfinite(v) else v
    return dict(schema_version=1, source_raw_sha256=hashlib.sha256(raw).hexdigest(),
                per_file=[{k: clean(r[k]) for k in keys} for r in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["dsv4", "dsv32", "baseline", "nonce"])
    p.add_argument("--data", default=Path("data"), type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.kind == "nonce":
        if not a.input:
            p.error("--input must point to the V4 tokenizer directory")
        obj = nonce(a.input)
    elif a.kind == "baseline":
        if not a.input:
            p.error("--input required")
        obj = compact(a.input)
    else:
        obj = suite(a.data, a.kind)
    payload = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(payload)


if __name__ == "__main__":
    main()
