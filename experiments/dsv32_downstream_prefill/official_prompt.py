"""Pinned official V3.2 single-user, non-thinking input protocol."""
import argparse
import json
from pathlib import Path

from common import ROOT, sha, validate_model
from reference.official_v32.encoding_dsv32 import encode_messages

REVISION = 'a7e62ac04ecb2c0a54d736dc46601c5606cf10a6'
REFERENCE = ROOT/'reference/official_v32'
SPECIAL = {'<｜begin▁of▁sentence｜>': 0, '<｜end▁of▁sentence｜>': 1,
           '<｜User｜>': 128803, '<｜Assistant｜>': 128804,
           '<think>': 128798, '</think>': 128799}


def render_prompt(text):
    return encode_messages([{'role': 'user', 'content': text}],
                           thinking_mode='chat', drop_thinking=True,
                           add_default_bos_token=True)


def encoding_provenance():
    return {'profile': 'deepseek-v3.2-official-chat',
            'repository': 'deepseek-ai/DeepSeek-V3.2', 'revision': REVISION,
            'reference_files': {p.name: sha(p) for p in sorted(REFERENCE.iterdir()) if p.is_file()},
            'thinking_mode': 'chat', 'drop_thinking': True,
            'add_default_bos_token': True, 'tokenizer_add_special_tokens': False}


def validate_official_checkpoint(model):
    path = Path(model)
    if any(name in path.resolve().name.lower() for name in ('exp', 'speciale')):
        raise ValueError('Use the official DeepSeek-V3.2 checkpoint, not Exp or Speciale')
    cfg = validate_model(model)
    generation = json.loads((path/'generation_config.json').read_text())
    if cfg.get('bos_token_id') != 0 or cfg.get('eos_token_id') != 1 or generation.get('eos_token_id') != 1:
        raise ValueError('Expected official V3.2 BOS=0 and EOS=1 in model/generation config')
    # This validates metadata, not identity of hundreds of GB of weight tensors.
    return cfg


def validate_tokenizer(tokenizer):
    for token, expected in SPECIAL.items():
        actual = tokenizer.encode(token, add_special_tokens=False)
        if actual != [expected]:
            raise ValueError(f'Wrong tokenizer: {token!r} -> {actual}, expected {[expected]}')
    prompt = render_prompt('hello')
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if ids != [0, 128803, 33310, 128804, 128799]:
        raise ValueError(f'Official non-thinking prompt sanity failed: {ids}')
    return {'prompt': prompt, 'token_ids': ids, 'eos_token_id': 1}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    a = ap.parse_args()
    validate_official_checkpoint(a.model)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    print(json.dumps({'encoding': encoding_provenance(),
                      'sanity': validate_tokenizer(tokenizer)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
