import argparse
import inspect
import json
from common import model_info, runtime_info


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--tp', type=int, default=8)
    a=p.parse_args()
    import torch
    from transformers import Qwen4ExpTextConfig, AutoTokenizer
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer
    runtime=runtime_info()
    required={'language_model_only','engram_config','kernel_config','attention_config','enable_expert_parallel'}
    if required-set(inspect.signature(EngineArgs).parameters):
        raise RuntimeError(f'EngineArgs missing {required-set(inspect.signature(EngineArgs).parameters)}')
    info=model_info(a.model)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    if not tok.encode('QSA capture test',add_special_tokens=False):
        raise RuntimeError('Tokenizer check failed')
    if not torch.cuda.is_available() or torch.cuda.device_count()<a.tp:
        raise RuntimeError(f'Need {a.tp} visible GPUs; CUDA/driver check failed')
    devices=[dict(name=torch.cuda.get_device_name(i),capability=torch.cuda.get_device_capability(i),
                  total_GiB=round(torch.cuda.get_device_properties(i).total_memory/1024**3,2)) for i in range(a.tp)]
    # Actual CUDA allocation/synchronization catches many driver-wheel mismatches.
    for i in range(a.tp):
        with torch.cuda.device(i):
            x=torch.ones(4,device=f'cuda:{i}')
            assert float(x.sum())==4
            torch.cuda.synchronize()
    print(json.dumps(dict(status='passed',runtime=runtime,model=info,torch_cuda=torch.version.cuda,
                          devices=devices,note='Model weights have not been loaded; run smoke next.'),indent=2))


if __name__=='__main__':
    main()
