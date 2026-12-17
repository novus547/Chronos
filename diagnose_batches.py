"""Chronos diagnostic only. Run beside check_baseline.py and profile_t4.py."""
import json
from pathlib import Path
from check_baseline import kit, oracle
from profile_t4 import compare

def regroup(caches, width, cat, new_cache):
    # Equal-length, fully populated Qwen2 dynamic caches only. Rebuild once at
    # the prefill/decode boundary, in the original order, without padding.
    if caches[0].layers[0].keys.shape[0] == width:
        return caches
    result = [new_cache() for _ in range(8 // width)]
    for layer_idx in range(len(caches[0].layers)):
        layers = [c.layers[layer_idx] for c in caches]
        k = cat([layer.keys for layer in layers],dim=0)
        v = cat([layer.values for layer in layers],dim=0)
        assert k.shape[0] == v.shape[0] == 8
        for i,cache in enumerate(result):
            s = slice(i*width,(i+1)*width)
            cache.update(k[s].clone(),v[s].clone(),layer_idx)
    return result

def generate(model, ids, pre, dec, count, cat, new_cache):
    caches, first = [], []
    for i in range(0,8,pre):
        kv = None
        for part in ids[i:i+pre].split(128,dim=1):
            out = model(input_ids=part,past_key_values=kv,use_cache=True,
                        return_dict=True,logits_to_keep=1)
            kv = out.past_key_values
        first.extend(out.logits[:,-1,:].argmax(dim=-1).tolist())
        caches.append(kv)
    states = regroup(caches,dec,cat,new_cache)
    tokens = [[x] for x in first]
    for i,kv in enumerate(states):
        group = tokens[i*dec:(i+1)*dec]
        for _ in range(count-1):
            x = ids.new_tensor([[r[-1]] for r in group])
            out = model(input_ids=x,past_key_values=kv,use_cache=True,
                        return_dict=True,logits_to_keep=1)
            kv = out.past_key_values
            for row,t in zip(group,out.logits[:,-1,:].argmax(dim=-1).tolist(),strict=True):
                row.append(t)
    return tokens

def main():
    import torch
    import transformers as hf
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('T4')
    assert torch.__version__=='2.12.0+cu126' and hf.__version__=='5.15.1'
    rev = kit['TARGET_REVISION']
    tok = hf.AutoTokenizer.from_pretrained(kit['TARGET'],revision=rev)
    fixture = kit['prepare'](json.loads(kit['PUBLIC_DATA'].read_text()),tok)
    # Reproduce EXACTLY the 128-token group constructed by profile_t4.py.
    ids = torch.tensor([r['prompt_ids'][:128] for r in fixture['burst'][:8]],device='cuda')
    assert tuple(ids.shape)==(8,128)
    model = hf.AutoModelForCausalLM.from_pretrained(kit['TARGET'],revision=rev,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
    path = Path(__file__).resolve().parent/'results'/'diagnose_batches.json'
    path.parent.mkdir(exist_ok=True)
    report = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        transformers=hf.__version__,revision=rev,prompt_length=128,output_tokens=24,cases=[])
    with torch.inference_mode():
        refs = [oracle(model,ids[i:i+1],24) for i in range(8)]
        report['reference_ids']=refs
        for pre,dec in [(1,1),(8,8),(1,8),(8,1),(4,4),(1,4),(4,1),(2,2),(1,2),(2,1)]:
            outputs = generate(model,ids,pre,dec,24,torch.cat,lambda: hf.DynamicCache(config=model.config))
            errors = compare(outputs,refs)
            report['cases'].append(dict(prefill_batch=pre,decode_batch=dec,
                                        first_mismatches=errors,token_ids=outputs))
            print(f'prefill={pre} decode={dec} exact={8-len(errors)}/8',errors,flush=True)
            path.write_text(json.dumps(report,indent=2))
    print('Saved',path)

if __name__=='__main__':
    main()
