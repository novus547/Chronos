"""Chronos T4 diagnostics. Place beside check_baseline.py in the kit root."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from check_baseline import kit, oracle, p95

ROOT = Path(__file__).resolve().parent

def stats(samples):
    return dict(n=len(samples), median_ms=median(samples), p95_ms=p95(samples),
                max_ms=max(samples), samples_ms=samples)

def compare(outputs, refs):
    errors = []
    for i, (row, expected) in enumerate(zip(outputs,refs,strict=True)):
        assert len(row)==len(expected)
        for pos,(got,want) in enumerate(zip(row,expected),1):
            if got!=want:
                errors.append(dict(row=i,position=pos,expected=want,actual=got))
                break
    return errors

def run_batch(model, ids, count):
    kv = None
    timings = []
    outputs = [[] for _ in range(len(ids))]
    for step in range(count):
        start = perf_counter_ns()
        if step==0:
            pieces=ids.split(128,dim=1)
        else:
            pieces=(ids.new_tensor(previous).view(-1,1),)
        for chunk in pieces:
            out=model(input_ids=chunk,past_key_values=kv,use_cache=True,
                      logits_to_keep=1,return_dict=True)
            kv=out.past_key_values
        previous=out.logits[:,-1,:].argmax(dim=-1).tolist()
        timings.append((perf_counter_ns()-start)/1e6)
        for row,t in zip(outputs,previous):
            row.append(t)
    return outputs,timings

def profile(torch,model,rows,report,path):
    for length in (128,512,768):
        # Construct equal-length groups from eight distinct public topics.
        prompts=[(p*((length+len(p)-1)//len(p)))[:length] for p in rows]
        ids=torch.tensor(prompts,device='cuda')
        count=24
        ref=[oracle(model,ids[i:i+1],count) for i in range(8)]
        for b in (1,2,4,8):
            x=ids[:b]
            run_batch(model,x,4)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            first,decode,failures=[],[],[]
            for trial in range(3):
                result,t=run_batch(model,x,count)
                first.append(t[0])
                decode.extend(t[1:])
                failures.extend(dict(trial=trial,**e) for e in compare(result,ref[:b]))
            if b==1:
                single=median(decode)
            ratio=b*single/median(decode)
            record=dict(prompt_length=length,batch=b,first=stats(first),decode=stats(decode),
                        estimated_decode_speedup=ratio,first_mismatches=failures,
                        peak_mib=torch.cuda.max_memory_allocated()/2**20)
            report['cases'].append(record)
            path.write_text(json.dumps(report,indent=2))
            print(f'prompt={length} batch={b} decode median={median(decode):.2f} ms '
                  f'p95={p95(decode):.2f} ms estimated={ratio:.2f}x '
                  f'mismatched rows={len(failures)}/{3*b}',flush=True)
            if failures:
                print('First mismatch', failures[0],flush=True)

def main():
    import torch
    import transformers as hf
    assert torch.cuda.device_count()==1
    gpu=torch.cuda.get_device_name()
    assert gpu.endswith('T4') and torch.__version__=='2.12.0+cu126' and hf.__version__=='5.15.1'
    revision=kit['TARGET_REVISION']
    tok=hf.AutoTokenizer.from_pretrained(kit['TARGET'],revision=revision)
    fixture=kit['prepare'](json.loads(kit['PUBLIC_DATA'].read_text()),tok)
    rows=[r['prompt_ids'] for r in fixture['burst'][:8]]
    assert len(rows)==8
    model=hf.AutoModelForCausalLM.from_pretrained(kit['TARGET'],revision=revision,
            dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
    path=ROOT/'results'/'profile_t4.json'
    path.parent.mkdir(exist_ok=True)
    report=dict(gpu=gpu,torch=torch.__version__,transformers=hf.__version__,
                target_revision=revision,cases=[])
    with torch.inference_mode():
        profile(torch,model,rows,report,path)
    print('Saved',path)
    print('Cases with mismatches:',sum(bool(c['first_mismatches']) for c in report['cases']))

if __name__=='__main__':
    main()
