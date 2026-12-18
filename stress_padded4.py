"""Chronos exactness checks. Run beside test_padded4.py and its dependencies."""
import argparse
import hashlib
import importlib.util
import json
import random
from pathlib import Path
from check_baseline import kit, oracle, replay, metrics

ROOT = Path(__file__).resolve().parent

def load_engine():
    source = ROOT / 'test_padded4.py'
    if not source.exists():
        copies = list(ROOT.glob('test_padded4*.py'))
        if len(copies)!=1:
            raise SystemExit('Place one copy of test_padded4.py next to this script.')
        source = copies[0]
    spec = importlib.util.spec_from_file_location('chronos_candidate', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Padded4, source

def traces(tok, seed, extra):
    rng = random.Random(seed)
    texts = [
        'Write a C++ function that computes the length of the longest increasing subsequence.',
        'On the first morning of the survey, the students counted six birds over the lake.',
        'A train travels at 70 km per hour for two hours. How far did it travel?',
        'Describe how attention masks work in an autoregressive language model.',
        'def merge_sorted(a, b):\n    result = []\n    while a and b:\n',
        'भारत की राजधानी क्या है? इसका उत्तर हिंदी में दें।',
        'List the prime numbers below 100 in increasing order, separated by commas.',
        '1, 1, 2, 3, 5, 8, 13, 21,',
    ]
    bank=[tok.encode(t,add_special_tokens=False) for t in texts]
    def row(i,p,n,delay=0,steady=False):
        return dict(request_id=f'r{i}',prompt_ids=p,output_tokens=n,arrival_ms=delay,steady=steady)
    def repeat(p,n):
        return (p*((n+len(p)-1)//len(p)))[:n]
    yield 'natural',False,[row(i,p,32) for i,p in enumerate(bank)]
    lengths=[1,127,128,129,255,256,257,511,512,513,767,768]
    yield 'boundaries',False,[row(i,repeat(bank[i%8],n),[1,2,3,17,31,9,64,13,2,8,21,12][i],i*31)
                              for i,n in enumerate(lengths)]
    # Reproduce the prior diagnostic group with the actual online scheduler.
    inputs=kit['prepare'](json.loads(kit['PUBLIC_DATA'].read_text()),tok)
    yield 'regression',False,[row(i,r['prompt_ids'][:128],24) for i,r in enumerate(inputs['burst'][:8])]
    prefix=repeat(bank[0],256)
    yield 'shared',False,[row(i,prefix[:] if i%3==0 else prefix[:-1]+[17+i],4+i,0)
                          for i in range(24)]
    for t in range(2+extra):
        pressure=t%2==0
        count=12 if t==0 else 24 if t==1 else rng.randint(5 if pressure else 1,24)
        rows=[]
        for i in range(count):
            steady=pressure and i<4
            n=rng.randint(1,768)
            p=([rng.randrange(1,100000) for _ in range(n)] if i%2 else repeat(rng.choice(bank),n))
            delay=0 if steady or (pressure and i==4) or i==0 else rng.randint(0,5000)
            budget=rng.randint(12 if steady else 1,32)
            if i==0: budget=64
            rows.append(row(i,p,budget,delay,steady))
        yield f'mixed_{t}',pressure,rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=547)
    p.add_argument('--extra',type=int,default=0,choices=range(0,51))
    args=p.parse_args()
    engine,source=load_engine()
    import torch
    import transformers as hf
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('T4')
    assert torch.__version__=='2.12.0+cu126' and hf.__version__=='5.15.1'
    rev=kit['TARGET_REVISION']
    tok=hf.AutoTokenizer.from_pretrained(kit['TARGET'],revision=rev)
    model=hf.AutoModelForCausalLM.from_pretrained(kit['TARGET'],revision=rev,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
    def tensor(ids):
        return torch.tensor([ids],device='cuda')
    path=ROOT/'results'/f'stress_{args.seed}_{args.extra}.json'
    path.parent.mkdir(exist_ok=True)
    report=dict(seed=args.seed,extra=args.extra,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        transformers=hf.__version__,target_revision=rev,source=source.name,
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),cases={})
    failures=total=0
    with torch.inference_mode():
        for name,pressure,rows in traces(tok,args.seed,args.extra):
            print(name,len(rows),'requests, generating reference',flush=True)
            ref={r['request_id']:oracle(model,tensor(r['prompt_ids']),r['output_tokens']) for r in rows}
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            run=replay(engine(model,tensor),rows,pressure)
            run['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
            run['metrics']=metrics(run,rows,ref)
            errors={}
            for k,expected in ref.items():
                for i,(e,a) in enumerate(zip(expected,run['token_ids'][k],strict=True),1):
                    if e!=a:
                        errors[k]=dict(position=i,expected=e,actual=a)
                        break
            total+=len(rows)
            failures+=len(errors)
            report['cases'][name]=dict(pressure=pressure,rows=rows,reference_ids=ref,run=run,errors=errors)
            report.update(total=total,failed_requests=failures)
            path.write_text(json.dumps(report,indent=2))
            print(name,'exact',len(rows)-len(errors),'/',len(rows),errors,flush=True)
    print('Saved',path,'exact',total-failures,'/',total)
    if failures:
        raise SystemExit('Mismatches found. Inspect errors before using this candidate.')

if __name__=='__main__':
    main()
