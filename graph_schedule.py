"""Chronos diagnostic. Keep graph_one.py, stress_padded4.py and check_baseline.py beside it."""
import argparse
import json
from pathlib import Path
from statistics import median
from graph_one import GraphOne, SingleEngine
from check_baseline import Baseline, kit, oracle, metrics, replay
from stress_padded4 import traces

class Scheduled(SingleEngine):
    def __init__(self,model,tensor,graph,width=4):
        super().__init__(model,tensor,graph)
        self.width=width
        self.tick=0
        self.overflow_rounds=0

    def step(self,arrivals,emit):
        self.tick+=1
        self.waiting.extend(arrivals)
        while self.waiting and len(self.active)<8:
            r=self.waiting.popleft()
            self.active[r['request_id']]=dict(prompt=r['prompt_ids'],pos=0,
                cache=None,last=None,left=r['output_tokens'],served=self.tick)
        ready=[k for k,j in self.active.items() if j['last'] is not None]
        first=next((k for k,j in self.active.items() if j['last'] is None),None)
        selected=ready
        if (first is not None or self.waiting) and len(ready)>self.width:
            selected=ready[:self.width]
            self.overflow_rounds+=1
            # Alternate an extra slot for the least recently served overflow
            # request. With width 4 and 8 slots this takes at most 8 rounds.
            if self.overflow_rounds%2==0:
                selected.append(min(ready[self.width:],key=lambda k:self.active[k]['served']))
                self.stats['rotating_slots']+=1
            self.stats['deferred_decodes']+=len(ready)-len(selected)
        for k in selected:
            self.active[k]['served']=self.tick
            self.advance(k,emit)
        if first is not None:
            self.active[first]['served']=self.tick
            self.advance(first,emit)

def summarize(run,rows,ref):
    m=metrics(run,rows,ref)
    gaps={k:max((y-x for x,y in zip(ts,ts[1:])),default=0)
          for k,ts in run['commit_ms'].items()}
    m['all_stream_max_gap']=max(gaps.values())
    run['per_request_max_gap']=gaps
    run['metrics']=m
    run['errors']={}
    for k,seq in ref.items():
        for i,(a,b) in enumerate(zip(seq,run['token_ids'][k],strict=True),1):
            if a!=b:
                run['errors'][k]=dict(position=i,expected=a,actual=b)
                break

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--trials',type=int,choices=[1,3],default=3)
    p.add_argument('--seed',type=int,default=547)
    p.add_argument('--width',type=int,choices=[4,5,6],default=4)
    args=p.parse_args()
    import torch
    import transformers as hf
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('T4')
    assert torch.__version__=='2.12.0+cu126' and hf.__version__=='5.15.1'
    rev=kit['TARGET_REVISION']
    tok=hf.AutoTokenizer.from_pretrained(kit['TARGET'],revision=rev)
    public=kit['prepare'](json.loads(kit['PUBLIC_DATA'].read_text()),tok)
    model=hf.AutoModelForCausalLM.from_pretrained(kit['TARGET'],revision=rev,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
    def tensor(ids):return torch.tensor([ids],device='cuda')
    warm=[dict(request_id=str(t),arrival_ms=0,prompt_ids=[t]*n,output_tokens=3)
          for t,n in [(17,32),(21,160)]]
    cases=[(k,k=='pressure',v) for k,v in public.items()]+list(traces(tok,args.seed,0))
    report=dict(config=vars(args),revision=rev,gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,transformers=hf.__version__,cases={})
    path=Path(__file__).resolve().parent/'results'/f'schedule_{args.width}_{args.trials}_{args.seed}.json'
    path.parent.mkdir(exist_ok=True)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(),torch.cuda.stream(stream):
        replay(Baseline(model,tensor),warm)
        torch.cuda.synchronize()
        graph=GraphOne(torch,model)
        torch.cuda.synchronize()
        builds={'baseline':lambda:Baseline(model,tensor),
                'ablation':lambda:SingleEngine(model,tensor,graph),
                'optimized':lambda:Scheduled(model,tensor,graph,args.width)}
        for name,pressure,rows in cases:
            print('Reference',name,flush=True)
            ref={r['request_id']:oracle(model,tensor(r['prompt_ids']),r['output_tokens']) for r in rows}
            variants=list(builds) if name in public else ['optimized']
            results=report['cases'][name]={label:[] for label in variants}
            for i in range(args.trials if name in public else 1):
                for label in variants[i:]+variants[:i]:
                    build=builds[label]
                    replay(build(),warm)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    run=replay(build(),rows,pressure)
                    run['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
                    summarize(run,rows,ref)
                    results[label].append(run)
                    print(name,i+1,label,run['metrics'],run['errors'],flush=True)
                    path.write_text(json.dumps(report,indent=2))
            for label,runs in results.items():
                print(name,label,'all exact',all(not r['errors'] for r in runs),
                      'medians',{k:round(median(r['metrics'][k] for r in runs),2)
                                 for k in ('ttft','gap','makespan','all_stream_max_gap')},flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    print('Saved',path)
if __name__=='__main__':
    main()
