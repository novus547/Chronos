"""Kaggle diagnostic beside check_guard.py. Suffix replay is a heuristic.
The cache before the replay window may differ from batch-one inference.
"""
import json
import argparse
from pathlib import Path
from check_guard import Base,Guard,kit,traces,oracle,replay,metrics
from check_baseline import Baseline

def prefix_cache(factory,cache,row,pad,expected,window):
    # DynamicCache has already appended the current input. Exclude the last
    # window positions, strip left padding, and never mutate the source.
    result=factory()
    assert 0<window<expected
    for i,layer in enumerate(cache.layers):
        def prefix(x):
            assert x.shape[-2]==pad+expected,(x.shape,pad,expected)
            return x[row:row+1,:,pad:pad+expected-window,:].clone()
        result.update(prefix(layer.keys),prefix(layer.values),i)
    return result

class SuffixGuard(Guard):
    group=None
    def __init__(self,model,tensor,threshold,window):
        super().__init__(model,tensor,threshold)
        self.window=window

    def decode(self,group,emit):
        self.group=group
        try:
            super().decode(group,emit)
        finally:
            self.group=None

    def verify(self,key):
        from transformers import DynamicCache
        if self.group is None:
            cache,row,pad=self.active[key]['cache'],0,0
        else:
            keys,cache,pads,_=self.group
            row=keys.index(key)
            pad=pads[row]
        history=self.history[key]
        n=min(self.window,len(history))
        length=len(self.active[key]['prompt'])+len(history)
        single=prefix_cache(lambda:DynamicCache(config=self.model.config),cache,row,pad,length,n)
        for token in history[-n:]:
            out=self.model(input_ids=self.tensor([token]),past_key_values=single,
                           use_cache=True,return_dict=True)
            single=out.past_key_values
            self.stats['suffix_steps']+=1
        return int(out.logits[0,-1].argmax().item())

def differences(ref,got):
    bad={}
    for k,expected in ref.items():
        for pos,(a,b) in enumerate(zip(expected,got[k],strict=True),1):
            if a!=b:
                bad[k]=dict(position=pos,expected=a,actual=b)
                break
    return bad

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=547)
    p.add_argument('--threshold',type=float,default=1/64)
    args=p.parse_args()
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
    warm=[dict(request_id=str(t),arrival_ms=0,prompt_ids=[t]*n,output_tokens=3)
          for t,n in [(17,32),(21,160)]]
    public=kit['prepare'](json.loads(kit['PUBLIC_DATA'].read_text()),tok)
    cases=list(traces(tok,args.seed,0))+[(k,k=='pressure',v) for k,v in public.items()]
    report=dict(seed=args.seed,threshold=args.threshold,revision=rev,gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,transformers=hf.__version__,cases={},controlled={})
    path=Path(__file__).resolve().parent/'results'/f'suffix_{args.seed}.json'
    path.parent.mkdir(exist_ok=True)
    variants={'stock':Base,'one':lambda m,t:SuffixGuard(m,t,args.threshold,1),
              'four':lambda m,t:SuffixGuard(m,t,args.threshold,4)}
    with torch.inference_mode():
        for name,pressure,rows in cases:
            print('Oracle',name,flush=True)
            ref={r['request_id']:oracle(model,tensor(r['prompt_ids']),r['output_tokens']) for r in rows}
            live=report['cases'][name]={}
            for label,cls in ({'baseline':Baseline,**variants} if name in public else variants).items():
                replay(cls(model,tensor),warm)
                eng=cls(model,tensor)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                run=replay(eng,rows,pressure)
                run['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
                run['metrics']=metrics(run,rows,ref)
                run['errors']=differences(ref,run['token_ids'])
                run['checks']=getattr(eng,'checks',[])
                live[label]=run
                print(name,label,run['metrics'],'errors',run['errors'],flush=True)
                path.write_text(json.dumps(report,indent=2))
                del eng
            # Offline control: all variants receive identical arrivals by step.
            # Keep this separate from live latency tests. Never use it in the adapter.
            if args.seed==547 and name=='mixed_1':
                from probe_projections import steps_for, fixed
                steps=steps_for(name,rows)
                for label,cls in {**variants,'full':lambda m,t:Guard(m,t,args.threshold)}.items():
                    eng=cls(model,tensor)
                    result=fixed(eng,steps,ref)
                    bad=differences(ref,result)
                    report['controlled'][label]=dict(errors=bad,checks=getattr(eng,'checks',[]))
                    print('fixed mixed_1',label,bad,flush=True)
                    path.write_text(json.dumps(report,indent=2))
                    del eng
    print('Saved',path)

if __name__=='__main__':
    main()
