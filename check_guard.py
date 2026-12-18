"""Experimental near-tie replay. No fixture IDs or oracle tokens enter the engine.
Run from the project root alongside stress_padded4.py and its dependencies.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
from stress_padded4 import load_engine, traces, kit, oracle, replay, metrics

Base, source = load_engine()

class Guard(Base):
    def __init__(self, model, tensor, threshold):
        super().__init__(model,tensor)
        self.threshold=threshold
        self.history=defaultdict(list)
        self.shadow={}
        self.checks=[]
        self.gaps=defaultdict(list)

    def choose(self, scores):
        # topk gives values only. argmax is needed to break exact ties by ID.
        vals=scores.topk(2,dim=-1).values.float()
        ids=scores.argmax(dim=-1)
        return list(zip(ids.tolist(),(vals[:,0]-vals[:,1]).tolist()))

    def verify(self,key):
        # Rebuild or extend an independent batch-one cache. Never use the
        # fast KV state to certify itself. Inputs are actual committed tokens.
        history=self.history[key]
        if key not in self.shadow:
            kv=None
            prompt=self.tensor(self.active[key]['prompt'])
            for x in prompt.split(128,dim=1):
                out=self.model(input_ids=x,past_key_values=kv,use_cache=True,return_dict=True)
                kv=out.past_key_values
                self.stats['verify_prefills']+=1
            consumed=0
        else:
            consumed,kv=self.shadow[key]
            assert consumed<len(history)
        for t in history[consumed:]:
            out=self.model(input_ids=self.tensor([t]),past_key_values=kv,use_cache=True,return_dict=True)
            kv=out.past_key_values
            self.stats['verify_decodes']+=1
        self.shadow[key]=(len(history),kv)
        return int(out.logits[0,-1].argmax().item())

    def commit(self,key,token,margin,emit,check):
        pos=len(self.history[key])+1
        if check:
            start=perf_counter()
            corrected=self.verify(key)
            self.checks.append(dict(key=key,position=pos,margin=margin,candidate=token,
                                    verified=corrected,ms=(perf_counter()-start)*1000))
            token=corrected
        emit(key,token)
        self.gaps[key].append(margin)
        self.history[key].append(token)
        j=self.active[key]
        j['last']=token
        j['left']-=1
        if j['left']==0:
            del self.active[key]
            self.shadow.pop(key,None)
            del self.history[key]

    def advance(self,key,emit):
        j=self.active[key]
        pre=j['last'] is None
        if pre:
            ids=j['prompt'][j['pos']:j['pos']+128]
            j['pos']+=len(ids)
        else:
            ids=[j['last']]
        self.stats['prefill' if pre else 'decode']+=1
        # Same full-logit prompt forward as the isolated oracle, including
        # short/non-aligned prompts. No need to rerun this first token.
        out=self.model(input_ids=self.tensor(ids),past_key_values=j['cache'],
                       use_cache=True,return_dict=True)
        j['cache']=out.past_key_values
        if j['pos']==len(j['prompt']):
            if pre:
                self.commit(key,int(out.logits[0,-1].argmax().item()),None,emit,False)
            else:
                token,gap=self.choose(out.logits[:,-1,:])[0]
                self.commit(key,token,gap,emit,gap<=self.threshold)

    def decode(self,group,emit):
        import torch
        keys,cache,pads,size=group
        ids=[self.active[k]['last'] for k in keys]
        x=self.tensor(ids+[ids[-1]]*(4-len(keys))).view(4,1)
        kwargs={}
        if any(pads):
            offsets=x.new_tensor(pads).view(4,1)
            kwargs['attention_mask']=(torch.arange(size+1,device=x.device)[None,:]>=offsets).long()
            kwargs['position_ids']=size-offsets
        out=self.model(input_ids=x,past_key_values=cache,use_cache=True,
                       logits_to_keep=1,return_dict=True,**kwargs)
        choices=self.choose(out.logits[:,-1,:])
        pending=[]
        for k,(t,gap) in zip(keys,choices):
            if gap<=self.threshold:
                pending.append((k,t,gap))
            else:
                self.commit(k,t,gap,emit,False)
        for k,t,gap in pending:
            self.commit(k,t,gap,emit,True)
        self.stats['four_rows_'+str(len(keys))+'_real']+=1
        if all(k in self.active for k in keys):
            self.groups.append((keys,out.past_key_values,pads,size+1))
        else:
            self.split(keys,out.past_key_values,pads)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threshold',type=float,default=1/64)
    p.add_argument('--seed',type=int,default=547)
    args=p.parse_args()
    assert 0<=args.threshold<=1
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
    cases=list(traces(tok,args.seed,0))
    public=kit['prepare'](json.loads(kit['PUBLIC_DATA'].read_text()),tok)
    cases.extend((name,name=='pressure',rows) for name,rows in public.items())
    report=dict(threshold=args.threshold,seed=args.seed,revision=rev,torch=torch.__version__,
                transformers=hf.__version__,gpu=torch.cuda.get_device_name(),cases={})
    path=Path(__file__).resolve().parent/'results'/'guard.json'
    path.parent.mkdir(exist_ok=True)
    with torch.inference_mode():
        for name,pressure,rows in cases:
            print(name,'building isolated reference',flush=True)
            ref={r['request_id']:oracle(model,tensor(r['prompt_ids']),r['output_tokens']) for r in rows}
            report['cases'][name]={}
            for label,cls in [('stock',Base),('guard',lambda m,t:Guard(m,t,args.threshold))]:
                replay(cls(model,tensor),warm)
                eng=cls(model,tensor)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                run=replay(eng,rows,pressure)
                run['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
                run['metrics']=metrics(run,rows,ref)
                run['checks']=getattr(eng,'checks',[])
                run['margins']=getattr(eng,'gaps',{})
                run['errors']={}
                for k,seq in ref.items():
                    for i,(a,b) in enumerate(zip(seq,run['token_ids'][k],strict=True)):
                        if a!=b:
                            run['errors'][k]=dict(position=i+1,expected=a,actual=b,
                                  margin=eng.gaps[k][i] if label=='guard' else None)
                            break
                report['cases'][name][label]=run
                print(label,run['metrics'],'checks',len(run['checks']),'errors',run['errors'],flush=True)
                path.write_text(json.dumps(report,indent=2))
                del eng
    print('Saved',path)
if __name__=='__main__':
    main()
