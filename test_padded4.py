"""Run alongside test_decode4.py and check_baseline.py. Diagnostic, not submission."""
import argparse
import json
from pathlib import Path
from statistics import median
from test_decode4 import Baseline, Decode4, kit, metrics, oracle, replay


class Padded4(Decode4):
    """Reuse full groups. Use masked left padding for KV length differences,
    and extra tensor rows for 2 or 3 real requests. No extra request is admitted.
    """
    def pack(self, keys):
        rows = keys + [keys[-1]] * (4-len(keys))
        _, cache, pads, size = super().pack(rows)
        return keys, cache, pads, size

    def forward4(self, ids, cache, pads, size):
        import torch
        x = self.tensor(ids).view(4,1)
        kwargs = {}
        if any(pads):
            offsets = x.new_tensor(pads).view(4,1)
            kwargs['attention_mask'] = (torch.arange(size+1,device=x.device)[None,:] >= offsets).long()
            kwargs['position_ids'] = size-offsets
        out = self.model(input_ids=x,past_key_values=cache,use_cache=True,
                         logits_to_keep=1,return_dict=True,**kwargs)
        return out.logits[:,-1,:].argmax(dim=-1).tolist(),out.past_key_values

    def decode(self, group, emit):
        keys,cache,pads,size = group
        ids = [self.active[k]['last'] for k in keys]
        tokens,cache = self.forward4(ids + [ids[-1]]*(4-len(ids)),cache,pads,size)
        for k,t in zip(keys,tokens[:len(keys)],strict=True):
            emit(k,t)
            j = self.active[k]
            j['last'] = t
            j['left'] -= 1
            if not j['left']:
                del self.active[k]
        self.stats[f'four_rows_{len(keys)}_real'] += 1
        if all(k in self.active for k in keys):
            self.groups.append((keys,cache,pads,size+1))
        else:
            self.split(keys,cache,pads)

    def step(self, arrivals, emit):
        self.waiting.extend(arrivals)
        while self.waiting and len(self.active)<8:
            r = self.waiting.popleft()
            self.active[r['request_id']] = dict(prompt=r['prompt_ids'],pos=0,
                cache=None,last=None,left=r['output_tokens'])
        ready = [k for k,j in self.active.items() if j['last'] is not None]
        # Full groups stay together. Repack a partial group only if its
        # membership changes, so no old padded rows become real requests.
        full = [g for g in self.groups if len(g[0])==4]
        used = {k for g in full for k in g[0]}
        rest = [k for k in ready if k not in used]
        todo = full[:]
        for g in self.groups:
            if len(g[0])<4:
                if g[0]==rest:
                    todo.append(g)
                    rest=[]
                else:
                    self.split(*g[:3])
        self.groups=[]
        while len(rest)>=2:
            todo.append(self.pack(rest[:4]))
            rest=rest[4:]
        for g in todo:
            self.decode(g,emit)
        for key in rest:
            self.advance(key,emit)
        first = next((k for k,j in self.active.items() if j['last'] is None),None)
        if first is not None:
            self.advance(first,emit)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--trials',type=int,choices=[1,3],default=3)
    n=parser.parse_args().trials
    import torch
    import transformers as hf
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('T4')
    assert torch.__version__=='2.12.0+cu126' and hf.__version__=='5.15.1'
    rev=kit['TARGET_REVISION']
    tok=hf.AutoTokenizer.from_pretrained(kit['TARGET'],revision=rev)
    fixtures=kit['prepare'](json.loads(kit['PUBLIC_DATA'].read_text()),tok)
    model=hf.AutoModelForCausalLM.from_pretrained(kit['TARGET'],revision=rev,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
    def tensor(ids):
        return torch.tensor([ids],device='cuda')
    warm=[dict(request_id=str(t), arrival_ms=0,prompt_ids=[t]*m,output_tokens=3)
          for t,m in [(17,32),(21,160)]]
    path=Path(__file__).resolve().parent/'results'/f'padded4_{n}.json'
    path.parent.mkdir(exist_ok=True)
    report=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=hf.__version__,
                target_revision=rev,workloads={})
    variants=[Baseline,Decode4,Padded4]
    with torch.inference_mode():
        for name,rows in fixtures.items():
            ref={r['request_id']:oracle(model,tensor(r['prompt_ids']),r['output_tokens']) for r in rows}
            results=report['workloads'][name]={cls.__name__:[] for cls in variants}
            for i in range(n):
                for cls in variants[i:]+variants[:i]:
                    replay(cls(model,tensor),warm)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    r=replay(cls(model,tensor),rows,name=='pressure')
                    r['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
                    r['metrics']=metrics(r,rows,ref)
                    r['errors']={}
                    for k,expected in ref.items():
                        for pos,(a,b) in enumerate(zip(expected,r['token_ids'][k],strict=True),1):
                            if a!=b:
                                r['errors'][k]=dict(position=pos,expected=a,actual=b)
                                break
                    results[cls.__name__].append(r)
                    print(name,i+1,cls.__name__,r['metrics'],r['counters'],r['errors'],flush=True)
                    path.write_text(json.dumps(report,indent=2))
            for key,runs in results.items():
                print(name,key,'all exact',all(not r['errors'] for r in runs),
                      {m:round(median(r['metrics'][m] for r in runs),2)
                       for m in ('ttft','gap','makespan','mib')},flush=True)
    print('Saved',path)

if __name__=='__main__':
    main()
