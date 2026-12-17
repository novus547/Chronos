"""Diagnostic replay only. Run beside check_baseline.py on one T4."""
from pathlib import Path
import json
from check_baseline import Baseline, kit, metrics, oracle, replay


class Decode4(Baseline):
    def __init__(self, model, tensor):
        super().__init__(model, tensor)
        self.groups = []

    def pack(self, keys):
        import torch
        from transformers import DynamicCache
        jobs = [self.active[k] for k in keys]
        lengths = [int(j['cache'].get_seq_length()) for j in jobs]
        pads = [max(lengths)-n for n in lengths]
        cache = DynamicCache(config=self.model.config)
        for i in range(len(jobs[0]['cache'].layers)):
            def stack(field):
                rows = []
                for job, pad in zip(jobs, pads):
                    x = getattr(job['cache'].layers[i],field)
                    rows.append(torch.nn.functional.pad(x,(0,0,pad,0)) if pad else x)
                return torch.cat(rows,dim=0)
            cache.update(stack('keys'),stack('values'),i)
        for j in jobs:
            j['cache'] = None
        self.stats['packs'] += 1
        return keys,cache,pads,max(lengths)

    def split(self, keys, cache, pads):
        from transformers import DynamicCache
        for row,k in enumerate(keys):
            if k not in self.active:
                continue
            single = DynamicCache(config=self.model.config)
            for i,layer in enumerate(cache.layers):
                single.update(layer.keys[row:row+1,:,pads[row]:,:].clone(),
                              layer.values[row:row+1,:,pads[row]:,:].clone(),i)
            self.active[k]['cache'] = single

    def decode(self, group, emit):
        import torch
        keys,cache,pads,size = group
        x = self.tensor([self.active[k]['last'] for k in keys]).view(4,1)
        kwargs = {}
        if any(pads):
            offsets = x.new_tensor(pads).view(4,1)
            kwargs['attention_mask'] = (torch.arange(size+1,device=x.device)[None,:] >= offsets).long()
            kwargs['position_ids'] = size-offsets
        out = self.model(input_ids=x,past_key_values=cache,use_cache=True,
                         logits_to_keep=1,return_dict=True,**kwargs)
        tokens = out.logits[:,-1,:].argmax(dim=-1).tolist()
        for k,t in zip(keys,tokens,strict=True):
            emit(k,t)
            j = self.active[k]
            j['last'] = t
            j['left'] -= 1
            if not j['left']:
                del self.active[k]
        self.stats['decode4'] += 1
        if all(k in self.active for k in keys):
            self.groups.append((keys,out.past_key_values,pads,size+1))
        else:
            self.split(keys,out.past_key_values,pads)

    def step(self, arrivals, emit):
        self.waiting.extend(arrivals)
        while self.waiting and len(self.active)<8:
            r = self.waiting.popleft()
            self.active[r['request_id']] = dict(prompt=r['prompt_ids'],pos=0,
                cache=None,last=None,left=r['output_tokens'])
        todo,self.groups = self.groups,[]
        used = {k for keys,*_ in todo for k in keys}
        singles = [k for k,j in self.active.items() if k not in used and j['last'] is not None]
        while len(singles)>=4:
            todo.append(self.pack(singles[:4]))
            singles = singles[4:]
        for group in todo:
            self.decode(group,emit)
        for key in singles:
            self.advance(key,emit)
        first = next((k for k,j in self.active.items() if j['last'] is None),None)
        if first is not None:
            self.advance(first,emit)


def main():
    import torch
    import transformers as hf
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('T4')
    assert torch.__version__=='2.12.0+cu126' and hf.__version__=='5.15.1'
    rev = kit['TARGET_REVISION']
    tok = hf.AutoTokenizer.from_pretrained(kit['TARGET'],revision=rev)
    fixtures = kit['prepare'](json.loads(kit['PUBLIC_DATA'].read_text()),tok)
    model = hf.AutoModelForCausalLM.from_pretrained(kit['TARGET'],revision=rev,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
    def tensor(ids):
        return torch.tensor([ids],device='cuda')
    warm = [dict(request_id=str(t),arrival_ms=0,prompt_ids=[t]*n,output_tokens=3)
            for t,n in [(17,32),(21,160)]]
    path = Path(__file__).resolve().parent/'results'/'decode4.json'
    path.parent.mkdir(exist_ok=True)
    report = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=hf.__version__,
                  target_revision=rev,workloads={})
    with torch.inference_mode():
        for name,rows in fixtures.items():
            ref = {r['request_id']:oracle(model,tensor(r['prompt_ids']),r['output_tokens']) for r in rows}
            results = report['workloads'][name] = {}
            for cls in (Baseline,Decode4):
                replay(cls(model,tensor),warm)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                r = replay(cls(model,tensor),rows,name=='pressure')
                r['peak_allocated_mib'] = torch.cuda.max_memory_allocated()/2**20
                r['metrics'] = metrics(r,rows,ref)
                r['errors'] = {}
                for k,expected in ref.items():
                    for i,(a,b) in enumerate(zip(expected,r['token_ids'][k],strict=True),1):
                        if a!=b:
                            r['errors'][k] = dict(position=i,expected=a,actual=b)
                            break
                results[cls.__name__] = r
                print(name,cls.__name__,r['metrics'],r['counters'],r['errors'],flush=True)
                path.write_text(json.dumps(report,indent=2))
    print('Saved',path)

if __name__=='__main__':
    main()
