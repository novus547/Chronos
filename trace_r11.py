"""Offline seed-547 diagnostic only. Run beside probe_projections.py.
Compare the first three r11 decisions on the saved mixed_1 arrival schedule.
"""
from pathlib import Path
from contextlib import ExitStack
import json
from probe_projections import steps_for, projections, GROUPS, isolate, kit, traces, load_engine

def main():
    import torch
    import transformers as hf
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('T4')
    assert torch.__version__=='2.12.0+cu126' and hf.__version__=='5.15.1'
    engine,src=load_engine()
    rev=kit['TARGET_REVISION']
    tok=hf.AutoTokenizer.from_pretrained(kit['TARGET'],revision=rev)
    rows=next(rows for name,_,rows in traces(tok,547,0) if name=='mixed_1')
    steps=steps_for('mixed_1',rows)
    target='r11'
    prompt=next(r['prompt_ids'] for r in rows if r['request_id']==target)
    assert len(prompt)==101
    model=hf.AutoModelForCausalLM.from_pretrained(kit['TARGET'],revision=rev,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
    assert not getattr(model.config,'use_sliding_window',False)
    def tensor(ids):
        return torch.tensor([ids],device='cuda')
    state={'pads':None}
    active=None
    ref=[]
    report=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=hf.__version__,
                source=src.name,revision=rev,request=target,prompt_length=len(prompt),modes={})
    path=Path(__file__).resolve().parent/'results'/'trace_r11.json'
    path.parent.mkdir(exist_ok=True)
    def start(row,group,pad):
        nonlocal active
        active=dict(row=row,group=group,pad=pad,values={})
    def hook(name):
        def save(module,args,out):
            if active is None: return
            r=active['row']
            for i,y in enumerate(out if isinstance(out,tuple) else (out,)):
                if not torch.is_tensor(y) or y.ndim<2: continue
                idx=r if y.shape[0]>1 else 0
                active['values'][name+'.'+str(i)]=y[idx].detach().clone()
        return save
    def model_output(module,args,output):
        if active is None: return
        r=active['row']
        active['logits']=output.logits[r,-1].detach().clone()
        for n,layer in enumerate(output.past_key_values.layers):
            for key in ('keys','values'):
                active['values'][f'cache.{n}.{key}']=getattr(layer,key)[r,:,active['pad']:,:].detach().clone()
    def summary(x):
        y=x['logits'].float()
        vals=y.topk(2).values.tolist()
        return dict(token=int(y.argmax().item()),margin=vals[0]-vals[1],
                    logit82=y[82].item(),logit220=y[220].item(),group=x['group'],left_pad=x['pad'])
    def compare(x,y):
        result=summary(y)
        result['max_logit_delta']=(x['logits'].float()-y['logits'].float()).abs().max().item()
        a,b=x['values'],y['values']
        result['missing']=sorted(set(a)^set(b))
        result['shapes']={k:[list(v.shape),list(b[k].shape)] for k,v in a.items() if k in b and v.shape!=b[k].shape}
        keys=[k for k,v in a.items() if k in b and v.shape==b[k].shape]
        ds=torch.stack([(a[k].float()-b[k].float()).abs().max() for k in keys]).tolist()
        diffs=[(k,d) for k,d in zip(keys,ds) if d!=0]
        for label,cache in [('module',False),('kv',True)]:
            changes=[(k,d) for k,d in diffs if k.startswith('cache.')==cache]
            result[label+'_changed']=len(changes)
            result[label+'_first']=changes[:5]
        return result

    class Probe(engine):
        def advance(self,key,emit):
            nonlocal active
            if key==target: start(0,[key],0)
            try: super().advance(key,emit)
            finally: active=None
        def decode(self,group,emit):
            nonlocal active
            keys,_,pads,_=group
            if target in keys:
                i=keys.index(target)
                start(i,list(keys),pads[i])
            try: super().decode(group,emit)
            finally: active=None
        def forward4(self,ids,cache,pads,size):
            state.update(pads=pads,total=size+1)
            try: return super().forward4(ids,cache,pads,size)
            finally: state['pads']=None

    with torch.inference_mode(), ExitStack() as scope:
        for name,mod in model.named_modules():
            if not name.startswith('model.'):continue
            handle=mod.register_forward_hook(hook(name))
            scope.callback(handle.remove)
        scope.callback(model.register_forward_hook(model_output).remove)
        x=tensor(prompt)
        kv=None
        for i in range(3):
            start(0,[target],0)
            out=model(input_ids=x,past_key_values=kv,use_cache=True,return_dict=True)
            ref.append(active)
            active=None
            kv=out.past_key_values
            x=out.logits[:,-1,:].argmax(dim=-1,keepdim=True)
        report['reference']=[summary(v) for v in ref]
        print('Reference',report['reference'],flush=True)
        for mode in ['stock','combined']:
            state.update(pads=None,attention_calls=0,head_calls=0,calls={g:0 for g in GROUPS})
            probe=Probe(model,tensor)
            records=report['modes'][mode]=[]
            def emit(k,t):
                if k!=target: return
                r=compare(ref[len(records)],active)
                assert r['token']==t
                records.append(r)
                print(mode,len(records),t,'first changes',r['module_first'][:1],r['kv_first'][:1],flush=True)
            with isolate(torch,model,'attention+head' if mode=='combined' else 'stock',state), projections(
                    torch,model,tuple(GROUPS) if mode=='combined' else (),state):
                for step in steps:
                    probe.step(list(step),emit)
                    if len(records)==3:break
            assert len(records)==3
            path.write_text(json.dumps(report,indent=2))
    print('Saved',path)
if __name__=='__main__':
    main()
