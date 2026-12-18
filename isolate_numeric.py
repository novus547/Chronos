"""Offline diagnostic only. Run beside stress_padded4.py. No private fixtures needed."""
from pathlib import Path
import json
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from stress_padded4 import kit, load_engine, traces, oracle, replay

class Recorder:
    def __init__(self, engine):
        self.engine = engine
        self.steps = []
    def step(self, arrivals, emit):
        self.steps.append(list(arrivals))
        self.engine.step(arrivals, emit)

def fixed(engine, steps, refs):
    tokens = {key:[] for key in refs}
    def emit(key,t):
        tokens[key].append(t)
    for batch in steps:
        engine.step(list(batch), emit)
    assert all(len(tokens[k])==len(refs[k]) for k in refs)
    return tokens

def errors(refs,tokens):
    result = {}
    for key,row in refs.items():
        for i,(expected,actual) in enumerate(zip(row,tokens[key],strict=True),1):
            if expected!=actual:
                result[key]=dict(position=i,expected=expected,actual=actual)
                break
    return result

@contextmanager
def isolate(torch, model, mode, state):
    # Restore all changes on leaving this context. Only run in a single worker.
    F = torch.nn.functional
    original = F.scaled_dot_product_attention
    def attention(query,key,value,attn_mask=None,dropout_p=0.,is_causal=False,**kw):
        if state['pads'] is None:
            return original(query,key,value,attn_mask,dropout_p,is_causal,**kw)
        assert query.shape[0]==4 and query.shape[-2]==1 and dropout_p==0
        assert key.shape[-2]==state['total'], (key.shape,state['total'])
        state['attention_calls']+=1
        # Qwen2 full (non-sliding) one-token decode. All non-pad keys
        # are past/current. Removing padding makes a mask unnecessary.
        return torch.cat([original(query[i:i+1].contiguous(),
                                   key[i:i+1,:,pad:,:].contiguous(),
                                   value[i:i+1,:,pad:,:].contiguous(),
                                   attn_mask=None,dropout_p=0.,is_causal=False,**kw)
                          for i,pad in enumerate(state['pads'])],dim=0)
    def per_row(fn):
        def apply(x,*args,**kw):
            if state['pads'] is None:
                return fn(x,*args,**kw)
            assert x.shape[0]==4
            state['head_calls']+=1
            return torch.cat([fn(row,*args,**kw) for row in x.split(1,dim=0)],dim=0)
        return apply
    with ExitStack() as stack:
        if 'attention' in mode:
            stack.enter_context(patch.object(F,'scaled_dot_product_attention',attention))
        if 'head' in mode:
            head=model.get_output_embeddings()
            stack.enter_context(patch.object(head,'forward',per_row(head.forward)))
        yield

def main():
    import torch
    import transformers as hf
    engine,src=load_engine()
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('T4')
    assert torch.__version__=='2.12.0+cu126' and hf.__version__=='5.15.1'
    rev=kit['TARGET_REVISION']
    tok=hf.AutoTokenizer.from_pretrained(kit['TARGET'],revision=rev)
    model=hf.AutoModelForCausalLM.from_pretrained(kit['TARGET'],revision=rev,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
    assert not getattr(model.config,'use_sliding_window',False)
    def tensor(ids):
        return torch.tensor([ids],device='cuda')
    state={}
    class Probe(engine):
        def forward4(self,ids,cache,pads,size):
            state['pads'],state['total']=pads,size+1
            try:
                return super().forward4(ids,cache,pads,size)
            finally:
                state['pads']=None
    path=Path(__file__).resolve().parent/'results'/'isolate_numeric.json'
    path.parent.mkdir(exist_ok=True)
    report=dict(seed=547,source=src.name,target_revision=rev,torch=torch.__version__,
                transformers=hf.__version__,gpu=torch.cuda.get_device_name(),cases={})
    with torch.inference_mode():
        for name,pressure,rows in traces(tok,547,0):
            if name not in ('regression','shared','mixed_1'):
                continue
            print(name,'computing references and recording new schedule',flush=True)
            refs={r['request_id']:oracle(model,tensor(r['prompt_ids']),r['output_tokens']) for r in rows}
            rec=Recorder(engine(model,tensor))
            first=replay(rec,rows,pressure)['token_ids']
            case=report['cases'][name]=dict(recorded_errors=errors(refs,first),
                arrivals=[[r['request_id'] for r in step] for step in rec.steps],modes={})
            print('recorded',case['recorded_errors'],flush=True)
            for mode in ['stock','head','attention','attention+head']:
                state.update(pads=None,attention_calls=0,head_calls=0)
                with isolate(torch,model,mode,state):
                    tokens=fixed(Probe(model,tensor),rec.steps,refs)
                for component in ('head','attention'):
                    if component in mode and not state[component+'_calls']:
                        raise RuntimeError(component+' hook never ran. Cannot interpret this experiment.')
                result=dict(errors=errors(refs,tokens),same_as_recording=tokens==first,
                    attention_calls=state['attention_calls'],head_calls=state['head_calls'])
                case['modes'][mode]=result
                print(name,mode,result,flush=True)
                path.write_text(json.dumps(report,indent=2))
    print('Saved',path)

if __name__=='__main__':
    main()
