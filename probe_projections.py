"""Offline diagnostic. Reproduce the seed-547 cases, never import into a submission."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from pathlib import Path
import json
from isolate_numeric import fixed, errors, isolate
from stress_padded4 import load_engine, traces, kit, oracle

# Step indices copied from the prior diagnostic, not wall-clock timestamps.
SCHEDULE = {'regression': (31, [(0, ['r0', 'r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7'])]), 'shared': (78, [(0, ['r0', 'r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7', 'r8', 'r9', 'r10', 'r11', 'r12', 'r13', 'r14', 'r15', 'r16', 'r17', 'r18', 'r19', 'r20', 'r21', 'r22', 'r23'])]), 'mixed_1': (114, [(0, ['r0']), (4, ['r18']), (14, ['r23']), (24, ['r6']), (25, ['r2']), (27, ['r14']), (30, ['r15']), (31, ['r10']), (35, ['r9']), (38, ['r19']), (40, ['r17']), (43, ['r1']), (44, ['r11', 'r21']), (47, ['r7']), (51, ['r8']), (54, ['r13']), (55, ['r12', 'r16']), (58, ['r5']), (61, ['r22']), (65, ['r20']), (66, ['r4']), (70, ['r3'])])}
GROUPS = {'qkv':('q_proj','k_proj','v_proj'), 'out':('o_proj',),
          'mlp':('gate_proj','up_proj','down_proj')}
MODES = {'stock':(), 'qkv':('qkv',), 'out':('out',), 'mlp':('mlp',),
         'projections':tuple(GROUPS), 'combined':tuple(GROUPS)}

def steps_for(name, rows):
    n, arrivals = SCHEDULE[name]
    by_id = {r['request_id']:{k:v for k,v in r.items() if k!='steady'} for r in rows}
    steps = [[] for _ in range(n)]
    for i,keys in arrivals:
        steps[i]=[by_id[k] for k in keys]
    assert sorted(r['request_id'] for step in steps for r in step)==sorted(by_id)
    return steps

@contextmanager
def projections(torch, model, groups, state):
    selected={leaf:g for g in groups for leaf in GROUPS[g]}
    seen={leaf:0 for leaf in selected}
    def wrap(fn,g):
        def apply(x,*args,**kwargs):
            if state['pads'] is None:
                return fn(x,*args,**kwargs)
            assert x.shape[0]==4, x.shape
            state['calls'][g]+=1
            return torch.cat([fn(row,*args,**kwargs) for row in x.split(1,dim=0)],dim=0)
        return apply
    with ExitStack() as stack:
        for name,module in model.named_modules():
            leaf=name.split('.')[-1]
            if leaf in selected:
                seen[leaf]+=1
                stack.enter_context(patch.object(module,'forward',wrap(module.forward,selected[leaf])))
        assert all(v==model.config.num_hidden_layers for v in seen.values()),seen
        yield

def main():
    import torch
    import transformers as hf
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('T4')
    assert torch.__version__=='2.12.0+cu126' and hf.__version__=='5.15.1'
    engine,src=load_engine()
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

    path=Path(__file__).resolve().parent/'results'/'projection_probe.json'
    path.parent.mkdir(exist_ok=True)
    report=dict(seed=547,source=src.name,target_revision=rev,torch=torch.__version__,
        transformers=hf.__version__,gpu=torch.cuda.get_device_name(),cases={})
    with torch.inference_mode():
        for name,pressure,rows in traces(tok,547,0):
            if name not in SCHEDULE:
                continue
            assert not pressure
            steps=steps_for(name,rows)
            print(name,'building isolated references',flush=True)
            refs={r['request_id']:oracle(model,tensor(r['prompt_ids']),r['output_tokens']) for r in rows}
            case=report['cases'][name]={}
            for mode,groups in MODES.items():
                state.update(pads=None,attention_calls=0,head_calls=0,calls={g:0 for g in groups})
                extra='attention+head' if mode=='combined' else 'stock'
                with isolate(torch,model,extra,state),projections(torch,model,groups,state):
                    tokens=fixed(Probe(model,tensor),steps,refs)
                assert all(state['calls'].values()),state
                if mode=='combined':
                    assert state['attention_calls'] and state['head_calls']
                case[mode]=dict(errors=errors(refs,tokens),calls=state['calls'],
                    attention_calls=state['attention_calls'],head_calls=state['head_calls'])
                print(name,mode,case[mode]['errors'],flush=True)
                path.write_text(json.dumps(report,indent=2))
    print('Saved',path)
if __name__=='__main__':
    main()
