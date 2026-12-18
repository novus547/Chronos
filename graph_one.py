"""Diagnostic only. Single-request Qwen2 decode with graph sections between SDPA calls.
Run beside stress_padded4.py and check_baseline.py. No batching or margin decisions.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from check_baseline import Baseline, kit, metrics, oracle, replay
from stress_padded4 import traces

class GraphOne:
    def __init__(self, torch, model):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        self.sdpa = sdpa_attention_forward
        self.torch=torch
        body=model.model
        layers=list(body.layers)
        self.layers=layers
        assert not getattr(model.config,'use_sliding_window',False)
        self.tok=torch.tensor([[17]],device='cuda')
        self.pos=torch.tensor([[128]],device='cuda')
        self.buf=torch.empty((1,1,model.config.hidden_size),device='cuda',dtype=model.dtype)
        self.buf.zero_()
        self.blocks=[]

        def project(layer,h,cos,sin):
            a=layer.self_attn
            z=layer.input_layernorm(h)
            shape=(1,1,-1,a.head_dim)
            q=a.q_proj(z).view(shape).transpose(1,2)
            k=a.k_proj(z).view(shape).transpose(1,2)
            v=a.v_proj(z).view(shape).transpose(1,2)
            q,k=apply_rotary_pos_emb(q,k,cos,sin)
            return h,q,k,v

        def begin():
            h=body.embed_tokens(self.tok)
            cos,sin=body.rotary_emb(h,self.pos)
            return cos,sin,*project(layers[0],h,cos,sin)

        def capture(fn):
            # Called on the non-default stream, after eager kernel warmup.
            for _ in range(3):
                fn()
            graph=torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                out=fn()
            finally:
                graph.capture_end()
            graph.replay()
            self.blocks.append((graph,out))
            return out

        cos,sin,h,*_=capture(begin)
        for i,layer in enumerate(layers):
            def finish(layer=layer,i=i,residual=h):
                z=residual+layer.self_attn.o_proj(self.buf)
                z=z+layer.mlp(layer.post_attention_layernorm(z))
                if i+1==len(layers):
                    return model.lm_head(body.norm(z))[0,-1].argmax()
                return project(layers[i+1],z,cos,sin)
            out=capture(finish)
            if i+1<len(layers):
                h=out[0]

    def next_token(self,job):
        # These static buffers are overwritten before every use on the same stream.
        self.tok.fill_(job['last'])
        self.pos.fill_(job['length'])
        cache=job['cache']
        self.blocks[0][0].replay()
        for i,layer in enumerate(self.layers):
            _,q,k,v=self.blocks[i][1][-4:]
            # Nonempty dynamic cache concatenates into request-owned storage.
            key,value=cache.update(k,v,i)
            a=layer.self_attn
            y,_=self.sdpa(a,q,key,value,attention_mask=None,dropout=0.0,
                          scaling=a.scaling,is_causal=False)
            self.buf.copy_(y.reshape(1,1,-1))
            self.blocks[i+1][0].replay()
        return int(self.blocks[-1][1].item())

class SingleEngine(Baseline):
    def __init__(self,model,tensor,graph):
        super().__init__(model,tensor)
        self.graph=graph

    def advance(self,key,emit):
        j=self.active[key]
        if j['last'] is None:
            ids=j['prompt'][j['pos']:j['pos']+128]
            out=self.model(input_ids=self.tensor(ids),past_key_values=j['cache'],
                           use_cache=True,return_dict=True)
            j['cache']=out.past_key_values
            self.stats['prefill']+=1
            j['pos']+=len(ids)
            j['length']=j['pos']
            if j['pos']<len(j['prompt']):
                return
            token=int(out.logits[0,-1].argmax().item())
        else:
            token=self.graph.next_token(j)
            self.stats['decode']+=1
            j['length']+=1
        emit(key,token)
        j['last']=token
        j['left']-=1
        if not j['left']:
            del self.active[key]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--seed',type=int,default=547)
    args=parser.parse_args()
    import torch
    import transformers as hf
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('T4')
    assert torch.__version__=='2.12.0+cu126' and hf.__version__=='5.15.1'
    rev=kit['TARGET_REVISION']
    tok=hf.AutoTokenizer.from_pretrained(kit['TARGET'],revision=rev)
    public=kit['prepare'](json.loads(kit['PUBLIC_DATA'].read_text()),tok)
    model=hf.AutoModelForCausalLM.from_pretrained(kit['TARGET'],revision=rev,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
    def tensor(ids): return torch.tensor([ids],device='cuda')
    warm=[dict(request_id=str(t),arrival_ms=0,prompt_ids=[t]*n,output_tokens=3)
          for t,n in [(17,32),(21,160)]]
    cases=list(traces(tok,args.seed,0))
    if args.smoke:
        cases=[row for row in cases if row[0]=='regression']
    else:
        cases.extend((k,k=='pressure',v) for k,v in public.items())
    report=dict(seed=args.seed,revision=rev,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                transformers=hf.__version__,cases={})
    path=Path(__file__).resolve().parent/'results'/('graph_smoke.json' if args.smoke else f'graph_{args.seed}.json')
    path.parent.mkdir(exist_ok=True)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(),torch.cuda.stream(stream):
        replay(Baseline(model,tensor),warm)
        torch.cuda.synchronize()
        start=perf_counter()
        graph=GraphOne(torch,model)
        torch.cuda.synchronize()
        report['capture_ms']=(perf_counter()-start)*1000
        print('Graph setup ms',report['capture_ms'],flush=True)
        for name,pressure,rows in cases:
            ref={r['request_id']:oracle(model,tensor(r['prompt_ids']),r['output_tokens']) for r in rows}
            variants={'graph':lambda:SingleEngine(model,tensor,graph)}
            if name in public or args.smoke:
                variants={'baseline':lambda:Baseline(model,tensor),**variants}
            report['cases'][name]={}
            for label,build in variants.items():
                replay(build(),warm)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                run=replay(build(),rows,pressure)
                run['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
                run['metrics']=metrics(run,rows,ref)
                run['errors']={}
                for k,expected in ref.items():
                    for pos,(a,b) in enumerate(zip(expected,run['token_ids'][k],strict=True),1):
                        if a!=b:
                            run['errors'][k]=dict(position=pos,expected=a,actual=b)
                            break
                report['cases'][name][label]=run
                path.write_text(json.dumps(report,indent=2))
                print(name,label,run['metrics'],run['errors'],flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    print('Saved',path)
if __name__=='__main__':
    main()
