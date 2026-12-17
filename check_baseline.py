"""Run from the participant kit root. Diagnostic only, not official timings."""
import argparse
import json
import math
import runpy
import time
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
kit = runpy.run_path(str(ROOT / 'benchmark/prepare_inputs.py'))


def oracle(model, prompt, count):
    """Single request, full logits, no scheduler and no reuse across requests."""
    cache = None
    for chunk in prompt.split(128, dim=1):
        out = model(input_ids=chunk, past_key_values=cache, use_cache=True, return_dict=True)
        cache = out.past_key_values
    result = []
    for i in range(count):
        token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        result.append(token.item())
        if i + 1 < count:
            out = model(input_ids=token, past_key_values=cache, use_cache=True, return_dict=True)
            cache = out.past_key_values
    return result


class Baseline:
    def __init__(self, model, tensor):
        self.model = model
        self.tensor = tensor
        self.waiting = deque()
        self.active = {}
        self.stats = Counter()

    def advance(self, key, emit):
        job = self.active[key]
        is_prompt = job['last'] is None
        if is_prompt:
            ids = job['prompt'][job['pos']:job['pos'] + 128]
            job['pos'] += len(ids)
        else:
            ids = [job['last']]
        self.stats['prefill' if is_prompt else 'decode'] += 1
        out = self.model(input_ids=self.tensor(ids), past_key_values=job['cache'],
                         use_cache=True, return_dict=True, logits_to_keep=1)
        job['cache'] = out.past_key_values
        if job['pos'] == len(job['prompt']):
            token = int(out.logits[0, -1].argmax().item())
            emit(key, token)
            job['last'] = token
            job['left'] -= 1
            if job['left'] == 0:
                del self.active[key]

    def step(self, arrivals, emit):
        self.waiting.extend(arrivals)
        while self.waiting and len(self.active) < 8:
            r = self.waiting.popleft()
            self.active[r['request_id']] = dict(prompt=r['prompt_ids'], pos=0,
                cache=None, last=None, left=r['output_tokens'])
        for key in list(self.active):
            if self.active[key]['last'] is not None:
                self.advance(key, emit)
        first = next((k for k,v in self.active.items() if v['last'] is None), None)
        if first is not None:
            self.advance(first, emit)


def replay(engine, rows, pressure=False):
    steady = {r['request_id'] for r in rows if r.get('steady')}
    budgets = {r['request_id']:r['output_tokens'] for r in rows}
    pending, delayed = [], []
    for i, r in enumerate(rows):
        (delayed if pressure and r['request_id'] not in steady else pending).append(
            (r['arrival_ms'], i, r))
    pending.sort()
    scheduled = {}
    tokens = {k:[] for k in budgets}
    times = {k:[] for k in budgets}
    finished = 0
    start = time.perf_counter_ns()
    def now():
        return (time.perf_counter_ns()-start)/1e6

    def emit(k, token):
        nonlocal finished
        t = now()
        counts[k] += 1
        assert k in scheduled and type(token) is int and counts[k] <= 8
        assert len(tokens[k]) < budgets[k]
        tokens[k].append(token)
        times[k].append(t)
        if len(tokens[k]) == budgets[k]:
            finished += 1
        if delayed and k in steady and len(tokens[k]) == 4:
            pending.extend((t+offset,i,r) for offset,i,r in delayed)
            pending.sort()
            delayed.clear()

    while finished < len(rows):
        t = now()
        if t > 90000:
            raise TimeoutError('90 s')
        if len(scheduled)==finished and pending and pending[0][0]>t:
            time.sleep((pending[0][0]-t)/1000)
            continue
        arrivals = []
        while pending and pending[0][0] <= t:
            release, _, r = pending.pop(0)
            scheduled[r['request_id']] = release
            arrivals.append(dict(request_id=r['request_id'], arrival_ms=release,
                                 prompt_ids=r['prompt_ids'], output_tokens=r['output_tokens']))
        counts = Counter()
        engine.step(arrivals, emit)
    if now()>90000:
        raise TimeoutError('90 s')
    return dict(token_ids=tokens, scheduled_arrival_ms=scheduled, commit_ms=times,
                counters=dict(getattr(engine,'stats',{})))

def p95(xs):
    xs = sorted(xs)
    return xs[math.ceil(.95*len(xs))-1]

def metrics(run, rows, ref):
    a, c = run['scheduled_arrival_ms'], run['commit_ms']
    gaps = [max(y-x for x,y in zip(ts,ts[1:])) for r in rows if r.get('steady')
            for ts in [c[r['request_id']]]]
    return dict(exact=sum(run['token_ids'][k]==v for k,v in ref.items())/len(ref),
                ttft=p95(c[k][0]-a[k] for k in c),
                gap=p95(gaps) if gaps else 0,
                makespan=max(ts[-1] for ts in c.values())-min(a.values()),
                mib=run['peak_allocated_mib'])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true', help='Test both full public fixtures')
    full = parser.parse_args().full
    import torch
    import transformers as hf
    assert torch.cuda.device_count() == 1, 'Expose one T4 using CUDA_VISIBLE_DEVICES=0'
    gpu = torch.cuda.get_device_name(0)
    print(gpu, torch.__version__, hf.__version__, flush=True)
    assert gpu.endswith('T4') and torch.__version__ == '2.12.0+cu126' and hf.__version__ == '5.15.1'
    revision = kit['TARGET_REVISION']
    tokenizer = hf.AutoTokenizer.from_pretrained(kit['TARGET'], revision=revision)
    fixtures = kit['prepare'](json.loads(kit['PUBLIC_DATA'].read_text()), tokenizer)
    model = hf.AutoModelForCausalLM.from_pretrained(kit['TARGET'], revision=revision,
        dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
    def tensor(ids):
        return torch.tensor([ids], dtype=torch.long, device='cuda')
    warm = [dict(request_id=str(t), arrival_ms=0, prompt_ids=[t]*n, output_tokens=3)
            for t,n in [(17,32),(21,160)]]
    path = ROOT / 'results' / ('check_full.json' if full else 'check_mini.json')
    path.parent.mkdir(exist_ok=True)
    report = dict(gpu=gpu, torch=torch.__version__, transformers=hf.__version__,
                  target_revision=revision, workloads={})
    failed = False
    with torch.inference_mode():
        for name, rows in fixtures.items():
            if not full:
                rows = rows[:6] if name == 'pressure' else [r for r in rows if len(r['prompt_ids']) == 128]
            print(name, 'computing isolated reference for', len(rows), 'requests', flush=True)
            ref = {r['request_id']:oracle(model,tensor(r['prompt_ids']),r['output_tokens']) for r in rows}
            replay(Baseline(model,tensor),warm)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            run = replay(Baseline(model,tensor),rows,name=='pressure')
            run['peak_allocated_mib'] = torch.cuda.max_memory_allocated()/2**20
            run['metrics'] = metrics(run,rows,ref)
            run['reference_ids'] = ref
            report['workloads'][name] = run
            for key, expected in ref.items():
                actual = run['token_ids'][key]
                if expected != actual:
                    failed = True
                    i = next(i for i,t in enumerate(expected) if actual[i]!=t)
                    print('Mismatch',key,'zero-based position',i,'expected',expected[i],'got',actual[i])
            print(name,run['metrics'],run['counters'],flush=True)
            path.write_text(json.dumps(report,indent=2))
    print('Saved',path)
    if failed:
        raise SystemExit('FAIL: resolve differing tokens before optimizing.')
    print('PASS: all baseline tokens matched isolated reference.')


if __name__=='__main__':
    main()
