import pathlib, json, collections, hashlib, statistics
r=pathlib.Path('research/paper2_revision/runs/methods_v1')
def load(p): return json.loads(p.read_bytes())
def digest(d): return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def summarize(file):
  comp=load(r/'completion'/file)
  cases={}; counts=collections.defaultdict(collections.Counter); times=collections.defaultdict(list); results={}; seen=set(); missing_ref=set()
  def reference(c):
    ident=dict(case=c,freeze=comp['freeze'],seconds=600,solver='highs',threads=16,wall_cap=900)
    p=r/'references'/(digest(c)+'.json')
    if not p.is_file(): return None
    obj=load(p); assert obj['identity']==ident, (obj['identity'],ident)
    res=obj.get('result') or {}; v=res.get('validation') or {}
    if res.get('valid') and v.get('valid'): return v['cost'],bool(res.get('proven_optimal'))
  for p,h in comp['records'].items():
    raw=pathlib.Path(p).read_bytes(); d=json.loads(raw); assert hashlib.sha256(raw).hexdigest()==h and d['complete']; i=d['identity']; c=d['case']; k,m,b=i['key'],i['method'],i['budget']
    assert i['case_sha256']==c['scenario_sha256'] and i['freeze']==comp['freeze']
    run=(k,m,b,i['repetition']); assert run not in seen; seen.add(run)
    if k not in cases: cases[k]=reference(c)
    ref=cases[k]
    if ref is None: missing_ref.add(k)
    v=(d.get('result') or {}).get('validation') or {}
    ok=bool(d.get('success') and not d.get('forced') and d.get('returncode')==0 and d.get('all_processes_exited') and d['exit_s']<=b and v.get('valid'))
    assert ok==bool(d.get('success'))
    good_s=ok and v['ens_mwh']<=.001
    good_ec=ok and ref is not None and v['cost']-ref[0]<=(.05*abs(ref[0]) if abs(ref[0])>1 else 1)
    for g in ('all',c['condition'],*(('matched24',) if c['expected_horizon']==24 else ())):
      counts[g,m,b].update({'n':1,'valid':int(ok),'service':int(good_s),'cost5':int(good_ec),'joint5':int(good_s and good_ec)})
      if ok: times[g,m,b].append(d['exit_s'])
    if i['repetition']==0: results[k,m,b]=(ok,good_s,good_s and good_ec)
  conditions=sorted({k[0] for k in counts}); methods=sorted({k[1] for k in counts})
  budgets=sorted({k[2] for k in counts}); print('STUDY',file,len(cases),len(missing_ref),sum(x[1] for x in cases.values() if x is not None),conditions,methods,budgets)
  for g in conditions:
    for b in budgets:
      print(g,b,{m:list(counts[g,m,b].values())+[round(statistics.median(times[g,m,b]),3) if times[g,m,b] else None] for m in methods})
  print('ROUTING HINDSIGHT')
  for b in budgets:
    print(b,[(j,sum(any(results.get((k,m,b),(False,False,False))[j] for m in methods) for k in cases)) for j in [1,2]])
summarize('controlled_test_four_44136fa355.json')

summarize('controlled_test_multi_44136fa355.json')