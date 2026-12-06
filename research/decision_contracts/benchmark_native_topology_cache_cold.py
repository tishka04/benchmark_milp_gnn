"""Fresh-process latency and peak working set for the exact topology cache."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def peak_windows():
    import ctypes
    from ctypes import wintypes

    class Counter(ctypes.Structure):
        _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD)]+[
            (n,ctypes.c_size_t) for n in ("PeakWorkingSetSize","WorkingSetSize",
              "QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage","QuotaPeakNonPagedPoolUsage",
              "QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage")]

    record=Counter()
    record.cb=ctypes.sizeof(record)
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    stats=ctypes.WinDLL("psapi",use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    stats.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counter),wintypes.DWORD]
    stats.GetProcessMemoryInfo.restype=wintypes.BOOL
    assert stats.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(record),record.cb)
    return int(record.PeakWorkingSetSize)


def invoke_case(opt,row):
    import hashlib
    import numpy as np
    import torch

    from . import benchmark_native_anticipation_diverse as d
    from .benchmark_native_topology_cache import execute

    t=perf_counter()
    torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    load_s=perf_counter()-t
    t=perf_counter()
    _,_,q,memo=execute(net,recipes,rank,ck,row,opt.arm=="cache")
    plan_s=perf_counter()-t
    h=hashlib.sha256()
    for x in q:
        a=np.asarray(x)
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes(order="C"))
    print(json.dumps(dict(plan_sha=h.hexdigest(),load_weights_s=load_s,first_plan_s=plan_s,
                          peak_mib=peak_windows()/1024**2,paths_reused=memo.hits)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",required=True,type=Path)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--arm",choices=("normal","cache"))
    p.add_argument("--index",type=int,default=0)
    opt=p.parse_args()
    rows=json.loads(opt.cohort.read_bytes())["test"]
    if opt.arm:
        invoke_case(opt,rows[opt.index])
        return
    assert opt.out is not None
    opt.out.mkdir(exist_ok=True,parents=True)
    res=[]
    for j in (0,len(rows)//2):
        r=rows[j]
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            res.append(json.loads(dst.read_bytes()))
            continue
        item=dict(scenario_id=r["scenario_id"],zones=r["zones"])
        for arm in (("normal","cache") if not res else ("cache","normal")):
            t=perf_counter()
            child=subprocess.run([sys.executable,"-m",__spec__.name,"--cohort",str(opt.cohort),
                                  "--checkpoint",str(opt.checkpoint),"--arm",arm,"--index",str(j)],
                                 capture_output=True,text=True,check=True)
            sec=perf_counter()-t
            item[arm]=dict(json.loads(child.stdout.splitlines()[-1]),fresh_process_s=sec)
        assert item["normal"]["plan_sha"]==item["cache"]["plan_sha"]
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(item));tmp.replace(dst)
        res.append(item)
        print(j,item["normal"]["fresh_process_s"],item["cache"]["fresh_process_s"],flush=True)
    (opt.out/"summary.json").write_text(json.dumps(res,indent=2))
    print(json.dumps(res),flush=True)


if __name__=="__main__":
    main()

