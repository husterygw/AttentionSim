"""Fixed-holdout numerical parity and CPU cost of fast versus event solving."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from statistics import median
import numpy as np
from attention_sim.hardware.loader import load
from attention_sim.problem import Problem,from_shape
from attention_sim.solvers.event_sim import predict
from harness.native import persist,sha

ROOT=Path(__file__).resolve().parents[2]


def audit():
    source=ROOT/"configs/suites/final.json"
    problems=[Problem.parse(from_shape(s)) for s in json.loads(source.read_text())["fixed_holdout"]]
    base=load();results={}
    for solver in ("event","fast"):
        runs=[]; predictions=[]
        for i in range(6):
            start=perf_counter_ns()
            predictions=[predict(p,base,solver=solver)["latency_us"] for p in problems]
            runs.append((perf_counter_ns()-start)/1000)
        results[solver]=(predictions,median(runs[1:]))
    event=np.array(results["event"][0]);fast=np.array(results["fast"][0])
    error=abs(fast/event-1)*100
    return dict(n=len(problems),p50=float(np.median(error)),p90=float(np.percentile(error,90)),
                max_abs_us=float(abs(fast-event).max()),suite=sha(source),
                per_suite_cpu_us={k:v[1] for k,v in results.items()},warm_runs=5)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    persist(p.parse_args().out,audit())
