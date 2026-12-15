"""Isolate the vLLM prefill remap with native selected IDs on the original probe grid."""

from pathlib import Path
import argparse

import torch
import vllm

from attention_sim.hardware.loader import digest
from benchmarks.vllm.dsa_prefill_core import Core, sample
from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, module
from harness.native import persist
from microbench.dsa_prefill_core import probes


def collect(out):
    rows = []
    with module.runtime() as cfg:
        runner = Runner(cfg)
        for b, n, route in probes():
            if route != "sparse_mqa":
                continue
            prompt = Case(runner, b, n, 14932 + b + n)
            with prompt.context("eager"):
                core = Core(prompt)
                samples = sample(core.stages()["mapping"])
            rows.append(dict(b=b, n=n, samples=samples))
            print(b, n, flush=True)
            del core, prompt
    doc = dict(device=torch.cuda.get_device_name(), vllm=vllm.__version__, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    collect(parser.parse_args().out)
