"""Check real varlen outputs, split continuation, checkpoint, and FP64 recurrence."""

from pathlib import Path
import argparse

import torch
import torch.nn.functional as F
from benchmarks.vllm.chunk_resource import Case
from harness.native import persist


def check(f, h, lens):
    splits = [(q - 1) // 16 * 16 if q > 16 else q // 2 for q in lens]
    case = Case(f, lens, h, offsets=splits if f == "kda" and min(splits) >= 16 else None)
    case.run()
    torch.cuda.synchronize()
    diff = {}

    def compare(key, x, y):
        torch.testing.assert_close(x.double(), y.double(), rtol=0.045, atol=0.004)
        diff[key] = max(diff.get(key, 0.0), (x.double() - y.double()).abs().max().item())

    offset = 0
    for i, n in enumerate(lens):
        s = case.initial[i].double()
        predicted = []
        for t in range(offset, offset + n):
            q, k, v = [x[t].double() for x in (case.q, case.k, case.v)]
            if f == "kda":
                q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
                decay = (-5 * case.g[t].double().sigmoid()).exp()
                beta = case.beta[t].double().sigmoid()
            else:
                q, k = [x.repeat_interleave(h // 16, dim=0) for x in (q, k)]
                decay = case.g[t].double()[:, None]
                beta = case.beta[t].double()
            s = s * decay[:, None, :]
            r = (v - (s @ k[:, :, None]).squeeze(-1)) * beta[:, None]
            s += r[:, :, None] * k[:, None, :]
            predicted.append((s @ q[:, :, None]).squeeze(-1) * 128**-0.5)
            if case.kda and case.ck is not None and t == offset + splits[i] - 1:
                compare("checkpoint", case.ck[i], s)
        compare("state", case.final[i], s)
        compare("output", case.out[offset : offset + n], torch.stack(predicted))
        offset += n
    prev = case.initial
    for second in (False, True):
        spans = [(a, n) if second else (0, a) for a, n in zip(splits, lens)]
        part = Case(f, [e - s for s, e in spans], h)

        def select(x):
            return torch.cat([t[start:end] for t, (start, end) in zip(x.split(lens), spans)])

        for key in ("q", "k", "v", "g", "beta"):
            setattr(part, key, select(getattr(case, key)))
        part.initial = prev
        part.run()
        compare("split_output", part.out, select(case.out))
        if not second and case.kda and case.ck is not None:
            compare("split_checkpoint", part.final, case.ck)
        prev = part.final
    compare("split_final", prev, case.final)
    return dict(family=f, heads=h, lengths=lens, split=splits, max_abs=diff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["kda", "gdn"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(828)
    f = args.family
    rows = []
    for h in (12, 24, 48, 96) if f == "kda" else (16, 32, 48, 64):
        for lens in ([15, 16, 17], [63], [64], [65], [63, 64, 65], [127, 128, 129]):
            row = check(f, h, lens)
            print(row, flush=True)
            rows.append(row)
    persist(args.out, rows)
