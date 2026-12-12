"""Compare two real graph steps on worker-strided pages with null vs private padding."""

import argparse
from pathlib import Path

from harness.native import persist
from microbench.recurrent_native import fixture


def verify(family, b, padded, layout):
    import torch

    h = 96 if family == "kda" else 32
    case, core = fixture(family, padded, h)
    conv = case.conv if family == "kda" else case.history
    page = layout[1]["stride"][0]
    buf = torch.empty((padded + 1, page), device="cuda", dtype=torch.float32)
    size = h * 128 * 128
    state = buf[:, -size:].view(padded + 1, h, 128, 128)
    history = buf[:, :-size].view(torch.bfloat16).view(padded + 1, 3, -1).transpose(1, 2)
    state.copy_(case.state)
    history.copy_(conv)
    if (
        list(state.stride()) != layout[1]["stride"]
        or list(history.transpose(1, 2).stride()) != layout[0]["stride"]
    ):
        raise ValueError("unexpected worker pitch")
    case.state = state
    if family == "kda":
        case.conv = history
    else:
        case.history = history
    original = buf.clone()
    core()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        core()
    expected = []
    for pad in (False, True):
        buf.copy_(original)
        if pad:
            case.ids[b:] = 0
        for step in range(2):
            graph.replay()
            out = (case.out[0] if family == "kda" else case.out[:, 0])[:b]
            active = (out, state[1 : b + 1], history[1 : b + 1])
            if not pad:
                expected.append([x.clone() for x in active])
            else:
                for got, ref in zip(active, expected[step], strict=True):
                    torch.testing.assert_close(got, ref, atol=0, rtol=0)
                torch.testing.assert_close(buf[b + 1 :], original[b + 1 :], atol=0, rtol=0)
    return dict(
        family=family,
        b=b,
        graph_batch=padded,
        active_match_steps=2,
        scratch_changed=not torch.equal(original[0], buf[0]),
        unselected_unchanged=True,
    )


if __name__ == "__main__":
    import torch
    import vllm
    from harness.validation.recurrent import read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires B200 and vLLM 0.32.0")
    with torch.inference_mode():
        rows = [
            verify(f, b, m, read(f + "_worker")["layout"])
            for f in ("kda", "gdn")
            for b, m in ((3, 4), (5, 8), (17, 24))
        ]
    persist(args.out, rows)
