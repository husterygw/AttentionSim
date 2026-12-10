"""FLASHINFER_MLA dense BF16 q=1, P64, SM100: fmhaKernels.cuh selection loop."""

from math import ceil, prod


def launch(b, h, k, budget):
    candidate_ctas = b * ceil(h / 16)
    candidate_splits = min(ceil(k / 256), max(1, budget // candidate_ctas))
    swaps = h <= 32 or (candidate_ctas <= budget and ceil(k / candidate_splits) <= 1024)
    qt = (8 if h <= 8 else 16) if swaps else 64
    step = 256 if swaps else 128
    peers = 2 if h == 128 and not swaps else 1
    width = 256 if peers == 2 else 512
    multi = True
    for _ in range(4):
        groups_y = 1 if peers == 2 else ceil(h / qt) * (512 // width)
        independent = b * peers * groups_y
        splits = (
            min(ceil(k / (2 * step)), max(1, budget // independent)) if multi else 1
        )
        if multi and splits == 1:
            multi = False
            continue
        factor = 1 if b == 1 else 2
        if peers == 1 and width == 512 and independent * splits * factor <= budget:
            width = 128 if independent * splits * 2 * factor <= budget else 256
            continue
        mode = ("inline" if swaps else "separate") if multi else "persistent"
        grid = [peers * splits, groups_y, b]
        reduction_grid = None
        if mode == "separate":
            output_width = width * peers
            reduction_y = ceil(h / qt) * (512 // output_width)
            slices = qt * output_width * 2 // (512 * 16)
            reduction_grid = [
                min(slices, 2 * budget // (b * reduction_y)),
                reduction_y,
                b,
            ]
        return dict(
            reduction_grid=reduction_grid,
            status="source_derived",
            head_tile=qt,
            token_tile=step,
            page_size=64,
            v_per_cta=width,
            cta_group=peers,
            merge=mode,
            grid=grid,
            splits=splits,
            workers=prod(grid),
            max_serial_tiles=ceil(ceil(k / step) / splits),
        )
    raise ValueError("MLA launch selection did not converge")
