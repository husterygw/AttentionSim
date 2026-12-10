"""Launch geometry for B200 FlashInfer TRT-LLM attention."""

from math import ceil


def launch(b, h, g, q, k, span, window, budget):
    group = h // g
    padded = span
    split = 1
    qt = 256 if q > 1 else max(8, 1 << (group - 1).bit_length())
    kt = 128 if q > 1 else 256
    if q == 1:
        padded = min(k, span + kt - 1) if window and span < k else span
        split = min(ceil(padded / (2 * kt)), max(1, budget // (b * g)))
    ctas = b * g * split if q == 1 else b * h * ceil(q / qt)
    return qt, kt, split, ctas, padded
