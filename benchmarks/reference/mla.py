"""FP64 mathematical references for a single request with post-RoPE inputs."""

import numpy as np


def absorb(q_content, q_rope, w_key):
    return np.concatenate((np.einsum("hd,hdr->hr", q_content, w_key), q_rope), axis=1)


def expanded(q_content, q_rope, latent, rope, w_key, w_value):
    keys = np.einsum("tr,hdr->htd", latent, w_key)
    values = np.einsum("tr,hrv->htv", latent, w_value)
    scores = np.einsum("hd,htd->ht", q_content, keys) + q_rope @ rope.T
    scores /= np.sqrt(q_content.shape[1] + q_rope.shape[1])
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return np.einsum("ht,htv->hv", p, values)


def absorbed(query, latent, rope, scale, chunk):
    packed = np.concatenate((latent, rope), axis=1)
    peak = np.full((len(query), 1), -np.inf)
    mass = np.zeros_like(peak)
    acc = np.zeros((len(query), latent.shape[1]))
    for pos in range(0, len(latent), chunk):
        scores = (query @ packed[pos : pos + chunk].T) * scale
        nxt = np.maximum(peak, scores.max(axis=1, keepdims=True))
        prior = np.exp(peak - nxt)
        weights = np.exp(scores - nxt)
        mass = prior * mass + weights.sum(axis=1, keepdims=True)
        acc = prior * acc + weights @ latent[pos : pos + chunk]
        peak = nxt
    return acc / mass
