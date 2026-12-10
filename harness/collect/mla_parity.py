"""Check automatic vLLM backend selection and expanded/absorbed output parity."""

import argparse
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from vllm.config import (
    CacheConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.v1.attention.selector import get_attn_backend
from benchmarks.flashinfer.mla import operator
from benchmarks.reference.mla import absorb, absorbed, expanded
from harness.native import persist


def make_config(folder, max_model_len=8192, quant_config=None):
    config = dict(
        model_type="deepseek_v3",
        architectures=["DeepseekV3ForCausalLM"],
        num_attention_heads=128,
        num_hidden_layers=1,
        hidden_size=7168,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        max_position_embeddings=131072,
    )
    (folder / "config.json").write_text(json.dumps(config))
    model = ModelConfig(
        model=str(folder),
        tokenizer=str(folder),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=max_model_len,
    )
    return VllmConfig(
        model_config=model,
        quant_config=quant_config,
        cache_config=CacheConfig(block_size=64, cache_dtype="auto"),
        scheduler_config=SchedulerConfig(
            max_model_len=max_model_len,
            max_num_batched_tokens=8192,
            max_num_seqs=8,
            is_encoder_decoder=False,
        ),
    )


def selection(folder):
    with set_current_vllm_config(make_config(folder)):
        return {
            str(h): get_attn_backend(
                576, torch.bfloat16, "auto", use_mla=True, num_heads=h
            ).get_name()
            for h in (1, 2, 4, 8, 16, 32, 64, 128)
        }


def check(k):
    rng = np.random.default_rng(430 + k)
    b, h = 2, 8
    w_key = rng.normal(size=(h, 128, 512)) / 512**0.5
    w_value = rng.normal(size=(h, 512, 128)) / 512**0.5

    def rand(shape):
        return torch.from_numpy(rng.normal(size=shape)).bfloat16()

    def arr(t):
        return t.double().numpy()

    q_c, q_r = rand((b, h, 128)), rand((b, h, 64))
    pages = ceil(k / 64)
    cache = rand((b * pages, 64, 576))
    table = rng.permutation(b * pages).reshape(b, pages).astype(np.int32)
    packed = np.stack([absorb(arr(q_c[i]), arr(q_r[i]), w_key) for i in range(b)])
    q = torch.from_numpy(packed).bfloat16()
    run, check_latent, _ = operator(
        b, h, k, prepared=(q.cuda(), cache.cuda(), torch.from_numpy(table).cuda())
    )
    out = run()
    check_latent(out)
    worst = 0.0
    for i in range(b):
        logical = arr(cache[table[i]].reshape(-1, 576)[:k])
        c, kr = logical[:, :512], logical[:, 512:]
        ref = expanded(arr(q_c[i]), arr(q_r[i]), c, kr, w_key, w_value)
        z = absorbed(packed[i], c, kr, 192**-0.5, 64)
        np.testing.assert_allclose(np.einsum("hr,hrv->hv", z, w_value), ref, atol=1e-11)
        actual = np.einsum("hr,hrv->hv", out[i].double().cpu().numpy(), w_value)
        np.testing.assert_allclose(actual, ref, atol=0.012, rtol=0.03)
        worst = max(worst, float(np.abs(actual - ref).max()))
    return dict(shape=[b, h, k], max_projected_abs_error=worst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with TemporaryDirectory() as tmp:
        routes = selection(Path(tmp))
    if set(routes.values()) != {"FLASHINFER_MLA"}:
        raise ValueError(f"unexpected default B200 backend: {routes}")
    rows = [check(k) for k in (63, 64, 65, 513, 4097)]
    persist(
        args.out,
        dict(device=torch.cuda.get_device_name(), default_backend=routes, rows=rows),
    )
