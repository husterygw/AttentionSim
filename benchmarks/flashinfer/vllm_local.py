"""One real vLLM attention layer, with runtime configuration and no weights."""

import json
from contextlib import contextmanager
from pathlib import Path
import torch
from vllm.config import (
    CacheConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.attention.attention import Attention
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import (
    get_supported_kv_cache_layouts,
    resolve_kv_cache_layout,
)


def config(folder, b, h, g, q, k, cache_dtype="auto"):
    path = Path(folder) / "config.json"
    path.write_text(
        json.dumps(
            dict(
                model_type="llama",
                architectures=["LlamaForCausalLM"],
                hidden_size=128 * h,
                head_dim=128,
                num_attention_heads=h,
                num_key_value_heads=g,
                num_hidden_layers=1,
                intermediate_size=256 * h,
                max_position_embeddings=262144,
                vocab_size=64,
            )
        )
    )
    mc = ModelConfig(
        model=str(folder),
        tokenizer=str(folder),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=k,
        seed=23,
        hf_overrides=dict(
            hidden_size=128 * h,
            num_attention_heads=h,
            num_key_value_heads=g,
            head_dim=128,
        ),
    )
    return VllmConfig(
        model_config=mc,
        cache_config=CacheConfig(block_size=64, cache_dtype=cache_dtype),
        scheduler_config=SchedulerConfig(
            max_model_len=k,
            max_num_batched_tokens=max(b * q, b),
            max_num_seqs=b,
            is_encoder_decoder=False,
        ),
    )


@contextmanager
def operator(case, folder, inputs=None):
    b, h, g, q, p = case["shape"]
    k = p + q
    cfg = config(folder, b, h, g, q, k, case.get("cache_dtype", "auto"))
    with set_current_vllm_config(cfg):
        dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            with torch.device("cuda"):
                layer = Attention(
                    h,
                    128,
                    128**-0.5,
                    num_kv_heads=g,
                    cache_config=cfg.cache_config,
                    per_layer_sliding_window=case["window"] or None,
                    prefix="layers.0.attn",
                )
        finally:
            torch.set_default_dtype(dtype)
        backend = layer.get_attn_backend()
        spec = layer.get_kv_cache_spec(cfg)
        layout = resolve_kv_cache_layout(
            cfg, [[x.name for x in get_supported_kv_cache_layouts([backend])]], [spec]
        )
        pages = (k + 63) // 64
        blocks = 1 + b * pages
        axes = layout.layer_view_order
        dims = (blocks, g, 64, 256)
        cache = torch.zeros(
            [dims[i] for i in axes], device="cuda", dtype=spec.dtype
        ).permute([axes.index(i) for i in range(4)])
        offsets = torch.arange(b + 1, dtype=torch.int32) * q
        seq = torch.full((b,), k, dtype=torch.int32)
        table = (1 + torch.randperm(blocks - 1, device="cuda", dtype=torch.int32)).view(
            b, pages
        )

        def slots(start, stop):
            pos = torch.arange(start, stop, device="cuda")
            return (table[:, pos // 64].long() * 64 + pos % 64).flatten()

        newslots = slots(p, k)
        metadata = CommonAttentionMetadata(
            query_start_loc=offsets.cuda(),
            query_start_loc_cpu=offsets,
            seq_lens=seq.cuda(),
            seq_lens_cpu_upper_bound=seq,
            num_reqs=b,
            num_actual_tokens=b * q,
            max_query_len=q,
            max_seq_len=k,
            block_table_tensor=table,
            slot_mapping=newslots,
            is_prefilling=torch.full(
                (b,), case["phase"] == "context", dtype=torch.bool
            ),
        )
        builder = backend.get_builder_cls()(
            spec, ["layers.0.attn"], cfg, torch.device("cuda")
        )
        meta = builder.build(common_prefix_len=0, common_attn_metadata=metadata)
        if inputs is None:
            opts = dict(dtype=torch.bfloat16, device="cuda")
            query = torch.randn(b * q, h, 128, **opts)
            keys = torch.randn(b, k, g, 128, **opts)
            values = torch.randn_like(keys)
        else:
            query, keys, values = inputs

        def kv_slice(x, start, stop):
            return x[:, start:stop].reshape(-1, g, 128).contiguous()

        writer = layer.impl.do_kv_cache_update
        if p:
            writer(
                layer, kv_slice(keys, 0, p), kv_slice(values, 0, p), cache, slots(0, p)
            )
        newk, newv = kv_slice(keys, p, k), kv_slice(values, p, k)
        output = torch.empty_like(query)

        def update():
            writer(layer, newk, newv, cache, newslots)

        def prepare_q():
            if layer.query_quant is not None and layer.impl.supports_quant_query_input:
                packed, _ = layer.query_quant(query.view(b * q, -1), layer._q_scale)
                return packed.view_as(query)
            return query

        def core():
            layer.impl.forward(
                layer, prepare_q(), newk, newv, cache, meta, output=output
            )

        def combined():
            if not backend.forward_includes_kv_cache_update:
                update()
            core()

        if not backend.forward_includes_kv_cache_update:
            update()
        yield dict(
            layer=layer,
            cache=cache,
            table=table,
            prepare_q=prepare_q,
            metadata=meta,
            backend=backend.get_name(),
            layout=layout.name,
            core=core,
            update=update,
            combined=combined,
            output=output,
            inputs=(query, keys, values),
            fused=backend.forward_includes_kv_cache_update,
        )
