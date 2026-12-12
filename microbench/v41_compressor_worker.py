"""Audit actual V4.1 cache publication in unspeculated B200 FULL decode graphs."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.worker_attention import batch, engine, gpu_events, launch_geometry
from harness.native import persist, sha
from microbench.v41_decode_resource import CORE
from microbench.v41_indexer_worker import SharingAudit

SHAPES = ((127,), (128,), (255, 256, 257), (512,)*8, (513,)*8,
          tuple(381+i%2 for i in range(17)), (63,)*32)
STAGES = ("_fused_save_compress_norm_kernel", "_rope_quant_insert_nvfp4_kernel",
          "_indexer_k_norm_rope_quant_store_kernel")


def record_bytes(cache, slot, data):
    page, width = cache.shape[-2:]
    block, row = divmod(slot, page)
    scale = width-data
    flat = cache[block].flatten()
    return (flat[row*data:(row+1)*data],
            flat[page*data+row*scale:page*data+(row+1)*scale])


class PublicationAudit(SharingAudit):
    def attention_sim_v41_arm_writes(self):
        self._v41_writes = None
        runner = self.model_runner
        replay = runner.cudagraph_manager.run_fullgraph

        def check(desc):
            inputs, metadata, mode = self._v41_decode
            writes, seen = [], {}
            past = inputs.num_computed_tokens_np[:inputs.num_reqs].tolist()
            for layer in runner.compilation_config.static_forward_context.values():
                if not getattr(layer, "is_kv_source", False) or not hasattr(layer, "_forward_decode_mega"):
                    continue
                ratio = layer.compress_ratio
                compressor = layer.compressor
                main = layer._compressed_kv_cache()
                main_meta = metadata[layer.compressed_cache_prefix]
                index = layer.indexer.k_cache.kv_cache
                index_meta = metadata[layer.indexer.k_cache.prefix]
                main_slots, index_slots = main_meta.slot_mapping.tolist(), index_meta.slot_mapping.tolist()
                if any(n >= 0 for n in main_slots[len(past):]+index_slots[len(past):]):
                    raise ValueError("padding has a compressed cache write slot")
                group = seen[str(ratio)] = dict(main=list(main.shape[1:]), main_strides=list(main.stride()),
                                               index=list(index.shape[1:]), index_strides=list(index.stride()),
                                               main_slots=main_slots, index_slots=index_slots,
                                               rows=[{} for _ in past])
                if compressor.state_cache is not None:
                    ring = compressor.state_cache.kv_cache
                    ring_meta = metadata[compressor.state_cache.prefix]
                    state_slots, offsets = ring_meta.slot_mapping.tolist(), ring_meta.query_start_loc.tolist()
                    if any(s != len(past) for s in offsets[len(past):]):
                        raise ValueError("a padding request has a nonempty ring update interval")
                    group.update(ring=list(ring.shape[1:]), ring_strides=list(ring.stride()), state_slots=state_slots,
                                 ring_query_start=offsets)
                    for i, slot in enumerate(state_slots[:len(past)]):
                        block, row = divmod(slot, ring.shape[1])
                        target = ring[block, row]
                        target.fill_(1777.)
                        writes.append((group["rows"][i], "ring", (target,), 1777., True))
                for i, p in enumerate(past):
                    publish = (p+1) % ratio == 0
                    for key, pool, table, slots, width in (
                        ("main", main, main_meta.block_table, main_slots, 256),
                        ("index", index, index_meta.decode.block_table, index_slots, 128),
                    ):
                        page, inner = divmod(p//ratio, pool.shape[1])
                        slot = int(table[i, page])*pool.shape[1]+inner
                        if slots[i] != (slot if publish else -1) or slot < pool.shape[1]:
                            raise ValueError(f"unexpected {key} write mapping {slots[i]} for {p}")
                        data = record_bytes(pool, slot, width)
                        for segment in data:
                            segment.fill_(0x55)
                        writes.append((group["rows"][i], key, data, 0x55, publish))
            answer = replay(desc)
            for row, key, data, marker, expected in writes:
                changed = tuple(bool((part != marker).any()) for part in data)
                if any(x != expected for x in changed):
                    raise ValueError(f"{key} canary differs from expected write {expected}: {changed}")
                row[key] = changed
            self._v41_writes = dict(past=past, graph_rows=desc.num_tokens, mode=mode.name, layers=seen)
            return answer

        runner.cudagraph_manager.run_fullgraph = check

    def attention_sim_v41_read_writes(self):
        return self._v41_writes


def launches(events, m):
    layers, pending = [], []
    for e in events:
        name = e["name"].split("<", 1)[0]
        if name in STAGES or CORE in name or "gemm" in name.lower():
            pending.append(dict(kernel=name, launch=launch_geometry(e), start_us=e["ts"]-events[0]["ts"],
                                us=e["dur"], stream=e["args"].get("stream")))
        if CORE in name:
            layers.append(pending)
            pending = []
    if len(layers) != 6:
        raise ValueError("expected six MegaAttention consumers")
    for i, kernels in enumerate(layers):
        writes = {x["kernel"]: x for x in kernels if x["kernel"] in STAGES}
        if i in (1, 3):
            n = m if i == 3 else m+(m+1)//2
            if set(writes) != set(STAGES) or [writes[s]["launch"]["grid"][0] for s in STAGES] != [n, m, m]:
                raise ValueError(f"unexpected producer launch geometry {writes}")
            if writes[STAGES[1]]["stream"] == writes[STAGES[2]]["stream"]:
                raise ValueError("main and index writes did not use the expected worker streams")
        elif writes:
            raise ValueError("a non-producer emitted compression writes")
    return layers


def collect(out, folder):
    rows = []
    cases = [dict(kind="v41", ratio=0, v41_index_sharing=True, phase="decode", b=len(p), p=max(p),
                  q=1, capture_max_length=24576) for p in SHAPES]
    folder.mkdir(parents=True, exist_ok=True)

    def run(llm, past):
        batch(llm, [{"prompt_token_ids": [2+(k+31*i)%1000 for k in range(p)]}
                    for i, p in enumerate(past)], 2)

    with engine(cases[0], cases, folder, True, kv_cache_bytes=8 << 30,
                worker_extension_cls="microbench.v41_compressor_worker.PublicationAudit") as llm:
        sizes, = llm.collective_rpc("attention_sim_v41_decode_setup")
        for i, past in enumerate(SHAPES):
            run(llm, past)
            label = f"v41-publication-{i}"
            llm.start_profile(profile_prefix=label)
            try:
                run(llm, past)
            finally:
                llm.stop_profile()
            path, = folder.glob(f"{label}*.pt.trace.json.gz")
            _, _, partitions = gpu_events(path)
            events, graphs = partitions[-1]
            decoded, = llm.collective_rpc("attention_sim_v41_decode_layout")
            if decoded["past"] != list(past) or decoded["mode"] != "FULL" or graphs != 1:
                raise ValueError(f"unexpected worker step {decoded}")
            rows.append(dict(past=past, graph=decoded["graph"], trace_sha256=sha(path),
                             kernels=launches([e for e in events if e.get("cat") == "kernel"], decoded["graph"]["tokens"])))
            print("timed", past, flush=True)
        llm.collective_rpc("attention_sim_v41_arm_writes")
        for row in rows:
            run(llm, row["past"])
            state, = llm.collective_rpc("attention_sim_v41_read_writes")
            if state["past"] != list(row["past"]) or state["mode"] != "FULL":
                raise ValueError("write witness did not replay the same request step")
            row["writes"] = state
            print("verified", row["past"], [v.get("ring_strides") for v in state["layers"].values()], flush=True)
    body = dict(protocol="v41_native_compressor_worker", device="NVIDIA B200", vllm="0.32.0", graph_batches=sizes, rows=rows)
    persist(out, dict(body, id=digest(body)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("traces", type=Path)
    args = p.parse_args()
    collect(args.out, args.traces)
