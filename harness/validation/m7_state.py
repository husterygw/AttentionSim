"""Cross-check native cache pages, model state events and transactional visibility."""

from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v41 import compressor as writer
from attention_sim.paths.deepseek_v41 import indexer as index
from attention_sim.paths.deepseek_v41 import replay
from attention_sim.paths.deepseek_v41 import worker_module as layer
from attention_sim.hardware.resource import load_resource
from attention_sim.state.transaction import StateStore
from harness.calibration.v41_replay import spec
from harness.calibration.v41_worker_module import spec as module_spec


def require(condition, message):
    if not condition:
        raise ValueError(message)


def publication(doc):
    from attention_sim.paths.deepseek_v4.decode import Decode, geometry
    from attention_sim.paths.deepseek_v4.worker_module import predict

    case = dict(
        family="deepseek_v4",
        variant="hca",
        execution="vllm_worker",
        boundary="module",
        requests=[dict(id="r", past_tokens=127)],
    )
    require(predict(case, load_resource())["status"] == "unsupported", "HCA worker accidentally enabled")
    require(
        doc["protocol"] == "m7_hca_publication" and min(doc["rope"].values()) > 65663, "invalid HCA evidence"
    )
    failed = []
    widths = []
    # The test model uses a 73728-token limit. The native metadata builder
    # caps the power-of-two extent at the allocated, 128-aligned buffer.
    capacity = 128 * ceil(73728 / (128 * 128))
    for row, p in zip(doc["rows"], (126, 127, 254, 255, 65662, 65663), strict=True):
        boundary = (p + 1) % 128 == 0
        require(
            row["past"] == [p] and row["native_mode"] == row["replay"]["mode"] == "FULL", "wrong HCA graph"
        )
        require(
            row["c128_boundary"] == boundary and (row["slots"][0] >= 0) == boundary, "wrong C128 metadata"
        )
        prepared = geometry(Decode("hca", (p,)), doc["sm_count"])
        ids = row["indices"]
        require(
            ids["visible"] == prepared.compressed[0] and ids["capacity"] == min(capacity, prepared.widths[1]),
            "C128 logical length or metadata capacity changed",
        )
        if boundary:
            require(ids["last"] == row["slots"][0], "newest C128 index is not the write slot")
        widths.append(ids["capacity"])
        require(bool(row["native_changed_bytes"][0]) == boundary, "direct C128 control failed")
        if bool(row["changed_bytes"][0]) != boundary:
            failed.append(p)
    return dict(
        id=doc["id"],
        mismatched_past=failed,
        metadata_widths=widths,
        unsupported="v4_hca_worker_module",
        reason="full_graph_publication" if failed else "requires_independent_latency_holdout",
    )


def layout(doc):
    layers = doc["layout"]["layers"]
    keys = [f"language_model.model.layers.{i}.attn" for i in range(6)]
    rows = [layers[k] for k in keys]
    require(
        all(doc["config"][k] == v for k, v in layer.DIMENSIONS.items()) and len(layers) == 6,
        "wrong worker topology",
    )
    require([x["ratio"] for x in rows] == [0, 2, 2, 1, 1, 1], "wrong compression ratios")
    require([x["kv_source"] for x in rows] == [None, 1, 1, 3, 3, 3], "wrong main KV source")
    require([x["index_source"] for x in rows] == [None, 1, 1, 3, 4, 4], "wrong Top-K source")
    require([i for i, x in enumerate(rows) if x["owns_kv"]] == [1, 3], "duplicate writer")
    require([i for i, x in enumerate(rows) if "index" in x] == [1, 3, 4], "duplicate indexer")
    for i in (2, 4, 5):
        require(rows[i]["allocation"] == rows[rows[i]["kv_source"]]["allocation"], "main KV alias mismatch")
    require(rows[3]["index"]["allocation"] == rows[4]["index"]["allocation"], "Index K alias mismatch")
    pools = [x["allocation"] for i in (1, 3) for x in (rows[i], rows[i]["index"])]
    require(len(set(pools)) == 4, "unrelated pools overlap")
    return keys


def check_pages(step, previous, end):
    pages = step["pages"]
    for name in ("c1_full", "c2_full"):
        for pool in ("main", "index"):
            ids = pages[name][pool]
            old = previous[name][pool] if previous else []
            require(
                len(ids) == ceil(end / 128) and min(ids) > 0 and len(set(ids)) == len(ids),
                "invalid page table",
            )
            require(ids[: len(old)] == old, "history remapped across steps")
    return pages


def prefill(row, hw):
    end = row["lengths"][0]
    seed = row["seed"]
    hit = row["hit"]
    require(len(seed) == int(bool(hit)), "missing prefix seed")
    pages = check_pages(seed[0], None, hit) if hit else None
    lengths = [8192, end] if end > 8192 else [end]
    p = read_profile(replay.PROFILE)
    cursor = hit
    for n, s in zip(lengths, row["steps"][:-3], strict=True):
        inputs = replay.requests(spec([n], hit))
        expected = replay.estimate(inputs, p, hw, trace=True)
        require(all(s[k] == v for k, v in expected["schedule"].items()), "worker prefill plan mismatch")
        delta = expected["cache_delta"]["0"]
        require(
            delta["c1_append"] == [cursor, n] and delta["c2_append"] == [cursor // 2, n // 2], "double append"
        )
        rewind = [hit - 128, hit] if hit else [cursor, cursor]
        require(delta["swa_rebuild"] == rewind, "invalid SWA rewind")
        require(delta["c1_rewrite"] == [n - 128, n], "unexpected C1 suffix")
        for role, job in expected["layers"].items():
            if not role.endswith("full"):
                require(not job["published"] and not job["outer_published"], "consumer wrote KV")
            if role in ("c1_reuse", "c1_reindex"):
                require(
                    (job["main_source"], job["index_source"]) == ("c1_full", "c1_reindex"), "wrong C1 version"
                )
        pages = check_pages(s, pages, n)
        cursor = n
    return pages


def check_writes(step, ratio, past, used):
    writes = step["writes"]
    require(
        step["mode"] == writes["mode"] == "FULL"
        and step["past"] == writes["past"] == [past]
        and step["query"] == [1]
        and writes["graph_rows"] == step["padded"] == 1,
        "wrong decode sequence",
    )
    require(set(writes["layers"]) == {"1", "2"}, "unexpected producer")
    g = writer.geometry(writer.Compressor(ratio, (past,), 1))
    group = writes["layers"][str(ratio)]
    (record,) = g["published_records"]
    (changed,) = group["rows"]
    if ratio == 2:
        require(changed["ring"] == [True], "C2 ring was not updated")
    for pool in ("main", "index"):
        slots = group[pool + "_slots"]
        page = step["pages"][f"c{ratio}_full"][pool][-1]
        expected = -1 if record is None else page * (128 // ratio) + record % (128 // ratio)
        require(slots == [expected] and changed[pool] == [record is not None] * 2, "slot or canary mismatch")
        if record is not None:
            key = (ratio, pool, expected)
            require(key not in used, "duplicate physical append")
            used.add(key)
    return g["visible_compressed"][0]


def replay_group(store, step, keys, ratio, past, used, hw):
    pool = check_writes(step, ratio, past, used)
    group = f"c{ratio}"
    selection = step["selection"]
    full, consumer = (1, 2) if ratio == 2 else (3, 5)
    producer = selection[keys[full]]
    tx = store.begin("request", group)
    if tx.base:
        require(tx.base[-1].pool_size == past // ratio, "state pool did not continue")
    parent = tx.full(pool, producer["selected"][0])
    view = parent
    blocks = ()
    if ratio == 1:
        candidates = producer["candidates"]
        require(
            candidates == selection[keys[4]]["candidates"] == selection[keys[5]]["candidates"],
            "candidate buffer changed",
        )
        blocks = index.local_ids(candidates[0], ceil(pool / index.BLOCK), index.KEEP)
        tx.publish_candidates(parent, blocks, index.BLOCK)
        view = tx.reindex(parent, selection[keys[4]]["selected"][0], candidate_view=parent)
        require(
            view.epoch == parent.epoch and view.index_epoch != parent.index_epoch, "wrong Reindex version"
        )
    require(tx.reuse(view).selected == tuple(selection[keys[consumer]]["selected"][0]), "stale Reuse Top-K")
    for mode in ("full", "reuse") if ratio == 2 else ("full", "reindex", "reuse"):
        ids = parent.selected if mode == "full" else view.selected
        req = dict(id="request", past_tokens=past, selected_indices=ids, candidate_blocks=blocks)
        model = index.shape(
            dict(family="deepseek_v41", boundary="indexer", mode=mode, compress_ratio=ratio, requests=[req])
        )
        result = index.estimate(model, hw, read_profile(index.PROFILE))
        geom = result["geometry"]
        if mode == "reuse":
            require(result["latency_us"] == 0 and not result["service_us"], "charged reused index")
        require(geom["selected"] == (len(ids),) and len(ids) == index.TOPK, "invalid selected count")
        require((geom["index_scan_requested_bytes"] == 0) == (mode == "reuse"), "duplicate index scan")
        # The indexer extends beyond the verified 8192-token core envelope.
        if past < layer.core.VISIBLE_LIMIT:
            s = module_spec(f"{group}_{mode}", [past])
            s["requests"] = [
                dict(req, compressed_pages=step["pages"][group + "_full"]["main"][: ceil(pool * ratio / 128)])
            ]
            result = layer.predict(s, hw, trace=True)
            require(result["status"] == "estimated", "unsupported decode module")
            stages = result["service_us"]
            require(
                ("main_store" in stages) == ("index_store" in stages) == (mode == "full")
                and ("indexer" in stages) == (mode != "reuse"),
                "wrong layer work",
            )
    require(tx.commit(1) == (view,), "wrong view committed")
    reader = store.begin("request", group)
    require(reader.base[-1] == view and reader.reuse(view) == view, "committed view lost")
    if blocks:
        require(reader.candidate_blocks(view) == (index.BLOCK, blocks), "candidate publication lost")
    # Exercise rollback with a real pending version. Neither the candidate
    # publication nor the rejected index epoch may leak into the next step.
    draft = reader.full(pool, parent.selected)
    if blocks:
        reader.publish_candidates(draft, blocks, index.BLOCK)
        draft = reader.reindex(draft, view.selected, candidate_view=draft)
    reader.rollback()
    check = store.begin("request", group)
    require(check.base[-1] == view, "rollback changed committed history")
    try:
        check.reuse(draft)
    except ValueError:
        pass
    else:
        raise ValueError("rejected index still visible")
    check.rollback()
    return dict(
        visible=past + 1,
        ratio=ratio,
        pool=pool,
        main_epoch=parent.epoch,
        index_epoch=view.index_epoch,
        candidates=len(blocks),
        excluded=ceil(pool / index.BLOCK) - len(blocks) if blocks else 0,
        changed_ids=len(set(view.selected) - set(parent.selected)),
    )


def sharing(doc):
    require(doc["protocol"] == "m7_v41_sharing" and doc["expert_tensors"] > 0, "invalid worker witness")
    keys = layout(doc)
    hw = load_resource()
    events = []
    prompt, prefix, long, mixed = doc["rows"]
    for row, n, hit in ((prompt, 4096, 0), (prefix, 4096, 2048), (long, 16382, 0)):
        require(row["lengths"] == [n] and row["hit"] == hit, "unexpected history")
        pages = prefill(row, hw)
        store = StateStore()
        used = set()
        for s, past in zip(row["steps"][-3:], range(n, n + 3), strict=True):
            pages = check_pages(s, pages, past + 1)
            require(
                set(s["invalid"]) == {"c1_full", "c2_full"}
                and s["nonfinite_logits"] == 0
                and all(not any(v.values()) for v in s["invalid"].values()),
                "invalid worker logits or Index K",
            )
            for r in (2, 1):
                events.append(dict(prefix_hit=hit, **replay_group(store, s, keys, r, past, used, hw)))
    require(
        [(e["visible"], e["pool"], e["candidates"]) for e in events[:6]]
        == [(e["visible"], e["pool"], e["candidates"]) for e in events[6:12]],
        "prefix hit changed decode visibility",
    )
    require(
        mixed["lengths"] == [80, 96, 127, 128, 129, 160, 192, 256]
        and mixed["steps"][0]["query"] == mixed["lengths"],
        "wrong mixed prefill",
    )
    expected = replay.estimate(
        replay.requests(spec(mixed["lengths"], 0)), read_profile(replay.PROFILE), hw, trace=True
    )
    require(
        len(mixed["steps"]) == 1 and all(mixed["steps"][0][k] == v for k, v in expected["schedule"].items()),
        "mixed graph layout differs",
    )
    scratch = mixed["scratch"]
    require(
        sum(scratch["workspace_bytes"]) > 0
        and set(scratch["results"]) == {"zero", "inherited", "finite", "nan_bytes", "reset"},
        "incomplete scratch controls",
    )
    for test in scratch["results"].values():
        require(
            test["equal"] == dict.fromkeys(replay.ROLES, True)
            and test["nonfinite"] == dict.fromkeys(replay.ROLES, 0),
            "scratch-dependent output",
        )
    control = doc["dummy"]
    require(control["past"] == [16384], "missing dummy control")
    return dict(
        id=doc["id"],
        events=events,
        passed=True,
        groups_checked=len(events),
        scratch_conditions=len(scratch["results"]),
        dummy_nonfinite_logits=control["nonfinite_logits"],
        dummy_newest=2048 in control["selection"][keys[3]]["candidates"][0],
    )
