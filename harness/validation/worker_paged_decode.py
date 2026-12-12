"""Freeze and validate the resource model against local vLLM BF16 GQA decode."""

import argparse
import csv
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.dense import paged as worker_paged
from attention_sim.hardware.resource import load_resource
from harness.collect import worker_attention
from harness.native import persist, sha
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.evidence import matches_source

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/b200/worker_attention"
BATCHES = (1, 4, 8, 16)
ANCHORS = (16, 128, 512, 2048, 4096, 8192)
CONTROL_CACHE = ((1, 1072), (4, 2464), (8, 2688), (16, 1416), (16, 6160))
PAGE_CASES = ((16, 63), (16, 64), (16, 65), (4, 1023), (4, 1024), (4, 1025))
CONFIRM_CACHE = ((1, 1104), (4, 2528), (8, 2752), (16, 1452), (16, 6208))
CONFIRM_PAGES = ((16, 95), (16, 96), (16, 97), (4, 5119), (4, 5120), (4, 5121))


def used_shapes(survey):
    used = {(r["b"], r["k"]) for r in survey}
    for name in ("holdout", "primitive", "followup_primitives", "followup_worker", "followup_alternate"):
        with gzip.open(RAW / (name+".json.gz"), "rt") as f:
            for row in json.load(f):
                case = row.get("case", {})
                if (case.get("kind"), case.get("kv_heads"), case.get("cache"), case.get("phase")) == (
                        "dense", 8, "bf16", "decode"):
                    used.add((case["b"], case["q"] + case["p"]))
    return used


def catalog():
    found = {}
    with gzip.open(ROOT / "configs/suites/ops_simu.csv.gz", "rt") as src:
        for r in csv.DictReader(src):
            if tuple(r[k] for k in ("phase", "B200", "q_heads", "kv_heads", "qk_dim", "query", "window", "attention_dtype", "kv_dtype")) == (
                "generation", "1", "32", "8", "128", "1", "0", "bfloat16", "bfloat16",
            ):
                found[int(r["batch"]), int(r["past"])+1] = r["id"]
    return found


def cases(survey, *, confirmation=False):
    old, origins = used_shapes(survey), catalog()
    rows = []
    for b, anchor in product(BATCHES, ANCHORS):
        # Keep the catalog size distribution, with new live page-tail cases.
        if confirmation:
            length = anchor+21 if anchor < 8192 else anchor-49
        else:
            fallback = anchor+9 if anchor < 8192 else anchor-17
            length = anchor if anchor < 8192 and (b,anchor) not in old else fallback
        if (b, length) in old or (b,anchor) not in origins:
            raise ValueError((b, anchor, "not an independent catalog-derived shape"))
        rows.append(dict(id=f"worker-b{b}-k{length}", kind="dense", phase="decode", b=b, q=1, p=length-1,
                         kv_heads=8, cache="bf16", cohort="dense-8-bf16-decode", anchor=anchor,
                         catalog_id=origins[b,anchor]))
    return rows


def spec(batch, k, *, state="after_kv_write", pages=None):
    requests = [dict(id=f"r{i}", query_tokens=1, past_tokens=k-1) for i in range(batch)]
    if pages is not None:
        for request, table in zip(requests, pages, strict=True):
            request["pages"] = table
    return dict(family="dense", execution="vllm_worker", boundary="core", kv_heads=8, requests=requests, cache=state)


def freeze(candidate_path, survey_path, output, *, confirmation=False):
    hardware = load_resource()
    profile = worker_paged.load_worker_profile(hardware, candidate_path)
    survey = json.loads(survey_path.read_text())
    rows = cases(survey, confirmation=confirmation)
    if confirmation:
        earlier = {(r["b"],r["p"]+1) for r in cases(survey)}
        if any((r["b"],r["p"]+1) in earlier for r in rows):
            raise ValueError("confirmation shapes intersect the earlier worker campaign")
    shapes = {}
    for case in rows:
        result = worker_paged.predict(spec(case["b"], case["p"]+1), hardware, profile)
        if result["status"] != "estimated":
            raise ValueError((case, "missing prediction with same boundary"))
        shapes[case["id"]] = result
    controls = {}
    cache_cases, page_cases = (CONFIRM_CACHE, CONFIRM_PAGES) if confirmation else (CONTROL_CACHE, PAGE_CASES)
    for b, k in (*cache_cases, *page_cases):
        controls[f"b{b}-k{k}"] = {state: worker_paged.predict(spec(b, k, state=state), hardware, profile)
                                   for state in worker_paged.CACHE_STATES}
    doc = dict(rows=rows, predictions=shapes, controls=controls, profile=profile,
               cache_cases=cache_cases, page_cases=page_cases,
               source_sha256=sha(Path(worker_paged.__file__)), hardware_id=hardware["id"])
    persist(output, dict(doc,id=digest(doc)))


def collect_native(lock, work, output):
    frozen = verified(lock)
    worker_attention.run(frozen["rows"], work, 3, False, retry_errors=True, capture_pages=True)
    rows = [json.loads((work/f"{case['id']}.json").read_text()) for case in frozen["rows"]]
    doc = dict(forecast_id=frozen["id"], rows=rows)
    persist(output, dict(doc,id=digest(doc)))


def collect_controls(lock, output, *, read_eviction=False, balanced=False):
    from microbench.worker_paged_decode import Fixture, timed_states, require_b200
    from harness.collect.mla_worker_decode import kernel_timings

    frozen = verified(lock)
    meta = require_b200()
    rows = {}
    eviction = "read" if read_eviction else "write"
    for b, k in (*frozen.get("cache_cases", CONTROL_CACHE), *frozen.get("page_cases", PAGE_CASES)):
        fx = Fixture(b,k,seed=883,eviction=eviction)
        fx.verify()
        stages, times = timed_states(fx, balanced=balanced)
        rows[f"b{b}-k{k}"] = dict(batch=b, length=k, stages=stages, times_us=times,
                                  update=kernel_timings(fx.update, launch_details=True))
        print(b,k,{s:round(median(v),2) for s,v in times.items()},flush=True)
    doc = dict(meta, forecast_id=frozen["id"], rows=rows, eviction=eviction,
               sampling="balanced_same_graph" if balanced else "one_graph_per_state")
    persist(output, dict(doc,id=digest(doc)))


def topology(timeline, forecast):
    main, = [t for t in timeline if "ForGen" in t["kernel"]]
    if len(timeline) != 1 or main["kernel"] != forecast["kernel"]:
        raise ValueError("worker activity has a different main kernel or visible reduction")
    observed = main["launch"]
    if (observed.get("grid"), observed.get("block")) != (forecast["grid"], forecast["block"]):
        raise ValueError(f"worker launch differs from frozen geometry: {observed}")


def compare(a,b,pred_a,pred_b,*,worker=False):
    ref = median(b)-median(a)
    if worker:
        decisive = max(a)<min(b) or max(b)<min(a)
        noise = None
    else:
        noise = max(.03*min(median(a),median(b)),3*max(median(abs(v-median(s)) for v in s) for s in (a,b)))
        decisive = abs(ref)>noise
    delta = {model:pred_b[model]-pred_a[model] for model in pred_a}
    return dict(actual_delta_us=ref, predicted_delta_us=delta, decisive=decisive, noise_us=noise,
                correct={model:(p*ref>0 and (worker or abs(p)>noise)) for model,p in delta.items()})


def direction_summary(pairs, key):
    selected = [p for p in pairs if p["decisive"] and key in p["correct"]]
    correct = sum(p["correct"][key] for p in selected)
    return dict(decisive=len(selected), correct=correct, passed=bool(selected) and correct/len(selected)>=.85)


def forecast_times(result):
    times = dict(resource=result["latency_us"])
    if "legacy_worker_us" in result:
        times["legacy"] = result["legacy_worker_us"]
    return times


def score(lock, native, controls, out):
    f, a, x = map(verified,(lock,native,controls))
    if a["forecast_id"]!=f["id"] or x["forecast_id"]!=f["id"]:
        raise ValueError("measurements did not use the frozen forecast")
    hw=load_resource()
    if not matches_source(f, sha(Path(worker_paged.__file__))) or f["hardware_id"] != hw["id"]:
        raise ValueError("the resource model changed after the forecast was frozen")
    rows, rejected, controls_results, pairs = [],{},[],[]
    for c,r in zip(f["rows"],a["rows"],strict=True):
        key=c["id"]
        if r["case"]!=c:
            raise ValueError("worker case changed")
        try:
            if r.get("error"):
                raise ValueError(r["error"])
            opts = f["predictions"][key]
            samples = []
            updates = []
            for pages, (step,) in zip(r["decode_pages"],r["samples"],strict=True):
                topology(step["core"]["timeline"],opts)
                if r["page_size"]!=16 or pages["page_size"]!=16 or step["graph_launches"]!=1:
                    raise ValueError("the worker cache layout or graph changed")
                realized = worker_paged.predict(spec(c["b"],c["p"]+1,pages=pages["rows"]),hw,f["profile"])
                if realized.get("traffic")!=opts["traffic"] or realized.get("latency_us")!=opts["latency_us"]:
                    raise ValueError("actual page placement differs from the frozen cache assumption")
                samples.append(step["core"]["busy_us"])
                if step["kv_update"]:
                    updates.append(step["kv_update"]["busy_us"])
            if len(samples)!=3:
                raise ValueError("expected three worker runs")
            rows.append(dict(case=c, samples_us=samples, update_samples_us=updates,
                             update_predicted_us=curve(f["profile"]["update_us"], c["b"]),
                             models=forecast_times(opts)))
        except ValueError as e:
            rejected[key]=str(e)
    for axis,on in (("b","p"),("p","b")):
        for value in sorted({r["case"][on] for r in rows}):
            ordered=sorted((r for r in rows if r["case"][on]==value),key=lambda r:r["case"][axis])
            for left,right in zip(ordered,ordered[1:]):
                pairs.append(dict(kind=f"worker_{axis}", before=left["case"]["id"], after=right["case"]["id"],
                                  **compare(left["samples_us"],right["samples_us"],left["models"],right["models"],worker=True)))
    if x["rows"].keys()!=f["controls"].keys():
        raise ValueError("controlled coverage changed")
    for key, states in f["controls"].items():
        observed=x["rows"][key]
        for state, prediction in states.items():
            topology(observed["stages"][state],prediction)
            controls_results.append(dict(case=key,state=state,actual_us=median(observed["times_us"][state]),
                                         predicted_us=prediction["latency_us"]))
        for before,after in (("warm","cold"),("after_kv_write","cold")):
            pairs.append(dict(kind="cache", case=key,before=before,after=after,
                              **compare(observed["times_us"][before],observed["times_us"][after],
                                        {"resource":states[before]["latency_us"]},{"resource":states[after]["latency_us"]})))
    page_cases = f.get("page_cases", PAGE_CASES)
    for a_shape,b_shape in zip(page_cases,page_cases[1:]):
        if a_shape[0]!=b_shape[0]:
            continue
        left,right=(f"b{b}-k{k}" for b,k in (a_shape,b_shape)); state="after_kv_write"
        pairs.append(dict(kind="page_edge",before=left,after=right,
                          **compare(x["rows"][left]["times_us"][state],x["rows"][right]["times_us"][state],
                                    {"resource":f["controls"][left][state]["latency_us"]},
                                    {"resource":f["controls"][right][state]["latency_us"]})))
    model_stats={}
    for model in (rows[0]["models"] if rows else ("resource",)):
        values = ape([r["models"][model] for r in rows],[r["samples_us"] for r in rows])
        error=percentiles(values) if values else None
        model_stats[model]=dict(ape_pct=error, latency_pass=bool(error and error["p50"]<=15 and error["p90"]<=30),
                                direction=direction_summary([p for p in pairs if p["kind"].startswith("worker")],model))
    interventions=direction_summary([p for p in pairs if not p["kind"].startswith("worker")],"resource")
    writer = [r for r in rows if r["update_samples_us"]]
    writer_ape = ape([r["update_predicted_us"] for r in writer], [r["update_samples_us"] for r in writer])
    passed = (not rejected and model_stats["resource"]["latency_pass"] and model_stats["resource"]["direction"]["passed"]
              and interventions["passed"])
    doc=dict(forecast_id=f["id"], native_id=a["id"], controlled_id=x["id"], models=model_stats,
             intervention_direction=interventions,gates_pass=passed, rejected=rejected, rows=rows,
             kv_update=dict(count=len(writer), ape_pct=percentiles(writer_ape) if writer_ape else None),
             controls=controls_results,pairs=pairs)
    if "eviction" in x:
        doc["control_eviction"] = x["eviction"]
        doc["control_sampling"] = x.get("sampling", "one_graph_per_state")
    persist(out,dict(doc,id=digest(doc)))


def publish(lock, scores, out):
    forecast, statistics = map(verified, (lock, scores))
    if forecast["source_sha256"] != sha(Path(worker_paged.__file__)):
        raise ValueError("publishing requires a forecast from the current worker model")
    if statistics["forecast_id"] != forecast["id"] or not statistics["gates_pass"]:
        raise ValueError("the worker candidate has not passed the frozen gates")
    if (statistics.get("control_eviction"), statistics.get("control_sampling")) != ("read", "balanced_same_graph"):
        raise ValueError("publication requires balanced read-only controls")
    candidate = forecast["profile"]
    verified_batches = {str(row["case"]["b"]) for row in statistics["rows"]}
    released = {k: v for k, v in candidate.items() if k != "id"}
    released["dispatch"] = {k: v for k,v in candidate["dispatch"].items() if k in verified_batches}
    released["provenance"] = dict(candidate["provenance"], candidate_id=candidate["id"],
                                  worker_validation=statistics["id"])
    persist(out, dict(released,id=digest(released)))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="action",required=True)
    for name,fields in dict(freeze=("candidate","survey","out"),native=("lock","work","out"),
                            controls=("lock","out"),score=("lock","native","controls","out"),
                            publish=("lock","scores","out")).items():
        s=sub.add_parser(name)
        for field in fields:
            s.add_argument(field,type=Path)
        if name=="controls":
            s.add_argument("--read-eviction",action="store_true")
            s.add_argument("--balanced",action="store_true")
        if name=="freeze":
            s.add_argument("--confirmation", action="store_true")
    a=p.parse_args()
    if a.action=="freeze": freeze(a.candidate,a.survey,a.out,confirmation=a.confirmation)
    elif a.action=="native": collect_native(a.lock,a.work,a.out)
    elif a.action=="controls": collect_controls(a.lock,a.out,read_eviction=a.read_eviction,balanced=a.balanced)
    elif a.action=="publish": publish(a.lock,a.scores,a.out)
    else: score(a.lock,a.native,a.controls,a.out)
