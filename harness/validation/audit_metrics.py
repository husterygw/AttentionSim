"""Keep B200 timing scopes, auxiliary diagnostics and interventions separate."""

from collections import defaultdict


def latency(stats, primitive=False):
    n = stats.get("count", stats.get("n"))
    values = stats.get("ape_pct", stats)
    if not n or not all(k in values for k in ("p50", "p90")):
        raise ValueError(f"missing measured distribution {stats}")
    p50, p90 = values["p50"], values["p90"]
    absolute = stats.get("abs_us", stats.get("absolute_us", {}))
    return dict(
        n=n,
        p50=p50,
        p90=p90,
        median_absolute_us=stats.get("median_absolute_us", absolute.get("p50")),
        passed=p50 <= 10 and p90 <= 20 if primitive else p50 < 15 and p90 < 30,
    )


def direction(d):
    k, n = d["correct"], d.get("decisive", d.get("resolved"))
    if not 0 <= k <= n:
        raise ValueError("invalid intervention counts")
    return dict(correct=k, decisive=n, passed=k * 100 >= 85 * n if n else None)


def dsa_axes(pairs):
    groups = defaultdict(list)
    for p in pairs:
        groups[p["kind"]].append(p)
    return {
        name: dict(
            decisive=sum(bool(p["measured_direction"]) for p in rows),
            correct=sum(
                p["measured_direction"] != 0
                and p["measured_direction"] == p["predicted_direction"]["stage_candidate"]
                for p in rows
            ),
        )
        for name, rows in groups.items()
    }


def summarize(scores, probes, checks):
    primary = []
    diagnostics = {}
    directions = {}
    legacy = {}

    def axis(key, groups):
        for k, d in groups.items():
            directions[key + "/" + k] = direction(d)

    def other(key, stats):
        if stats and stats.get("count", stats.get("n")):
            diagnostics[key] = latency(stats)

    def add(panel, route, stats, trend=None, *, gate=True, prior=None, example=None, scope="route"):
        key = panel + "/" + route
        if prior:
            legacy[key] = latency(prior)
        if trend is not None:
            directions[key] = direction(trend)
        primary.append(
            dict(
                panel=panel,
                route=route,
                **latency(stats),
                direction=directions.get(key),
                direction_scope=scope,
                evidence_passed=bool(gate),
                example=example or route,
            )
        )

    d = scores["dense"]
    legacy["dense/overall"] = latency(d["hot_graph_legacy"])
    for k, v in d["by_route"].items():
        add("dense", k, v, d["direction_by_route"][k], gate=d["gates"]["complete_counter_coverage"])
    axis("dense", d["direction_by_intervention"])
    for k, v in checks["by_heads"].items():
        other("dense/" + k, v)

    d = scores["dsa"]
    m = d["stats"]["stage_candidate"]

    def total(v):
        return dict(n=d["native_count"], **v["native_ape_pct"]["total_us"])

    add(
        "dsa",
        "prepared_core",
        total(m),
        dict(correct=m["direction_correct"], decisive=m["direction_decisive"]),
        prior=total(d["stats"]["compat"]),
        example="panel",
        scope="controlled",
    )
    axis("dsa", dsa_axes(d["pairs"]))
    for k, v in m["native_ape_pct"].items():
        if k != "total_us":
            other("dsa/" + k, dict(n=d["native_count"], **v))
    other("dsa/controls", dict(n=d["controlled_count"], **m["controls_ape_pct"]))
    for name in ("dsa_indexer", "dsa_prefill_indexer"):
        d = scores[name]
        groups = d["metrics"] if name == "dsa_indexer" else {"all": d["metrics"]}
        axis(name, d["directions"])
        for route, g in groups.items():
            for op, v in g.items():
                if op == "indexer" and route == "all":
                    ok = (
                        set(d["verified_kernels"]) == set(groups) - {"all"}
                        if name == "dsa_indexer"
                        else d["passed"]
                    )
                    add(
                        name,
                        "indexer",
                        v["resource"],
                        d["directions"]["context_growth" if name == "dsa_indexer" else "length"],
                        scope="length",
                        gate=ok,
                        prior=v["legacy"],
                        example="panel",
                    )
                else:
                    other(f"{name}/{route}/{op}", v["resource"])

    name = "worker_paged"
    d = scores[name]
    add(
        name,
        "core",
        dict(n=len(d["rows"]), **d["models"]["resource"]),
        d["intervention_direction"],
        gate=d["gates_pass"] and not d["rejected"],
        prior=dict(n=len(d["rows"]), **d["models"]["legacy"]),
        example="panel",
    )
    other(name + "/kv_update", d["kv_update"])
    name = "worker_paged_fp8"
    d = scores[name]
    g = d["metrics"]["fp8"]
    add(
        name,
        "core",
        g["core"],
        d["intervention_direction"],
        gate=d["gates_pass"],
        prior=g["legacy_core"],
        example="panel",
    )
    axis(name, d["direction"])
    other(name + "/writer", g["writer"])
    for name in ("worker_mla", "worker_mla_fp8"):
        d = scores[name]
        fp8 = name.endswith("fp8")
        if fp8:
            axis(name + "/precision", d["precision_direction"])
            axis(name, dict(cache=d["cache_direction"]))
        else:
            axis(name, d["direction"])
        for stage, v in (d["metrics"]["fp8"] if fp8 else d["metrics"]).items():
            if stage in ("core_us", "q_core_us"):
                k = stage.removesuffix("_us")
                add(
                    name,
                    k,
                    v["resource"],
                    d["cache_direction"] if fp8 else d["intervention_direction"],
                    gate=k in d["verified_boundaries"] if fp8 else d["gates_pass"],
                    prior=v.get("legacy"),
                    scope="cache_core" if fp8 else "route",
                )
            else:
                other(name + "/" + stage, v["resource"])
    name = "worker_mla_expanded"
    d = scores[name]
    for phase, group in d["metrics"].items():
        for k, v in group.items():
            if k == "kv_update":
                other(name + "/" + phase + "/" + k, v["resource"])
            else:
                add(
                    name,
                    phase + "/" + k,
                    v["resource"],
                    d["workspace_direction"][k],
                    gate=k in d["verified_boundaries"][phase],
                    prior=v.get("legacy"),
                    scope="workspace",
                )
    for stage, v in d["stages"].items():
        other(name + "/" + stage, v)
    for name, d in scores["m7"]["panels"].items():
        axis(name, d["interventions"])
        for k, v in d["routes"].items():
            if name == "v41_replay" and k != "overall":
                other(name + "/" + k, v)
                continue
            example = {"0": "swa", "1": "c1", "2": "c2"}.get(k, k) if name == "v41_decode" else k
            add(
                name,
                k,
                v,
                v.get("direction", d["direction"]),
                gate=d["passed"] and scores["m7"]["state"]["passed"],
                example="panel" if name == "v41_replay" else example,
                scope="route" if "direction" in v else "panel",
            )
    for f in ("kda", "gdn"):
        d = scores["recurrent"]["panels"][f + "_worker_confirm"]
        v = d["groups"]["worker"]
        add(
            "recurrent",
            f + "_decode/core",
            v["resource"],
            d["direction"],
            gate=d["passed"],
            prior=v["legacy"],
        )
        axis("recurrent/" + f, d["axes"])
        native = scores["recurrent"]["panels"][f + "_native_confirm"]
        axis("recurrent/native/" + f, native["axes"])
        for k, v in native["groups"].items():
            other("recurrent/native/" + f + "/" + k, v["resource"])
        for k in ("archive", "ragged"):
            other("rm20/native/" + f + "/" + k, scores["rm20"]["native"][f][k])
        for boundary in ("module", "core"):
            v = scores["speculative"]["worker"][f][boundary]
            add(
                "speculative",
                f + "_speculative/" + boundary,
                v["timing"],
                v["directions"],
                gate=scores["speculative"]["passed"],
            )
            axis("speculative/" + f + "/" + boundary, v["directions"]["by_axis"])
        other("speculative/" + f + "/conv", scores["speculative"]["worker"][f]["conv"])
    d = scores["speculative"]
    axis("speculative/cache", d["cache_directions"])
    for k, v in d["native"].items():
        other("speculative/native/" + k, v)
    for k, v in scores["rm20"]["worker"].items():
        add(
            "rm20",
            k + "/core",
            v["resource"],
            v["directions"]["resource"],
            gate=scores["rm20"]["core_passed"],
            prior=v["legacy"],
        )
        axis("rm20/" + k, v["directions"]["by_axis"])
        for sub, g in v["auxiliary_diagnostics"].items():
            other("rm20/" + k + "/" + sub, g)
    d = scores["rm21"]
    for k, v in d["worker"].items():
        add("rm21", k + "/module", v["timing"], v["directions"], gate=d["passed"])
        axis("rm21/" + k, v["directions"]["by_axis"])
        for sub, g in v["projection_busy"].items():
            other("rm21/" + k + "/projection/" + sub, g)
    for k in ("worker_busy", "worker_span", "gpu_span"):
        other("rm21/" + k, d[k])
    return dict(
        primary=primary,
        diagnostics=diagnostics,
        interventions=directions,
        legacy=legacy,
        primitive={k: latency(v, True) for k, v in probes.items()},
    )


def status(row, interventions):
    if not row["passed"] or not row["evidence_passed"]:
        return "diagnostic"
    trend = row["direction"]
    if trend and trend["passed"] is False:
        return "direction_limited"
    if not trend or trend["passed"] is None:
        return "latency_only"
    if any(d["passed"] is False for k, d in interventions.items() if k.startswith(row["panel"] + "/")):
        return "panel_warning"
    return "in_scope"
