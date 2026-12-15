"""Keep B200 timing scopes, auxiliary diagnostics and interventions separate."""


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
