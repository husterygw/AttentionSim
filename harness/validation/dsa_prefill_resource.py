"""Score matched sparse attention interventions, including the noise band."""

from statistics import median


from harness.validation.dsa_resource_cases import COUNTS


def directions(lock, actual, row_axis=(37, 148, 296), counts=COUNTS):
    forecasts = {
        (r["rows"], r["k"], r["variant"]): r["prediction"]
        for r in lock["interventions"]
    }
    measured = {
        (r["rows"], r["k"], r["variant"]): r["samples_us"] for r in actual["rows"]
    }
    if measured.keys() != forecasts.keys() or len(measured) != len(actual["rows"]):
        raise ValueError("incomplete intervention grid")
    results = []
    for a, samples in measured.items():
        rows, k, variant = a
        pairs = []
        if variant == "ordered":
            pairs += [("order", (rows, k, "shuffle")), ("pages", (rows, k, "pages"))]
        if k + 1 in counts:
            pairs.append(
                ("tile" if k % 128 == 0 else "within_tile", (rows, k + 1, variant))
            )
        if rows != row_axis[-1]:
            pairs.append(
                ("parallel_rows", (row_axis[row_axis.index(rows) + 1], k, variant))
            )
        for kind, b in pairs:
            t1, t2 = median(samples), median(measured[b])
            mad = max(
                median(abs(x - median(xs)) for x in xs) for xs in (samples, measured[b])
            )
            delta = forecasts[b]["attention_us"] - forecasts[a]["attention_us"]
            tol = max(min(t1, t2) * 0.03, 3 * mad)
            sign = lambda x: 1 if x > tol else -1 if x < -tol else 0
            results.append(
                dict(
                    kind=kind,
                    a=list(a),
                    b=list(b),
                    delta_us=t2 - t1,
                    predicted_delta_us=delta,
                    tolerance_us=tol,
                    observed=sign(t2 - t1),
                    predicted=sign(delta),
                )
            )
    stats = {}
    for key in ("all", "order", "pages", "tile", "within_tile", "parallel_rows"):
        group = [r for r in results if key == "all" or r["kind"] == key]
        decisive = [r for r in group if r["observed"]]
        correct = sum(r["observed"] == r["predicted"] for r in decisive)
        stats[key] = dict(
            total=len(group),
            decisive=len(decisive),
            correct=correct,
            noise=len(group) - len(decisive),
            false_moves=sum(bool(r["predicted"]) and not r["observed"] for r in group),
        )
    return dict(summary=stats, pairs=results)
