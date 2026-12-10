"""Interpolate measured tile startup, step and online-reduction services."""

from attention_sim.microarch.service_curve import curve


def pipeline(scope, blocks, pack=1, qrows=256, steps=1):
    points = scope["pipe"]

    def cost(k):
        base = curve({c: v[k] for c, v in points.items()}, blocks)
        if "query_rows" in scope:

            def at_grid(table):
                values = {}
                for c, v in table.items():
                    val = v[k]
                    if k.endswith("step_us") and steps > 8:
                        val = (
                            8 * val
                            + (steps - 8) * v[k.replace("step_us", "long_step_us")]
                        ) / steps
                    values[c] = val
                return curve(values, blocks)

            by_rows = {q: at_grid(table) for q, table in scope["query_rows"].items()}
            effect = curve(by_rows, qrows)
            if blocks < 32:
                effect += base - curve({c: v[k] for c, v in points.items()}, 32)
            return max(0.0, effect)
        if pack == 1 or "packed" not in scope:
            return base
        values = {"1": base}
        for h, table in scope["packed"].items():
            # For unmeasured high concurrency preserve the measured ungrouped
            # saturation increase and use the last observed packing differential.
            c = min(blocks, max(map(int, table)))
            grouped = curve({i: r[k] for i, r in table.items()}, c)
            ungrouped = curve({i: r[k] for i, r in points.items()}, c)
            values[h] = max(0.0, base + grouped - ungrouped)
        return curve(values, pack)

    setup = cost("setup_us") + max(
        0.0, cost("stats_setup_us") - cost("common_setup_us")
    )
    exposed = max(0.0, cost("stats_step_us") - cost("common_step_us"))
    return setup, cost("step_us"), curve(scope["online"], blocks), exposed
