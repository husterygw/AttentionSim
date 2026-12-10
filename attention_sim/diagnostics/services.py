def diagnose(result):
    if result.get("status") != "estimated":
        return result
    costs = result.get("service_us", result.get("stage_us", {}))
    if "dominant" not in result:
        route = (
            result.get("route")
            or result.get("variant")
            or result.get("family")
            or result.get("boundary")
        )
        latency = result.get("latency_us", result.get("core_us"))
        return dict(
            route=route,
            boundary=result.get("boundary"),
            estimated_us=latency,
            stage_us=costs,
            largest_timed_stage=max(costs, key=costs.get) if costs else None,
            interpretation="largest modeled stage on this path; resource attribution requires a matched intervention",
        )
    return dict(
        route=result["route"],
        dominant_service=result["dominant"],
        overlapping_service_us=costs,
        estimated_us=result["latency_us"],
        independent_estimates_us=result.get("independent_service_estimates_us", {}),
        interpretation="conditional service estimate; a change must be checked by an independent intervention",
    )
