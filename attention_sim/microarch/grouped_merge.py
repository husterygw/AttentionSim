"""DSM merge service per KV group, grouped Q heads and split count."""

from attention_sim.hardware.loader import read_profile
from attention_sim.microarch.service_curve import curve


def load(path=None):
    return read_profile("grouped_merge.json", path)


def apply(plan, shape, dtype, waves, profile=None):
    if plan.get("merge") != "cluster":
        return plan
    profile = load() if profile is None else profile
    if waves["id"] != profile["bf16_profile_id"]:
        raise ValueError("incompatible cluster calibration")
    batch, h, g, _, _ = shape
    groups = batch * g
    heads = h // g
    splits = plan["splits"]
    resource = profile["resources"][dtype][str(plan["q_tile"])]
    table = profile["delta_us"][resource][str(splits)]
    head_axis = sorted(map(int, table))
    group_axis = sorted(map(int, table[str(head_axis[0])]))
    if (
        not head_axis[0] <= heads <= head_axis[-1]
        or not group_axis[0] <= groups <= group_axis[-1]
    ):
        raise ValueError("grouped merge outside calibrated domain")
    reduction = curve({r: curve(by_g, groups) for r, by_g in table.items()}, heads)
    costs = dict(plan["service_us"])
    core = plan["core_us"] - costs["reduction"] + reduction
    costs["reduction"] = reduction
    result = dict(
        plan,
        core_us=core,
        combined_us=core + plan["update_us"],
        service_us=costs,
        merge_profile_id=profile["id"],
        merge_config=dict(
            groups=groups,
            heads_per_group=heads,
            splits=splits,
            resource=resource,
            group_range=[group_axis[0], group_axis[-1]],
            head_range=[head_axis[0], head_axis[-1]],
        ),
    )
    if "latency_us" in plan:
        result.update(latency_us=core, dominant=max(costs, key=costs.get))
    return result
