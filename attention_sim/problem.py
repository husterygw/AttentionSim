"""Dense core contract. Logical positions are zero based, upper bounds exclusive."""

from dataclasses import dataclass
from math import ceil
from attention_sim.semantics.dense import visible_interval
from attention_sim.state.snapshot import Snapshot


def integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class Request:
    name: str
    past: int
    query: int
    pages: tuple


@dataclass(frozen=True)
class Problem:
    requests: tuple
    heads: int
    kv_heads: int
    dim: int
    value_dim: int
    window: int | None
    page_size: int
    layout: str
    splits: int
    route: str
    cache: str

    @classmethod
    def parse(cls, spec):
        allowed = {
            "boundary",
            "dtype",
            "family",
            "mask",
            "q_heads",
            "kv_heads",
            "qk_dim",
            "v_dim",
            "window",
            "page_size",
            "layout",
            "split_kv",
            "schedule",
            "cache",
            "requests",
        }
        if set(spec) - allowed:
            raise ValueError(f"unknown problem fields: {sorted(set(spec) - allowed)}")
        if (
            spec.get("boundary", "core") != "core"
            or spec.get("dtype", "bf16") != "bf16"
        ):
            raise ValueError("supported boundary and dtype: core, bf16")
        if (
            spec.get("family", "dense") != "dense"
            or spec.get("mask", "causal") != "causal"
        ):
            raise ValueError(
                "supported family and mask: dense, causal (optional window)"
            )
        h = integer(spec["q_heads"], "q_heads")
        g = integer(spec["kv_heads"], "kv_heads")
        if h % g:
            raise ValueError("q_heads must be divisible by kv_heads")
        d = integer(spec["qk_dim"], "qk_dim")
        v = integer(spec.get("v_dim", d), "v_dim")
        page = integer(spec.get("page_size", 16), "page_size")
        layout = spec.get("layout", "contiguous")
        cache = spec.get("cache", "warm")
        if layout not in ("contiguous", "paged") or cache not in ("cold", "warm"):
            raise ValueError("illegal state layout or cache")
        window = spec.get("window")
        if window is not None:
            integer(window, "window")
        requests = []
        ids = set()
        for row in spec["requests"]:
            if set(row) - {"id", "query_tokens", "past_tokens", "pages"}:
                raise ValueError("unknown request fields")
            name = row["id"]
            if not isinstance(name, str) or not name or name in ids:
                raise ValueError("request IDs must be distinct non-empty strings")
            ids.add(name)
            q = integer(row["query_tokens"], "query_tokens")
            p = integer(row["past_tokens"], "past_tokens", 0)
            count = ceil((q + p) / page)
            if "pages" in row and layout != "paged":
                raise ValueError("explicit pages require paged layout")
            pages = tuple(row.get("pages", (f"{name}:{i}" for i in range(count))))
            if (
                len(pages) != count
                or any(not isinstance(x, str) or not x for x in pages)
                or len(set(pages)) != count
            ):
                raise ValueError("invalid page table")
            requests.append(Request(name, p, q, pages))
        if not requests:
            raise ValueError("empty batch")
        route = spec.get("schedule", "auto_fixed")
        if route == "auto_fixed":
            route = "decode" if all(r.query == 1 for r in requests) else "prefill"
        if route not in ("decode", "prefill") or (
            route == "decode" and any(r.query != 1 for r in requests)
        ):
            raise ValueError("invalid fixed schedule")
        if layout == "paged":
            Snapshot.before_core(requests, page)
        return cls(
            tuple(requests),
            h,
            g,
            d,
            v,
            window,
            page,
            layout,
            integer(spec.get("split_kv", 1), "split_kv"),
            route,
            cache,
        )

    def visible(self, request, row):
        return visible_interval(request, row, self.window)


def from_shape(shape):
    b, h, g, q, p = shape
    return dict(
        q_heads=h,
        kv_heads=g,
        qk_dim=128,
        requests=[dict(id=f"r{i}", query_tokens=q, past_tokens=p) for i in range(b)],
    )
