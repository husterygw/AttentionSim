"""Committed prefix pages may be shared. Current-step writes are request-private."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Snapshot:
    committed: dict
    visible: dict
    shared_pages: frozenset

    @classmethod
    def before_core(cls, requests, page_size):
        owners = {}
        for r in requests:
            for idx, page in enumerate(r.pages):
                owners.setdefault(page, []).append((r, idx))
        shared = set()
        for page, views in owners.items():
            if len(views) > 1:
                if len({idx for _, idx in views}) != 1:
                    raise ValueError(
                        "shared prefix page has inconsistent logical position"
                    )
                if any((idx + 1) * page_size > r.past for r, idx in views):
                    raise ValueError(
                        "current-step append needs copy-on-write for a shared tail page"
                    )
                shared.add(page)
        return cls(
            {r.name: r.past for r in requests},
            {r.name: r.past + r.query for r in requests},
            frozenset(shared),
        )
