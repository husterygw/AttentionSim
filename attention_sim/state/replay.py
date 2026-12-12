"""Replay request-local Full/Reindex/Reuse and bounded window reconstruction."""

from dataclasses import asdict

from attention_sim.state.transaction import StateStore
from attention_sim.state.window_replay import needed_positions


def replay(spec):
    store = StateStore()
    residents = {}
    records = []
    for step in spec["steps"]:
        req, group = step["request"], step["group"]
        txn = store.begin(req, group)
        events = []
        for token in step["tokens"]:
            view = txn.full(token["pool_size"], token["selected"])
            producer = view
            full = dict(mode="full", view=asdict(view))
            if "candidate_blocks" in token:
                txn.publish_candidates(view, token["candidate_blocks"], token["candidate_block_size"])
                size, blocks = txn.candidate_blocks(view)
                full.update(candidate_blocks=blocks, candidate_block_size=size)
            events.append(full)
            for layer in token.get("layers", []):
                mode = layer["mode"]
                if mode == "reindex":
                    view = txn.reindex(view, layer["selected"],
                                       candidate_view=producer if "candidate_blocks" in full else None)
                elif mode == "reuse":
                    view = txn.reuse(view)
                else:
                    raise ValueError("expected reuse or reindex")
                event = dict(mode=mode, view=asdict(view))
                if "window" in layer:
                    name = layer.get("layer")
                    if not isinstance(name, str) or not name:
                        raise ValueError(
                            "bounded SWA replay needs a consumer layer identity"
                        )
                    resident = residents.setdefault((req, group, name), {})
                    history = {v.token: v.epoch for v in (*txn.base, *txn.pending)}
                    positions = needed_positions(
                        history, view.token, layer["window"], resident
                    )
                    for pos in positions:
                        resident[pos] = history[pos]
                    first = view.token + 1 - layer["window"]
                    for old in list(resident):
                        if old < first or old > view.token:
                            del resident[old]
                    event["swa_replay_positions"] = list(positions)
                events.append(event)
        accepted = txn.commit(step["accepted"])
        prefix = len(txn.base) + len(accepted)
        # Speculative writes may already have evicted older ring entries.
        # Removing rejected entries must not resurrect those evicted rows.
        for (r, g, _), resident in residents.items():
            if (req, group) == (r, g):
                for pos in list(resident):
                    if pos >= prefix:
                        del resident[pos]
        records.append(
            dict(
                events=events,
                accepted=[asdict(v) for v in accepted],
                committed_tokens=prefix,
            )
        )
    return dict(steps=records)
