"""Count disjoint token intervals on shared physical pages."""


def unique_tokens(pages):
    state = 0
    for intervals in pages.values():
        end = 0
        for lo, hi in sorted(intervals):
            state += max(0, hi - max(end, lo))
            end = max(end, hi)
    return state
