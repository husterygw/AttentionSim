"""Visible KV interval for one causal query, with optional sliding window."""


def visible_interval(request, row, window):
    stop = request.past + row + 1
    return max(0, stop - window) if window else 0, stop
