"""Critical-path timing for the two-rank context-parallel rendezvous."""


def rendezvous(ready_us, service_us):
    """Both ranks must be ready before the payload service can complete."""
    start = max(ready_us)
    finish = start + service_us
    return {
        "completion_us": finish,
        "wait_us": [start - ready for ready in ready_us],
        "rank_interval_us": [finish - ready for ready in ready_us],
    }
