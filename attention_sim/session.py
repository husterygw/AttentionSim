"""Bounded CPU prediction cache for callers replaying an inference workload."""

import json
from functools import lru_cache

from attention_sim.runtime import predict


class PredictionSession:
    """Reuse release predictions within a simulation run using complete request keys."""

    def __init__(self, maxsize=512):
        if type(maxsize) is not int or maxsize < 1:
            raise ValueError("maxsize must be a positive integer")

        @lru_cache(maxsize=maxsize)
        def compute(problem):
            # Serialize results so a caller can safely annotate the returned trace.
            return json.dumps(predict(json.loads(problem)), allow_nan=False)

        self._compute = compute

    def predict(self, spec):
        key = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return json.loads(self._compute(key))

    def clear(self):
        self._compute.cache_clear()

    def cache_info(self):
        return self._compute.cache_info()
