"""Resource-driven attention prediction."""

from .api import Options, predict
from .paths.delta.speculative import commit_speculative

__all__ = ["Options", "predict", "commit_speculative"]
