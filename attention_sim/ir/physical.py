from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    request: str
    head: int
    kv_head: int
    q0: int
    start: int
    stop: int
    nsteps: int
    qrows: int
