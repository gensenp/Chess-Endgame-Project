"""Run a search function against a position and time it.

The point of keeping this separate from search.py is that the harness
does not care how the search works. Anything with the signature

    search_fn(board, depth) -> (move, score, nodes)

can be dropped in -- minimax now, alpha-beta later, iterative deepening
after that -- and compared on identical positions with identical timing.

    python -m benchmark.harness               # all positions, depth 3
    python -m benchmark.harness 4             # all positions, depth 4
    python -m benchmark.harness 4 KQK KRK     # just those two
    python -m benchmark.harness compare 4     # minimax vs alpha-beta
"""

import time
from dataclasses import dataclass
from typing import Callable, Optional

import chess

from benchmark.positions import POSITIONS
from engine.search import mate_in, search, search_alphabeta


@dataclass
class Result:
    """One search of one position."""

    name: str
    depth: int
    move: Optional[chess.Move]
    score: int
    nodes: int
    seconds: float

    @property
    def nps(self) -> float:
        """Nodes per second -- the speed number, independent of depth."""
        return self.nodes / self.seconds if self.seconds > 0 else float("nan")

    @property
    def san(self) -> str:
        """The move in algebraic notation, which needs the position back."""
        if self.move is None:
            return "-"
        return chess.Board(POSITIONS[self.name]).san(self.move)


def run(
    board: chess.Board,
    search_fn: Callable[[chess.Board, int], tuple] = search,
    depth: int = 3,
    name: str = "position",
) -> Result:
    """Time one call to `search_fn` and package up what it returned.

    perf_counter() rather than time() because it is monotonic and has far
    better resolution -- a depth-1 search finishes in well under the
    ~16 ms that time() can be granular to on Windows.
    """
    start = time.perf_counter()
    move, score, nodes = search_fn(board, depth)
    elapsed = time.perf_counter() - start
    return Result(name, depth, move, score, nodes, elapsed)


def run_position(name: str, search_fn=search, depth: int = 3) -> Result:
    """Same as run(), but looks the FEN up in the benchmark set by name."""
    return run(chess.Board(POSITIONS[name]), search_fn, depth, name)


def run_all(search_fn=search, depth: int = 3, names=None) -> list:
    """Run every position (or the named subset) at one depth."""
    return [run_position(n, search_fn, depth) for n in (names or POSITIONS)]


def print_table(results) -> None:
    """Print results as a fixed-width table."""
    header = f"{'position':22} {'depth':>5} {'move':>6} {'score':>8} {'nodes':>10} {'secs':>8} {'nodes/s':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        m = mate_in(r.score)
        score = f"#{m}" if m is not None else f"{r.score:+d}"
        print(
            f"{r.name:22} {r.depth:5d} {r.san:>6} {score:>8} "
            f"{r.nodes:10,d} {r.seconds:8.3f} {r.nps:10,.0f}"
        )


def compare(depth: int = 3, names=None) -> None:
    """Minimax against alpha-beta on identical positions.

    Prints the node counts side by side with the saving, and -- the part that
    matters more than the speed -- whether the two agreed on the move and the
    score. Pruning that changes the answer is a bug, not an optimisation, so
    this column should read "ok" on every row or the numbers above it mean
    nothing.
    """
    header = (f"{'position':22} {'minimax':>12} {'alpha-beta':>12} {'saved':>7} "
              f"{'speedup':>8} {'move':>6} {'agree':>6}")
    print(f"depth {depth}")
    print(header)
    print("-" * len(header))
    tot_mm = tot_ab = 0
    for name in (names or POSITIONS):
        mm = run_position(name, search, depth)
        ab = run_position(name, search_alphabeta, depth)
        tot_mm += mm.nodes
        tot_ab += ab.nodes
        agree = "ok" if (mm.move, mm.score) == (ab.move, ab.score) else "DIFFER"
        saved = 1 - ab.nodes / mm.nodes
        print(f"{name:22} {mm.nodes:12,d} {ab.nodes:12,d} {saved:6.1%} "
              f"{mm.nodes / ab.nodes:7.2f}x {ab.san:>6} {agree:>6}")
    print("-" * len(header))
    print(f"{'TOTAL':22} {tot_mm:12,d} {tot_ab:12,d} {1 - tot_ab / tot_mm:6.1%} "
          f"{tot_mm / tot_ab:7.2f}x")


def branching_factor(nodes: int, depth: int) -> float:
    """Effective branching factor: the b for which a uniform b-ary tree of this
    depth would hold this many nodes. The number alpha-beta is supposed to pull
    from b toward sqrt(b)."""
    return nodes ** (1.0 / depth)


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if args and args[0] == "compare":
        rest = args[1:]
        d = int(rest[0]) if rest and rest[0].isdigit() else 3
        compare(d, [a for a in rest if not a.isdigit()] or None)
        raise SystemExit
    depth = int(args[0]) if args and args[0].isdigit() else 3
    names = [a for a in args if not a.isdigit()] or None
    if names:
        unknown = [n for n in names if n not in POSITIONS]
        if unknown:
            raise SystemExit(
                f"unknown position(s): {', '.join(unknown)}\n"
                f"available: {', '.join(POSITIONS)}"
            )
    print_table(run_all(depth=depth, names=names))
