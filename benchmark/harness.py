"""Run a search function against a position and time it.

The point of keeping this separate from search.py is that the harness
does not care how the search works. Anything with the signature

    search_fn(board, depth) -> (move, score, nodes)

can be dropped in -- minimax now, alpha-beta later, iterative deepening
after that -- and compared on identical positions with identical timing.

    python -m benchmark.harness               # all positions, depth 3
    python -m benchmark.harness 4             # all positions, depth 4
    python -m benchmark.harness 4 KQK KRK     # just those two
    python -m benchmark.harness compare 4     # all three algorithms
    python -m benchmark.harness horizon       # horizon effect, with and without
"""

import functools
import time
from dataclasses import dataclass
from typing import Callable, Optional

import chess

from benchmark.positions import ALL_POSITIONS, CONTACT_POSITIONS, POSITIONS
from engine.search import mate_in, search, search_alphabeta, search_ordered, search_q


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
        return chess.Board(ALL_POSITIONS[self.name]).san(self.move)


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
    return run(chess.Board(ALL_POSITIONS[name]), search_fn, depth, name)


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


ALGORITHMS = [
    ("minimax", search),
    ("alpha-beta", search_alphabeta),
    ("ordered", functools.partial(search_ordered, use_captures=True,
                                  use_killers=True, use_checks=True)),
]


def compare(depth: int = 3, names=None) -> None:
    """Every algorithm on identical positions, node counts side by side.

    The `score` column is the verification that matters. Pruning and ordering
    are allowed to change how long the answer takes and which of several
    equally-good moves comes back; they are not allowed to change the score.
    A "DIFFER" there is a bug. A differing move with an equal score is not.
    """
    labels = [n for n, _ in ALGORITHMS]
    header = f"{'position':22}" + "".join(f"{l:>12}" for l in labels) + f"{'ord saved':>11}{'score':>9}"
    print(f"depth {depth}")
    print(header)
    print("-" * len(header))
    totals = {l: 0 for l in labels}
    for name in (names or POSITIONS):
        results = [(l, run_position(name, fn, depth)) for l, fn in ALGORITHMS]
        for l, r in results:
            totals[l] += r.nodes
        scores = {r.score for _, r in results}
        agree = "ok" if len(scores) == 1 else "DIFFER"
        base, best = results[1][1].nodes, results[-1][1].nodes
        row = f"{name:22}" + "".join(f"{r.nodes:12,d}" for _, r in results)
        print(row + f"{1 - best / base:10.1%}{agree:>9}")
    print("-" * len(header))
    print(f"{'TOTAL':22}" + "".join(f"{totals[l]:12,d}" for l in labels)
          + f"{1 - totals[labels[-1]] / totals[labels[1]]:10.1%}")


def horizon(depth_range=(1, 2, 3, 4), names=None) -> None:
    """Show the horizon effect as a controlled before-and-after.

    Same position, same depth, same ordering; the only difference is whether
    leaves are depth-0 positions or quiet ones. The `score` columns are the
    point: without quiescence the engine reports a score it cannot justify,
    because it is counting material it is about to lose.
    """
    for name in (names or CONTACT_POSITIONS):
        fen = ALL_POSITIONS[name]
        board = chess.Board(fen)
        ref_move, ref_score, _ = search_q(chess.Board(fen), 6, quiescence=True)
        print()
        print(f"{name}  ({fen})")
        print(f"  reference, depth 6 with quiescence: {board.san(ref_move)} {ref_score:+d}")
        print(f"  {'depth':>5} | {'fixed-depth':>12} {'score':>7} | "
              f"{'quiescence':>12} {'score':>7} | verdict")
        for d in depth_range:
            m1, s1, _ = search_q(chess.Board(fen), d, quiescence=False)
            m2, s2, _ = search_q(chess.Board(fen), d, quiescence=True)
            if m1 != ref_move and m2 == ref_move:
                verdict = "horizon effect, fixed by quiescence"
            elif m1 != ref_move:
                verdict = "both disagree with reference"
            else:
                verdict = "-"
            print(f"  {d:5d} | {board.san(m1):>12} {s1:+7d} | "
                  f"{board.san(m2):>12} {s2:+7d} | {verdict}")


def branching_factor(nodes: int, depth: int) -> float:
    """Effective branching factor: the b for which a uniform b-ary tree of this
    depth would hold this many nodes. The number alpha-beta is supposed to pull
    from b toward sqrt(b)."""
    return nodes ** (1.0 / depth)


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if args and args[0] == "horizon":
        rest = [a for a in args[1:] if not a.isdigit()]
        horizon(names=rest or None)
        raise SystemExit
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
