# Chess Endgame Project

A depth-limited game-tree search over chess endgames, built to measure what
search depth costs and what it buys. The search is the assignment; the
evaluation and the benchmark harness exist to give it something to search
and something to be measured by.

## Layout

```
engine/
  evaluate.py     static evaluation (material now, piece-square tables next)
  search.py       minimax, alpha-beta, and alpha-beta with move ordering
benchmark/
  positions.py    the named FEN test set
  harness.py      runs a search function, returns move / score / nodes / time
notebook.ipynb    the deliverable write-up (not written yet)
```

## Setup

```
pip install -r requirements.txt
```

Needs Python 3.8+. Tested on 3.14 with python-chess 1.11.2.

## Running it

Print the test set and eyeball every board:

```
python -m benchmark.positions
```

Benchmark every position at depth 3:

```
python -m benchmark.harness            # depth 3, all positions
python -m benchmark.harness 4          # depth 4, all positions
python -m benchmark.harness 4 KQK      # depth 4, one position
python -m benchmark.harness compare 4  # all three algorithms, node counts
```

From Python:

```python
import chess
from benchmark.harness import run
from engine.search import search

result = run(chess.Board("8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1"), search, depth=3)
print(result.move, result.score, result.nodes, result.seconds)
```

## Conventions

Two rules hold everywhere, and most sign bugs come from breaking one of them:

- **Scores are centipawns from White's point of view**, in every function, no
  matter whose turn it is. A pawn is 100. Positive means White is better.
  `evaluate()` never looks at `board.turn`; the search expresses whose turn it
  is by choosing `max()` or `min()`, not by negating.
- **Mate scores are distance-scaled.** A mate `ply` half-moves away scores
  `±(10000 - ply)`, so a mate in 1 beats a mate in 5. Without this every mate
  scores an identical ±10000, and the engine will announce a forced win and
  then shuffle pieces forever instead of delivering it.

A search function is anything with the signature
`search_fn(board, depth) -> (move, score, nodes)`. The harness only knows
about that signature, so alpha-beta can be dropped in beside minimax and
compared on identical positions.

## Status

Working: material evaluation, minimax with a depth cutoff, alpha-beta, node
counting, terminal handling (checkmate distance-scaled, stalemate and draws
at 0), and the timing harness. Verified that the board is left unmodified
after a search, that the search is deterministic, that mate scores carry the
right sign for both colours, and that alpha-beta returns the identical move
and score as minimax on all 10 positions at depths 1-5.

Headline numbers (10 positions, totals):

| depth | minimax nodes | alpha-beta nodes | saved | speedup |
|------:|--------------:|-----------------:|------:|--------:|
| 3 | 12,176 | 4,456 | 63.4% | 2.7x |
| 4 | 68,625 | 8,682 | 87.3% | 7.9x |
| 5 | 1,243,046 | 102,985 | 91.7% | 12.1x |

Move ordering (MVV-LVA, killer moves, checks-first) is implemented and
returns the same score as minimax at every depth, but buys only 8-9% on this
test set. The reason is in "Known limits" below and it is the most useful
result so far.

Not done yet: piece-square tables, iterative deepening, quiescence search,
transposition tables, MCTS, and the notebook.

### Known limits

Material-only evaluation cannot tell `KPK` (won) from `KPK_draw` (drawn) --
both report +100 -- because the difference is the opposition, not the
material. `KBNK` has a mate about 30 plies away, which plain minimax will
never reach, so it returns a flat +600 and wanders. Both are in the test set
on purpose: they are what the next evaluation change has to fix.

Alpha-beta here searches moves in whatever order `board.legal_moves` yields,
which is close to arbitrary. Measured effective branching factor drops from
about 11-13 to about 5-7 -- roughly b/2, not the b -> sqrt(b) that perfect
ordering would give (~3.2 here).

Move ordering does *not* close that gap here, and the reason is the
evaluation function rather than the ordering code. A material-only
evaluation assigns the **same score to every non-terminal leaf** in a bare
endgame: of KQK's 14,922 leaves at depth 4, 14,582 score exactly +900 and
the rest are terminal. KRK and KPK likewise have exactly one distinct leaf
value. Alpha-beta prunes a move only once a sibling is known to be better,
so when every line evaluates identically there is nothing to find early and
no ordering can help.

The controlled comparison is `KRKP`, the one position whose evaluation takes
8 distinct leaf values because captures change the material. Identical
ordering code there saves 50-58%, rising with depth, against 8-9% everywhere
else:

| position | depth 4 | depth 5 | depth 6 |
|---|---|---|---|
| all ten (total) | 7.6% | 9.1% | 9.4% |
| `KRKP` alone | 50.1% | 55.3% | 58.3% |

So move ordering is bounded by how well the evaluation function
discriminates between positions. Piece-square tables are not only a strength
improvement; they are what makes ordering and pruning work at all here.
