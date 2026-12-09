# Chess Endgame Project

A depth-limited game-tree search over chess endgames, built to measure what
search depth costs and what it buys. The search is the assignment; the
evaluation and the benchmark harness exist to give it something to search
and something to be measured by.

## Layout

```
engine/
  evaluate.py     static evaluation: material + piece-square tables
  search.py       minimax, alpha-beta, move ordering, quiescence search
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

Piece-square tables are implemented, and the experiment they were added for
confirms the hypothesis: move ordering went from saving **9.1%** to saving
**50.9%** on the same positions with the same ordering code, purely because
the evaluation can now tell leaves apart (1 distinct leaf value per position
became 21-31).

Quiescence search is implemented, and with it the horizon effect is
reproducible on demand. In `horizon_queen`, a depth-1 fixed-depth search
plays `Qxd4+` and scores the position **+845** when the truth is +365: it is
a queen up at its horizon and never sees `Kxd4`. Quiescence at the same depth
plays `Qf3` and scores +345.

```
horizon_queen  (8/8/8/2k5/3r4/8/8/3QK3 w - - 0 1)
  reference, depth 6 with quiescence: Qf3 +365
  depth |  fixed-depth   score |   quiescence   score | verdict
      1 |        Qxd4+    +845 |          Qf3    +345 | horizon effect, fixed by quiescence
      2 |         Qh5+    +335 |          Qf3    +340 | horizon effect, fixed by quiescence
      3 |          Qf3    +370 |          Qf3    +370 | -
```

It costs 1.55x the nodes on the bare endgames and 2.05x on contact material
at depth 4. Note that it is *not* free even where no capture exists at the
root: captures still arise deeper in the tree, which is why the bare
endgames pay 1.55x rather than 1.00x.

Not done yet: iterative deepening, transposition tables, MCTS, the notebook.

### Two things the PST result complicates

**The old alpha-beta node counts were flattered by the flat evaluation.**
Unordered alpha-beta expands *more* nodes with PSTs (102,985 -> 238,476 at
depth 5) rather than fewer. With a flat evaluation every sibling ties, and
`value >= beta` fires on equality, so a large share of the old cutoffs were
ties rather than refutations. Pruning against a constant function is not the
same phenomenon as pruning against a real one.

**PSTs did not fix the thing they were supposed to fix.** `KPK` is won and
`KPK_draw` is drawn, and after PSTs the search still prefers the drawn one
(+125 against +75). A piece-square table is a sum of independent per-piece
terms, so it cannot represent the opposition, which is a *relation* between
the two kings rather than a property of either king's square. No table over
single squares can express it.

### Known limits

`KPK` (won) and `KPK_draw` (drawn) are still not told apart -- see above.
`KBNK` has a mate about 30 plies away, which no reachable depth finds, so it
still wanders.

The ten bare endgames contain no captures at the root, which is why the five
contact-material positions were added rather than folded into the same dict:
keeping them separate means every node count measured against `POSITIONS`
stays comparable with the figures reported at the milestone.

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
