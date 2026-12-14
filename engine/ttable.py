"""A transposition table: cache search results by position, not by path.

The motivation is that a game tree is not actually a tree. 1.Kd2 Kd5 2.Ke3
and 1.Ke3 Kd5 2.Kd2 reach the same position, and a plain alpha-beta search
expands it twice, along with everything underneath it. In an endgame, where
the pieces shuffle around a small board, the same position can be reached
dozens of ways. Hashing the position (engine/zobrist.py) and remembering
what the search already concluded about it turns the tree back into the
graph it really is.

What makes this more delicate than an ordinary memo table is that
alpha-beta does not always learn a position's exact value. When a branch
cuts off, the search has proved only a bound: "this is at least 300" or
"this is at most 300". Storing that as if it were exact would corrupt
later searches. So every entry carries a flag saying which of the three it
is, and a probe can only reuse an entry when the bound it holds is strong
enough to answer the question being asked now.

The other subtlety is mate scores. engine.search scores a mate as
+/-(MATE_SCORE - ply), which is measured from the ROOT of the search. The
same position reached at a different ply would need a different number, so
scores near mate are converted to a distance from the current node before
being stored and converted back on the way out.
"""

from engine.zobrist import zobrist_hash

# Flags. The value is exact, or it is a bound in one direction.
EXACT = 0
LOWER = 1    # true value is >= the stored value (search failed high)
UPPER = 2    # true value is <= the stored value (search failed low)

# Scores at least this large are mates rather than evaluations, and need
# the ply correction below. engine.search.MATE_SCORE is 10000 and no
# evaluation in this project comes close to 9000.
MATE_BOUND = 9_000


class TTStats:
    """Counters, so the table can be measured rather than assumed to help."""

    def __init__(self) -> None:
        self.probes = 0        # lookups attempted
        self.hits = 0          # key matched and the entry was deep enough
        self.cutoffs = 0       # hits that answered the question outright
        self.stores = 0
        self.overwrites = 0    # a slot already holding a DIFFERENT position
        self.rejected = 0      # stores refused because the slot was deeper

    @property
    def hit_rate(self) -> float:
        return self.hits / self.probes if self.probes else 0.0

    def __repr__(self) -> str:
        return (f"TTStats(probes={self.probes:,}, hits={self.hits:,}, "
                f"cutoffs={self.cutoffs:,}, hit_rate={self.hit_rate:.1%})")


class TranspositionTable:
    """Fixed-size, direct-mapped, depth-preferred.

    Direct-mapped means a position's key picks exactly one slot, so there
    is no bucket to search and no memory growth. Two positions that land
    on the same slot simply compete for it, which is why every entry
    stores its full 64-bit key: a probe compares keys and treats a
    mismatch as a miss, so a collision costs a cache slot, never
    correctness.

    Depth-preferred means a deeper result is not thrown away for a
    shallower one. A result from a depth-6 subtree cost far more to
    compute and answers more questions than a depth-2 one.
    """

    def __init__(self, size_mb_equivalent: int = 20) -> None:
        # Power of two so the index is a mask rather than a modulo.
        self.size = 1 << size_mb_equivalent
        self.mask = self.size - 1
        self.table = [None] * self.size
        self.stats = TTStats()

    def clear(self) -> None:
        self.table = [None] * self.size
        self.stats = TTStats()

    # -- mate-score correction ------------------------------------------
    #
    # Stored scores are "distance from THIS node"; search scores are
    # "distance from the root". The two differ by ply.

    @staticmethod
    def _to_table(value: int, ply: int) -> int:
        if value > MATE_BOUND:
            return value + ply
        if value < -MATE_BOUND:
            return value - ply
        return value

    @staticmethod
    def _from_table(value: int, ply: int) -> int:
        if value > MATE_BOUND:
            return value - ply
        if value < -MATE_BOUND:
            return value + ply
        return value

    # -- the two operations ----------------------------------------------

    def probe(self, board, depth: int, alpha: int, beta: int, ply: int):
        """Return (value, move) where value is None if the entry cannot answer.

        A hit still returns its stored move even when the value is
        unusable: an entry that was too shallow to trust still names the
        move that was best last time, which is the single most valuable
        move-ordering hint there is.
        """
        self.stats.probes += 1
        key = zobrist_hash(board)
        entry = self.table[key & self.mask]

        if entry is None or entry[0] != key:
            return None, None

        _, e_depth, e_value, e_flag, e_move = entry

        if e_depth < depth:
            # Searched less deeply than we need now. The value is not
            # trustworthy at this depth, but the move still orders well.
            return None, e_move

        self.stats.hits += 1
        value = self._from_table(e_value, ply)

        if e_flag == EXACT:
            self.stats.cutoffs += 1
            return value, e_move
        if e_flag == LOWER and value >= beta:
            self.stats.cutoffs += 1
            return value, e_move
        if e_flag == UPPER and value <= alpha:
            self.stats.cutoffs += 1
            return value, e_move

        # Right position, deep enough, but the bound points the wrong way
        # to settle this window.
        return None, e_move

    def store(self, board, depth: int, value: int, flag: int, move, ply: int) -> None:
        key = zobrist_hash(board)
        index = key & self.mask
        entry = self.table[index]

        if entry is not None:
            if entry[0] == key:
                if entry[1] > depth:
                    self.stats.rejected += 1
                    return
            else:
                if entry[1] > depth:
                    self.stats.rejected += 1
                    return
                self.stats.overwrites += 1

        self.table[index] = (key, depth, self._to_table(value, ply), flag, move)
        self.stats.stores += 1
