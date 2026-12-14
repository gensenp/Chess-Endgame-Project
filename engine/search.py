"""Depth-limited minimax over chess positions.

Scores are centipawns from WHITE's point of view, exactly like
evaluate(). White is the maximising player and Black is the minimising
player in every function here, which is why nothing ever needs to negate
a returned score -- the perspective is fixed, and only the choice of
max() vs min() changes with the side to move.

Alpha-beta goes in this file next; minimax is deliberately left intact
so the two can be benchmarked against each other on identical positions.
"""

import chess

from engine.evaluate import evaluate

# Comfortably larger than any material score the evaluation can produce
# (the most material one side can hold is about 10 300 in theory, but in
# these endgames it never exceeds a few thousand), so a mate always
# outranks a merely winning position.
MATE_SCORE = 10_000


class SearchStats:
    """Mutable node counter threaded down the recursion.

    A plain int cannot work here -- Python ints are immutable, so an
    increment inside a recursive call would never be seen by the caller.
    An attribute on a shared object is the smallest thing that does.
    """

    def __init__(self) -> None:
        self.nodes = 0

    def __repr__(self) -> str:
        return f"SearchStats(nodes={self.nodes})"


def terminal_score(board: chess.Board, ply: int) -> int:
    """Score a position that board.is_game_over() has already accepted.

    `ply` is the distance in half-moves from the root of this search, and
    it is what makes the engine prefer mating *sooner*. Without it every
    forced mate scores an identical +10000, so a mate in 1 and a mate in
    5 look the same, the engine picks whichever it happened to try first,
    and in KQK you watch it shuffle the queen around forever while
    "winning". Subtracting ply makes the quicker mate strictly better.

    Checkmate is scored for the side to move, which is the side that has
    just been mated -- so a checkmate with White to move is terrible for
    White. Everything else that ends a game (stalemate, insufficient
    material, repetition, the move counters) is a draw and scores 0.
    """
    if board.is_checkmate():
        if board.turn == chess.WHITE:
            return -(MATE_SCORE - ply)   # White is mated
        return MATE_SCORE - ply          # Black is mated
    return 0                             # stalemate / draw


def minimax(board: chess.Board, depth: int, stats: SearchStats, ply: int = 0) -> int:
    """Return the minimax value of `board`, searching `depth` more plies.

    White maximises, Black minimises. The board is left exactly as it was
    found: every push() below has a matching pop(), including on the
    paths that update the best score.
    """
    stats.nodes += 1

    # Game over is checked before the depth cutoff. Backwards and a
    # checkmate at the horizon gets scored as a quiet +900 material edge
    # instead of a win, which is the whole game.
    if board.is_game_over():
        return terminal_score(board, ply)
    if depth == 0:
        return evaluate(board)

    if board.turn == chess.WHITE:
        best = -MATE_SCORE * 2
        for move in board.legal_moves:
            board.push(move)
            score = minimax(board, depth - 1, stats, ply + 1)
            board.pop()
            if score > best:
                best = score
        return best

    best = MATE_SCORE * 2
    for move in board.legal_moves:
        board.push(move)
        score = minimax(board, depth - 1, stats, ply + 1)
        board.pop()
        if score < best:
            best = score
    return best


def search(board: chess.Board, depth: int):
    """Pick a move for the side to move.

    Returns (move, score, nodes). `move` is None only when the position
    is already over. The root is split out from minimax() because
    minimax() returns a score and the root has to remember which move
    produced it.

    The board passed in is not modified.
    """
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")

    stats = SearchStats()
    stats.nodes += 1                      # the root counts as a node too
    board = board.copy()                  # never mutate the caller's board

    if board.is_game_over():
        return None, terminal_score(board, 0), stats.nodes

    white_to_move = board.turn == chess.WHITE
    best_move = None
    best_score = -MATE_SCORE * 2 if white_to_move else MATE_SCORE * 2

    for move in board.legal_moves:
        board.push(move)
        score = minimax(board, depth - 1, stats, ply=1)
        board.pop()
        # Strict comparison keeps the first move found at a given score,
        # which makes the search deterministic across runs.
        if (white_to_move and score > best_score) or (
            not white_to_move and score < best_score
        ):
            best_score, best_move = score, move

    return best_move, best_score, stats.nodes


def mate_in(score: int):
    """Translate a search score into "mate in N moves", or None.

    MATE_SCORE - ply is a mate `ply` half-moves away; N full moves is
    ply rounded up over two. Returns a positive N if White is mating and
    a negative N if Black is.
    """
    if abs(score) <= MATE_SCORE - 1000:
        return None
    ply = MATE_SCORE - abs(score)
    moves = (ply + 1) // 2
    return moves if score > 0 else -moves


# ---------------------------------------------------------------------------
# Alpha-beta
# ---------------------------------------------------------------------------
#
# Same game tree, same values, fewer nodes. The structure below deliberately
# mirrors minimax() line for line so that a node-count comparison between the
# two is measuring pruning and nothing else.
#
# The invariant: alpha is the best score White can already guarantee somewhere
# above this node, beta is the best Black can already guarantee. If they ever
# cross, the player who moved into this node would never have allowed it, so
# whatever is left here cannot affect the root and the loop can stop.
#
# This follows the AIMA 4e 5.3 formulation: on a cutoff it returns the value
# that caused the cutoff, which may lie outside [alpha, beta]. That is a
# *bound*, not an exact score -- true for alpha-beta generally, and the reason
# a transposition table has to record whether a stored score was exact or
# merely a bound.

INFINITY = MATE_SCORE * 2


def alphabeta(
    board: chess.Board,
    depth: int,
    stats: SearchStats,
    ply: int = 0,
    alpha: int = -INFINITY,
    beta: int = INFINITY,
) -> int:
    """Return the minimax value of `board`, pruning branches that cannot matter.

    Returns exactly what minimax() returns for the same board and depth --
    pruning changes the cost, never the answer.
    """
    stats.nodes += 1

    if board.is_game_over():
        return terminal_score(board, ply)
    if depth == 0:
        return evaluate(board)

    if board.turn == chess.WHITE:
        value = -INFINITY
        for move in board.legal_moves:
            board.push(move)
            score = alphabeta(board, depth - 1, stats, ply + 1, alpha, beta)
            board.pop()
            if score > value:
                value = score
            if value >= beta:
                return value        # beta cutoff: Black had a better option already
            if value > alpha:
                alpha = value
        return value

    value = INFINITY
    for move in board.legal_moves:
        board.push(move)
        score = alphabeta(board, depth - 1, stats, ply + 1, alpha, beta)
        board.pop()
        if score < value:
            value = score
        if value <= alpha:
            return value            # alpha cutoff: White had a better option already
        if value < beta:
            beta = value
    return value


def search_alphabeta(board: chess.Board, depth: int):
    """Alpha-beta root. Same (move, score, nodes) contract as search().

    No cutoff is attempted at the root: there is no shallower sibling to prune
    against, so alpha/beta are only ever *tightened* here, never tested. The
    tie-break is the same strict comparison search() uses, which is what makes
    the two return the identical move and not merely an identical score.
    """
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")

    stats = SearchStats()
    stats.nodes += 1
    board = board.copy()

    if board.is_game_over():
        return None, terminal_score(board, 0), stats.nodes

    white_to_move = board.turn == chess.WHITE
    best_move = None
    alpha, beta = -INFINITY, INFINITY
    best_score = -INFINITY if white_to_move else INFINITY

    for move in board.legal_moves:
        board.push(move)
        score = alphabeta(board, depth - 1, stats, 1, alpha, beta)
        board.pop()
        if white_to_move:
            if score > best_score:
                best_score, best_move = score, move
                alpha = max(alpha, best_score)
        else:
            if score < best_score:
                best_score, best_move = score, move
                beta = min(beta, best_score)

    return best_move, best_score, stats.nodes


# ---------------------------------------------------------------------------
# Move ordering
# ---------------------------------------------------------------------------
#
# Alpha-beta prunes a sibling only once something better is already known, so
# everything depends on meeting the good move early. Unordered, this engine
# reaches an effective branching factor of about 5-6 where the sqrt(b) bound
# predicts about 3.2; ordering is the attempt to close that gap.
#
# Three heuristics, measurable separately so each can be shown to earn its
# place (or not):
#
#   captures  MVV-LVA -- try taking the most valuable victim with the least
#             valuable attacker first. Standard, and worth almost nothing on
#             THIS test set, because none of the endgame positions contains a
#             single legal capture. Implemented anyway, since it costs little
#             and the contact-material positions will need it.
#   killers   Two quiet moves per ply that caused a cutoff in a sibling node.
#             A move that refuted one line usually refutes its neighbours.
#   checks    Forcing moves, tried before other quiet moves. Not in the
#             original plan, added because in a mating endgame nearly every
#             good move is a check and the other two heuristics are close to
#             silent here.

from engine.evaluate import PIECE_VALUES

# Ordering bands, far enough apart that no within-band score can cross them.
_CAPTURE_BASE = 1_000_000
_PROMO_BASE = 900_000
_KILLER_1 = 800_000
_KILLER_2 = 700_000
_CHECK_BASE = 600_000

MAX_PLY = 64


class Killers:
    """Two killer moves per ply.

    Two rather than one because the best quiet refutation is often not unique,
    and keeping a second slot costs nothing. A new killer displaces the older
    one instead of overwriting the better one.
    """

    def __init__(self, max_ply: int = MAX_PLY) -> None:
        self.table = [[None, None] for _ in range(max_ply)]

    def add(self, ply: int, move: chess.Move) -> None:
        if ply >= len(self.table):
            return
        slot = self.table[ply]
        if slot[0] != move:
            slot[1] = slot[0]
            slot[0] = move

    def get(self, ply: int):
        return self.table[ply] if ply < len(self.table) else (None, None)


def mvv_lva(board: chess.Board, move: chess.Move) -> int:
    """Most Valuable Victim - Least Valuable Attacker.

    Capturing a queen with a pawn is tried before capturing a pawn with a
    queen: the first is far more likely to be good, and trying it first is
    what makes the cutoff happen early.
    """
    attacker = board.piece_type_at(move.from_square)
    victim = board.piece_type_at(move.to_square)
    if victim is None:                      # en passant: the victim is a pawn
        victim = chess.PAWN
    return PIECE_VALUES[victim] * 10 - PIECE_VALUES[attacker]


def order_moves(
    board: chess.Board,
    moves: list,
    ply: int,
    killers=None,
    use_captures: bool = True,
    use_killers: bool = True,
    use_checks: bool = False,
) -> list:
    """Sort `moves` best-first. The sort is stable, so moves that score equally
    keep python-chess's generation order and the search stays deterministic."""
    k1 = k2 = None
    if use_killers and killers is not None:
        k1, k2 = killers.get(ply)

    def score(move: chess.Move) -> int:
        if use_captures and board.is_capture(move):
            return _CAPTURE_BASE + mvv_lva(board, move)
        if move.promotion:
            return _PROMO_BASE + PIECE_VALUES[move.promotion]
        if use_killers:
            if move == k1:
                return _KILLER_1
            if move == k2:
                return _KILLER_2
        if use_checks and board.gives_check(move):
            return _CHECK_BASE
        return 0

    return sorted(moves, key=score, reverse=True)


def alphabeta_ordered(
    board: chess.Board,
    depth: int,
    stats: SearchStats,
    ply: int = 0,
    alpha: int = -INFINITY,
    beta: int = INFINITY,
    killers=None,
    opts: dict = None,
) -> int:
    """Alpha-beta with the move ordering above. Same value as minimax, always.

    The move it eventually picks at the root may differ from minimax's when
    several moves share the best score, because ordering changes which of them
    is examined first. That is not an error -- see search_ordered().
    """
    stats.nodes += 1
    opts = opts or {}

    if board.is_game_over():
        return terminal_score(board, ply)
    if depth == 0:
        return evaluate(board)

    moves = order_moves(board, list(board.legal_moves), ply, killers, **opts)

    if board.turn == chess.WHITE:
        value = -INFINITY
        for move in moves:
            board.push(move)
            score = alphabeta_ordered(board, depth - 1, stats, ply + 1, alpha, beta, killers, opts)
            board.pop()
            if score > value:
                value = score
            if value >= beta:
                # Only quiet moves become killers. A capture is already sorted
                # high by MVV-LVA, so storing it would waste a slot.
                if killers is not None and not board.is_capture(move):
                    killers.add(ply, move)
                return value
            if value > alpha:
                alpha = value
        return value

    value = INFINITY
    for move in moves:
        board.push(move)
        score = alphabeta_ordered(board, depth - 1, stats, ply + 1, alpha, beta, killers, opts)
        board.pop()
        if score < value:
            value = score
        if value <= alpha:
            if killers is not None and not board.is_capture(move):
                killers.add(ply, move)
            return value
        if value < beta:
            beta = value
    return value


def search_ordered(board: chess.Board, depth: int, **opts):
    """Alpha-beta with move ordering. Returns (move, score, nodes).

    `opts` selects which heuristics are active (use_captures, use_killers,
    use_checks), so each can be measured on its own rather than assumed to
    help.

    On verification: this returns the same SCORE as minimax, but not
    necessarily the same MOVE. When several moves share the best score --
    routine in a won endgame, where many moves preserve the win -- the one
    returned is whichever was examined first, and ordering changes that. The
    right check is that the scores agree, not the moves.
    """
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")

    stats = SearchStats()
    stats.nodes += 1
    board = board.copy()

    if board.is_game_over():
        return None, terminal_score(board, 0), stats.nodes

    killers = Killers()
    white_to_move = board.turn == chess.WHITE
    best_move = None
    alpha, beta = -INFINITY, INFINITY
    best_score = -INFINITY if white_to_move else INFINITY

    for move in order_moves(board, list(board.legal_moves), 0, killers, **opts):
        board.push(move)
        score = alphabeta_ordered(board, depth - 1, stats, 1, alpha, beta, killers, opts)
        board.pop()
        if white_to_move:
            if score > best_score:
                best_score, best_move = score, move
                alpha = max(alpha, best_score)
        else:
            if score < best_score:
                best_score, best_move = score, move
                beta = min(beta, best_score)

    return best_move, best_score, stats.nodes


# ---------------------------------------------------------------------------
# Quiescence search
# ---------------------------------------------------------------------------
#
# A fixed depth cutoff stops wherever the counter runs out, including halfway
# through an exchange. Evaluating there is meaningless: the side that just
# captured looks a rook up, and the recapture sitting one ply past the horizon
# is invisible. That is the horizon effect, and it makes a deeper search
# sometimes play worse than a shallower one.
#
# The fix is to stop only at QUIET positions. At depth 0, instead of calling
# evaluate(), keep searching -- but captures only -- until no captures remain.
#
# The "stand pat" idea is what makes this terminate and stay sound. The side
# to move is not obliged to capture, so the static evaluation is a floor on
# what they can achieve (a ceiling, for the minimising side). If that floor
# already beats beta, the node cuts off without generating anything.

MAX_QDEPTH = 8


def quiesce(
    board: chess.Board,
    alpha: int,
    beta: int,
    stats: SearchStats,
    ply: int = 0,
    qdepth: int = 0,
) -> int:
    """Search captures only, until the position is quiet. Returns a score.

    Capture sequences are finite, so this terminates on its own; MAX_QDEPTH is
    a guard against pathological positions rather than a correctness
    requirement.
    """
    stats.nodes += 1

    if board.is_game_over():
        return terminal_score(board, ply)

    stand_pat = evaluate(board)
    if qdepth >= MAX_QDEPTH:
        return stand_pat

    captures = [m for m in board.generate_legal_captures()]
    if not captures:
        return stand_pat
    captures.sort(key=lambda m: mvv_lva(board, m), reverse=True)

    if board.turn == chess.WHITE:
        if stand_pat >= beta:
            return stand_pat          # standing pat already refutes this line
        best = stand_pat
        if best > alpha:
            alpha = best
        for move in captures:
            board.push(move)
            score = quiesce(board, alpha, beta, stats, ply + 1, qdepth + 1)
            board.pop()
            if score > best:
                best = score
            if best >= beta:
                return best
            if best > alpha:
                alpha = best
        return best

    if stand_pat <= alpha:
        return stand_pat
    best = stand_pat
    if best < beta:
        beta = best
    for move in captures:
        board.push(move)
        score = quiesce(board, alpha, beta, stats, ply + 1, qdepth + 1)
        board.pop()
        if score < best:
            best = score
        if best <= alpha:
            return best
        if best < beta:
            beta = best
    return best


def alphabeta_q(
    board: chess.Board,
    depth: int,
    stats: SearchStats,
    ply: int = 0,
    alpha: int = -INFINITY,
    beta: int = INFINITY,
    killers=None,
    opts: dict = None,
    quiescence: bool = True,
) -> int:
    """Ordered alpha-beta whose leaves are quiet positions, not depth-0 ones.

    Identical to alphabeta_ordered() except for the single line at depth 0.
    Keeping both lets the horizon effect be demonstrated as a controlled
    before-and-after on the same position at the same depth.
    """
    stats.nodes += 1
    opts = opts or {}

    if board.is_game_over():
        return terminal_score(board, ply)
    if depth == 0:
        return quiesce(board, alpha, beta, stats, ply) if quiescence else evaluate(board)

    moves = order_moves(board, list(board.legal_moves), ply, killers, **opts)

    if board.turn == chess.WHITE:
        value = -INFINITY
        for move in moves:
            board.push(move)
            score = alphabeta_q(board, depth - 1, stats, ply + 1, alpha, beta, killers, opts, quiescence)
            board.pop()
            if score > value:
                value = score
            if value >= beta:
                if killers is not None and not board.is_capture(move):
                    killers.add(ply, move)
                return value
            if value > alpha:
                alpha = value
        return value

    value = INFINITY
    for move in moves:
        board.push(move)
        score = alphabeta_q(board, depth - 1, stats, ply + 1, alpha, beta, killers, opts, quiescence)
        board.pop()
        if score < value:
            value = score
        if value <= alpha:
            if killers is not None and not board.is_capture(move):
                killers.add(ply, move)
            return value
        if value < beta:
            beta = value
    return value


def search_q(board: chess.Board, depth: int, quiescence: bool = True, **opts):
    """Ordered alpha-beta with optional quiescence. Returns (move, score, nodes)."""
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")

    stats = SearchStats()
    stats.nodes += 1
    board = board.copy()
    if board.is_game_over():
        return None, terminal_score(board, 0), stats.nodes

    killers = Killers()
    white = board.turn == chess.WHITE
    best_move = None
    alpha, beta = -INFINITY, INFINITY
    best = -INFINITY if white else INFINITY

    for move in order_moves(board, list(board.legal_moves), 0, killers, **opts):
        board.push(move)
        score = alphabeta_q(board, depth - 1, stats, 1, alpha, beta, killers, opts, quiescence)
        board.pop()
        if white:
            if score > best:
                best, best_move = score, move
                alpha = max(alpha, best)
        else:
            if score < best:
                best, best_move = score, move
                beta = min(beta, best)
    return best_move, best, stats.nodes


# ---------------------------------------------------------------------------
# Transposition table search
# ---------------------------------------------------------------------------
#
# Everything above treats the search space as a tree. It is not: endgame
# pieces shuffle around a small board, so the same position is reached by
# many move orders and alpha-beta re-expands it every time. engine/ttable.py
# caches what the search concluded about a position, keyed by its Zobrist
# hash, so the second arrival can reuse the first one's work.
#
# Two things make this more than a memo table.
#
# First, a cut-off branch yields a BOUND, not a value -- "at least 300" or
# "at most 300" -- so each entry records which of the three it holds and a
# probe may only reuse it when that bound settles the current window.
#
# Second, the stored move is useful even when the stored value is not. An
# entry searched to a shallower depth cannot be trusted for its score, but
# the move it found best is still the best ordering hint available, better
# than MVV-LVA or a killer. That alone prunes a great deal.
#
# Note where the probe sits: AFTER the game-over and depth-0 checks, not
# before them. Terminal positions are never stored, so probing first could
# hand back a cached score for a position that is actually checkmate. The
# cost of that ordering is real -- is_game_over() was already measured at
# 54% of runtime, and the table cannot save any of it.

from engine.ttable import TranspositionTable, EXACT, LOWER, UPPER  # noqa: E402


def alphabeta_tt(
    board: chess.Board,
    depth: int,
    stats: SearchStats,
    tt: TranspositionTable,
    ply: int = 0,
    alpha: int = -INFINITY,
    beta: int = INFINITY,
    killers=None,
    opts: dict = None,
) -> int:
    """Ordered alpha-beta with a transposition table. Same value as minimax."""
    stats.nodes += 1
    opts = opts or {}

    if board.is_game_over():
        return terminal_score(board, ply)
    if depth == 0:
        return evaluate(board)

    alpha_orig, beta_orig = alpha, beta

    cached, tt_move = tt.probe(board, depth, alpha, beta, ply)
    if cached is not None:
        return cached

    moves = order_moves(board, list(board.legal_moves), ply, killers, **opts)
    if tt_move is not None:
        # The table's move goes first whatever the heuristics said. It is
        # the only ordering hint derived from an actual search of this
        # exact position rather than from a general rule about chess.
        try:
            moves.remove(tt_move)
            moves.insert(0, tt_move)
        except ValueError:
            pass    # entry came from a colliding position; ignore its move

    best_move = None

    if board.turn == chess.WHITE:
        value = -INFINITY
        for move in moves:
            board.push(move)
            score = alphabeta_tt(board, depth - 1, stats, tt, ply + 1,
                                 alpha, beta, killers, opts)
            board.pop()
            if score > value:
                value, best_move = score, move
            if value >= beta:
                if killers is not None and not board.is_capture(move):
                    killers.add(ply, move)
                tt.store(board, depth, value, LOWER, move, ply)
                return value
            if value > alpha:
                alpha = value
    else:
        value = INFINITY
        for move in moves:
            board.push(move)
            score = alphabeta_tt(board, depth - 1, stats, tt, ply + 1,
                                 alpha, beta, killers, opts)
            board.pop()
            if score < value:
                value, best_move = score, move
            if value <= alpha:
                if killers is not None and not board.is_capture(move):
                    killers.add(ply, move)
                tt.store(board, depth, value, UPPER, move, ply)
                return value
            if value < beta:
                beta = value

    # No cutoff. Which of the three kinds of result this is depends on
    # where the value landed relative to the window we were GIVEN, not the
    # window as the loop narrowed it. Because scores here are absolute
    # (always White's point of view), this test reads the same at a MAX
    # node and a MIN node.
    if value <= alpha_orig:
        flag = UPPER
    elif value >= beta_orig:
        flag = LOWER
    else:
        flag = EXACT
    tt.store(board, depth, value, flag, best_move, ply)
    return value


def search_tt(board: chess.Board, depth: int, tt: TranspositionTable = None, **opts):
    """Ordered alpha-beta + transposition table. Returns (move, score, nodes).

    Pass an existing `tt` to keep entries across calls (what an engine
    playing a game would do). The default is a fresh table per search,
    which is what the benchmarks use so that a node count measures one
    search rather than whatever happened to be left over from the last.
    """
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")

    if tt is None:
        tt = TranspositionTable()

    stats = SearchStats()
    stats.nodes += 1
    board = board.copy()

    if board.is_game_over():
        return None, terminal_score(board, 0), stats.nodes

    killers = Killers()
    white_to_move = board.turn == chess.WHITE
    best_move = None
    alpha, beta = -INFINITY, INFINITY
    best_score = -INFINITY if white_to_move else INFINITY

    _, tt_move = tt.probe(board, depth, alpha, beta, 0)
    moves = order_moves(board, list(board.legal_moves), 0, killers, **opts)
    if tt_move is not None and tt_move in moves:
        moves.remove(tt_move)
        moves.insert(0, tt_move)

    for move in moves:
        board.push(move)
        score = alphabeta_tt(board, depth - 1, stats, tt, 1, alpha, beta, killers, opts)
        board.pop()
        if white_to_move:
            if score > best_score:
                best_score, best_move = score, move
                alpha = max(alpha, best_score)
        else:
            if score < best_score:
                best_score, best_move = score, move
                beta = min(beta, best_score)

    tt.store(board, depth, best_score, EXACT, best_move, 0)
    return best_move, best_score, stats.nodes
