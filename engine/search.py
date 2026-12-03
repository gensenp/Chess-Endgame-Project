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
