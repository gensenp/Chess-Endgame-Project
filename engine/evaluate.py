"""Static evaluation.

Material only, for now. Piece-square tables are the obvious next step --
see the note at the bottom of the file -- but nothing in the search
depends on how this function gets its number, so it can be swapped out
later without touching search.py.

Unit: centipawns (a pawn is 100). Sign: always from WHITE's point of
view, in every position, no matter whose turn it is. Positive means
White is better. The search is responsible for negating this when it
needs Black's view; evaluate() never looks at board.turn.
"""

import chess

# Standard textbook values. The king is listed at 0 rather than left out
# so that piece_map() lookups can never raise a KeyError -- both kings
# are always on the board, so they cancel out anyway.
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def material(board: chess.Board) -> int:
    """White's material minus Black's, in centipawns.

    piece_map() hands back every occupied square in one call, which is
    much cheaper than scanning 64 squares with piece_at().
    """
    score = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUES[piece.piece_type]
        score += value if piece.color == chess.WHITE else -value
    return score


def evaluate(board: chess.Board) -> int:
    """Score the position from White's point of view, in centipawns.

    This is the function the search calls at a leaf. Right now it is just
    material, so it is completely blind to king activity, opposition and
    pawn advancement -- which is exactly why KPK and KPK_draw both come
    back as +100 and why KBNK looks like a flat +600 forever.

    Next step: add piece-square tables here, keeping the same signature
    and the same White-positive sign convention, so search.py and the
    benchmark harness carry on working unchanged.
    """
    return material(board)
