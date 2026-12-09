"""Static evaluation: material plus piece-square tables.

Unit: centipawns (a pawn is 100). Sign: always from WHITE's point of view,
in every position, no matter whose turn it is. Positive means White is
better. The search expresses whose turn it is by choosing max or min;
evaluate() never looks at board.turn.

Why piece-square tables matter more here than "the engine plays better":
with material alone, every non-terminal leaf in a bare endgame scores
identically -- KQK has exactly one distinct leaf value across 14,922
leaves at depth 4. Alpha-beta prunes a move only once a sibling is known
to be worse, so a flat evaluation makes pruning structurally impossible
and move ordering inert. These tables exist to give the search something
to tell positions apart by.
"""

import chess

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# Every table below is written as the board looks to White, rank 8 on the
# first row and rank 1 on the last, so it can be read as a picture. Index 0
# is a8 and index 63 is h1. python-chess numbers squares the other way
# (0 = a1), which _pst_value() reconciles.

# Pawns: the endgame weighting. Advancement is nearly the whole story,
# because a pawn one square from promotion is worth far more than its 100.
PAWN_PST = [
     0,  0,  0,  0,  0,  0,  0,  0,
    80, 80, 80, 80, 80, 80, 80, 80,
    50, 50, 50, 50, 50, 50, 50, 50,
    30, 30, 30, 30, 30, 30, 30, 30,
    15, 15, 20, 25, 25, 20, 15, 15,
     5,  5, 10, 15, 15, 10,  5,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,
]

# Knights are short-range: on the rim they attack half as many squares.
KNIGHT_PST = [
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50,
]

BISHOP_PST = [
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -20,-10,-10,-10,-10,-10,-10,-20,
]

# Rooks: the 7th rank, and otherwise off the edge files.
ROOK_PST = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
]

QUEEN_PST = [
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
     0,  0,  5,  5,  5,  5,  0, -5,
   -10,  5,  5,  5,  5,  5,  0,-10,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20,
]

# The king table is the one that does the work in this project. It is the
# ENDGAME king table: centre good, edges bad, corners worst. Because the
# table is applied to both kings with opposite signs, one table buys both
# halves of mating technique at once -- it rewards walking your own king
# toward the centre AND driving the enemy king toward the edge, which is
# exactly the KQK and KRK winning method. No separate "drive to edge" term
# is needed.
KING_PST = [
   -50,-40,-30,-20,-20,-30,-40,-50,
   -30,-20,-10,  0,  0,-10,-20,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-30,  0,  0,  0,  0,-30,-30,
   -50,-30,-30,-30,-30,-30,-30,-50,
]

PIECE_SQUARE_TABLES = {
    chess.PAWN: PAWN_PST,
    chess.KNIGHT: KNIGHT_PST,
    chess.BISHOP: BISHOP_PST,
    chess.ROOK: ROOK_PST,
    chess.QUEEN: QUEEN_PST,
    chess.KING: KING_PST,
}


def _pst_value(piece: chess.Piece, square: int) -> int:
    """Look up one piece's positional bonus, from White's point of view.

    The tables are written rank 8 first; python-chess numbers a1 as 0. For a
    White piece the square is flipped (`square ^ 56`, which is
    chess.square_mirror) to index the picture. For a Black piece the flip is
    already what mirroring the board does, so the raw square indexes it --
    a Black king on a1 scores like a White king on a8.
    """
    table = PIECE_SQUARE_TABLES[piece.piece_type]
    if piece.color == chess.WHITE:
        return table[square ^ 56]
    return table[square]


def material(board: chess.Board) -> int:
    """White's material minus Black's, in centipawns."""
    score = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUES[piece.piece_type]
        score += value if piece.color == chess.WHITE else -value
    return score


def piece_square(board: chess.Board) -> int:
    """The positional term alone, White minus Black."""
    score = 0
    for square, piece in board.piece_map().items():
        value = _pst_value(piece, square)
        score += value if piece.color == chess.WHITE else -value
    return score


def evaluate(board: chess.Board) -> int:
    """Score the position from White's point of view, in centipawns.

    One pass over piece_map() for both terms, since the search calls this at
    every leaf and it is the hottest function in the program.
    """
    score = 0
    for square, piece in board.piece_map().items():
        value = PIECE_VALUES[piece.piece_type] + _pst_value(piece, square)
        score += value if piece.color == chess.WHITE else -value
    return score
