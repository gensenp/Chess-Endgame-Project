"""Zobrist hashing: a 64-bit fingerprint for a chess position.

The idea is one random 64-bit number per (piece, colour, square), plus one
for "Black to move", plus one per castling right and en-passant file. The
hash of a position is the XOR of the numbers for everything true about it.

XOR is what makes this worth doing. It is its own inverse, so a move can
update the hash incrementally -- XOR out the piece on its old square, XOR
it in on its new one -- instead of rescanning the board. The hash of a
position reached by 1.e4 e5 2.Nf3 is then bit-identical to the hash of the
same position reached by 1.Nf3 e5 2.e4, which is exactly the property a
transposition table needs: two different move orders that arrive at one
position must agree on its name.

This module computes the hash from scratch rather than incrementally.
That is the slower choice and a deliberate one: these are endgames with
three to five pieces, so a full rescan is a handful of XORs, and doing it
this way keeps the hashing independent of engine.search -- the search does
not have to thread hash updates through push/pop to stay correct. The
incremental version is the obvious optimisation if this ever ran on
middlegame positions with 32 pieces on the board.

Collisions are possible and not defended against here. With 64 bits and
the tree sizes in this project (a few million positions at most), the
probability of any collision at all is on the order of 1e-7. The
transposition table stores the full key and compares it on probe, so a
collision would have to survive a 64-bit equality check.
"""

import random

import chess

# Fixed seed: the same position must hash the same on every run, or node
# counts stop being reproducible between benchmark runs.
_rng = random.Random(0x5EED_C4100)


def _rand64() -> int:
    return _rng.getrandbits(64)


# [colour][piece_type][square]. piece_type is 1..6 (chess.PAWN..chess.KING),
# so index 0 is left unused rather than fiddling with offsets at lookup time.
_PIECE_KEYS = [[[_rand64() for _ in range(64)] for _ in range(7)] for _ in range(2)]

_BLACK_TO_MOVE = _rand64()
_CASTLING_KEYS = [_rand64() for _ in range(4)]   # K, Q, k, q
_EP_FILE_KEYS = [_rand64() for _ in range(8)]


def zobrist_hash(board: chess.Board) -> int:
    """Return the 64-bit Zobrist key of `board`.

    Two positions get the same key exactly when they have the same pieces
    on the same squares, the same side to move, the same castling rights
    and the same en-passant possibility -- which is the definition of "the
    same position" for search purposes.
    """
    key = 0

    for square, piece in board.piece_map().items():
        key ^= _PIECE_KEYS[int(piece.color)][piece.piece_type][square]

    if board.turn == chess.BLACK:
        key ^= _BLACK_TO_MOVE

    if board.has_kingside_castling_rights(chess.WHITE):
        key ^= _CASTLING_KEYS[0]
    if board.has_queenside_castling_rights(chess.WHITE):
        key ^= _CASTLING_KEYS[1]
    if board.has_kingside_castling_rights(chess.BLACK):
        key ^= _CASTLING_KEYS[2]
    if board.has_queenside_castling_rights(chess.BLACK):
        key ^= _CASTLING_KEYS[3]

    # Only when the capture is actually available: python-chess sets
    # ep_square whenever a pawn double-steps, but two positions that
    # differ only in an en-passant capture nobody can make are the same
    # position, and hashing them apart would lose transpositions.
    if board.ep_square is not None and board.has_legal_en_passant():
        key ^= _EP_FILE_KEYS[chess.square_file(board.ep_square)]

    return key
