"""Named FEN test set for the endgame search benchmark.

Every position here is White to move unless the name says otherwise.
Run this file directly to print each board and confirm it is what you
think it is before trusting a benchmark number that came out of it:

    python -m benchmark.positions
"""

POSITIONS = {
    # --- the three from the assignment ---------------------------------
    # King + queen vs lone king. Forced mate, short. The first thing that
    # breaks if mate scores are not distance-scaled: the engine finds a
    # mate but shuffles instead of playing it.
    "KQK": "8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1",

    # King + rook vs lone king. Same idea, longer and narrower: the rook
    # has to cut the king off rather than just walk up to it.
    "KRK": "8/8/8/4k3/8/8/8/R3K3 w - - 0 1",

    # King + pawn vs king. Won only if White takes the opposition; a
    # material-only eval cannot see the difference, so this is the
    # position that shows why the eval needs more than material.
    "KPK": "8/8/8/8/4k3/8/4P3/4K3 w - - 0 1",

    # --- a couple more -------------------------------------------------
    # Qb8# is available immediately, and so are three stalemates (Kf7,
    # Qb3, Qa2). A correct search at any depth >= 1 must return Qb8# and
    # a mate score; a search that mishandles stalemate often picks one of
    # the others, because a 0 looks better than it is.
    "KQK_mate_in_1": "7k/8/6K1/8/8/8/8/1Q6 w - - 0 1",

    # Black king in the corner but not yet mated: Rh8+ is met by Ka7, so
    # White has to bring the king to b6 first. Mate in 2 (3 plies), which
    # means depth 1 and 2 play a pointless king move and only depth 3
    # finds it. The cheapest demonstration that depth is the whole story.
    "KRK_corner": "k7/8/2K5/8/8/8/8/7R w - - 0 1",

    # Dead drawn: the black king is in front of the pawn and cannot be
    # driven out. A material-only eval reports +100 forever, which is the
    # honest failure to point at in the write-up.
    "KPK_draw": "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1",

    # Stalemate trap: the obvious queen move takes the last square away.
    # Catches a search that scores stalemate as a win instead of 0.
    "KQK_stalemate_trap": "7k/8/5K2/8/8/8/8/6Q1 w - - 0 1",

    # Black to move, Black is the one with the material. Catches sign
    # errors: the search must return a large *negative* score here,
    # because evaluate() is always from White's point of view.
    "KQK_black_to_move": "K7/4q3/8/8/4k3/8/8/8 b - - 0 1",

    # --- fourth group: King + rook vs King + pawn -----------------------
    # The only position here where both sides have something to do, and the
    # one the proposal expects the algorithms to start coming apart on. The
    # black pawn is one square from promoting and the white rook has to stop
    # it while the white king is boxed into the corner, so the tree is both
    # wider and sharper than anything above. No theoretical verdict is
    # asserted here -- that would need a tablebase, which this project does
    # not use.
    "KRKP": "8/8/8/8/8/1k6/1p6/1K1R4 w - - 0 1",

    # Bishop + knight vs king. The textbook hard one: mate exists but is
    # ~30 plies away, far past any depth plain minimax can reach. Expect
    # a flat score and aimless moves — that is the point of including it.
    "KBNK": "8/8/8/4k3/8/8/8/4KBN1 w - - 0 1",
}



# ---------------------------------------------------------------------------
# Contact material
# ---------------------------------------------------------------------------
#
# Every position in POSITIONS above is a bare endgame in which the pieces
# never touch: not one of them contains a single legal capture. That was a
# consequence of cutting scope to small endgames, and it made quiescence
# search untestable -- with no captures it expands no extra nodes and changes
# nothing.
#
# These positions put two to three pieces per side in contact, so captures and
# recaptures exist. They are kept in a SEPARATE dict so that every node count
# measured against POSITIONS stays comparable with the numbers reported in the
# milestone; ALL_POSITIONS is the union for when the whole set is wanted.

CONTACT_POSITIONS = {
    # Rook against rook, en prise to each other. The simplest position where
    # a search has to evaluate an exchange rather than a quiet move.
    "KRKR": "8/8/4k3/8/8/4K3/3r4/3R4 w - - 0 1",

    # Queen against rook, likewise in contact.
    "KQKR": "8/8/4k3/8/8/4K3/3r4/3Q4 w - - 0 1",

    # Horizon effect, the clean case. Qxd4+ wins a rook and loses the queen to
    # Kxd4. At depth 1 a fixed-depth search plays it and scores the position
    # +845, against a true +365: it is a queen up at its horizon and never
    # sees the recapture. Quiescence search at the same depth plays Qf3.
    "horizon_queen": "8/8/8/2k5/3r4/8/8/3QK3 w - - 0 1",

    # The same trap with a spare tempo move available, which pushes the
    # misjudgement out to depth 3 before quiescence corrects it.
    "horizon_deep": "8/8/8/2k5/3r4/8/7P/3QK3 w - - 0 1",

    # Rook takes a knight defended by the king: a smaller version of the same
    # error, worth 200 rather than 400.
    "horizon_rook": "8/8/8/2k5/3n4/8/8/3RK3 w - - 0 1",
}

ALL_POSITIONS = {**POSITIONS, **CONTACT_POSITIONS}


def _print_all() -> None:
    import chess

    for name, fen in ALL_POSITIONS.items():
        board = chess.Board(fen)
        side = "White" if board.turn == chess.WHITE else "Black"
        print(f"--- {name} --- ({side} to move)")
        # str(board) is plain ASCII on purpose: board.unicode() uses the
        # chess-piece codepoints, which a cp1252 Windows console cannot print.
        print(board)
        print(f"FEN:   {fen}")
        print(f"valid: {board.status()!r}  legal moves: {board.legal_moves.count()}")
        print()


if __name__ == "__main__":
    _print_all()
