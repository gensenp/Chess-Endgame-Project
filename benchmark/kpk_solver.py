"""Exact KPK solver: layered fixpoint, one layer per pawn square.
Promotion is scored GENEROUSLY for White (any safe queen = win), so a
'draw' verdict here is a lower bound and therefore certain."""
import chess

SQ = range(64)
def rank(s): return s >> 3
def file(s): return s & 7
KING = {s: [t for t in SQ if t != s and abs(rank(s)-rank(t)) <= 1 and abs(file(s)-file(t)) <= 1] for s in SQ}
def adj(a, b): return a != b and abs(rank(a)-rank(b)) <= 1 and abs(file(a)-file(b)) <= 1
def pawn_atk(p):
    out = []
    if rank(p) < 7:
        if file(p) > 0: out.append(p + 7)
        if file(p) < 7: out.append(p + 9)
    return out

W, B = True, False

def legal(wk, bk, p, turn):
    if len({wk, bk, p}) < 3: return False
    if adj(wk, bk): return False
    if turn == W and bk in pawn_atk(p): return False   # black in check, not black's turn
    return True

def promo_win(wk, bk):
    b = chess.Board(None)
    b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    b.set_piece_at(chess.E8, chess.Piece(chess.QUEEN, chess.WHITE))
    b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
    b.turn = chess.BLACK
    if not b.is_valid(): return None
    if b.is_stalemate(): return False
    if adj(bk, chess.E8) and not adj(wk, chess.E8): return False   # queen hangs
    return True

PAWNS = [chess.E7, chess.E6, chess.E5, chess.E4, chess.E3, chess.E2]
solved = {}   # (wk,bk,p,turn) -> True (white wins) / False (draw)

for p in PAWNS:
    states, succ, term = [], {}, {}
    for wk in SQ:
        for bk in SQ:
            for turn in (W, B):
                if not legal(wk, bk, p, turn): continue
                k = (wk, bk, turn)
                states.append(k)
                mv = []
                if turn == W:
                    for wk2 in KING[wk]:
                        if wk2 != bk and wk2 != p and not adj(wk2, bk):
                            mv.append(("s", (wk2, bk, B)))
                    one = p + 8
                    if one != wk and one != bk:
                        if rank(one) == 7:
                            r = promo_win(wk, bk)
                            if r is not None: mv.append(("t", r))
                        else:
                            mv.append(("l", (wk, bk, B, one)))
                        if rank(p) == 1:
                            two = p + 16
                            if two != wk and two != bk:
                                mv.append(("l", (wk, bk, B, two)))
                else:
                    for bk2 in KING[bk]:
                        if bk2 == wk or adj(bk2, wk): continue
                        if bk2 == p:
                            if not adj(p, wk): mv.append(("t", False))   # pawn captured = draw
                            continue
                        if bk2 in pawn_atk(p): continue
                        mv.append(("s", (wk, bk2, W)))
                succ[k] = mv
                if not mv:
                    term[k] = (turn == B and bk in pawn_atk(p))   # mate = white win, else stalemate
    # fixpoint
    val = dict(term)
    changed = True
    while changed:
        changed = False
        for k in states:
            if k in val: continue
            wk, bk, turn = k
            res = []
            for kind, d in succ[k]:
                if kind == "t": res.append(d)
                elif kind == "l":
                    wk2, bk2, t2, p2 = d
                    res.append(solved[(wk2, bk2, p2, t2)])
                else:
                    res.append(val.get(d))
            if turn == W:
                if any(r is True for r in res): val[k] = True; changed = True
            else:
                if all(r is True for r in res): val[k] = True; changed = True
    for k in states:
        wk, bk, turn = k
        solved[(wk, bk, p, turn)] = val.get(k, False)


def verdict(fen: str) -> str:
    """Exact game-theoretic value of a K+P(e-file) vs K position: 'WIN' or 'DRAW'.

    Promotion is scored generously for White (any queen that is not stalemate and
    not immediately capturable counts as a win), so a 'DRAW' verdict is a lower
    bound on White's result and therefore certain.
    """
    b = chess.Board(fen)
    wk, bk = b.king(chess.WHITE), b.king(chess.BLACK)
    pawns = list(b.pieces(chess.PAWN, chess.WHITE))
    if len(pawns) != 1 or b.pieces(chess.PAWN, chess.BLACK) or wk is None or bk is None:
        raise ValueError("verdict() handles K+P vs K only")
    p = pawns[0]
    if p % 8 != 4:
        raise ValueError("verdict() is solved for e-file pawns only")
    return "WIN" if solved[(wk, bk, p, b.turn == chess.WHITE)] else "DRAW"
