"""COMP 424 Goblet Gobblers agent (Fall 2026).

How it plays
------------
* State: six 16-bit bitboards (player x size) plus the six reserve counts. Top pieces, legal moves,
  the uncovering rule and wins are all computed with bit operations, and they match helpers.py
  exactly (checked on thousands of random positions).
* Search: negamax alpha-beta with iterative deepening and principal-variation search (null
  windows), a transposition table (exact 97-bit position key), killer moves and a history
  heuristic for ordering, threat extensions near the leaves, and a quiescence search that keeps
  going while the side to move must stop an immediate win. Every node first checks whether the
  side to move can win at once, and when the opponent threatens a win only the candidate
  defences are generated.
* Repetitions: a position already seen in the game or on the current search path scores as a
  draw, so the agent stops shuffling a piece back and forth when it has something better.
* Evaluation: pieces in reserve and on top (weighted by size and by how many open lines run
  through the square), open lines (more for 2 and 3 own pieces, less when an opponent piece we
  can still cover sits in the line, nothing when an opponent large blocks it), and "pins"
  (opponent pieces sitting on ours inside our lines: lifting them hands us the square).
* Opponent model: the agent carries an exact model of the course's depth-2 alpha-beta baseline
  (same move generation, evaluation and tie-breaking, so it returns the set of moves the
  baseline can choose). After each opponent move it checks that move against the model. Once
  the opponent has matched it in two free (non-forced) positions, and never missed, the root
  search assumes the opponent plays one of its predicted replies (and also at the opponent's
  forced defences a few plies deep) instead of a perfect reply. One mismatch turns the model
  off for the rest of the game, so against any other agent this is plain minimax.
* Time: iterative deepening stops starting new depths after ~0.65 s and aborts at 1.70 s;
  step() always returns a legal move (it falls back to a legal move if anything goes wrong).
"""
from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES, get_valid_moves, check_move_validity
import constants
from constants import BOARD_SIZE, OBSTACLE
import time

WIN = 1_000_000            # a win made at game ply p scores WIN - p for the winner
MATE = WIN - 10_000        # |score| above this is a forced win / loss
INF = 10 ** 9
TT_CAP = 400_000           # transposition-table entries; cleared at the start of a step past this
EVAL_CAP = 300_000         # cached evaluations
PRED_CAP = 50_000          # cached baseline predictions
EXACT, LOWER, UPPER = 0, 1, 2

# evaluation weights
RES_W = (1, 2, 4)              # a piece in reserve, by size
TOP_W = (2, 5, 10)             # a piece on top, by size
LINE_W4 = (0, 3, 20, 150, 0)   # open line holding 0..4 own top pieces (WIN_LENGTH 4)
LINE_W3 = (0, 3, 30, 0)        # WIN_LENGTH 3
PIN_W4 = (0, 0, 15, 80, 0)     # opponent top sitting on our piece in a line with n of our tops
PIN_W3 = (0, 0, 80, 0)
AB_W = {3: (0, 1, 10, 0), 4: (0, 1, 5, 25, 0)}   # the alpha-beta baseline's own line weights
AB_WIN = 1_000_000


class _Timeout(Exception):
    pass


@register_agent("student_agent13")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent13"
        self.budget = 1.45         # seconds: do not start a new iteration after 45% of this
        self.hard = 1.70           # seconds: abort the search
        self.max_ext = 6           # threat extensions per path
        self.qmax = 6              # plies of forced defence in quiescence
        self.contempt = 0          # score of a repeated position for the side to move at the root
        self.use_model = True
        self.model_plies = 5       # apply the model at forced baseline nodes this close to the root
        self.check_cache = {}
        self.model_min_hits = 2
        self.calls = 0
        self.ready = False
        self.tt = {}
        self.ecache = {}
        self.pred_cache = {}
        self.hist = [dict(), dict()]
        self.game_seen = set()
        self.ab_hits = 0
        self.ab_off = False
        self.after_ours = None
        self.model_on = False
        self.me = 0
        self.root_ply = 0
        self.salt = 0
        self.last_depth = 0
        self.last_score = 0
        self.nodes = 0
        nc = BOARD_SIZE * BOARD_SIZE
        self.nc = nc
        self.bits = [tuple(i for i in range(nc) if x >> i & 1) for x in range(1 << nc)]

    # ------------------------------------------------------------------ setup
    def _setup(self, board):
        n, nc = BOARD_SIZE, self.nc
        obs = 0
        bl = board.tolist()
        for r in range(n):
            for c in range(n):
                if bl[r][c][0] == OBSTACLE:
                    obs |= 1 << (r * n + c)
        self.obs = obs
        self.free = ((1 << nc) - 1) & ~obs
        self.wl = wl = constants.WIN_LENGTH
        self.allow = bool(constants.ALLOW_MOVES)
        lines = []
        for ln in LINES[wl]:
            m = 0
            for (r, c) in ln:
                m |= 1 << (r * n + c)
            if not m & obs:
                lines.append(m)
        self.lines = tuple(lines)
        self.cell_lines = [tuple(m for m in lines if m >> i & 1) for i in range(nc)]
        cw = [len(self.cell_lines[i]) for i in range(nc)]
        cws = [0] * (1 << nc)
        for x in range(1, 1 << nc):
            low = x & -x
            cws[x] = cws[x ^ low] + cw[low.bit_length() - 1]
        self.cws = cws
        self.cw = cw
        self.line_w = LINE_W4 if wl == 4 else LINE_W3
        self.pin_w = PIN_W4 if wl == 4 else PIN_W3
        self.abw = AB_W[wl]
        self.side_bit = 1 << (6 * nc)
        self.ready = True

    def _load(self, board, reserves):
        n = BOARD_SIZE
        B = [0] * 6
        bl = board.tolist()
        for r in range(n):
            row = bl[r]
            for c in range(n):
                st = row[c]
                bit = 1 << (r * n + c)
                for s in range(3):
                    v = st[s]
                    if v == 1:
                        B[s] |= bit
                    elif v == 2:
                        B[3 + s] |= bit
        R = [int(reserves[1, s]) for s in range(3)] + [int(reserves[2, s]) for s in range(3)]
        return B, R

    def _key(self, B, side):
        nc = self.nc
        return (B[0] | B[1] << nc | B[2] << 2 * nc | B[3] << 3 * nc | B[4] << 4 * nc | B[5] << 5 * nc
                | side << 6 * nc)

    # ------------------------------------------------------------------ rules on bitboards
    def _quick_result(self, x, src, d):
        """Result right after x moved a piece to d (from src, or -1): 1 x wins, -1 x loses, 0."""
        B = self.B
        L = B[2] | B[5]
        ML = B[1] | B[4] | L
        if x == 0:
            tx = B[2] | (B[1] & ~L) | (B[0] & ~ML)
            ty = B[5] | (B[4] & ~L) | (B[3] & ~ML)
        else:
            ty = B[2] | (B[1] & ~L) | (B[0] & ~ML)
            tx = B[5] | (B[4] & ~L) | (B[3] & ~ML)
        if src >= 0 and ty >> src & 1:
            for ln in self.cell_lines[src]:
                if ty & ln == ln:
                    return -1
        for ln in self.cell_lines[d]:
            if tx & ln == ln:
                return 1
        return 0

    def _result_of(self, x, m):
        """Exact result of x playing m now (the position is restored): 1 win, -1 loss, 0."""
        B = self.B
        s = m & 3
        d = (m >> 2) & 15
        src = (m >> 6) - 1
        k = 3 * x + s
        if src < 0:
            B[k] |= 1 << d
            r = self._quick_result(x, src, d)
            B[k] ^= 1 << d
        else:
            B[k] ^= (1 << src) | (1 << d)
            r = self._quick_result(x, src, d)
            B[k] ^= (1 << src) | (1 << d)
        return r

    def _fill_info(self, x, tx, L, M, S, first):
        """Gaps x could fill right now to win.

        Returns (gaps, line_cells, filler_srcs, win_move). With first=True it stops at the first
        winning move (win_move >= 0); otherwise it collects every threatened line.
        """
        R = self.R
        B = self.B
        k = 3 * x
        wl1 = self.wl - 1
        gaps = cells = srcs = 0
        allow = self.allow
        for ln in self.lines:
            a = tx & ln
            if a.bit_count() != wl1:
                continue
            g = ln & ~a
            if g & L:
                continue
            if g & gaps:
                cells |= ln
                continue
            gs = 1 if g & M else (0 if g & S else -1)
            gi = g.bit_length() - 1
            found = -1
            for s in range(gs + 1, 3):
                if R[k + s]:
                    found = s + 4 * gi
                    break
            if found < 0 and allow:
                for s in range(2, gs, -1):
                    if s == 2:
                        cand = B[k + 2]
                    elif s == 1:
                        cand = B[k + 1] & ~L
                    else:
                        cand = B[k] & ~(M | L)
                    for src in self.bits[cand]:
                        m = s + 4 * gi + 64 * (src + 1)
                        if self._result_of(x, m) == 1:
                            srcs |= 1 << src
                            if found < 0:
                                found = m
                            if first:
                                break
                    if found >= 0 and first:
                        break
            if found >= 0:
                if first:
                    return g, ln, srcs, found
                gaps |= g
                cells |= ln
        return gaps, cells, srcs, -1

    def _node_info(self, p):
        """(win_move, in_check, evasion_mask) for side p to move."""
        B = self.B
        L = B[2] | B[5]
        M = B[1] | B[4]
        S = B[0] | B[3]
        ML = M | L
        t0 = B[2] | (B[1] & ~L) | (B[0] & ~ML)
        t1 = B[5] | (B[4] & ~L) | (B[3] & ~ML)
        if p == 0:
            tp, tq = t0, t1
        else:
            tp, tq = t1, t0
        wl1 = self.wl - 1
        cp = cq = False
        for ln in self.lines:
            if (tp & ln).bit_count() == wl1:
                cp = True
            if (tq & ln).bit_count() == wl1:
                cq = True
        if cp:
            wm = self._fill_info(p, tp, L, M, S, True)[3]
            if wm >= 0:
                return wm, False, 0
        if cq:
            gq, cells, srcs, _ = self._fill_info(1 - p, tq, L, M, S, False)
            if gq:
                em = cells | srcs
                if srcs:
                    # a board filler can be pinned: make lifting it reveal our own line
                    cl = self.cell_lines
                    for src in self.bits[srcs]:
                        for ln in cl[src]:
                            em |= ln
                return -1, True, em
        return -1, False, 0

    def _threatens(self, x, d):
        """True if x, who just moved a piece to d, now has a winning gap to fill."""
        B = self.B
        L = B[2] | B[5]
        M = B[1] | B[4]
        S = B[0] | B[3]
        ML = M | L
        tx = (B[2] | (B[1] & ~L) | (B[0] & ~ML)) if x == 0 else (B[5] | (B[4] & ~L) | (B[3] & ~ML))
        wl1 = self.wl - 1
        for ln in self.cell_lines[d]:
            if (tx & ln).bit_count() == wl1:
                return self._fill_info(x, tx, L, M, S, True)[3] >= 0
        return False

    def _gen(self, x, dmask):
        B, R, bits = self.B, self.R, self.bits
        k = 3 * x
        L = B[2] | B[5]
        ML = B[1] | B[4] | L
        S = B[0] | B[3]
        free = self.free & dmask
        d0 = free & ~(S | ML)
        d1 = free & ~ML
        d2 = free & ~L
        mv = []
        if R[k + 2]:
            mv += [2 + 4 * d for d in bits[d2]]
        if R[k + 1]:
            mv += [1 + 4 * d for d in bits[d1]]
        if R[k]:
            mv += [4 * d for d in bits[d0]]
        if self.allow:
            for src in bits[B[k + 2]]:
                base = 64 * (src + 1) + 2
                mv += [base + 4 * d for d in bits[d2]]
            for src in bits[B[k + 1] & ~L]:
                base = 64 * (src + 1) + 1
                mv += [base + 4 * d for d in bits[d1]]
            for src in bits[B[k] & ~ML]:
                base = 64 * (src + 1)
                mv += [base + 4 * d for d in bits[d0]]
        return mv

    # ------------------------------------------------------------------ evaluation
    def _evaluate(self, p, key):
        e = self.ecache.get(key)
        if e is not None:
            return e
        B, R = self.B, self.R
        L = B[2] | B[5]
        M = B[1] | B[4]
        ML = M | L
        S = B[0] | B[3]
        topM = M & ~L
        topS = S & ~ML
        t0 = B[2] | (B[1] & ~L) | (B[0] & ~ML)
        t1 = B[5] | (B[4] & ~L) | (B[3] & ~ML)
        u0 = (L & (B[1] | (B[0] & ~M))) | (topM & B[0])     # cells where player 0 lies just under the top
        u1 = (L & (B[4] | (B[3] & ~M))) | (topM & B[3])
        cws = self.cws
        rw0, rw1, rw2 = RES_W
        pw0, pw1, pw2 = TOP_W
        tl = t0 & L
        tm = t0 & topM
        ts = t0 & topS
        s0 = (R[0] * rw0 + R[1] * rw1 + R[2] * rw2 + ts.bit_count() * pw0 + tm.bit_count() * pw1
              + tl.bit_count() * pw2 + 2 * (cws[t0] + cws[tl]))
        a0 = 2 if R[2] else (1 if R[1] else (0 if R[0] else -1))
        if self.allow:
            b = 2 if tl else (1 if tm else (0 if ts else -1))
            if b > a0:
                a0 = b
        tl = t1 & L
        tm = t1 & topM
        ts = t1 & topS
        s1 = (R[3] * rw0 + R[4] * rw1 + R[5] * rw2 + ts.bit_count() * pw0 + tm.bit_count() * pw1
              + tl.bit_count() * pw2 + 2 * (cws[t1] + cws[tl]))
        a1 = 2 if R[5] else (1 if R[4] else (0 if R[3] else -1))
        if self.allow:
            b = 2 if tl else (1 if tm else (0 if ts else -1))
            if b > a1:
                a1 = b
        lw, pw = self.line_w, self.pin_w
        for ln in self.lines:
            x0 = t0 & ln
            x1 = t1 & ln
            if x0:
                c = x0.bit_count()
                if x1:
                    pins = (x1 & u0).bit_count()
                    if pins:
                        s1 -= pw[c] * pins
                    if not x1 & L and a0 >= (2 if x1 & topM else 1):
                        s0 += lw[c] >> (2 * x1.bit_count())
                else:
                    s0 += lw[c]
            if x1:
                c = x1.bit_count()
                if x0:
                    pins = (x0 & u1).bit_count()
                    if pins:
                        s0 -= pw[c] * pins
                    if not x0 & L and a1 >= (2 if x0 & topM else 1):
                        s1 += lw[c] >> (2 * x0.bit_count())
                else:
                    s1 += lw[c]
        v = s0 - s1 if p == 0 else s1 - s0
        ec = self.ecache
        if len(ec) < EVAL_CAP:
            ec[key] = v
        return v

    # ------------------------------------------------------------------ model of the alpha-beta baseline
    def _ab_eval(self, x):
        """The baseline's evaluation for player x: open lines of x minus open lines of the opponent."""
        B = self.B
        L = B[2] | B[5]
        ML = B[1] | B[4] | L
        t0 = B[2] | (B[1] & ~L) | (B[0] & ~ML)
        t1 = B[5] | (B[4] & ~L) | (B[3] & ~ML)
        mine, theirs = (t0, t1) if x == 0 else (t1, t0)
        w = self.abw
        s = 0
        for ln in self.lines:
            a = mine & ln
            if a:
                if not theirs & ln:
                    s += w[a.bit_count()]
            else:
                b = theirs & ln
                if b:
                    s -= w[b.bit_count()]
        return s

    def _ab_predict(self, q, ply):
        """Moves the depth-2 alpha-beta baseline (side q to move) may play in this position.

        Mirrors agents/alphabeta_agent.py: a depth-1 pass, then a depth-2 pass that searches the
        depth-1 best move first; ties are broken by a random shuffle, so the result is the set of
        moves that can come out first.
        """
        B, R = self.B, self.R
        moves = self._gen(q, -1)
        if not moves:
            return ()
        p = 1 - q
        maxp = self.maxp
        W = AB_WIN
        v1 = []
        for m in moves:
            s = m & 3
            d = (m >> 2) & 15
            src = (m >> 6) - 1
            k = 3 * q + s
            if src < 0:
                R[k] -= 1
                B[k] |= 1 << d
            else:
                B[k] ^= (1 << src) | (1 << d)
            r = self._quick_result(q, src, d)
            if r == 1:
                v = W
            elif r == -1:
                v = -W
            elif ply + 1 >= maxp:
                v = 0
            else:
                v = self._ab_eval(q)
            if src < 0:
                R[k] += 1
                B[k] ^= 1 << d
            else:
                B[k] ^= (1 << src) | (1 << d)
            v1.append((v, m))
        best1 = max(v for v, _ in v1)
        t1 = [m for v, m in v1 if v == best1]
        if best1 >= W - 1000 or best1 <= -(W - 1000):
            return tuple(t1)
        v1.sort(reverse=True)
        best2 = -INF
        t2 = []
        for _, m in v1:
            s = m & 3
            d = (m >> 2) & 15
            src = (m >> 6) - 1
            k = 3 * q + s
            if src < 0:
                R[k] -= 1
                B[k] |= 1 << d
            else:
                B[k] ^= (1 << src) | (1 << d)
            r = self._quick_result(q, src, d)
            if r == 1:
                v = W
            elif r == -1:
                v = -W
            elif ply + 1 >= maxp:
                v = 0
            else:
                replies = self._gen(p, -1)
                if not replies:
                    v = (W - 1) if self.allow else self._ab_eval(q)
                else:
                    v = INF
                    for m2 in replies:
                        s2 = m2 & 3
                        d2 = (m2 >> 2) & 15
                        src2 = (m2 >> 6) - 1
                        k2 = 3 * p + s2
                        if src2 < 0:
                            R[k2] -= 1
                            B[k2] |= 1 << d2
                        else:
                            B[k2] ^= (1 << src2) | (1 << d2)
                        r2 = self._quick_result(p, src2, d2)
                        if r2 == 1:
                            x = 1 - W
                        elif r2 == -1:
                            x = W - 1
                        elif ply + 2 >= maxp:
                            x = 0
                        else:
                            x = self._ab_eval(q)
                        if src2 < 0:
                            R[k2] += 1
                            B[k2] ^= 1 << d2
                        else:
                            B[k2] ^= (1 << src2) | (1 << d2)
                        if x < v:
                            v = x
                            if v < best2:
                                break
            if src < 0:
                R[k] += 1
                B[k] ^= 1 << d
            else:
                B[k] ^= (1 << src) | (1 << d)
            if v > best2:
                best2 = v
                t2 = [m]
            elif v == best2:
                t2.append(m)
        s2 = set(t2)
        if all(m in s2 for m in t1):
            return tuple(t1)
        return tuple(t2)

    def _predicted(self, q, ply, key):
        e = self.pred_cache.get(key)
        if e is None:
            if len(self.pred_cache) > PRED_CAP:
                self.pred_cache.clear()
            e = self._ab_predict(q, ply)
            self.pred_cache[key] = e
        return e

    def _ab_predict_check(self, q, ply, emask):
        """Baseline replies when it must stop our threat: the same answer as _ab_predict, but the
        depth-2 pass only needs the candidate defences (moves into emask)."""
        B, R = self.B, self.R
        p = 1 - q
        maxp = self.maxp
        W = AB_WIN
        best1 = -INF
        t1 = []
        for m in self._gen(q, -1):
            s = m & 3
            d = (m >> 2) & 15
            src = (m >> 6) - 1
            k = 3 * q + s
            if src < 0:
                R[k] -= 1
                B[k] |= 1 << d
            else:
                B[k] ^= (1 << src) | (1 << d)
            r = self._quick_result(q, src, d)
            if r == 1:
                v = W
            elif r == -1:
                v = -W
            elif ply + 1 >= maxp:
                v = 0
            else:
                v = self._ab_eval(q)
            if src < 0:
                R[k] += 1
                B[k] ^= 1 << d
            else:
                B[k] ^= (1 << src) | (1 << d)
            if v > best1:
                best1 = v
                t1 = [m]
            elif v == best1:
                t1.append(m)
        if best1 >= W - 1000 or best1 <= -(W - 1000):
            return tuple(t1)
        best2 = -INF
        t2 = []
        for m in self._gen(q, emask):
            s = m & 3
            d = (m >> 2) & 15
            src = (m >> 6) - 1
            k = 3 * q + s
            if src < 0:
                R[k] -= 1
                B[k] |= 1 << d
            else:
                B[k] ^= (1 << src) | (1 << d)
            r = self._quick_result(q, src, d)
            if r == 1:
                v = W
            elif r == -1:
                v = -W
            elif ply + 1 >= maxp:
                v = 0
            else:
                v = INF
                for m2 in self._gen(p, -1):
                    s2 = m2 & 3
                    d2 = (m2 >> 2) & 15
                    src2 = (m2 >> 6) - 1
                    k2 = 3 * p + s2
                    if src2 < 0:
                        R[k2] -= 1
                        B[k2] |= 1 << d2
                    else:
                        B[k2] ^= (1 << src2) | (1 << d2)
                    r2 = self._quick_result(p, src2, d2)
                    if r2 == 1:
                        x = 1 - W
                    elif r2 == -1:
                        x = W - 1
                    elif ply + 2 >= maxp:
                        x = 0
                    else:
                        x = self._ab_eval(q)
                    if src2 < 0:
                        R[k2] += 1
                        B[k2] ^= 1 << d2
                    else:
                        B[k2] ^= (1 << src2) | (1 << d2)
                    if x < v:
                        v = x
                        if v < best2:
                            break
            if src < 0:
                R[k] += 1
                B[k] ^= 1 << d
            else:
                B[k] ^= (1 << src) | (1 << d)
            if v > best2:
                best2 = v
                t2 = [m]
            elif v == best2:
                t2.append(m)
        if best2 <= 1 - W:
            return tuple(t1)        # nothing defends: every move loses, the depth-1 choice is kept
        s2 = set(t2)
        if all(m in s2 for m in t1):
            return tuple(t1)
        return tuple(t2)

    def _predicted_check(self, q, ply, key, emask):
        e = self.check_cache.get(key)
        if e is None:
            if len(self.check_cache) > PRED_CAP:
                self.check_cache.clear()
            e = self._ab_predict_check(q, ply, emask)
            self.check_cache[key] = e
        return e

    def _update_model(self, p, ply):
        """Compare the opponent's last move with the baseline model: count matches, stop on a miss."""
        if self.ab_off or self.after_ours is None:
            return
        pB, pR, pk = self.after_ours
        B = self.B
        q = 1 - p
        for i in range(3 * p, 3 * p + 3):
            if B[i] != pB[i]:
                return          # our own move was replaced (a strike): skip this check
        mv = -1
        for s in range(3):
            k = 3 * q + s
            gone = pB[k] & ~B[k]
            new = B[k] & ~pB[k]
            if not gone and not new:
                continue
            if mv >= 0 or new.bit_count() != 1 or gone.bit_count() > 1:
                self.ab_off = True
                return
            d = new.bit_length() - 1
            src = gone.bit_length() - 1 if gone else -1
            mv = s + 4 * d + 64 * (src + 1)
        if mv < 0:
            self.ab_off = True
            return
        cur = (self.B, self.R)
        self.B, self.R = list(pB), list(pR)
        try:
            pred = self._predicted(q, ply - 1, pk)
            n_moves = len(self._gen(q, -1))
            ni = self._node_info(q)
        finally:
            self.B, self.R = cur
        if mv not in pred:
            self.ab_off = True              # one miss and the model stays off for the whole game
        elif ni[0] < 0 and not ni[1] and len(pred) * 6 <= n_moves:
            self.ab_hits += 1               # evidence only from free (non-forced) choices

    # ------------------------------------------------------------------ search
    def _order(self, moves, p, ply, ttm):
        """Sort best-first: TT move, killers, history, captures, central squares, size."""
        B = self.B
        if p == 0:
            L = B[2] | B[5]
            tq = B[5] | (B[4] & ~L) | (B[3] & ~(B[1] | B[4] | L))
        else:
            L = B[2] | B[5]
            tq = B[2] | (B[1] & ~L) | (B[0] & ~(B[1] | B[4] | L))
        cw = self.cw
        h = self.hist[p]
        k1, k2 = self.killers[ply]
        hg = h.get
        scored = []
        for m in moves:
            d = (m >> 2) & 15
            sc = hg(m, 0) + 100 * cw[d] + 30 * (m & 3)
            if tq >> d & 1:
                sc += 3000 + 1000 * (m & 3)
            if m == ttm:
                sc += 1 << 40
            elif m == k1:
                sc += 1 << 30
            elif m == k2:
                sc += 1 << 29
            scored.append((sc, m))
        scored.sort(reverse=True)
        return [m for _, m in scored]

    def _search(self, depth, alpha, beta, ply, p, key, ext):
        self.nodes += 1
        if not self.nodes & 511 and time.perf_counter() > self.deadline:
            raise _Timeout
        if ply >= self.maxp:
            return 0
        if key in self.path or key in self.game_seen:
            return -self.contempt if (ply & 1) == self.root_parity else self.contempt
        wm, in_check, emask = self._node_info(p)
        if wm >= 0:
            return WIN - ply
        mnode = in_check and self.model_on and p != self.me and ply - self.root_ply <= self.model_plies
        if depth <= 0:
            return self._qsearch(alpha, beta, ply, p, key, in_check, emask, self.qmax)
        tt = self.tt
        ttm = -1
        e = tt.get(key ^ self.salt)
        if e is not None:
            ed, ef, es, ttm = e
            if ed >= depth:
                if es > MATE:
                    es -= ply
                elif es < -MATE:
                    es += ply
                if ef == EXACT or (ef == LOWER and es >= beta) or (ef == UPPER and es <= alpha):
                    return es
        if mnode:
            if time.perf_counter() > self.deadline:
                raise _Timeout
            moves = list(self._predicted_check(p, ply, key, emask))
        else:
            moves = self._gen(p, emask if in_check else -1)
        if not moves:
            if in_check:
                return ply + 1 - WIN
            return ply - WIN if self.allow else 0
        if len(moves) > 1:
            moves = self._order(moves, p, ply, ttm)
        B, R = self.B, self.R
        q = 1 - p
        nc = self.nc
        sb = self.side_bit
        a0 = alpha
        best = -INF
        bm = moves[0]
        first = True
        max_ext = self.max_ext
        self.path.add(key)
        try:
            for m in moves:
                s = m & 3
                d = (m >> 2) & 15
                src = (m >> 6) - 1
                k = 3 * p + s
                if src < 0:
                    R[k] -= 1
                    B[k] |= 1 << d
                    nk = key ^ (1 << (k * nc + d)) ^ sb
                else:
                    B[k] ^= (1 << src) | (1 << d)
                    nk = key ^ (1 << (k * nc + d)) ^ (1 << (k * nc + src)) ^ sb
                try:
                    r = self._quick_result(p, src, d)
                    if r == 1:
                        v = WIN - ply
                    elif r == -1:
                        v = ply - WIN
                    else:
                        nd = depth - 1
                        ne = ext
                        if ext < max_ext and depth <= 2 and self._threatens(p, d):
                            nd = depth
                            ne = ext + 1
                        if first:
                            v = -self._search(nd, -beta, -alpha, ply + 1, q, nk, ne)
                        else:
                            v = -self._search(nd, -alpha - 1, -alpha, ply + 1, q, nk, ne)
                            if alpha < v < beta:
                                v = -self._search(nd, -beta, -alpha, ply + 1, q, nk, ne)
                finally:
                    if src < 0:
                        R[k] += 1
                        B[k] ^= 1 << d
                    else:
                        B[k] ^= (1 << src) | (1 << d)
                first = False
                if v > best:
                    best = v
                    bm = m
                    if v > alpha:
                        alpha = v
                        if alpha >= beta:
                            kl = self.killers[ply]
                            if kl[0] != m:
                                self.killers[ply] = (m, kl[0])
                            h = self.hist[p]
                            h[m] = h.get(m, 0) + depth * depth
                            break
        finally:
            self.path.discard(key)
        if ply + depth < self.maxp - 2:
            flag = UPPER if best <= a0 else (LOWER if best >= beta else EXACT)
            st = best
            if st > MATE:
                st += ply
            elif st < -MATE:
                st -= ply
            tt[key ^ self.salt] = (depth, flag, st, bm)
        return best

    def _qsearch(self, alpha, beta, ply, p, key, in_check, emask, qd):
        if not in_check:
            return self._evaluate(p, key)
        if qd <= 0:
            return self._evaluate(p, key) - 200
        if self.model_on and p != self.me and ply - self.root_ply <= self.model_plies:
            if time.perf_counter() > self.deadline:
                raise _Timeout
            moves = self._predicted_check(p, ply, key, emask)
        else:
            moves = self._gen(p, emask)
        B, R = self.B, self.R
        q = 1 - p
        nc = self.nc
        sb = self.side_bit
        best = ply + 1 - WIN       # nothing stops the threat: the opponent wins next ply
        for m in moves:
            s = m & 3
            d = (m >> 2) & 15
            src = (m >> 6) - 1
            k = 3 * p + s
            if src < 0:
                R[k] -= 1
                B[k] |= 1 << d
                nk = key ^ (1 << (k * nc + d)) ^ sb
            else:
                B[k] ^= (1 << src) | (1 << d)
                nk = key ^ (1 << (k * nc + d)) ^ (1 << (k * nc + src)) ^ sb
            try:
                r = self._quick_result(p, src, d)
                if r == 1:
                    v = WIN - ply
                elif r == -1:
                    v = ply - WIN
                else:
                    self.nodes += 1
                    wm, ic, em = self._node_info(q)
                    if wm >= 0:
                        v = ply + 1 - WIN
                    elif ply + 1 >= self.maxp:
                        v = 0
                    else:
                        v = -self._qsearch(-beta, -alpha, ply + 1, q, nk, ic, em, qd - 1)
            finally:
                if src < 0:
                    R[k] += 1
                    B[k] ^= 1 << d
                else:
                    B[k] ^= (1 << src) | (1 << d)
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break
        return best

    # ------------------------------------------------------------------ root
    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        try:
            mv = self._choose(board, reserves, player, start)
        except Exception:
            mv = None
        if mv is None or not check_move_validity(board, reserves, player, mv):
            moves = get_valid_moves(board, reserves, player)
            mv = moves[0] if moves else None
        return mv

    def _to_move(self, m):
        s = m & 3
        d = (m >> 2) & 15
        src = (m >> 6) - 1
        n = BOARD_SIZE
        return Move(None if src < 0 else divmod(src, n), divmod(d, n), s)

    def _choose(self, board, reserves, player, start):
        if not self.ready:
            self._setup(board)
        ply = 2 * self.calls + player - 1
        self.calls += 1
        self.maxp = constants.MAX_PLIES
        p = player - 1
        self.B, self.R = self._load(board, reserves)
        key = self._key(self.B, p)
        self.game_seen.add(key)
        self.deadline = start + self.hard
        self.nodes = 0
        self.root_parity = ply & 1
        if len(self.tt) > TT_CAP:
            self.tt.clear()
        if len(self.ecache) >= EVAL_CAP:
            self.ecache.clear()
        for h in self.hist:
            for m in list(h):
                h[m] >>= 2
        self.killers = [(-1, -1)] * (self.maxp + 64)
        self.path = set()
        moves = self._gen(p, -1)
        if not moves:
            return None
        self._update_model(p, ply)
        wm, in_check, emask = self._node_info(p)
        if wm >= 0:
            self._remember_after(p, wm, key)
            return self._to_move(wm)
        model = self.use_model and not self.ab_off and self.ab_hits >= self.model_min_hits
        if model != self.model_on:
            self.tt.clear()
        self.model_on = model
        self.me = p
        self.root_ply = ply
        self.salt = (1 << (6 * self.nc + 1)) if model else 0
        best = moves[0]
        order = self._order(moves, p, ply, -1)
        self.last_depth = 0
        self.partial = None
        for depth in range(1, 64):
            if depth > 1 and time.perf_counter() - start > 0.45 * self.budget:
                break
            try:
                if model:
                    val, bm = self._root_model(order, depth + 1, ply, p, key)
                else:
                    val, bm = self._root(order, depth, ply, p, key)
            except _Timeout:
                if self.partial is not None:
                    best = self.partial
                break
            best = bm
            self.last_depth = depth
            self.last_score = val
            order.remove(bm)
            order.insert(0, bm)
            if abs(val) > MATE:
                break
            if ply + depth >= self.maxp:
                break
        self._remember_after(p, best, key)
        return self._to_move(best)

    def _remember_after(self, p, m, key):
        """Store the position after our move m (opponent to move) for repetition and model checks."""
        s = m & 3
        d = (m >> 2) & 15
        src = (m >> 6) - 1
        k = 3 * p + s
        nc = self.nc
        B = list(self.B)
        R = list(self.R)
        if src < 0:
            R[k] -= 1
            B[k] |= 1 << d
            nk = key ^ (1 << (k * nc + d)) ^ self.side_bit
        else:
            B[k] ^= (1 << src) | (1 << d)
            nk = key ^ (1 << (k * nc + d)) ^ (1 << (k * nc + src)) ^ self.side_bit
        self.game_seen.add(nk)
        self.after_ours = (B, R, nk)

    def _root(self, order, depth, ply, p, key):
        B, R = self.B, self.R
        alpha, beta = -INF, INF
        best = -INF
        bm = order[0]
        self.partial = None
        q = 1 - p
        nc = self.nc
        sb = self.side_bit
        self.path.add(key)
        first = True
        try:
            for m in order:
                s = m & 3
                d = (m >> 2) & 15
                src = (m >> 6) - 1
                k = 3 * p + s
                if src < 0:
                    R[k] -= 1
                    B[k] |= 1 << d
                    nk = key ^ (1 << (k * nc + d)) ^ sb
                else:
                    B[k] ^= (1 << src) | (1 << d)
                    nk = key ^ (1 << (k * nc + d)) ^ (1 << (k * nc + src)) ^ sb
                try:
                    r = self._quick_result(p, src, d)
                    if r == 1:
                        v = WIN - ply
                    elif r == -1:
                        v = ply - WIN
                    elif first:
                        v = -self._search(depth - 1, -beta, -alpha, ply + 1, q, nk, 0)
                    else:
                        v = -self._search(depth - 1, -alpha - 1, -alpha, ply + 1, q, nk, 0)
                        if v > alpha:
                            v = -self._search(depth - 1, -beta, -alpha, ply + 1, q, nk, 0)
                finally:
                    if src < 0:
                        R[k] += 1
                        B[k] ^= 1 << d
                    else:
                        B[k] ^= (1 << src) | (1 << d)
                first = False
                if v > best:
                    best = v
                    bm = m
                    self.partial = m
                    if v > alpha:
                        alpha = v
        finally:
            self.path.discard(key)
        return best, bm

    def _root_model(self, order, depth, ply, p, key):
        """Root search against the baseline model: our move, then only the replies the baseline
        can actually choose, then an ordinary minimax search of depth - 2."""
        B, R = self.B, self.R
        alpha = -INF
        best = -INF
        bm = order[0]
        self.partial = None
        q = 1 - p
        nc = self.nc
        sb = self.side_bit
        maxp = self.maxp
        self.path.add(key)
        try:
            for m in order:
                s = m & 3
                d = (m >> 2) & 15
                src = (m >> 6) - 1
                k = 3 * p + s
                if src < 0:
                    R[k] -= 1
                    B[k] |= 1 << d
                    nk = key ^ (1 << (k * nc + d)) ^ sb
                else:
                    B[k] ^= (1 << src) | (1 << d)
                    nk = key ^ (1 << (k * nc + d)) ^ (1 << (k * nc + src)) ^ sb
                try:
                    r = self._quick_result(p, src, d)
                    if r == 1:
                        v = WIN - ply
                    elif r == -1:
                        v = ply - WIN
                    elif ply + 1 >= maxp:
                        v = 0
                    else:
                        v = INF
                        if time.perf_counter() > self.deadline:
                            raise _Timeout
                        self.path.add(nk)
                        try:
                            for m2 in self._predicted(q, ply + 1, nk):
                                s2 = m2 & 3
                                d2 = (m2 >> 2) & 15
                                src2 = (m2 >> 6) - 1
                                k2 = 3 * q + s2
                                if src2 < 0:
                                    R[k2] -= 1
                                    B[k2] |= 1 << d2
                                    nk2 = nk ^ (1 << (k2 * nc + d2)) ^ sb
                                else:
                                    B[k2] ^= (1 << src2) | (1 << d2)
                                    nk2 = nk ^ (1 << (k2 * nc + d2)) ^ (1 << (k2 * nc + src2)) ^ sb
                                try:
                                    r2 = self._quick_result(q, src2, d2)
                                    if r2 == 1:
                                        x = ply + 1 - WIN
                                    elif r2 == -1:
                                        x = WIN - ply - 1
                                    else:
                                        x = self._search(depth - 2, alpha, INF, ply + 2, p, nk2, 0)
                                finally:
                                    if src2 < 0:
                                        R[k2] += 1
                                        B[k2] ^= 1 << d2
                                    else:
                                        B[k2] ^= (1 << src2) | (1 << d2)
                                if x < v:
                                    v = x
                                    if v <= alpha:
                                        break
                        finally:
                            self.path.discard(nk)
                finally:
                    if src < 0:
                        R[k] += 1
                        B[k] ^= 1 << d
                    else:
                        B[k] ^= (1 << src) | (1 << d)
                if v > best:
                    best = v
                    bm = m
                    self.partial = m
                    if v > alpha:
                        alpha = v
        finally:
            self.path.discard(key)
        return best, bm