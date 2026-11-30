"""Negamax + alpha-beta with iterative deepening, a Zobrist-keyed transposition
table, killer/history move ordering and a bitboard line evaluation.
The search updates a local copy of the stacks and visible-piece masks.
"""
from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES
import constants
import random
import time

WIN, INF = 100000, 10**9
LINE_BY_MISSING = {1: 150, 2: 20, 3: 3}
PIECE_W = (2, 5, 10)
RESERVE_W = (1, 2, 4)
PIN_BY_MISSING = {1: 80, 2: 15}
EXACT, LOWER, UPPER = 0, 1, 2
TT_LIMIT = 100_000


@register_agent("agent_frankestein")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.size = constants.BOARD_SIZE
        self.area = self.size ** 2
        self.rng = random.Random(424)
        self.Z = [[[self.rng.getrandbits(64) for _ in range(3)]
                   for _ in range(3)] for _ in range(self.area)]
        self.ZR = [[[] for _ in range(3)] for _ in range(3)]
        self.previous_ply = None
        self.previous_opponent_reserve = None
        self.tt = {}
        self.hist = {}
        self.killers = [[None, None] for _ in range(constants.MAX_PLIES + 1)]
        self.last_depth = self.nodes = 0

    def load(self, board, reserves):
        """Copy the numpy position into lists, masks and a Zobrist hash."""
        self.S, self.bb, self.h = [0] * (3 * self.area), [0, 0, 0], 0
        self.R = [list(map(int, row)) for row in reserves]
        self.cells = []
        for i in range(self.area):
            r, c = divmod(i, self.size)
            if board[r, c, 0] == constants.OBSTACLE:
                continue
            self.cells.append(i)
            for s in range(3):
                p = int(board[r, c, s])
                if p:
                    self.S[3 * i + s] = p
                    self.h ^= self.Z[i][s][p]
            self.refresh(i)

        for p in (1, 2):
            for s in range(3):
                keys = self.ZR[p][s]
                while len(keys) <= self.R[p][s]:
                    keys.append(self.rng.getrandbits(64))
                self.h ^= keys[self.R[p][s]]

        live = [
            ln for ln in LINES[constants.WIN_LENGTH]
            if all(r * self.size + c in self.cells for r, c in ln)
        ]
        self.lines = [
            (
                sum(1 << (r * self.size + c) for r, c in ln),
                [r * self.size + c for r, c in ln],
            )
            for ln in live
        ]
        self.cell_w = [
            sum(i in idx for _, idx in self.lines) for i in range(self.area)
        ]
        self.L = L = constants.WIN_LENGTH
        self.line_w = [LINE_BY_MISSING.get(L - c, 0) for c in range(L + 1)]
        self.pin_w = [PIN_BY_MISSING.get(L - c, 0) for c in range(L + 1)]

    def top(self, i):
        S, b = self.S, 3 * i
        for s in (2, 1, 0):
            if S[b + s]:
                return S[b + s], s
        return 0, -1

    def revealed_owner(self, cell, top_size):
        for size in range(top_size - 1, -1, -1):
            owner = self.S[3 * cell + size]
            if owner:
                return owner
        return 0

    def refresh(self, i):
        bit = 1 << i
        self.bb[1] &= ~bit
        self.bb[2] &= ~bit
        o = self.top(i)[0]
        if o:
            self.bb[o] |= bit

    def do(self, p, m):
        src, dst, s = m
        if src < 0:
            c = self.R[p][s]
            self.h ^= self.ZR[p][s][c] ^ self.ZR[p][s][c - 1]
            self.R[p][s] = c - 1
        else:
            self.S[3 * src + s] = 0
            self.h ^= self.Z[src][s][p]
            self.refresh(src)
        self.S[3 * dst + s] = p
        self.h ^= self.Z[dst][s][p]
        self.refresh(dst)

    def undo(self, p, m):
        src, dst, s = m
        self.S[3 * dst + s] = 0
        self.h ^= self.Z[dst][s][p]
        self.refresh(dst)
        if src < 0:
            c = self.R[p][s]
            self.h ^= self.ZR[p][s][c] ^ self.ZR[p][s][c + 1]
            self.R[p][s] = c + 1
        else:
            self.S[3 * src + s] = p
            self.h ^= self.Z[src][s][p]
            self.refresh(src)

    def has_line(self, p):
        b = self.bb[p]
        return any(b & m == m for m, _ in self.lines)

    def winner(self, last):
        """Check the opponent of the last mover first under the uncovering rule."""
        return 3 - last if self.has_line(3 - last) else last if self.has_line(last) else 0

    def gaps(self):
        """Squares that could complete a line for either player."""
        g = set()
        for m, _ in self.lines:
            for b in self.bb[1:]:
                if (b & m).bit_count() == self.L - 1:
                    g.add((m & ~b).bit_length() - 1)
        return g

    def gen(self, p):
        T = [self.top(i) for i in range(self.area)]
        cells, moves = self.cells, []
        for s in range(3):
            if self.R[p][s]:
                moves += [(-1, i, s) for i in cells if T[i][1] < s]
        if constants.ALLOW_MOVES:
            for i in cells:
                o, s = T[i]
                if o == p:
                    moves += [(i, j, s) for j in cells if j != i and T[j][1] < s]
        return moves, T

    def evaluate(self, p, ply, tops):
        """Score the position from the perspective of the side to move."""
        T, R, bb, cells = tops, self.R, self.bb, self.cells
        sc, thr, avail = [0, 0, 0], [0, set(), set()], [-1, -1, -1]

        for q in (1, 2):
            for s in range(3):
                if R[q][s]:
                    avail[q] = s
                    sc[q] += RESERVE_W[s] * R[q][s]

        for i in cells:
            o, s = T[i]
            if o:
                sc[o] += PIECE_W[s] + (4 if s == 2 else 2) * self.cell_w[i]
                if constants.ALLOW_MOVES and s > avail[o]:
                    avail[o] = s

        for mask, idx in self.lines:
            for q in (1, 2):
                o = 3 - q
                c = (bb[q] & mask).bit_count()
                if not c:
                    continue

                pins = sum(
                    T[i][0] == o and self.revealed_owner(i, T[i][1]) == q
                    for i in idx
                )
                sc[o] -= self.pin_w[c] * pins

                blockers = [T[i][1] for i in idx if T[i][0] == o]
                if not blockers:
                    sc[q] += self.line_w[c]
                elif max(blockers) < avail[q]:
                    sc[q] += self.line_w[c] >> (2 * len(blockers))

                if c == self.L - 1:
                    i = next(i for i in idx if T[i][0] != q)
                    ts = T[i][1]

                    if any(R[q][s] for s in range(ts + 1, 3)):
                        if q == p:
                            return WIN - ply - 1
                        thr[q].add(i)

                    elif constants.ALLOW_MOVES:
                        for src in cells:
                            owner, size = T[src]
                            if owner != q or size <= ts or mask & (1 << src):
                                continue

                            # Covering the destination removes its old visible owner.
                            # Check whether lifting the source lets the opponent win.
                            if self.revealed_owner(src, size) == o:
                                after = (bb[o] & ~(1 << i)) | (1 << src)
                                if any(after & line == line for line, _ in self.lines):
                                    continue

                            if q == p:
                                return WIN - ply - 1
                            thr[q].add(i)
                            break

        for q in (1, 2):
            sc[q] += 100 * len(thr[q])
        if len(thr[3 - p]) >= 2:
            sc[3 - p] += 400

        limit = WIN - constants.MAX_PLIES - 1
        return max(-limit, min(limit, sc[p] - sc[3 - p]))

    def search(self, p, depth, ply, alpha, beta):
        self.nodes += 1
        if time.perf_counter() >= self.deadline:
            raise TimeoutError

        w = self.winner(3 - p)
        if w:
            return WIN - ply if w == p else ply - WIN
        if ply >= constants.MAX_PLIES:
            return 0

        key = (self.h, p, ply)
        e = self.tt.get(key)
        tt_move = e[3] if e else None
        if e and e[0] >= depth:
            v, f = e[1], e[2]
            if f == EXACT or (f == LOWER and v >= beta) or (f == UPPER and v <= alpha):
                return v

        if depth <= 0:
            tops = [self.top(i) for i in range(self.area)]
            # A legal move needs a piece larger than some destination's top.
            # Its own source cannot satisfy that strict inequality.
            minimum = min((tops[i][1] for i in self.cells), default=3)
            available = any(
                count and size > minimum for size, count in enumerate(self.R[p])
            )
            if constants.ALLOW_MOVES and not available:
                available = any(owner == p and size > minimum for owner, size in tops)
            if available:
                return self.evaluate(p, ply, tops)

        moves, T = self.gen(p)
        if not moves:
            if constants.ALLOW_MOVES:
                return ply - WIN
            if not self.gen(3 - p)[0]:
                return 0
            return -self.search(3 - p, depth - 1, ply + 1, -beta, -alpha)

        K, H, o, gaps = self.killers[ply], self.hist, 3 - p, self.gaps()
        moves.sort(
            reverse=True,
            key=lambda m: (
                (m == tt_move) * 10**9
                + (m[1] in gaps) * 10**8
                + (m in K) * 10**7
                + H.get((p, m), 0)
                + (T[m[1]][0] == o) * 50
                + 5 * m[2]
            ),
        )

        a0, best, bm = alpha, -INF, None
        for m in moves:
            self.do(p, m)
            try:
                v = -self.search(o, depth - 1, ply + 1, -beta, -alpha)
            finally:
                self.undo(p, m)

            if v > best:
                best, bm = v, m
                alpha = max(alpha, v)
                if alpha >= beta:
                    if m != K[0]:
                        K[1], K[0] = K[0], m
                    H[p, m] = H.get((p, m), 0) + depth * depth
                    break

        flag = UPPER if best <= a0 else LOWER if best >= beta else EXACT
        if key in self.tt or len(self.tt) < TT_LIMIT:
            self.tt[key] = (depth, best, flag, bm)
        return best

    def root(self, p, depth, ply, moves, prev):
        gaps = self.gaps()
        moves.sort(
            reverse=True,
            key=lambda m: (m == prev, m[1] in gaps, self.hist.get((p, m), 0)),
        )
        alpha, self.partial = -INF, None
        for m in moves:
            self.do(p, m)
            try:
                v = -self.search(3 - p, depth - 1, ply + 1, -INF, -alpha)
            finally:
                self.undo(p, m)

            if v > alpha:
                alpha, self.partial = v, m
        return alpha, self.partial

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        limit = max(0.0, constants.STEP_TIME_LIMIT)
        self.deadline = start + limit - min(0.5, limit / 4)

        opponent_reserve = sum(map(int, reserves[opponent]))
        if self.previous_ply is None:
            ply = player - 1
        else:
            # In placement-only games the engine may skip forced-pass callbacks.
            # Each intervening opponent placement consumes exactly one reserve.
            rounds = 1
            if not constants.ALLOW_MOVES:
                rounds = max(1, self.previous_opponent_reserve - opponent_reserve)
            ply = self.previous_ply + 2 * rounds

        self.previous_ply = ply
        self.previous_opponent_reserve = opponent_reserve
        self.nodes = self.last_depth = 0
        if len(self.tt) >= TT_LIMIT:
            self.tt.clear()
        self.hist = {m: v >> 1 for m, v in self.hist.items()}

        self.load(board, reserves)
        moves = self.gen(player)[0]
        if not moves:
            return None

        best = moves[0]
        for move in moves:
            if time.perf_counter() >= self.deadline:
                break
            self.do(player, move)
            won = self.winner(player) == player
            self.undo(player, move)
            if won:
                src, dst, size = move
                return Move(
                    None if src < 0 else divmod(src, self.size),
                    divmod(dst, self.size),
                    size,
                )

        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                score, best = self.root(player, depth, ply, moves, best)
            except TimeoutError:
                best = self.partial or best
                break

            self.last_depth = depth
            if abs(score) >= WIN - constants.MAX_PLIES:
                break

        src, dst, s = best
        return Move(
            None if src < 0 else divmod(src, self.size),
            divmod(dst, self.size),
            s,
        )