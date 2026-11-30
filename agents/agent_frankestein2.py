"""Iterative-deepening negamax with alpha-beta pruning for Goblet and Gobblers."""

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


@register_agent("agent_frankestein2")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.size = constants.BOARD_SIZE
        self.area = self.size ** 2

        self.rng = random.Random(424)
        self.Z = [
            [
                [self.rng.getrandbits(64) for _ in range(3)]
                for _ in range(3)
            ]
            for _ in range(self.area)
        ]
        self.ZR = [[[] for _ in range(3)] for _ in range(3)]

        self.previous_ply = None
        self.previous_opponent_reserve = None
        self.visits = {}
        self.tt = {}
        self.hist = {}
        self.killers = [
            [None, None] for _ in range(constants.MAX_PLIES + 1)
        ]
        self.last_depth = self.nodes = 0

    def load(self, board, reserves):
        """Read the referee's board into stacks, visible-piece masks and a hash."""
        self.S, self.bb, self.h = [0] * (3 * self.area), [0, 0, 0], 0
        self.R = [list(map(int, row)) for row in reserves]
        self.tops = [(0, -1)] * self.area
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
            line for line in LINES[constants.WIN_LENGTH]
            if all(r * self.size + c in self.cells for r, c in line)
        ]
        self.lines = [
            (
                sum(1 << (r * self.size + c) for r, c in line),
                [r * self.size + c for r, c in line],
            )
            for line in live
        ]
        self.cell_w = [
            sum(i in cells for _, cells in self.lines)
            for i in range(self.area)
        ]
        self.L = constants.WIN_LENGTH
        self.line_w = [
            LINE_BY_MISSING.get(self.L - count, 0)
            for count in range(self.L + 1)
        ]
        self.pin_w = [
            PIN_BY_MISSING.get(self.L - count, 0)
            for count in range(self.L + 1)
        ]

    def top(self, i):
        base = 3 * i
        for size in (2, 1, 0):
            if self.S[base + size]:
                return self.S[base + size], size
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
        self.tops[i] = self.top(i)
        owner = self.tops[i][0]
        if owner:
            self.bb[owner] |= bit

    def do(self, p, move):
        src, dst, size = move
        if src < 0:
            count = self.R[p][size]
            self.h ^= self.ZR[p][size][count] ^ self.ZR[p][size][count - 1]
            self.R[p][size] = count - 1
        else:
            self.S[3 * src + size] = 0
            self.h ^= self.Z[src][size][p]
            self.refresh(src)

        self.S[3 * dst + size] = p
        self.h ^= self.Z[dst][size][p]
        self.refresh(dst)

    def undo(self, p, move):
        src, dst, size = move
        self.S[3 * dst + size] = 0
        self.h ^= self.Z[dst][size][p]
        self.refresh(dst)

        if src < 0:
            count = self.R[p][size]
            self.h ^= self.ZR[p][size][count] ^ self.ZR[p][size][count + 1]
            self.R[p][size] = count + 1
        else:
            self.S[3 * src + size] = p
            self.h ^= self.Z[src][size][p]
            self.refresh(src)

    def has_line(self, p):
        visible = self.bb[p]
        return any(visible & mask == mask for mask, _ in self.lines)

    def winner(self, last):
        # The opponent wins first if lifting a piece uncovered their line.
        if self.has_line(3 - last):
            return 3 - last
        if self.has_line(last):
            return last
        return 0

    def gaps(self):
        gaps = set()
        for mask, _ in self.lines:
            for visible in self.bb[1:]:
                if (visible & mask).bit_count() == self.L - 1:
                    gaps.add((mask & ~visible).bit_length() - 1)
        return gaps

    def gen(self, p):
        tops = self.tops
        cells, moves = self.cells, []

        for size in range(3):
            if self.R[p][size]:
                moves += [
                    (-1, dst, size) for dst in cells if tops[dst][1] < size
                ]

        if constants.ALLOW_MOVES:
            for src in cells:
                owner, size = tops[src]
                if owner == p:
                    moves += [
                        (src, dst, size) for dst in cells
                        if dst != src and tops[dst][1] < size
                    ]
        return moves, tops

    def evaluate(self, p, ply, tops):
        """Score a position from the perspective of the side to move."""
        reserves, masks, cells = self.R, self.bb, self.cells
        scores = [0, 0, 0]
        threats = [0, set(), set()]
        available = [-1, -1, -1]

        for side in (1, 2):
            for size in range(3):
                if reserves[side][size]:
                    available[side] = size
                    scores[side] += RESERVE_W[size] * reserves[side][size]

        for i in cells:
            owner, size = tops[i]
            if owner:
                scores[owner] += (
                    PIECE_W[size]
                    + (4 if size == 2 else 2) * self.cell_w[i]
                )
                if constants.ALLOW_MOVES and size > available[owner]:
                    available[owner] = size

        for mask, line in self.lines:
            for side in (1, 2):
                other = 3 - side
                count = (masks[side] & mask).bit_count()
                if not count:
                    continue

                pins = self.pin_w[count] and sum(
                    tops[i][0] == other
                    and self.revealed_owner(i, tops[i][1]) == side
                    for i in line
                )
                scores[other] -= self.pin_w[count] * pins

                blockers = [tops[i][1] for i in line if tops[i][0] == other]
                if not blockers:
                    scores[side] += self.line_w[count]
                elif max(blockers) < available[side]:
                    scores[side] += self.line_w[count] >> (2 * len(blockers))

                if count != self.L - 1:
                    continue

                dst = next(i for i in line if tops[i][0] != side)
                dst_size = tops[dst][1]

                if any(reserves[side][s] for s in range(dst_size + 1, 3)):
                    if side == p:
                        return WIN - ply - 1
                    threats[side].add(dst)

                elif constants.ALLOW_MOVES:
                    for src in cells:
                        owner, size = tops[src]
                        if owner != side or size <= dst_size:
                            continue

                        revealed = self.revealed_owner(src, size)

                        # A source inside the target line must remain ours.
                        if mask & (1 << src) and revealed != side:
                            continue

                        # Covering dst and uncovering src happen in one move.
                        if revealed == other:
                            after = (masks[other] & ~(1 << dst)) | (1 << src)
                            if any(
                                after & other_line == other_line
                                for other_line, _ in self.lines
                            ):
                                continue

                        if side == p:
                            return WIN - ply - 1
                        threats[side].add(dst)
                        break

        for side in (1, 2):
            scores[side] += 100 * len(threats[side])
        if len(threats[3 - p]) >= 2:
            scores[3 - p] += 400

        limit = WIN - constants.MAX_PLIES - 1
        return max(-limit, min(limit, scores[p] - scores[3 - p]))

    def search(self, p, depth, ply, alpha, beta):
        self.nodes += 1
        if time.perf_counter() >= self.deadline:
            raise TimeoutError

        winner = self.winner(3 - p)
        if winner:
            return WIN - ply if winner == p else ply - WIN
        if ply >= constants.MAX_PLIES:
            return 0

        key = (self.h, p, ply)
        entry = self.tt.get(key)
        cached_move = entry[3] if entry else None
        if entry and entry[0] >= depth:
            value, flag = entry[1], entry[2]
            if (
                flag == EXACT
                or (flag == LOWER and value >= beta)
                or (flag == UPPER and value <= alpha)
            ):
                return value

        if depth <= 0:
            tops = self.tops
            minimum = min((tops[i][1] for i in self.cells), default=3)
            available = any(
                count and size > minimum
                for size, count in enumerate(self.R[p])
            )
            if constants.ALLOW_MOVES and not available:
                available = any(
                    owner == p and size > minimum for owner, size in tops
                )
            if available:
                return self.evaluate(p, ply, tops)

        moves, tops = self.gen(p)
        if not moves:
            if constants.ALLOW_MOVES:
                return ply - WIN
            if not self.gen(3 - p)[0]:
                return 0
            return -self.search(3 - p, depth - 1, ply + 1, -beta, -alpha)

        killers = self.killers[ply]
        history = self.hist
        opponent = 3 - p
        gaps = self.gaps()
        moves.sort(
            reverse=True,
            key=lambda m: (
                (m == cached_move) * 10**9
                + (m[1] in gaps) * 10**8
                + (m in killers) * 10**7
                + history.get((p, m), 0)
                + (tops[m[1]][0] == opponent) * 50
                + 5 * m[2]
            ),
        )

        original_alpha = alpha
        best, best_move = -INF, None

        for move in moves:
            self.do(p, move)
            try:
                value = -self.search(opponent, depth - 1, ply + 1, -beta, -alpha)
            finally:
                self.undo(p, move)

            if value > best:
                best, best_move = value, move
                alpha = max(alpha, value)
                if alpha >= beta:
                    if move != killers[0]:
                        killers[1], killers[0] = killers[0], move
                    history[p, move] = history.get((p, move), 0) + depth * depth
                    break

        flag = UPPER if best <= original_alpha else LOWER if best >= beta else EXACT
        if key in self.tt or len(self.tt) < TT_LIMIT:
            self.tt[key] = (depth, best, flag, best_move)
        return best

    def root(self, p, depth, ply, moves, previous):
        gaps = self.gaps()
        moves.sort(
            reverse=True,
            key=lambda m: (m == previous, m[1] in gaps, self.hist.get((p, m), 0)),
        )
        alpha, self.partial = -INF, None

        for move in moves:
            self.do(p, move)
            try:
                penalty = min(18, 6 * self.visits.get((self.h, 3 - p), 0))
                # Shift the child window to account for the root-only penalty.
                value = -self.search(
                    3 - p, depth - 1, ply + 1, -INF, -alpha - penalty
                ) - penalty
            finally:
                self.undo(p, move)

            if value > alpha:
                alpha, self.partial = value, move

        return alpha, self.partial

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        limit = max(0.0, constants.STEP_TIME_LIMIT)
        self.deadline = start + limit - min(0.5, limit / 4)

        opponent_reserve = sum(map(int, reserves[opponent]))
        if self.previous_ply is None:
            ply = player - 1
        else:
            rounds = 1
            if not constants.ALLOW_MOVES:
                rounds = max(1, self.previous_opponent_reserve - opponent_reserve)
            ply = self.previous_ply + 2 * rounds

        self.previous_ply = ply
        self.previous_opponent_reserve = opponent_reserve
        self.nodes = self.last_depth = 0

        if len(self.tt) >= TT_LIMIT:
            self.tt.clear()
        self.hist = {move: value >> 1 for move, value in self.hist.items()}

        self.load(board, reserves)
        key = (self.h, player)
        self.visits[key] = self.visits.get(key, 0) + 1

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

        self.do(player, best)
        key = (self.h, opponent)
        self.visits[key] = self.visits.get(key, 0) + 1
        self.undo(player, best)

        src, dst, size = best
        return Move(
            None if src < 0 else divmod(src, self.size),
            divmod(dst, self.size),
            size,
        )