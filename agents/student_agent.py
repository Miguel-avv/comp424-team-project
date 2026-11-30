"""Student agent: edit ONLY this file.

Iterative-deepening minimax with alpha-beta pruning, a transposition table,
history/threat move ordering, threat-based move filtering and a linear evaluation whose
weights were tuned offline by hill climbing (the tuned numbers are written into this file).
"""
from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES, check_move_validity, random_move
from operator import itemgetter
import constants
import random
import time

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------
WIN = 1_000_000          # terminal score; a quicker win scores a little higher (WIN + depth left)
TIME_BUDGET = 1.65       # seconds per move (hard limit is STEP_TIME_LIMIT = 2.0)
MAX_DEPTH = 64
TT_MAX = 400_000
EXACT, LOWER, UPPER = 0, 1, 2
N = 4                    # board is N x N, cells are numbered r * N + c

# Evaluation weights (all tuned offline by hill climbing, see tune.py). Layout for win length k:
#   0-2          reserve value per size S, M, L (per piece still in hand)
#   3-5          value of a top piece of size S, M, L
#   6, 7         extra value per line through its square: non-large piece, large piece
#   8 .. 8+k-2   value of an open line missing n = 1 .. k-1 squares
#   next         blocker factor: a line is worth this much per enemy piece we would have to cover
#   next 2       pin penalties: enemy piece sits on ours inside a line missing n = 1, 2 squares
#   next         bonus per square the side could complete next move (a threat)
#   last         bonus when the enemy has two different threatened squares
WEIGHTS = {
    4: [1, 2, 4, 2, 4.332, 10, 2.056, 7.107, 150, 14.982, 1.942, 0.145, 152.756, 11.647, 105.593, 292.237],
    3: [1, 2, 4, 2, 5, 10, 2, 4, 150, 20, 0.25, 80, 15, 100, 400],
}
# Allowed range per weight index (for the tuner): (low, high) for kinds of weights.

class SearchTimeout(Exception):
    pass


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. Runs once per game; builds the hash keys and empty tables."""
        super().__init__()
        self.name = "StudentAgent"
        rng = random.Random(424)
        # zob[size][player][cell]; reserves are implied by the board, so they need no key.
        self.zob = [[None] + [[rng.getrandbits(62) for _ in range(N * N)] for _ in (1, 2)]
                    for _ in range(3)]
        self.side_key = rng.getrandbits(62)
        self.tt = {}
        self.hist = [0] * (3 * N * N)
        self.obstacle = -2
        self.k = 0
        self.W = None
        self.fixed_depth = None          # set by the tuning script only
        self.time_budget = TIME_BUDGET
        self.nodes = 0
        self.last_depth = 0
        self.partial = None
        self.turns = 0

    # ------------------------------------------------------------------------------------
    # Setup of the search state from the numpy arrays
    # ------------------------------------------------------------------------------------
    def _setup(self, board, reserves):
        k = int(constants.WIN_LENGTH)
        self.allow_moves = bool(constants.ALLOW_MOVES)
        obs = -1
        for r in range(N):
            for c in range(N):
                if board[r, c, 0] == constants.OBSTACLE:
                    obs = r * N + c
        if obs != self.obstacle or k != self.k:
            self.obstacle, self.k = obs, k
            self.cells = [c for c in range(N * N) if c != obs]
            lines = []
            for ln in LINES[k]:
                idx = tuple(r * N + c for r, c in ln)
                if obs not in idx:                      # a line through the obstacle can't win
                    lines.append(idx)
            self.lines = lines
            thru = [[] for _ in range(N * N)]
            for ln in lines:
                for c in ln:
                    thru[c].append(ln)
            # aff[src + 1][dst]: the lines whose owners can change when src -> dst is played
            self.aff = []
            for s in range(-1, N * N):
                row = []
                for d in range(N * N):
                    seen, out = set(), []
                    for cell in (s, d):
                        if cell >= 0:
                            for ln in thru[cell]:
                                if ln not in seen:
                                    seen.add(ln)
                                    out.append(ln)
                    row.append(out)
                self.aff.append(row)
            self.cellw = [len(thru[c]) for c in range(N * N)]
            self.centre = [1 if (1 <= c // N <= N - 2 and 1 <= c % N <= N - 2) else 0
                           for c in range(N * N)]
        if self.W is None or len(self.W) != len(WEIGHTS[k]):
            self.W = list(WEIGHTS[k])

        self.sl = [[0] * (N * N) for _ in range(3)]       # sl[size][cell] = owner of that slot
        self.top_o = [0] * (N * N)
        self.top_s = [-1] * (N * N)
        h = 0
        for r in range(N):
            for c in range(N):
                cell = r * N + c
                if cell == obs:
                    self.top_o[cell], self.top_s[cell] = 3, 3
                    continue
                for s in range(3):
                    own = int(board[r, c, s])
                    if own:
                        self.sl[s][cell] = own
                        h ^= self.zob[s][own][cell]
                self._retop(cell)
        self.h = h
        self.res = [[0, 0, 0], [int(x) for x in reserves[1]], [int(x) for x in reserves[2]]]

    def _retop(self, cell):
        sl = self.sl
        for s in (2, 1, 0):
            own = sl[s][cell]
            if own:
                self.top_o[cell], self.top_s[cell] = own, s
                return
        self.top_o[cell], self.top_s[cell] = 0, -1

    # ------------------------------------------------------------------------------------
    # Make / unmake (in place, no validation: moves come from _gen)
    # ------------------------------------------------------------------------------------
    def _apply(self, p, src, dst, s):
        z = self.zob[s][p]
        sl = self.sl[s]
        if src < 0:
            self.res[p][s] -= 1
            self.h ^= z[dst]
        else:
            sl[src] = 0
            self._retop(src)
            self.h ^= z[src] ^ z[dst]
        sl[dst] = p
        self.top_o[dst] = p
        self.top_s[dst] = s

    def _undo(self, p, src, dst, s):
        z = self.zob[s][p]
        sl = self.sl[s]
        sl[dst] = 0
        self._retop(dst)
        if src < 0:
            self.res[p][s] += 1
            self.h ^= z[dst]
        else:
            sl[src] = p
            self._retop(src)
            self.h ^= z[src] ^ z[dst]

    def _winner(self, p, src, dst):
        """After p played src -> dst: return 3 - p if the enemy has a line (the uncovering rule
        gives the enemy priority), p if p has one, else 0. Only lines through src/dst can change."""
        o = 3 - p
        to = self.top_o
        mine = False
        for ln in self.aff[src + 1][dst]:
            a = to[ln[0]]
            if a != 1 and a != 2:
                continue
            for c in ln:
                if to[c] != a:
                    break
            else:
                if a == o:
                    return o
                mine = True
        return p if mine else 0

    # ------------------------------------------------------------------------------------
    # Move generation, scanning for threats, evaluation
    # ------------------------------------------------------------------------------------
    def _gen(self, p):
        to, ts, cells = self.top_o, self.top_s, self.cells
        rp = self.res[p]
        moves = []
        for s in (0, 1, 2):
            if rp[s] > 0:
                for c in cells:
                    if ts[c] < s:
                        moves.append((-1, c, s))
        if self.allow_moves:
            for c in cells:
                if to[c] == p:
                    s = ts[c]
                    for d in cells:
                        if d != c and ts[d] < s:
                            moves.append((c, d, s))
        return moves

    def _largest(self, p):
        rp = self.res[p]
        return 2 if rp[2] else (1 if rp[1] else (0 if rp[0] else -1))

    def _scan(self, p):
        """Return (win_cells, block, hot).
        win_cells: cells where p could complete a line by placing from its reserve.
        block: the cells of one enemy line the enemy can complete by placing from its reserve
               next turn (p must interfere with it), or None.
        hot: the missing cell of every line where either side holds all but one (ordering only)."""
        o = 3 - p
        to, ts = self.top_o, self.top_s
        k1 = self.k - 1
        mp, mo = self._largest(p), self._largest(o)
        win_cells, block, hot = set(), None, set()
        for ln in self.lines:
            m = oc = 0
            non_me = non_op = -1
            for c in ln:
                t = to[c]
                if t != p:
                    non_me = c
                    if t == o:
                        oc += 1
                    else:
                        non_op = c
                else:
                    non_op = c
                    m += 1
            if m == k1:
                hot.add(non_me)
                if oc <= 1 and mp > ts[non_me]:
                    win_cells.add(non_me)
            elif oc == k1:
                hot.add(non_op)
                if m <= 1 and mo > ts[non_op] and block is None:
                    block = ln
        return win_cells, block, hot

    def _eval(self, p):
        """Score for the player to move p. Returns WIN if p can complete a line by placing."""
        o = 3 - p
        to, ts, sl = self.top_o, self.top_s, self.sl
        W, k, res, cellw = self.W, self.k, self.res, self.cellw
        k1 = k - 1
        allow = self.allow_moves
        lb_i, bf_i = 8, 8 + k1
        pn_i, th_i = bf_i + 1, bf_i + 3
        db_i = th_i + 1
        bf = W[bf_i]
        score = [0.0, 0.0, 0.0]
        largest_res = [-1, self._largest(1), self._largest(2)]
        largest_top = [-1, -1, -1]
        pieces = [None, [], []]
        under = [0] * (N * N)                    # bit t set: owner t has a piece under the top
        for s in (1, 2):
            r = res[s]
            score[s] = W[0] * r[0] + W[1] * r[1] + W[2] * r[2]
        for c in self.cells:
            t = to[c]
            if t == 0:
                continue
            s = ts[c]
            u = 0
            for lower in range(s):
                u |= sl[lower][c]
            under[c] = u
            score[t] += W[3 + s] + (W[7] if s == 2 else W[6]) * cellw[c]
            pieces[t].append((c, s, bool(u & (3 - t))))     # last item: lifting it reveals the enemy
            if s > largest_top[t]:
                largest_top[t] = s
        threats = [None, None, None]
        for side in (1, 2):
            other = 3 - side
            largest = largest_res[side]
            if allow and largest_top[side] > largest:
                largest = largest_top[side]
            thr = set()
            mine_pieces = pieces[side]
            for ln in self.lines:
                n = nb = npin = 0
                maxb = -1
                gap = -1
                for c in ln:
                    if to[c] != side:
                        n += 1
                        gap = c
                        if to[c] == other:
                            nb += 1
                            if ts[c] > maxb:
                                maxb = ts[c]
                            if under[c] & side:
                                npin += 1
                if 1 <= n <= k1 and (nb == 0 or maxb < largest):
                    score[side] += W[lb_i + n - 1] * (bf ** nb if nb else 1.0)
                if npin and n <= 2:
                    score[other] -= npin * W[pn_i + n - 1]
                if n == 1:
                    gs = ts[gap]
                    if largest_res[side] > gs:
                        if side == p:
                            return WIN                    # placing completes a line right now
                        thr.add(gap)
                    elif allow:
                        for c, s, cov in mine_pieces:
                            if s > gs and not cov and c not in ln:
                                thr.add(gap)
                                break
            score[side] += W[th_i] * len(thr)
            threats[side] = thr
        if len(threats[o]) >= 2:
            score[o] += W[db_i]                          # two threats cannot both be blocked
        return score[p] - score[o]

    def _order(self, p, moves, ttm, win_cells, block, hot):
        to, ts, hist, cellw = self.top_o, self.top_s, self.hist, self.cellw
        o = 3 - p
        scored = []
        for mv in moves:
            src, dst, s = mv
            sc = hist[s * 16 + dst] + cellw[dst] * 4 + s * 2
            if to[dst] == o:
                sc += 30 + 10 * ts[dst]
            if dst in win_cells:
                sc += 100000
            if dst in hot:
                sc += 3000
            if block is not None and dst in block:
                sc += 5000
            if mv == ttm:
                sc += 10 ** 9
            scored.append((sc, mv))
        scored.sort(key=itemgetter(0), reverse=True)
        return [mv for _, mv in scored]

    # ------------------------------------------------------------------------------------
    # Alpha-beta (negamax). Score is from the view of p, the player to move.
    # ------------------------------------------------------------------------------------
    def _search(self, p, depth, alpha, beta, ply):
        self.nodes += 1
        if (self.nodes & 127) == 0 and time.perf_counter() >= self.deadline:
            raise SearchTimeout()
        if ply >= constants.MAX_PLIES:
            return 0.0                                        # draw by the ply cap
        if depth <= 0:
            return self._eval(p)

        o = 3 - p
        alpha0 = alpha
        key = self.h ^ (self.side_key if p == 2 else 0)
        if ply + depth >= constants.MAX_PLIES:
            key ^= (ply + 1) * 0x9E3779B97F4A7C15             # near the cap the ply matters
        entry = self.tt.get(key)
        ttm = None
        if entry is not None:
            e_depth, e_flag, e_val, ttm = entry
            if e_depth >= depth:
                if e_flag == EXACT:
                    return e_val
                if e_flag == LOWER:
                    if e_val > alpha:
                        alpha = e_val
                elif e_val < beta:
                    beta = e_val
                if alpha >= beta:
                    return e_val

        moves = self._gen(p)
        if not moves:
            if self.allow_moves:
                return -(WIN + depth)                         # no legal move loses
            if not self._gen(o):
                return 0.0                                    # nobody can place: draw
            return -self._search(o, depth - 1, -beta, -alpha, ply + 1)   # p passes

        win_cells, block, hot = self._scan(p)
        if block is not None:                                 # the enemy wins next turn unless we
            sl = self.sl                                      # interfere, win, or lift a stack
            kept = [mv for mv in moves
                    if mv[1] in block or mv[1] in win_cells
                    or (mv[0] >= 0 and any(sl[t][mv[0]] for t in range(mv[2])))]
            if kept:
                moves = kept
        moves = self._order(p, moves, ttm, win_cells, block, hot)

        best, best_mv = -float("inf"), None
        for mv in moves:
            src, dst, s = mv
            self._apply(p, src, dst, s)
            w = self._winner(p, src, dst)
            if w == p:
                self._undo(p, src, dst, s)
                self.tt[key] = (depth, EXACT, WIN + depth, mv)
                return WIN + depth
            if w == o:
                score = -(WIN + depth)                        # lifting uncovered the enemy's line
            else:
                score = -self._search(o, depth - 1, -beta, -alpha, ply + 1)
            self._undo(p, src, dst, s)
            if score > best:
                best, best_mv = score, mv
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        self.hist[s * 16 + dst] += depth * depth
                        break

        if len(self.tt) > TT_MAX:
            self.tt.clear()
        flag = EXACT
        if best <= alpha0:
            flag = UPPER
        elif best >= beta:
            flag = LOWER
        self.tt[key] = (depth, flag, best, best_mv)
        return best

    def _root(self, p, depth, moves, ply):
        """Search every root move to `depth`; moves[0] is the previous best. Returns (score, move)."""
        o = 3 - p
        alpha, beta = -float("inf"), float("inf")
        best, best_mv = -float("inf"), moves[0]
        for mv in moves:
            src, dst, s = mv
            self._apply(p, src, dst, s)
            w = self._winner(p, src, dst)
            if w == p:
                score = WIN + depth
            elif w == o:
                score = -(WIN + depth)
            else:
                try:
                    score = -self._search(o, depth - 1, -beta, -alpha, ply + 1)
                except SearchTimeout:
                    self._undo(p, src, dst, s)
                    self.partial = (best, best_mv)
                    raise
            self._undo(p, src, dst, s)
            if score > best:
                best, best_mv = score, mv
                if best > alpha:
                    alpha = best
            if score >= WIN:
                break
        return best, best_mv

    # ------------------------------------------------------------------------------------
    # Iterative deepening
    # ------------------------------------------------------------------------------------
    def ids(self, p, moves, ply):
        """Search depth 1, 2, 3, ... until the deadline; return the best move found.

        A depth that finishes replaces the answer. A depth cut off by the deadline still counts
        if its first move (the previous best) was searched and a later move beat it: that later
        move was searched fully, so its score is real."""
        best_mv = moves[0]
        top = min(self.fixed_depth or MAX_DEPTH, max(1, constants.MAX_PLIES - ply))
        for depth in range(1, top + 1):
            self.partial = None
            try:
                score, mv = self._root(p, depth, moves, ply)
            except SearchTimeout:
                part = self.partial
                if part is not None and part[0] > -float("inf") and part[1] != moves[0]:
                    best_mv = part[1]
                break
            best_mv = mv
            self.last_depth = depth
            moves.remove(mv)
            moves.insert(0, mv)
            if abs(score) >= WIN:                              # forced win / forced loss
                break
        return best_mv

    def step(self, board, reserves, player, opponent):
        """Return the Move to play."""
        start = time.perf_counter()
        self.deadline = start + self.time_budget
        self.nodes = 0
        ply = 2 * self.turns + player - 1                      # plies played so far
        self.turns += 1
        try:
            self._setup(board, reserves)
            self.hist = [x >> 2 for x in self.hist]            # age the history table
            moves = self._gen(player)
            if not moves:
                return random_move(board, reserves, player)
            if len(moves) > 1:
                win_cells, block, hot = self._scan(player)
                moves = self._order(player, moves, None, win_cells, block, hot)
                best = self.ids(player, moves, ply)
            else:
                best = moves[0]
            src, dst, size = best
            move = Move(None if src < 0 else (src // N, src % N), (dst // N, dst % N), size)
            if check_move_validity(board, reserves, player, move):
                return move
        except Exception:
            pass
        return random_move(board, reserves, player)