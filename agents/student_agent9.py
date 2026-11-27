"""Student agent: edit ONLY this file."""
import time
 
import constants
from agents.agent import Agent
from store import register_agent
from helpers import (LINES, check_endgame, copy_state, execute_move,
                     get_valid_moves, must_pass, state_key, top_view)
 
WIN = 100_000
INF = float("inf")
TABLE_LIMIT = 500_000   # clear the transposition table above this size (memory cap is 500 MB)
 
# Evaluation weights. After tuning, paste the values from tuned_weights.json here.
DEFAULT_W = {
    "res_S": 1, "res_M": 2, "res_L": 4,      # piece still in reserve
    "top_S": 2, "top_M": 5, "top_L": 10,     # piece on top of a cell
    "cell": 2,                               # per line through the cell a top piece sits on
    "line1": 3, "line2": 20, "line3": 150,   # open line with 1 / 2 / 3 of our top pieces
    "threat": 100,                           # per square we can fill next move to complete a line
    "pin": 80,                               # penalty: covering their piece in their 3-line gap
    "double": 400,                           # opponent of the side to move has 2+ threats
}
 
 
@register_agent("student_agent9")          # do not change this string
class StudentAgent(Agent):
    def __init__(self, weights=None, fixed_depth=None):
        """Runs once per game. weights / fixed_depth are only used by tune.py;
        the simulator calls StudentAgent() and gets DEFAULT_W with the time limit."""
        super().__init__()
        self.name = "StudentAgent"
        self.W = dict(DEFAULT_W)
        if weights:
            self.W.update(weights)
        self.fixed_depth = fixed_depth
        self.turns = 0
        self.last_depth = 0
        # Kept for the whole game (learning within a game is allowed), reset by the next game's __init__.
        self.table, self.history, self.killers = {}, {}, {}
 
    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        self.deadline = INF if self.fixed_depth else start + max(0.0, constants.STEP_TIME_LIMIT - 0.3)
        ply = 2 * self.turns + player - 1
        self.turns += 1
        self.last_depth = 0
        if len(self.table) > TABLE_LIMIT:
            self.table.clear()
 
        self.lines = [line for line in LINES[constants.WIN_LENGTH]
                      if all(board[r, c, 0] != constants.OBSTACLE for r, c in line)]
        self.cell_weight = {}
        for line in self.lines:
            for cell in line:
                self.cell_weight[cell] = self.cell_weight.get(cell, 0) + self.W["cell"]
 
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None
        best = moves[0]   # legal fallback if the first search runs out of time
        max_depth = constants.MAX_PLIES - ply
        if self.fixed_depth:
            max_depth = min(max_depth, self.fixed_depth)
        for depth in range(1, max_depth + 1):
            try:
                score, move = self.alphabetaSearch(board, reserves, player, depth, ply, -INF, INF, moves)
            except TimeoutError:
                break
            if move is not None:
                best = move
            self.last_depth = depth
            if abs(score) >= WIN - constants.MAX_PLIES:
                break
        return best
 
    def alphabetaSearch(self, board, reserves, player, depth, ply, alpha, beta, moves=None):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError
        opponent = 3 - player
        key = (state_key(board, reserves, player), ply)
        preferred = None
        entry = self.table.get(key)
        if entry:
            saved_depth, score, flag, preferred = entry
            if saved_depth >= depth:
                if (flag == "exact" or (flag == "lower" and score >= beta)
                        or (flag == "upper" and score <= alpha)):
                    return score, preferred
        over, winner, _ = check_endgame(board, reserves, player, ply)
        if over:
            if winner == player:
                return WIN - ply, None
            if winner == opponent:
                return ply - WIN, None
            return 0, None
 
        if not constants.ALLOW_MOVES and must_pass(board, reserves, player):
            value, _ = self.alphabetaSearch(board, reserves, opponent, max(0, depth - 1),
                                            ply + 1, -beta, -alpha)
            return -value, None
 
        if depth == 0:
            value = self.evaluate(board, reserves, player, ply)
            self.table[key] = (0, value, "exact", None)
            return value, None
        if moves is None:
            moves = get_valid_moves(board, reserves, player)
 
        killer = self.killers.get(ply)
        moves.sort(key=lambda m: (m == preferred, m == killer,
                                  self.history.get((player, m), 0), m.size),
                   reverse=True)
        initial_alpha = alpha
        best_score, best_move = -INF, None
        for move in moves:
            child, remaining = copy_state(board, reserves)
            execute_move(child, remaining, player, move)
            value, _ = self.alphabetaSearch(child, remaining, opponent, depth - 1, ply + 1, -beta, -alpha)
            if -value > best_score:
                best_score, best_move = -value, move
            alpha = max(alpha, best_score)
            if alpha >= beta:
                self.killers[ply] = move
                h = (player, move)
                self.history[h] = self.history.get(h, 0) + depth * depth
                break
 
        flag = "exact"
        if best_score <= initial_alpha:
            flag = "upper"
        elif best_score >= beta:
            flag = "lower"
        self.table[key] = (depth, best_score, flag, best_move)
        return best_score, best_move
 
    def evaluate(self, board, reserves, player, ply):
        W = self.W
        res_w = (W["res_S"], W["res_M"], W["res_L"])
        top_w = (W["top_S"], W["top_M"], W["top_L"])
        line_w = (0, W["line1"], W["line2"], W["line3"], 0)
 
        owners, sizes = top_view(board)
        score = [0, 0, 0]
        reserve_size = [-1, -1, -1]
        pieces = [[], [], []]
        threats = [set(), set(), set()]
        for side in (1, 2):
            for size in range(3):
                count = int(reserves[side, size])
                if count:
                    reserve_size[side] = size
                    score[side] += count * res_w[size]
 
        for r in range(owners.shape[0]):
            for c in range(owners.shape[1]):
                cell = (r, c)
                side = int(owners[cell])
                if side in (1, 2):
                    size = int(sizes[cell])
                    pieces[side].append((cell, size))
                    score[side] += top_w[size] + self.cell_weight.get(cell, 0)
        for side in (1, 2):
            other = 3 - side
            largest = reserve_size[side]
            if constants.ALLOW_MOVES:
                for _, size in pieces[side]:
                    largest = max(largest, size)
            for line in self.lines:
                gaps = [cell for cell in line if owners[cell] != side]
                count = len(line) - len(gaps)
                blockers = [int(sizes[cell]) for cell in gaps if owners[cell] == other]
                if not blockers or max(blockers) < largest:
                    score[side] += line_w[count] / (4 ** len(blockers))
                if len(gaps) != 1:
                    continue
                gap = gaps[0]
                size = int(sizes[gap])
                if reserve_size[side] > size:
                    if side == player:
                        return WIN - ply - 1
                    threats[side].add(gap)
                elif constants.ALLOW_MOVES and any(
                        s > size and cell not in line for cell, s in pieces[side]):
                    threats[side].add(gap)
                if owners[gap] == other and side in board[gap][:size]:
                    score[other] -= W["pin"]
            score[side] += W["threat"] * len(threats[side])
        opponent = 3 - player
        if len(threats[opponent]) >= 2:
            score[opponent] += W["double"]
        return score[player] - score[opponent]