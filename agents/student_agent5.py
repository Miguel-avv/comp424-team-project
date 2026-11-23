"""COMP 424 agent. Install as agents/student_agent5.py."""
import time

import constants
from agents.agent import Agent
from store import register_agent
from helpers import (
    LINES, check_endgame, copy_state, execute_move, get_valid_moves,
    must_pass, state_key, top_view,
)

WIN = 100_000
INF = float("inf")


@register_agent("student_agent5")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent5"
        self.turns = 0
        self.last_depth = 0

    def step(self, board, reserves, player, opponent):
        self.deadline = time.perf_counter() + max(0, constants.STEP_TIME_LIMIT - 0.3)
        ply = 2 * self.turns + player - 1
        self.turns += 1
        self.table = {}
        self.history = {}
        self.killers = {}
        self.last_depth = 0
        self.lines = [line for line in LINES[constants.WIN_LENGTH]
                      if all(board[r, c, 0] != constants.OBSTACLE for r, c in line)]
        self.cell_weight = {}
        for line in self.lines:
            for cell in line:
                self.cell_weight[cell] = self.cell_weight.get(cell, 0) + 2

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None
        best = moves[0]
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                score, move = self.search(board, reserves, player, depth, ply,
                                          -INF, INF, moves)
            except TimeoutError:
                break
            if move is not None:
                best = move
            self.last_depth = depth
            if abs(score) >= WIN - constants.MAX_PLIES:
                break
        return best

    def search(self, board, reserves, player, depth, ply, alpha, beta, moves=None):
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
            value, _ = self.search(board, reserves, opponent, max(0, depth - 1),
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
        best_score, best_move = -INF, moves[0]
        for move in moves:
            child, remaining = copy_state(board, reserves)
            execute_move(child, remaining, player, move)
            value, _ = self.search(child, remaining, opponent, depth - 1,
                                   ply + 1, -beta, -alpha)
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
        owners, sizes = top_view(board)
        score = [0, 0, 0]
        reserve_size = [-1, -1, -1]
        pieces = [[], [], []]
        threats = [set(), set(), set()]
        for side in (1, 2):
            for size, weight in enumerate((1, 2, 4)):
                count = int(reserves[side, size])
                if count:
                    reserve_size[side] = size
                    score[side] += count * weight
        for r in range(owners.shape[0]):
            for c in range(owners.shape[1]):
                cell = (r, c)
                side = int(owners[cell])
                if side in (1, 2):
                    size = int(sizes[cell])
                    pieces[side].append((cell, size))
                    score[side] += (2, 5, 10)[size] + self.cell_weight.get(cell, 0)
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
                    score[side] += (0, 3, 20, 150, 0)[count] // (4 ** len(blockers))
                if len(gaps) != 1:
                    continue
                gap = gaps[0]
                size = int(sizes[gap])
                if reserve_size[side] > size:
                    if side == player:
                        return WIN - ply - 1
                    threats[side].add(gap)
                elif constants.ALLOW_MOVES and any(
                    s > size and cell not in line for cell, s in pieces[side]
                ):
                    threats[side].add(gap)
                if owners[gap] == other and side in board[gap][:size]:
                    score[other] -= 80
            score[side] += 100 * len(threats[side])
        opponent = 3 - player
        if len(threats[opponent]) >= 2:
            score[opponent] += 400
        return score[player] - score[opponent]
