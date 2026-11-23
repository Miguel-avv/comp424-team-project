"""Minimax + alpha-beta, with a richer heuristic and search optimizations.

Edit/submit this file only. Heuristic weights are starting values to test,
not learned weights or guarantees of playing strength.
"""
from agents.agent import Agent
from store import register_agent
from helpers import (
    get_valid_moves, check_winner, top_view, state_key, LINES
)
import constants
import time


@register_agent("student_agent2")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent2"
        self.turns = 0
        self.win_score = 100000
        self.cache_limit = 40000
        self.table = {}
        self.lines = LINES[constants.WIN_LENGTH]
        # Debug statistics: available to local tests, never printed by the agent.
        self.last_depth = 0
        self.nodes = 0
        self.cache_hits = 0
        self.cutoffs = 0

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        self.deadline = start + max(0.0, constants.STEP_TIME_LIMIT - 0.3)
        self.player = player
        self.opponent = opponent
        # Correct for the tournament's alternating, no-pass rule set.
        ply = 2 * self.turns + player - 1
        self.turns += 1
        self.table.clear()  # Bound memory; reuse entries across depths this turn.
        self.last_depth = self.nodes = self.cache_hits = self.cutoffs = 0
        self.lines = tuple(
            line for line in LINES[constants.WIN_LENGTH]
            if all(board[r, c, constants.SMALL] != constants.OBSTACLE
                   for r, c in line)
        )

        moves = get_valid_moves(board, reserves, player)
        # The referee calls step only when at least one move is legal.
        best_move = moves[0]

        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                score, move = self.minimax(
                    board, reserves, player, depth, ply,
                    float("-inf"), float("inf")
                )
            except TimeoutError:
                break
            if move is not None:
                best_move = move
            self.last_depth = depth
            if abs(score) == self.win_score:
                break
        return best_move

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError

    # ---------- STEP 5: apply / undo instead of copying every position ----------
    def make_move(self, board, reserves, player, move):
        """Apply ONLY a move returned by get_valid_moves for this position.

        The destination's size slot is empty for a legal move. Smaller pieces
        stay in their own slots, so no covered piece is deleted.
        """
        if move.src is None:
            reserves[player, move.size] -= 1
        else:
            r, c = move.src
            board[r, c, move.size] = constants.EMPTY
        r, c = move.dest
        board[r, c, move.size] = player

    def undo_move(self, board, reserves, player, move):
        r, c = move.dest
        board[r, c, move.size] = constants.EMPTY
        if move.src is None:
            reserves[player, move.size] += 1
        else:
            r, c = move.src
            board[r, c, move.size] = player

    def evaluate(self, board, reserves):
        owners, sizes = top_view(board)
        owners, sizes = owners.tolist(), sizes.tolist()
        score = 0
        line_weights = (0, 3, 20, 150, 2000)
        piece_weights = (2, 5, 10)    # S, M, L on top of the board
        reserve_weights = (1, 2, 4)  # A modest bonus for unused flexibility

        # Largest currently available piece: reserve or movable top piece.
        available = [-1, -1, -1]
        for p in (self.player, self.opponent):
            for size in range(constants.NUM_SIZES):
                if reserves[p, size] > 0:
                    available[p] = size
                sign = 1 if p == self.player else -1
                score += sign * reserve_weights[size] * int(reserves[p, size])

        for r in range(constants.BOARD_SIZE):
            for c in range(constants.BOARD_SIZE):
                p, size = owners[r][c], sizes[r][c]
                if p not in (self.player, self.opponent):
                    continue
                sign = 1 if p == self.player else -1
                score += sign * piece_weights[size]
                if constants.ALLOW_MOVES:
                    available[p] = max(available[p], size)

        for line in self.lines:
            cells = [owners[r][c] for r, c in line]
            if constants.OBSTACLE in cells:
                continue

            for p in (self.player, self.opponent):
                other = 3 - p
                sign = 1 if p == self.player else -1
                count = cells.count(p)
                if count == 0:
                    continue
                opposing_sizes = [sizes[r][c] for r, c in line
                                  if owners[r][c] == other]
                value = 0
                if not opposing_sizes:
                    value = line_weights[count]
                elif all(size < available[p] for size in opposing_sizes):
                    # Mixed lines still have potential if their blockers can
                    # be covered. This is an estimate, not a forced-win test.
                    value = line_weights[count] // (4 ** len(opposing_sizes))
                score += sign * value

                if count == constants.WIN_LENGTH - 1:
                    target = next((r, c) for r, c in line if owners[r][c] != p)
                    target_size = sizes[target[0]][target[1]]
                    # Can complete from reserve, or move a larger top piece
                    # from OUTSIDE this line without removing one of its pieces.
                    can_fill = any(reserves[p, s] > 0
                                   for s in range(target_size + 1, constants.NUM_SIZES))
                    if not can_fill and constants.ALLOW_MOVES:
                        can_fill = any(
                            owners[r][c] == p and sizes[r][c] > target_size
                            and (r, c) not in line
                            for r in range(constants.BOARD_SIZE)
                            for c in range(constants.BOARD_SIZE)
                        )
                    if can_fill:
                        # Potential threat: the search still checks uncovering
                        # and the opponent's replies before calling it a win.
                        score += sign * 100

           
            if constants.ALLOW_MOVES:
                for r, c in line:
                    p, size = owners[r][c], sizes[r][c]
                    if p not in (self.player, self.opponent) or size <= 0:
                        continue
                    below = constants.EMPTY
                    for s in range(size - 1, -1, -1):
                        if board[r, c, s] != constants.EMPTY:
                            below = int(board[r, c, s])
                            break
                    if below == 3 - p:
                        count = cells.count(below)
                        penalty = 80 if count == constants.WIN_LENGTH - 1 else (
                            15 if count == constants.WIN_LENGTH - 2 else 0
                        )
                        score -= (1 if p == self.player else -1) * penalty
        return score

    # ---------- STEP 5: promising moves first; still keep EVERY legal move -------
    def order_moves(self, board, reserves, to_move, moves, preferred, depth):
        owners, sizes = top_view(board)
        owners, sizes = owners.tolist(), sizes.tolist()
        threats = [line for line in self.lines
                   if sum(owners[r][c] == 3 - to_move for r, c in line)
                   == constants.WIN_LENGTH - 1]
        ranked = []
        for move in moves:
            self.check_time()
            r, c = move.dest
            # A cheap guess at useful blocks and covers. It changes order only;
            # minimax, not this guess, decides whether a move is actually safe.
            block = sum(move.dest in line and owners[r][c] == 3 - to_move
                        for line in threats)
            fill = sum(move.dest in line and owners[r][c] == constants.EMPTY
                       for line in threats)
            quick = 100 * block + 60 * fill + 4 * move.size
            if owners[r][c] == 3 - to_move:
                quick += 15
            if move.src is None:
                quick += 2

            outcome = 0
            if depth > 1:
                # More accurate ordering near the top of the search tree.
                self.make_move(board, reserves, to_move, move)
                try:
                    winner = check_winner(board, to_move)
                    if winner:
                        outcome = 1 if winner == to_move else -1
                    else:
                        sign = 1 if to_move == self.player else -1
                        quick += sign * self.evaluate(board, reserves)
                finally:
                    self.undo_move(board, reserves, to_move, move)
            ranked.append(((outcome, move == preferred, quick), move))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in ranked]

    # ---------- Minimax with alpha-beta and a bounded transposition table -------
    def minimax(self, board, reserves, to_move, depth, ply, alpha, beta):
        self.check_time()
        self.nodes += 1

        # The ply matters: identical boards can be nearer to the 100-ply draw.
        key = (state_key(board, reserves, to_move), ply)
        entry = self.table.get(key)
        preferred = entry[3] if entry is not None else None
        if entry is not None and entry[0] >= depth:
            saved_depth, value, flag, move = entry
            self.cache_hits += 1
            if flag == "EXACT":
                return value, move
            if flag == "LOWER":
                alpha = max(alpha, value)
            else:  # UPPER
                beta = min(beta, value)
            if alpha >= beta:
                return value, move
        alpha_start, beta_start = alpha, beta

        # Same priority as check_endgame: opponent's revealed line first,
        # then the last mover's line, then the ply cap, then no legal moves.
        winner = check_winner(board, 3 - to_move)
        if winner:
            return (self.win_score if winner == self.player else -self.win_score), None
        if ply >= constants.MAX_PLIES:
            return 0, None

        # Generate once here instead of also doing it inside check_endgame.
        moves = get_valid_moves(board, reserves, to_move)
        if not moves:
            if constants.ALLOW_MOVES:
                return (-self.win_score if to_move == self.player else self.win_score), None
            # Optional placement-only variant: pass, or draw if both are stuck.
            if not get_valid_moves(board, reserves, 3 - to_move):
                return 0, None
            if depth == 0:
                return self.evaluate(board, reserves), None
            value, _ = self.minimax(board, reserves, 3 - to_move,
                                    depth - 1, ply + 1, alpha, beta)
            return value, None

        if depth == 0:
            value = self.evaluate(board, reserves)
            self.save_entry(key, 0, value, "EXACT", None)
            return value, None

        moves = self.order_moves(board, reserves, to_move, moves, preferred, depth)
        maximizing = to_move == self.player
        best_score = float("-inf") if maximizing else float("inf")
        best_move = moves[0]
        for move in moves:
            self.check_time()
            self.make_move(board, reserves, to_move, move)
            try:
                value, _ = self.minimax(
                    board, reserves, 3 - to_move, depth - 1, ply + 1,
                    alpha, beta
                )
            finally:
                # This ALWAYS runs, even when a deeper call times out.
                self.undo_move(board, reserves, to_move, move)

            if maximizing:
                if value > best_score:
                    best_score, best_move = value, move
                alpha = max(alpha, best_score)
            else:
                if value < best_score:
                    best_score, best_move = value, move
                beta = min(beta, best_score)
            if alpha >= beta:
                self.cutoffs += 1
                break

        if best_score <= alpha_start:
            flag = "UPPER"
        elif best_score >= beta_start:
            flag = "LOWER"
        else:
            flag = "EXACT"
        self.save_entry(key, depth, best_score, flag, best_move)
        return best_score, best_move

    def save_entry(self, key, depth, value, flag, move):
        if key in self.table or len(self.table) < self.cache_limit:
            self.table[key] = (depth, value, flag, move)