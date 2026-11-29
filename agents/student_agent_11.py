"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import Move, get_valid_moves, check_winner, top_view, LINES, state_key
from constants import *
import constants
import time

# Terminal outcomes should outweigh all heuristic evaluations.
WIN_SCORE = 100000

# Scores for each possible piece size
BOARD_SIZE_SCORES = [2, 5, 10]
RESERVE_SIZE_SCORES = [1, 2, 4]

# Line scores indexed by 4 minus the number of missing squares
LINE_WEIGHTS = [0, 3, 20, 150]
PIN_WEIGHTS = {1: 80, 2: 15}
THREAT_SCORE = 100
DOUBLE_THREAT_SCORE = 400

TIME_MARGIN = 0.1
TABLE_LIMIT = 200000

# Transposition table flags
# Actual minimax value is equal to the stored value
EXACT = "exact"
# Actual minimax value is at least the stored value
LOWER_BOUND = "lower"
# Actual minimax value is at most the stored value
UPPER_BOUND = "upper"

class SearchTimeout(Exception):
    pass

# Applies a legal move directly to the current board and reserves
def do_move(board, reserves, player, move):
    if move.src is None:
        reserves[player, move.size] -= 1
    else:
        r, c = move.src
        board[r, c, move.size] = EMPTY

    r, c = move.dest
    board[r, c, move.size] = player


# Restores the board and reserves to their state before do_move()
def undo_move(board, reserves, player, move):
    r, c = move.dest
    board[r, c, move.size] = EMPTY

    if move.src is None:
        reserves[player, move.size] += 1
    else:
        r, c = move.src
        board[r, c, move.size] = player
    

@register_agent("student_agent_11")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.ply = None
        self.our_player = None
        self.deadline = None
        self.transposition_table = {}
        self.pruning_moves = {}
        self.lines = []
        self.cells = []
        self.cell_weight = {}
        self.last_depth = 0

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()

        if self.ply is None:
            self.ply = 0 if player == 1 else 1

        self.deadline = start + STEP_TIME_LIMIT - TIME_MARGIN
        self.our_player = player
        if len(self.transposition_table) > TABLE_LIMIT:
            self.transposition_table.clear()

        # Reset moves that caused pruning during the previous turn (killer heuristic).
        self.pruning_moves.clear()
        self.last_depth = 0

        # The obstacle never moves, so these lines and square weights stay fixed during the search.
        self.cells = [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
                      if board[r, c, 0] != OBSTACLE]
        self.lines = [line for line in LINES[constants.WIN_LENGTH]
                      if all(board[r, c, 0] != OBSTACLE for r, c in line)]
        self.cell_weight = {}
        for line in self.lines:
            for cell in line:
                self.cell_weight[cell] = self.cell_weight.get(cell, 0) + 2

        # Generate all possible moves
        moves = get_valid_moves(board, reserves, player)

        # No possible moves
        if not moves:
            self.ply += 2
            return None

        # Always have a legal fallback move.
        best_move = moves[0]

        try:
            # Take an immediate win before spending time on a deeper search.
            for move in moves:
                self.check_time()
                do_move(board, reserves, player, move)
                try:
                    winner = check_winner(board, player)
                finally:
                    undo_move(board, reserves, player, move)
                if winner == player:
                    self.ply += 2
                    return move

            depth = 1

            # Keep increasing the search depth until we run out of time or until we reach the ply limit.
            while depth <= constants.MAX_PLIES - self.ply:
                alpha = -float("inf")
                beta = float("inf")

                iteration_best_value, iteration_best_move = self.minimax(board, reserves, player, depth, alpha, beta, self.ply, moves)

                # Only accept the result if the entire iteration finished.
                if iteration_best_move is not None:
                    best_move = iteration_best_move

                self.last_depth = depth

                # Stop if a forced win or loss has been found.
                if abs(iteration_best_value) >= WIN_SCORE - constants.MAX_PLIES:
                    break

                depth += 1

        except SearchTimeout:
            # Keep the best move from the last fully completed iteration.
            pass

        # We only play every other turn
        self.ply += 2

        return best_move

    def order_moves(self, board, reserves, player, moves, cached_move=None, ply=0, view=None):
        self.check_time()
        opponent = 3 - player
        if view is None:
            owners, sizes = top_view(board)
            owners, sizes = owners.tolist(), sizes.tolist()
        else:
            owners, sizes = view

        # Find squares that could complete a line for either player.
        winning_squares = set()
        blocking_squares = set()
        for line in self.lines:
            our_gaps = [cell for cell in line if owners[cell[0]][cell[1]] != player]
            opponent_gaps = [cell for cell in line if owners[cell[0]][cell[1]] != opponent]
            if len(our_gaps) == 1:
                winning_squares.add(our_gaps[0])
            if len(opponent_gaps) == 1:
                blocking_squares.add(opponent_gaps[0])

        pruning_move = self.pruning_moves.get(ply)

        # Order moves without simulating them. Each criterion takes priority over the next.
        # These are only promising destinations, not guaranteed winning or blocking moves.
        return sorted(moves, key=lambda move: (
            move == cached_move,
            move.dest in winning_squares,
            move.dest in blocking_squares,
            move == pruning_move,
            owners[move.dest[0]][move.dest[1]] == opponent,
            self.cell_weight.get(move.dest, 0),
            move.size
        ), reverse=True)

    def revealed_owner(self, board, r, c, size):
        # Only the largest piece underneath becomes visible when we lift a piece.
        for smaller_size in range(size - 1, -1, -1):
            owner = int(board[r, c, smaller_size])
            if owner != EMPTY:
                return owner
        return EMPTY

    def has_legal_move(self, reserves, player, owners, sizes, minimum_size):
        # A reserve piece can be placed if it is larger than the smallest top piece.
        # Empty squares have size -1. The obstacle is excluded from minimum_size.
        for size in range(NUM_SIZES - 1, minimum_size, -1):
            if reserves[player, size] > 0:
                return True

        # A visible piece larger than the smallest top piece can move to that square.
        # Its source must be different from that square because its size is larger.
        if constants.ALLOW_MOVES:
            return any(owners[r][c] == player and sizes[r][c] > minimum_size
                       for r, c in self.cells)
        return False

    def evaluate(self, board, reserves, player, ply, view=None):
        # All scores are from our player's perspective, even when it is MIN's turn.
        our_player = self.our_player
        opponent = 3 - our_player
        if view is None:
            owners, sizes = top_view(board)
            owners, sizes = owners.tolist(), sizes.tolist()
        else:
            owners, sizes = view

        scores = [0, 0, 0]
        largest_reserve = [-1, -1, -1]
        largest_piece = [-1, -1, -1]
        pieces = [[], [], []]
        threats = [set(), set(), set()]

        # Score pieces still in reserve, since they provide flexible options.
        for side in (1, 2):
            for size in range(NUM_SIZES):
                count = int(reserves[side, size])
                if count:
                    largest_reserve[side] = size
                    scores[side] += count * RESERVE_SIZE_SCORES[size]
            largest_piece[side] = largest_reserve[side]

        # Score each visible piece once, rather than once for every line containing it.
        # Large pieces receive extra positional value because they cannot be covered.
        for r, c in self.cells:
            side = owners[r][c]
            if side not in (1, 2):
                continue
            size = sizes[r][c]
            revealed = self.revealed_owner(board, r, c, size)
            pieces[side].append(((r, c), size, revealed))
            weight = self.cell_weight.get((r, c), 0)
            scores[side] += BOARD_SIZE_SCORES[size] + weight * (2 if size == LARGE else 1)
            if constants.ALLOW_MOVES:
                largest_piece[side] = max(largest_piece[side], size)

        # Score lines for both players and identify feasible winning threats.
        for side in (1, 2):
            other = 3 - side
            for line in self.lines:
                gaps = [cell for cell in line if owners[cell[0]][cell[1]] != side]
                num_gaps = len(gaps)
                count = len(line) - num_gaps
                blockers = [(r, c) for r, c in gaps if owners[r][c] == other]

                # A line with a blocker we cannot cover gets no completion bonus.
                # Each coverable blocker reduces the value of the line.
                if count and count < len(line):
                    if all(sizes[r][c] < largest_piece[side] for r, c in blockers):
                        # Index by gaps so this also works in the three-in-a-row variant.
                        scores[side] += LINE_WEIGHTS[4 - num_gaps] // (4 ** len(blockers))

                # Penalize the opposing piece if lifting it would actually reveal our piece.
                for r, c in blockers:
                    if self.revealed_owner(board, r, c, sizes[r][c]) == side:
                        scores[other] -= PIN_WEIGHTS.get(num_gaps, 0)

                if num_gaps != 1:
                    continue
                dest = gaps[0]
                r, c = dest
                dest_size = sizes[r][c]

                # Placing a reserve piece cannot uncover an opposing winning line.
                if largest_reserve[side] > dest_size:
                    threats[side].add(dest)
                    if side == player:
                        value = WIN_SCORE - (ply + 1)
                        return value if side == our_player else -value
                    continue

                if not constants.ALLOW_MOVES:
                    continue

                # A board move can also win, even from inside the line if it reveals
                # another friendly piece at its source. Verify it if it exposes an enemy.
                for src, size, revealed in pieces[side]:
                    if size <= dest_size or (src in line and revealed != side):
                        continue
                    if revealed == other:
                        self.check_time()
                        move = Move(src, dest, size)
                        do_move(board, reserves, side, move)
                        try:
                            winner = check_winner(board, side)
                        finally:
                            undo_move(board, reserves, side, move)
                        if winner != side:
                            continue
                    threats[side].add(dest)
                    if side == player:
                        value = WIN_SCORE - (ply + 1)
                        return value if side == our_player else -value
                    break

            # Count distinct winning destinations rather than lines sharing a destination.
            scores[side] += THREAT_SCORE * len(threats[side])

        # Multiple threats are dangerous but are not necessarily an unavoidable loss.
        if len(threats[3 - player]) >= 2:
            scores[3 - player] += DOUBLE_THREAT_SCORE

        return scores[our_player] - scores[opponent]

    def store_entry(self, key, depth, value, flag, best_move):
        # Preserve deeper searches and exact results in preference to weaker bounds.
        entry = self.transposition_table.get(key)
        if entry is not None:
            old_depth, old_value, old_flag, _ = entry
            if old_depth > depth:
                return
            if old_depth == depth:
                if old_flag == EXACT and flag != EXACT:
                    return
                if old_flag == flag == LOWER_BOUND and old_value >= value:
                    return
                if old_flag == flag == UPPER_BOUND and old_value <= value:
                    return
        self.transposition_table[key] = (depth, value, flag, best_move)

    def minimax(self, board, reserves, player, depth, alpha, beta, ply, moves=None):
        self.check_time()

        # We are MAX, the opponent is MIN
        our_player = self.our_player
        opponent = 3 - our_player

        # Generate the key for the current game state
        key = (state_key(board, reserves, player), ply)

        cached_move = None

        # Check whether we have already searched this position
        entry = self.transposition_table.get(key)

        if entry is not None:
            cached_depth, cached_value, cached_flag, cached_move = entry

            # Only reuse the value if the previous search was deep enough
            if cached_depth >= depth:
                if (cached_flag == EXACT) or (cached_flag == LOWER_BOUND and cached_value >= beta) or (cached_flag == UPPER_BOUND and cached_value <= alpha):
                    return cached_value, cached_move

        # Check terminal conditions without generating a full list of moves at every leaf.
        # Reuse the top view for evaluation and move ordering.
        owners, sizes = top_view(board)
        owners, sizes = owners.tolist(), sizes.tolist()
        view = (owners, sizes)

        # The current player wins first if the last mover uncovered their line.
        for side in (player, 3 - player):
            if any(all(owners[r][c] == side for r, c in line) for line in self.lines):
                value = WIN_SCORE - ply
                return (value if side == our_player else -value), None
        if ply >= constants.MAX_PLIES:
            return 0, None

        minimum_size = min(sizes[r][c] for r, c in self.cells)
        if not self.has_legal_move(reserves, player, owners, sizes, minimum_size):
            if constants.ALLOW_MOVES:
                value = WIN_SCORE - ply
                return (-value if player == our_player else value), None
            if not self.has_legal_move(reserves, 3 - player, owners, sizes, minimum_size):
                return 0, None
            # With board moves disabled, a player who cannot place a piece must pass.
            if depth > 0:
                value, _ = self.minimax(board, reserves, 3 - player, depth - 1,
                                        alpha, beta, ply + 1)
                return value, None
            # At the horizon, evaluate with the side who can actually move next.
            if ply + 1 >= constants.MAX_PLIES:
                return 0, None
            value = self.evaluate(board, reserves, 3 - player, ply + 1, view)
            self.store_entry(key, 0, value, EXACT, None)
            return value, None

        # Reached the search depth limit
        if depth == 0:
            value = self.evaluate(board, reserves, player, ply, view)
            self.store_entry(key, 0, value, EXACT, None)
            return value, None

        # Save the search window before exploring children
        original_alpha = alpha
        original_beta = beta

        # Generate valid moves
        # For the root position only, moves is passed in from step so that we can reuse the same available
        # move list across iterative deepening calls. For any other position, we re-call get_valid_moves()
        if moves is None:
            moves = get_valid_moves(board, reserves, player)
        # Order valid moves, prioritizing the best move found for this position on a previous search of it,
        # if a previous search for it exists
        moves = self.order_moves(board, reserves, player, moves, cached_move, ply, view)

        best_move = None

        # MAX: Our turn
        if player == our_player:
            best_value = -float("inf")

            for move in moves:
                self.check_time()
                do_move(board, reserves, player, move)
                try:
                    value, _ = self.minimax(board, reserves, 3 - player, depth - 1, alpha, beta, ply + 1)
                finally:
                    # Restore the original state even if the recursive search times out.
                    undo_move(board, reserves, player, move)

                if value > best_value:
                    best_value = value
                    best_move = move

                alpha = max(alpha, best_value)

                # Alpha-beta pruning.
                if alpha >= beta:
                    # Remember the move that caused a cutoff for future move ordering.
                    self.pruning_moves[ply] = move
                    break

        # MIN: Opponent's turn.
        else:
            best_value = float("inf")

            for move in moves:
                self.check_time()
                do_move(board, reserves, player, move)
                try:
                    value, _ = self.minimax(board, reserves, 3 - player, depth - 1, alpha, beta, ply + 1)
                finally:
                    # Restore the original state even if the recursive search times out.
                    undo_move(board, reserves, player, move)

                if value < best_value:
                    best_value = value
                    best_move = move

                beta = min(beta, best_value)

                # Alpha-beta pruning.
                if alpha >= beta:
                    # Remember the move that caused a cutoff for future move ordering.
                    self.pruning_moves[ply] = move
                    break

        # Determine whether the result is exact or a bound

        # The true minimax value of this position is at most best_value.
        if best_value <= original_alpha:
            flag = UPPER_BOUND

        # The true minimax value of this position is at least best_value.
        elif best_value >= original_beta:
            flag = LOWER_BOUND

        # The value of this position for this search depth is fully determined.
        # The result lies strictly within the original search window.
        # No pruning occurred at this node, so we searched all its immediate children.
        else:
            flag = EXACT

        # Store the search result and best move.
        self.store_entry(key, depth, best_value, flag, best_move)

        return best_value, best_move
