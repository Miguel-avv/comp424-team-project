"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, check_winner,
                     random_move, top_view, LINES, state_key)
from constants import *
import constants
import numpy as np
import time

# Terminal outcomes should outweigh all heuristic evaluations.
WIN_SCORE = 10000

# Scores for visible pieces on the board and pieces in reserve based on size
BOARD_SIZE_SCORES = [2, 5, 10]
RESERVE_SIZE_SCORES = [1, 2, 4]

# Scores for having 0, 1, 2, or 3 of our pieces in a line
LINE_WEIGHTS = [0, 3, 20, 150, 0]

# Penalties for having a piece that is pinned in place, where moving the piece would reveal either
# an opponent winning line, or an opponent line of 3, respectively
PIN_WEIGHTS = {1: 80, 2: 15}

# Bonus for each distinct square where a player could complete a winning line
THREAT_SCORE = 100

# Additional bonus for having two or more distinct winning threats
# since multiple simultaneous threats are harder to defend against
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
    

@register_agent("student_agent_13")          # do not change this string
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
        self.lines = None
        self.cell_weight = {}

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

        # Determine possible winning lines by finding all lines that don't contain the obstacle.
        # The obstacle doesn't move throughout the game, so we only do this once at the start.
        if self.lines is None:
            self.lines = [line for line in LINES[WIN_LENGTH] if all(board[r, c, 0] != OBSTACLE for r, c in line)]

            # Squares belonging to more winning lines are more valuable.
            for line in self.lines:
                for cell in line:
                    self.cell_weight[cell] = self.cell_weight.get(cell, 0) + 2

        # Generate all possible moves
        moves = get_valid_moves(board, reserves, player)

        # No possible moves
        if not moves:
            return None

        # Always have a legal fallback move.
        best_move = moves[0]

        try:
            depth = 1

            # Keep increasing the search depth until we run out of time or until we reach the ply limit.
            while depth <= 100 - self.ply:
                alpha = -float("inf")
                beta = float("inf")

                iteration_best_value, iteration_best_move = self.minimax(board, reserves, player, depth, alpha, beta, self.ply, moves)

                # Only accept the result if the entire iteration finished.
                if iteration_best_move is not None:
                    best_move = iteration_best_move

                # If we found an immediate winning move, we can stop searching
                if iteration_best_value == WIN_SCORE:
                    break

                depth += 1

        except SearchTimeout:
            pass

        # We only play every other turn
        self.ply += 2

        return best_move

    def order_moves(self, board, reserves, player, moves, cached_move=None):
        self.check_time()
        opponent = 3 - player
        owners, _ = top_view(board)
        owners = owners.tolist()

        # Find potential winning and blocking destinations for the current player.
        winning_squares = set()
        blocking_squares = set()

        for line in self.lines:
            our_gaps = [cell for cell in line if owners[cell[0]][cell[1]] != player]
            opponent_gaps = [cell for cell in line if owners[cell[0]][cell[1]] != opponent]

            if len(our_gaps) == 1:
                winning_squares.add(our_gaps[0])
            if len(opponent_gaps) == 1:
                blocking_squares.add(opponent_gaps[0])

        # Order moves without simulating them. Each criterion takes priority over the next.
        # Winning and blocking destinations are only hints, not guaranteed outcomes.
        return sorted(moves, key=lambda move: (
            move == cached_move,
            move.dest in winning_squares,
            move.dest in blocking_squares,
            owners[move.dest[0]][move.dest[1]] == opponent,
            self.cell_weight.get(move.dest, 0),
            move.size
        ), reverse=True)

    def evaluate(self, board, reserves, player):
        owners, sizes = top_view(board)
        owners, sizes = owners.tolist(), sizes.tolist()

        # Keep a separate score for each player, then return the difference.
        scores = [0, 0, 0]
        largest_reserve = [-1, -1, -1]
        largest_available = [-1, -1, -1]
        visible_pieces = [[], [], []]
        threats = [set(), set(), set()]

        # Score pieces in reserve and find the largest reserve piece for each player.
        for side in (1, 2):
            for size in range(NUM_SIZES):
                count = int(reserves[side, size])
                scores[side] += count * RESERVE_SIZE_SCORES[size]
                if count > 0:
                    largest_reserve[side] = size
            largest_available[side] = largest_reserve[side]

        # Score each visible piece once, including the importance of its square.
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                side = owners[r][c]
                if side not in (1, 2):
                    continue

                size = sizes[r][c]
                weight = self.cell_weight.get((r, c), 0)
                scores[side] += BOARD_SIZE_SCORES[size] + (2 * weight if size == LARGE else weight)

                # Find the piece that would actually be revealed if this piece moved.
                revealed = EMPTY
                for smaller_size in range(size - 1, -1, -1):
                    revealed = int(board[r, c, smaller_size])
                    if revealed != EMPTY:
                        break

                visible_pieces[side].append(((r, c), size, revealed))
                if ALLOW_MOVES:
                    largest_available[side] = max(largest_available[side], size)

        # Score possible winning lines separately for each player.
        for side in (1, 2):
            other = 3 - side
            for line in self.lines:
                gaps = [cell for cell in line if owners[cell[0]][cell[1]] != side]
                count = WIN_LENGTH - len(gaps)

                # A line is less valuable if an opponent's piece must be covered.
                blockers = [sizes[r][c] for r, c in gaps if owners[r][c] == other]
                if not blockers or max(blockers) < largest_available[side]:
                    scores[side] += LINE_WEIGHTS[count] // (4 ** len(blockers))

                # Penalize opposing pieces that would reveal our pieces in dangerous lines.
                if len(gaps) in PIN_WEIGHTS:
                    for (r, c), size, revealed in visible_pieces[other]:
                        if (r, c) in gaps and revealed == side:
                            scores[other] -= PIN_WEIGHTS[len(gaps)]

                # A winning threat requires a line with exactly one missing square.
                if len(gaps) != 1:
                    continue

                r, c = gaps[0]
                gap_size = sizes[r][c]

                # A reserve placement cannot expose an opponent's piece.
                if largest_reserve[side] > gap_size:
                    if side == player:
                        # The current player can win on the very next move.
                        return (WIN_SCORE - 1) if side == self.our_player else -(WIN_SCORE - 1)
                    threats[side].add((r, c))

                # A visible piece outside the line may also be able to complete it.
                # Conservatively exclude moves that reveal an opposing piece.
                elif ALLOW_MOVES and any(
                    size > gap_size and cell not in line and revealed != other
                    for cell, size, revealed in visible_pieces[side]
                ):
                    threats[side].add((r, c))

            # Count distinct winning destinations instead of counting lines.
            scores[side] += THREAT_SCORE * len(threats[side])
            if len(threats[side]) >= 2:
                scores[side] += DOUBLE_THREAT_SCORE

        return scores[self.our_player] - scores[3 - self.our_player]


    def has_legal_move(self, board, reserves, player):
        owners, sizes = top_view(board)
        owners, sizes = owners.tolist(), sizes.tolist()

        largest_available = -1
        smallest_destination = NUM_SIZES

        # Find the largest available reserve piece.
        for size in range(NUM_SIZES):
            if reserves[player, size] > 0:
                largest_available = size

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                owner = owners[r][c]
                size = sizes[r][c]

                # The obstacle cannot be a destination.
                if owner == OBSTACLE:
                    continue

                # Find the smallest possible destination.
                smallest_destination = min(smallest_destination, size)

                # Consider visible pieces that can be moved.
                if constants.ALLOW_MOVES and owner == player:
                    largest_available = max(largest_available, size)

        return largest_available > smallest_destination

    def check_endgame(self, board, reserves, player, ply):
        # Check whether either player has a winning line.
        winner = check_winner(board, 3 - player)
        if winner != 0:
            return True, winner

        # Check whether the maximum number of plies has been reached.
        if ply >= MAX_PLIES:
            return True, 0

        # With board movements enabled, having no legal moves is a loss.
        if constants.ALLOW_MOVES:
            if not self.has_legal_move(board, reserves, player):
                return True, 3 - player

        # With board movements disabled, neither player being able to place is a draw.
        else:
            if (not self.has_legal_move(board, reserves, player)
                    and not self.has_legal_move(board, reserves, 3 - player)):
                return True, 0

        return False, 0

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

        # Check if the game is over for this position. If so, return the score associated with a win for MAX or MIN.
        is_over, winner = self.check_endgame(board, reserves, player, ply)

        if is_over:
            if winner == our_player:
                # No best_move returned because we are at a leaf. So no possible moves from here, the game is over.
                return WIN_SCORE, None
            elif winner == opponent:
                return -WIN_SCORE, None
            else:
                return 0, None

        # Reached the search depth limit
        if depth == 0:
            # We use the evaluation function to determine the value at this position
            # since we cannot search it to determine its value
            value = self.evaluate(board, reserves, player)
            self.transposition_table[key] = (0, value, EXACT, None)
            # There is no best move from this position since we did not search it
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
        moves = self.order_moves(board, reserves, player, moves, cached_move)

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
        self.transposition_table[key] = (depth, best_value, flag, best_move)

        return best_value, best_move