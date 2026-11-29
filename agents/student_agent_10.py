"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, check_winner,
                     check_endgame, random_move, top_view, LINES, state_key)
from constants import *
import numpy as np
import time

# Terminal outcomes should outweigh all heuristic evaluations.
WIN_SCORE = 10000

# Scores for each possible piece size
SIZE_SCORES = [5, 10, 40]

# Scores for having 0, 1, 2, or 3 of our pieces in a line
LINE_WEIGHTS = [0, 5, 20, 100]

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
    

@register_agent("student_agent_10")          # do not change this string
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

    def order_moves(self, board, reserves, player, moves, cached_move = None):
        our_player = self.our_player
        scored_moves = []

        for move in moves:
            self.check_time()

            # Prioritize the best move found in a previous search
            if move == cached_move:
                if player == our_player:
                    score = float("inf")
                else:
                    score = -float("inf")

                scored_moves.append((score, move))
                continue

            do_move(board, reserves, player, move)
            try:
                winner = check_winner(board, player)

                if winner == our_player:
                    score = WIN_SCORE
                elif winner == 3 - our_player:
                    score = -WIN_SCORE
                else:
                    score = self.evaluate(board)
            finally:
                # Restore the original state before scoring the next move.
                undo_move(board, reserves, player, move)
            
            scored_moves.append((score, move))

        # MAX (us): highest scores first. MIN (opponent): lowest scores first.
        scored_moves.sort(key=lambda x: x[0], reverse=(player == our_player))

        return [move for (score, move) in scored_moves]

    def evaluate(self, board):
        our_player = self.our_player
        opponent = 3 - our_player
        owners, sizes = top_view(board)
        score = 0

        # Scoring lines
        our_threats = 0
        opponent_threats = 0

        for line in LINES[WIN_LENGTH]:
            # Number of our pieces in the current line
            our_count = 0
            # Number of opponent pieces in the current line
            opponent_count = 0
            # Score of the pieces in the current line based on their sizes
            size_score = 0
            # Whether this line contains the obstacle
            blocked = False

            # Go through every square in the current line
            for i, j in line:
                # Get the owner of the square and the size of the piece occupying it
                owner = owners[i, j]
                size = sizes[i, j]

                # There is an obstacle in this line
                if owner == 3:
                    blocked = True
                    break

                # If the square is empty, it doesn't contribute to the score
                if owner == -1:
                    continue

                if owner == our_player:
                    our_count += 1
                    size_score += SIZE_SCORES[size]

                elif owner == opponent:
                    opponent_count += 1
                    size_score -= SIZE_SCORES[size]

            # If the obstacle was detected in this line, we skip scoring this line as it cannot become a winning line
            if blocked:
                continue

            # Score for this line is calculated by considering how many of our pieces are in this line vs how many opponent
            # pieces are in this line, and the sizes of each piece 
            score += LINE_WEIGHTS[our_count] - LINE_WEIGHTS[opponent_count] + size_score

            # If this line has 3 of our pieces and none of the opponent, count it as a winning threat
            if our_count == 3 and opponent_count == 0:
                our_threats += 1

            # If this line has 3 of the opponent's pieces and none of ours, count it as a losing threat
            if opponent_count == 3 and our_count == 0:
                opponent_threats += 1

        # Factoring in a bonus or penalty based on the total number of threats on the current board
        # for both us and the opponent

        # Reward creating threats and preventing opponent threats
        if our_threats == 1:
            score += 100
        if opponent_threats == 1:
            score -= 100

        # Reward creating multiple simultaneous threats and preventing multiple simultaneous opponent threats
        if our_threats >= 2:
            score += 250

        if opponent_threats >= 2:
            score -= 250

        return score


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
        is_over, winner, _ = check_endgame(board, reserves, player, ply)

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
            value = self.evaluate(board)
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