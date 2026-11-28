"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES, state_key)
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

# Transposition table flags
# Actual minimax value is equal to the stored value
EXACT = 0
# Actual minimax value is at least the stored value
LOWER_BOUND = 1
# Actual minimax value is at most the stored value
UPPER_BOUND = 2

class SearchTimeout(Exception):
    pass

def simulate_move(board, reserves, player, move):
    """Return a new state after applying a move."""
    new_board, new_reserves = copy_state(board, reserves)
    execute_move(new_board, new_reserves, player, move)
    return new_board, new_reserves
    

@register_agent("student_agent_7")          # do not change this string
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
        self.transposition_table.clear()

        # Generate all possible moves
        moves = get_valid_moves(board, reserves, player)

        # No possible moves
        if not moves:
            return None

        # Always have a legal fallback move.
        best_move = moves[0]

        try:
            # order_moves can timeout
            moves = self.order_moves(board, reserves, player, moves)

            depth = 1

            # Keep increasing the search depth until we run out of time or until we reach the ply limit.
            while depth <= 100 - self.ply:
                iteration_best_move = None
                iteration_best_value = -float("inf")

                alpha = -float("inf")
                beta = float("inf")
                
                for move in moves:
                    self.check_time()

                    new_board, new_reserves = simulate_move(board, reserves, player, move)

                    value = self.minimax(new_board, new_reserves, 3 - player, depth - 1, alpha, beta, self.ply + 1)

                    if value > iteration_best_value:
                        iteration_best_value = value
                        iteration_best_move = move

                    # Carry alpha across possible moves
                    alpha = max(alpha, iteration_best_value)

                # Only accept the result if the entire iteration finished.
                best_move = iteration_best_move

                # If we found an immediate winning move, we can stop searching
                if iteration_best_value == WIN_SCORE:
                    break

                # Move the best_move found at this depth to the front of the moves queue
                # so it is searched first for the next depth iteration
                moves.remove(best_move)
                moves.insert(0, best_move)

                depth += 1

        except SearchTimeout:
            pass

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

            new_board, new_reserves = simulate_move(board, reserves, player, move)

            winner = check_winner(new_board, player)

            if winner == our_player:
                score = WIN_SCORE
            elif winner == 3 - our_player:
                score = -WIN_SCORE
            else:
                score = self.evaluate(new_board)
            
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


    def minimax(self, board, reserves, player, depth, alpha, beta, ply):
        self.check_time()

        our_player = self.our_player
        opponent = 3 - our_player

        # Check terminal conditions before evaluating the position.
        is_over, winner, reason = check_endgame(board, reserves, player, ply)

        if is_over:
            if winner == our_player:
                return WIN_SCORE
            elif winner == opponent:
                return -WIN_SCORE
            else:
                return 0

        # Reached the search depth limit
        if depth == 0:
            return self.evaluate(board)

        # Generate the key for the current game state
        key = (state_key(board, reserves, player), ply)

        # Check whether we have already searched this position
        entry = self.transposition_table.get(key)

        cached_move = None

        if entry is not None:
            cached_depth, cached_value, cached_flag, cached_move = entry

            # Only reuse the value if the previous search was deep enough.
            if cached_depth >= depth:
                if cached_flag == EXACT:
                    return cached_value

                elif cached_flag == LOWER_BOUND:
                    alpha = max(alpha, cached_value)

                elif cached_flag == UPPER_BOUND:
                    beta = min(beta, cached_value)

                # The cached bounds may be sufficient to prune this node
                if alpha >= beta:
                    return cached_value

        # Save the search window before exploring children
        original_alpha = alpha
        original_beta = beta

        # Generate and order moves, prioritizing the cached best move
        moves = get_valid_moves(board, reserves, player)
        moves = self.order_moves(board, reserves, player, moves, cached_move)

        best_move = None

        # MAX: Our turn
        if player == our_player:
            best_value = -float("inf")

            for move in moves:
                self.check_time()
                new_board, new_reserves = simulate_move(board, reserves, player, move)

                value = self.minimax(new_board, new_reserves, 3 - player, depth - 1, alpha, beta, ply + 1)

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
                new_board, new_reserves = simulate_move(board, reserves, player, move)

                value = self.minimax(new_board, new_reserves, 3 - player, depth - 1, alpha, beta, ply + 1)

                if value < best_value:
                    best_value = value
                    best_move = move

                beta = min(beta, best_value)

                # Alpha-beta pruning.
                if alpha >= beta:
                    break

        # Determine whether the result is exact or a bound
        if best_value <= original_alpha:
            flag = UPPER_BOUND
        elif best_value >= original_beta:
            flag = LOWER_BOUND
        else:
            flag = EXACT

        # Store the search result and best move.
        # Avoid replacing deeper entries with shallower ones.
        if best_move is not None:
            if entry is None or depth >= entry[0]:
                self.transposition_table[key] = (depth, best_value, flag, best_move)

        return best_value