"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

MAX_DEPTH = 2

# Terminal outcomes should outweigh all heuristic evaluations.
WIN_SCORE = 10000

# Scores for lines containing 1, 2, or 3 of our pieces.
LINE_WEIGHTS = [0, 1, 8, 50, 0]

def simulate_move(board, reserves, player, move):
    """Return a new state after applying a move."""
    new_board, new_reserves = copy_state(board, reserves)
    execute_move(new_board, new_reserves, player, move)
    return new_board, new_reserves

def evaluate(board, our_player):
    """
    Evaluate the board from our player's perspective.

    Positive = favourable to us.
    Negative = favourable to opponent.
    """

    opponent = 3 - our_player

    owners, sizes = top_view(board)

    score = 0

    for line in LINES[WIN_LENGTH]:
        our_count = 0
        opponent_count = 0
        blocked = False

        for r, c in line:
            owner = owners[r, c]

            # Obstacles block the line.
            if owner == 3:
                blocked = True
                break

            if owner == our_player:
                our_count += 1
            elif owner == opponent:
                opponent_count += 1

        # A line containing both players cannot become a winning line
        # without moving or covering an existing piece.
        if blocked or (our_count > 0 and opponent_count > 0):
            continue

        if our_count > 0:
            score += LINE_WEIGHTS[our_count]

        elif opponent_count > 0:
            score -= LINE_WEIGHTS[opponent_count]

    return score


def minimax(board, reserves, player, our_player, depth, alpha, beta, ply):

    opponent = 3 - player

    # Check terminal conditions before evaluating the position.
    is_over, winner, reason = check_endgame(
        board, reserves, player, ply
    )

    if is_over:
        if winner == our_player:
            return WIN_SCORE
        elif winner == opponent:
            return -WIN_SCORE
        else:
            return 0

    # Reached the search depth limit.
    if depth == 0:
        return evaluate(board, our_player)

    moves = get_valid_moves(board, reserves, player)

    # MAX: Our turn.
    if player == our_player:

        best_value = -float("inf")

        for move in moves:

            new_board, new_reserves = simulate_move(
                board, reserves, player, move
            )

            value = minimax(
                new_board,
                new_reserves,
                opponent,
                our_player,
                depth - 1,
                alpha,
                beta,
                ply + 1
            )

            best_value = max(best_value, value)
            alpha = max(alpha, best_value)

            # Alpha-beta pruning.
            if alpha >= beta:
                break

        return best_value

    # MIN: Opponent's turn.
    else:

        best_value = float("inf")

        for move in moves:

            new_board, new_reserves = simulate_move(
                board, reserves, player, move
            )

            value = minimax(
                new_board,
                new_reserves,
                opponent,
                our_player,
                depth - 1,
                alpha,
                beta,
                ply + 1
            )

            best_value = min(best_value, value)
            beta = min(beta, best_value)

            # Alpha-beta pruning.
            if alpha >= beta:
                break

        return best_value

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.ply = None

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        
         # Initialize the actual game ply on our first turn.
        if self.ply is None:
            self.ply = 0 if player == 1 else 1

        moves = get_valid_moves(board, reserves, player)

        best_move = moves[0]
        best_value = -float("inf")

        for move in moves:

            new_board, new_reserves = simulate_move(
                board, reserves, player, move
            )

            value = minimax(
                new_board,
                new_reserves,
                opponent,
                player,
                MAX_DEPTH - 1,
                -float("inf"),
                float("inf"),
                self.ply + 1
            )

            if value > best_value:
                best_value = value
                best_move = move

        # Our next turn will occur two plies later.
        self.ply += 2

        return best_move

