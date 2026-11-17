"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play."""
        start = time.perf_counter()

        moves = get_valid_moves(board, reserves, player)
        safe = []

        for mv in moves:
            b, r = after(board, reserves, player, mv)
            w = check_winner(b, player)

            if w == player:
                return mv               # wins now

            if w == opponent:
                continue                # uncovers their line

            opponent_wins = any(
                check_winner(
                    after(b, r, opponent, om)[0], opponent
                ) == opponent
                for om in get_valid_moves(b, r, opponent)
            )

            if not opponent_wins:
                safe.append(mv)         # no reply wins at once

        pool = safe or moves
        return pool[int(self.rng.integers(len(pool)))]