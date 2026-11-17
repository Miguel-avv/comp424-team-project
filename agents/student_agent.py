"""Student agent: edit ONLY this file."""
from __future__ import annotations

import time

import numpy as np

from agents.agent import Agent
from constants import *
from helpers import (Move, check_winner, copy_state, execute_move, get_valid_moves)
from store import register_agent


def after(board, reserves, player, move):
    """Return the position after `player` plays `move` without mutating the originals."""
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r


@register_agent("student_agent")  # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.rng = np.random.default_rng()

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.
        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        #start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        # start = time.perf_counter()
        moves = get_valid_moves(board, reserves, player)
        safe = []

        for mv in moves:
            b, r = after(board, reserves, player, mv)
            w = check_winner(b, player)

            if w == player:
                return mv

            if w == opponent:
                continue

            opponent_wins = any(
                check_winner(after(b, r, opponent, om)[0], opponent) == opponent
                for om in get_valid_moves(b, r, opponent)
            )

            if not opponent_wins:
                safe.append(mv)

        pool = safe or moves
        return pool[int(self.rng.integers(len(pool)))]