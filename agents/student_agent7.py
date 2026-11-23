"""COMP 424 Monte Carlo Tree Search agent. Can be loaded by file path."""
import math
import random
import time

import constants
from agents.agent import Agent
from helpers import check_endgame, copy_state, execute_move, get_valid_moves
from store import register_agent


class Node:
    """One position. Points belong to the player who moved to this node."""

    def __init__(self, board, reserves, player, ply, move=None):
        self.board = board
        self.reserves = reserves
        self.player = player
        self.ply = ply
        self.move = move
        self.visits = 0
        self.points = 0.0
        self.children = []
        self.over, self.winner, _ = check_endgame(board, reserves, player, ply)
        self.untried = []
        if not self.over:
            # An empty move list in a nonterminal position means a forced pass.
            self.untried = get_valid_moves(board, reserves, player) or [None]
            random.shuffle(self.untried)

    def expand(self):
        move = self.untried.pop()
        board, reserves = copy_state(self.board, self.reserves)
        if move is not None:
            execute_move(board, reserves, self.player, move)
        child = Node(board, reserves, 3 - self.player, self.ply + 1, move)
        self.children.append(child)
        return child

    def select_child(self):
        # Every expanded child has a completed rollout before the next selection.
        exploration = 2 * math.log(self.visits)

        def uct(child):
            return child.points / child.visits + math.sqrt(exploration / child.visits)

        return max(self.children, key=uct)


def rollout(node, deadline):
    """Play random legal moves to the end. None means time expired."""
    if node.over:
        return node.winner
    board, reserves = copy_state(node.board, node.reserves)
    player, ply = node.player, node.ply
    while time.perf_counter() < deadline:
        moves = get_valid_moves(board, reserves, player)
        if moves:
            execute_move(board, reserves, player, random.choice(moves))
        player = 3 - player
        ply += 1
        over, winner, _ = check_endgame(board, reserves, player, ply)
        if over:
            return winner
    return None


def tactical_moves(root, deadline):
    """Prefer a win, then moves that survive every possible first reply."""
    player = root.player
    opponent = 3 - player
    candidates = []
    safe = []
    for move in root.untried:
        if time.perf_counter() >= deadline:
            return safe or root.untried
        board, reserves = copy_state(root.board, root.reserves)
        execute_move(board, reserves, player, move)
        over, winner, _ = check_endgame(board, reserves, opponent, root.ply + 1)
        if over:
            if winner == player:
                return [move]
            if winner == 0:
                safe.append(move)
        else:
            candidates.append((move, board, reserves))

    for index, (move, board, reserves) in enumerate(candidates):
        replies = get_valid_moves(board, reserves, opponent)
        for reply in replies:
            if time.perf_counter() >= deadline:
                # Keep proven-safe moves first. Otherwise retain unclassified moves.
                return safe or [entry[0] for entry in candidates[index:]]
            child, remaining = copy_state(board, reserves)
            execute_move(child, remaining, opponent, reply)
            over, winner, _ = check_endgame(child, remaining, player, root.ply + 2)
            if over and winner == opponent:
                break
        else:
            safe.append(move)

    return safe or root.untried


@register_agent("student_agent7")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent7"
        self.turns = 0

    def step(self, board, reserves, player, opponent):
        deadline = time.perf_counter() + max(0, constants.STEP_TIME_LIMIT - 0.3)
        ply = 2 * self.turns + player - 1
        self.turns += 1
        root = Node(board, reserves, player, ply)
        if not root.untried or root.untried == [None]:
            return None
        root.untried = tactical_moves(root, deadline)
        fallback = root.untried[-1]
        if len(root.untried) == 1:
            return fallback
        while time.perf_counter() < deadline:
            node = root
            path = [node]

            # Select among explored moves until a new move can be tried.
            while not node.over and not node.untried:
                if time.perf_counter() >= deadline:
                    break
                node = node.select_child()
                path.append(node)
            if time.perf_counter() >= deadline:
                break

            if node.untried:
                node = node.expand()
                path.append(node)
                if len(path) == 2 and node.over and node.winner == player:
                    return node.move

            winner = rollout(node, deadline)
            if winner is None:
                break
            for visited in path:
                visited.visits += 1
                if winner == 0:
                    visited.points += 0.5
                elif winner == 3 - visited.player:
                    visited.points += 1

        if root.visits == 0:
            return fallback
        return max(root.children, key=lambda child: child.visits).move