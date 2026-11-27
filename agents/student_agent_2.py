"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (
    get_valid_moves, execute_move, check_endgame,
    copy_state, top_view, LINES
)
import constants
import time
@register_agent("student_agent_2")  # Do not change this string.
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.turns = 0

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()

        # Stop searching before the official time limit.
        self.deadline = start + max(
            0.0, constants.STEP_TIME_LIMIT - 0.3
        )

        # All scores are from our agent's perspective.
        self.player = player
        self.opponent = opponent

        # Number of turns already played by both players.
        # Assumes normal alternating play from the start of the game.
        ply = 2 * self.turns + (player - 1)
        self.turns += 1

        moves = get_valid_moves(board, reserves, player)

        if not moves:
            return None

        # Always have a legal move ready.
        best_move = moves[0]

        # Iterative deepening: try depth 1, then 2, then 3...
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                score, move = self.minimax(
                    board, reserves, player,
                    depth, ply,
                    float("-inf"), float("inf")
                )
            except TimeoutError:
                break

            # Keep only the result of a fully completed search.
            if move is not None:
                best_move = move

            # A forced win or loss was found within this search.
            if abs(score) == 100000:
                break

        return best_move

    def minimax(self, board, reserves, to_move,
                depth, ply, alpha, beta):

        if time.perf_counter() >= self.deadline:
            raise TimeoutError

        # Check terminal states before using the heuristic.
        finished, winner, _ = check_endgame(
            board, reserves, to_move, ply
        )

        if finished:
            if winner == self.player:
                return 100000, None
            if winner == self.opponent:
                return -100000, None
            return 0, None  # Draw.

        # Search limit reached: estimate the board's value.
        if depth == 0:
            return self.evaluate(board), None

        moves = get_valid_moves(board, reserves, to_move)
        maximizing = (to_move == self.player)

        best_score = float("-inf") if maximizing else float("inf")
        best_move = None

        for mv in moves:
            if time.perf_counter() >= self.deadline:
                raise TimeoutError

            # Try the move on copies.
            b, r = copy_state(board, reserves)
            execute_move(b, r, to_move, mv)

            # Players are numbered 1 and 2.
            next_player = 3 - to_move

            score, _ = self.minimax(
                b, r, next_player,
                depth - 1, ply + 1,
                alpha, beta
            )

            if maximizing:
                # Our turn: prefer higher scores.
                if score > best_score:
                    best_score = score
                    best_move = mv

                alpha = max(alpha, best_score)

            else:
                # Opponent's turn: prefer lower scores for us.
                if score < best_score:
                    best_score = score
                    best_move = mv

                beta = min(beta, best_score)

            # Remaining moves cannot improve the ancestor's choice.
            if alpha >= beta:
                break

        return best_score, best_move

    def evaluate(self, board):
        owners, _ = top_view(board)
        score = 0

        # Heuristic weights; these can be tuned later.
        weights = [0, 1, 10, 100, 1000]

        for line in LINES[constants.WIN_LENGTH]:
            cells = [int(owners[r, c]) for r, c in line]

            # Ignore lines that pass through the blocked square.
            if constants.OBSTACLE in cells:
                continue

            mine = cells.count(self.player)
            theirs = cells.count(self.opponent)

            # Only our pieces and empty squares.
            if theirs == 0:
                score += weights[mine]

            # Only opponent pieces and empty squares.
            if mine == 0:
                score -= weights[theirs]

        return score