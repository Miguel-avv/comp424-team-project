from agents.agent import Agent
from store import register_agent
from helpers import LINES, state_key, Move, get_valid_moves, check_winner, top_view
from constants import *
import time

import constants

WIN = 100_000
INF = float("inf")

RESERVE_W = (1, 2, 4)              
PIECE_W = (2, 5, 10)              
LINE_W = {1: 150, 2: 20, 3: 3}    
PIN_W = {1: 80, 2: 15}             
TABLE_LIMIT = 200_000


@register_agent("student_agent10")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent10"
        self.turns = 0
        self.last_depth = 0
        self.table = {}        # kept between turns: the key includes the ply
        self.history = {}

    # ------------------------------------------------------------- turn
    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        """
        start = time.perf_counter()
        self.deadline = start + max(0.0, constants.STEP_TIME_LIMIT - 0.30)
        ply = 2 * self.turns + player - 1
        self.turns += 1
        self.killers = {}
        self.last_depth = 0
        if len(self.table) > TABLE_LIMIT:
            self.table.clear()
        self.history = {k: v >> 1 for k, v in self.history.items()}   # old cutoffs fade

        self.cells = [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
                      if board[r, c, 0] != constants.OBSTACLE]
        self.lines = [line for line in LINES[constants.WIN_LENGTH]
                      if all(board[r, c, 0] != constants.OBSTACLE for r, c in line)]
        self.cell_weight = {}
        for line in self.lines:
            for cell in line:
                self.cell_weight[cell] = self.cell_weight.get(cell, 0) + 2

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None

        for m in moves:
            self.do_move(board, reserves, player, m)
            w = check_winner(board, player)
            self.undo_move(board, reserves, player, m)
            if w == player:
                return m

        # Step 3: iterative deepening, always holding a legal move.
        best = moves[0]
        self.root_ply = ply
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            self.partial = None
            try:
                score, move = self.alphabetaSearch(board, reserves, player, depth, ply, -INF, INF, moves)
            except TimeoutError:
                # Keep the best root move that this unfinished depth fully searched.
                if self.partial is not None:
                    best = self.partial
                break
            if move is not None:
                best = move
            self.last_depth = depth
            if abs(score) >= WIN - constants.MAX_PLIES:   # forced result found
                break
        print(f"AGENT10_DEPTH {self.last_depth}")  # ADD THIS LINE
        return best

    def do_move(self, board, reserves, player, move):
        """Play a move from get_valid_moves in place (no legality check)."""
        if move.src is None:
            reserves[player, move.size] -= 1
        else:
            r, c = move.src
            board[r, c, move.size] = EMPTY      # uncovers whatever is underneath
        r, c = move.dest
        board[r, c, move.size] = player

    def undo_move(self, board, reserves, player, move):
        """Exactly reverse do_move: the dest slot was empty and the src slot held our piece."""
        r, c = move.dest
        board[r, c, move.size] = EMPTY
        if move.src is None:
            reserves[player, move.size] += 1
        else:
            r, c = move.src
            board[r, c, move.size] = player

    def hot_squares(self, own):
        """Missing square of every line where either player has all but one: wins and blocks."""
        hot = set()
        for line in self.lines:
            for side in (1, 2):
                missing = [cell for cell in line if own[cell[0]][cell[1]] != side]
                if len(missing) == 1:
                    hot.add(missing[0])
        return hot

    # ------------------------------------------------------------- search
    def alphabetaSearch(self, board, reserves, player, depth, ply, alpha, beta, moves=None):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError
        opponent = 3 - player
        key = (state_key(board, reserves, player), ply)
        preferred = None
        entry = self.table.get(key)
        if entry:
            saved_depth, score, flag, preferred = entry
            if saved_depth >= depth and ply != self.root_ply:
                if (flag == "exact" or (flag == "lower" and score >= beta)
                        or (flag == "upper" and score <= alpha)):
                    return score, preferred

        # Same rules as check_endgame / must_pass, without generating moves at the leaves.
        w = check_winner(board, opponent)       # opponent made the last move
        if w:
            return (WIN - ply if w == player else ply - WIN), None
        if ply >= constants.MAX_PLIES:
            return 0, None

        if depth <= 0:
            value = self.evaluate(board, reserves, player, ply)
            self.table[key] = (0, value, "exact", None)
            return value, None

        if moves is None:
            moves = get_valid_moves(board, reserves, player)
        if not moves:
            if constants.ALLOW_MOVES:
                return ply - WIN, None           # no legal move: loss
            if not get_valid_moves(board, reserves, opponent):
                return 0, None                   # neither can place: draw
            value, _ = self.alphabetaSearch(board, reserves, opponent, depth - 1,
                                            ply + 1, -beta, -alpha)
            return -value, None                  # pass

        # Step 5: best move from the table, then wins and blocks, then killer and history.
        own = top_view(board)[0].tolist()
        hot = self.hot_squares(own)
        killer = self.killers.get(ply)
        history = self.history
        moves.sort(
            key=lambda m: (m == preferred, m.dest in hot, m == killer,
                           history.get((player, m), 0),
                           own[m.dest[0]][m.dest[1]] == opponent, m.size),
            reverse=True,
        )
        initialAlpha = alpha
        best_score, best_move = -INF, None
        for move in moves:
            self.do_move(board, reserves, player, move)
            try:
                value, _ = self.alphabetaSearch(board, reserves, opponent, depth - 1,
                                                ply + 1, -beta, -alpha)
            finally:
                self.undo_move(board, reserves, player, move)
            if -value > best_score:
                best_score, best_move = -value, move
                if ply == self.root_ply:
                    self.partial = move          # best fully searched root move so far
            alpha = max(alpha, best_score)
            if alpha >= beta:
                self.killers[ply] = move
                h = (player, move)
                history[h] = history.get(h, 0) + depth * depth
                break

        flag = "exact"
        if best_score <= initialAlpha:
            flag = "upper"
        elif best_score >= beta:
            flag = "lower"
        self.table[key] = (depth, best_score, flag, best_move)
        return best_score, best_move

    # ------------------------------------------------------------- evaluation
    def evaluate(self, board, reserves, player, ply):
        """Step 4. Score for `player`, the side to move."""
        owners, sizes = top_view(board)
        own, sz = owners.tolist(), sizes.tolist()
        allow_moves = constants.ALLOW_MOVES
        score = [0, 0, 0]
        reserveSize = [-1, -1, -1]
        pieces = [[], [], []]
        threats = [set(), set(), set()]

        # Reserves: pieces still in hand keep options open.
        for side in (1, 2):
            for size in range(NUM_SIZES):
                count = int(reserves[side, size])
                if count:
                    reserveSize[side] = size
                    score[side] += count * RESERVE_W[size]

        # Pieces on top. A large piece can never be covered, so its square counts double.
        for (r, c) in self.cells:
            side = own[r][c]
            if side in (1, 2):
                size = sz[r][c]
                covers = (3 - side) in board[r, c, :size].tolist()   # lifting it reveals the opponent
                pieces[side].append(((r, c), size, covers))
                w = self.cell_weight.get((r, c), 0)
                score[side] += PIECE_W[size] + (2 * w if size == LARGE else w)

        for side in (1, 2):
            other = 3 - side
            largest = reserveSize[side]
            if allow_moves:
                for _, size, _ in pieces[side]:
                    largest = max(largest, size)
            for line in self.lines:
                # A gap is any square this side does not control. It may contain an opposing piece.
                gaps = [cell for cell in line if own[cell[0]][cell[1]] != side]
                n = len(gaps)
                blockers = [sz[r][c] for r, c in gaps if own[r][c] == other]
                # Open lines: worth more the fewer squares are missing. Each blocker we can
                # still cover divides the value by 4; a blocker we cannot cover cancels it.
                if not blockers or max(blockers) < largest:
                    score[side] += LINE_W.get(n, 0) // (4 ** len(blockers))
                # Reveal risk: the opponent's piece sits on ours inside this line, so moving it
                # away would hand us the line (n == 1) or leave us one short (n == 2).
                for r, c in gaps:
                    if own[r][c] == other and side in board[r, c, :sz[r][c]].tolist():
                        score[other] -= PIN_W.get(n, 0)
                if n != 1:
                    continue
                # Threats: one square missing and we can fill it next move.
                gr, gc = gaps[0]
                gsize = sz[gr][gc]
                if reserveSize[side] > gsize:
                    # A placement only covers, so it cannot reveal anything: a sure win on our turn.
                    if side == player:
                        return WIN - ply - 1
                    threats[side].add(gaps[0])
                elif allow_moves and any(
                    s > gsize and cell not in line and not covers
                    for cell, s, covers in pieces[side]
                ):
                    # A board move from outside the line, skipping pieces whose lift would reveal.
                    threats[side].add(gaps[0])
            # Count each threatened square once, even when two lines share it.
            score[side] += 100 * len(threats[side])

        opponent = 3 - player
        # Two different threatened squares cannot both be blocked with one move.
        if len(threats[opponent]) >= 2:
            score[opponent] += 400
        return score[player] - score[opponent]