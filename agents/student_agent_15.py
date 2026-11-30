"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES
import constants
from constants import *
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

# Six bitboards: one for each (player, size) combination, including covered pieces.
FULL_BOARD = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1


def from_arrays(board, reserves):
    bits = [0] * 6
    obstacle = 0
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            bit = 1 << (r * BOARD_SIZE + c)
            for size in range(NUM_SIZES):
                owner = int(board[r, c, size])
                if owner in (1, 2):
                    bits[(owner - 1) * 3 + size] |= bit
                elif owner == OBSTACLE:
                    obstacle |= bit
    return bits, reserves.tolist(), obstacle


def iter_bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def visible_masks(board):
    # Remove pieces hidden by larger pieces, regardless of their owner.
    large = board[2] | board[5]
    medium = board[1] | board[4]
    covered = large | medium
    return (board[0] & ~covered, board[1] & ~large, board[2],
            board[3] & ~covered, board[4] & ~large, board[5])


def destination_masks(board, obstacle):
    free = FULL_BOARD & ~obstacle
    large = board[2] | board[5]
    medium_large = large | board[1] | board[4]
    return (free & ~(medium_large | board[0] | board[3]),
            free & ~medium_large, free & ~large)


def get_valid_moves(board, reserves, player, obstacle, allow_moves):
    # Moves store single-bit source and destination masks; zero source means reserve.
    destinations = destination_masks(board, obstacle)
    targets = tuple(tuple(iter_bits(mask)) for mask in destinations)
    moves = [(0, dst, size) for size in range(3) if reserves[player][size] > 0
             for dst in targets[size]]
    if allow_moves:
        offset = (player - 1) * 3
        visible = visible_masks(board)
        small, medium, large = visible[offset:offset + 3]
        # Preserve the original helper's row-major source ordering.
        for src in iter_bits(small | medium | large):
            size = 2 if src & large else 1 if src & medium else 0
            moves.extend((src, dst, size) for dst in targets[size])
    return moves


def to_move(move):
    src, dst, size = move
    return Move(divmod(src.bit_length() - 1, BOARD_SIZE) if src else None,
                divmod(dst.bit_length() - 1, BOARD_SIZE), size)


# Applies a legal move directly to the current board and reserves
def do_move(board, reserves, player, move):
    src, dst, size = move
    if not src:
        reserves[player][size] -= 1
    index = (player - 1) * 3 + size
    board[index] = (board[index] & ~src) | dst


# Restores the board and reserves to their state before do_move()
def undo_move(board, reserves, player, move):
    src, dst, size = move
    index = (player - 1) * 3 + size
    board[index] = (board[index] & ~dst) | src
    if not src:
        reserves[player][size] += 1


@register_agent("student_agent_15")          # do not change this string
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
        # Remember two cutoff-causing moves per search ply, and their historical success.
        self.killer_moves = {}
        self.move_history = {}

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()

        if self.ply is None:
            self.ply = 0 if player == 1 else 1

        self.deadline = start + STEP_TIME_LIMIT - TIME_MARGIN
        board, reserves, self.obstacle = from_arrays(board, reserves)
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        self.our_player = player

        # Killer moves are relative to the current root so we keep them across iterations only, not across turns
        self.killer_moves.clear()
        # Reduce old history scores so recent cutoffs are more influential.
        self.move_history = {key: score // 2 for key, score in self.move_history.items() if score > 1}
        if len(self.transposition_table) > TABLE_LIMIT:
            self.transposition_table.clear()

        # Determine possible winning lines by finding all lines that don't contain the obstacle.
        # The obstacle doesn't move throughout the game, so we only do this once at the start.
        if self.lines is None:
            self.lines = [sum(1 << (r * BOARD_SIZE + c) for r, c in line)
                          for line in LINES[self.win_length]]
            self.lines = [line for line in self.lines if not line & self.obstacle]

            # Assign weights to cells based on how many potential winning lines they are apart of
            for line in self.lines:
                for cell in iter_bits(line):
                    self.cell_weight[cell] = self.cell_weight.get(cell, 0) + 2

        # Generate all possible moves
        moves = get_valid_moves(board, reserves, player, self.obstacle, self.allow_moves)

        # No possible moves
        if not moves:
            return None

        # Always have a legal fallback move.
        best_move = moves[0]

        try:
            depth = 1

            # Keep increasing the search depth until we run out of time or until we reach the ply limit.
            while depth <= MAX_PLIES - self.ply:
                alpha = -float("inf")
                beta = float("inf")

                iteration_best_value, iteration_best_move = self.minimax(board, reserves, player, depth, alpha, beta, self.ply, moves)

                # Only accept the result if the entire iteration finished.
                if iteration_best_move is not None:
                    best_move = iteration_best_move

                # Stop once we have a proven winning line of play.
                if iteration_best_value >= WIN_SCORE - MAX_PLIES:
                    break

                depth += 1

        except SearchTimeout:
            pass

        # We only play every other turn
        self.ply += 2

        return to_move(best_move)

    def record_cutoff(self, player, move, depth, ply):
        # Keep the two most recent distinct killer moves at this search ply.
        search_ply = ply - self.ply
        killers = self.killer_moves.get(search_ply, ())
        recent_moves = [move]
        for previous_move in killers:
            if previous_move != move:
                recent_moves.append(previous_move)
                break
        self.killer_moves[search_ply] = recent_moves

        # A cutoff at greater remaining depth saves more search work.
        key = (player, move)
        self.move_history[key] = self.move_history.get(key, 0) + depth * depth

    def order_moves(self, board, player, moves, ply, cached_move=None):
        self.check_time()
        opponent = 3 - player
        visible = visible_masks(board)
        own = visible[0] | visible[1] | visible[2]
        other = visible[3] | visible[4] | visible[5]
        if player == 2:
            own, other = other, own

        # Find potential winning and blocking destinations for the current player
        winning_squares = 0
        blocking_squares = 0
        for line in self.lines:
            our_gaps = line & ~own
            opponent_gaps = line & ~other
            if our_gaps.bit_count() == 1:
                winning_squares |= our_gaps
            if opponent_gaps.bit_count() == 1:
                blocking_squares |= opponent_gaps

        # Killer moves are indexed by distance from the current root.
        killers = self.killer_moves.get(ply - self.ply, ())

        # Order the moves in order of the following criteria 
        return sorted(moves, key=lambda move: (
            # The move is the cached best move for this position
            move == cached_move,
            # The move targets a potential winning square
            bool(move[1] & winning_squares),
            # The move targets a potential winning square for the opponent
            bool(move[1] & blocking_squares),
            # The move previously caused pruning at this search ply
            move in killers,
            # The move has historically caused pruning for this player
            self.move_history.get((player, move), 0),
            # The move covers an opponent piece
            bool(move[1] & other),
            # The move places/moves a piece into a square that belongs to more potential winning lines
            self.cell_weight.get(move[1], 0),
            # The move places/moves a larger piece
            move[2]
        ), reverse=True)

    def evaluate(self, board, reserves, player):
        visible = visible_masks(board)
        owners = (0, visible[0] | visible[1] | visible[2],
                  visible[3] | visible[4] | visible[5])
        sizes = (visible[0] | visible[3], visible[1] | visible[4],
                 visible[2] | visible[5])
        scores = [0, 0, 0]
        largest_reserve = [-1, -1, -1]
        largest_available = [-1, -1, -1]
        # Bit masks of visible pieces that would reveal each player's piece.
        revealed = [[0, 0, 0] for _ in range(3)]
        threats = [0, 0, 0]

        # Score pieces in reserve and find the largest reserve piece for each player.
        for side in (1, 2):
            offset = (side - 1) * 3
            for size in range(3):
                count = reserves[side][size]
                scores[side] += count * RESERVE_SIZE_SCORES[size]
                if count > 0:
                    largest_reserve[side] = size
            largest_available[side] = largest_reserve[side]

            # Score each visible piece once, based on its positional advantage and size
            for size in range(3):
                pieces = visible[offset + size]
                scores[side] += pieces.bit_count() * BOARD_SIZE_SCORES[size]
                for cell in iter_bits(pieces):
                    weight = self.cell_weight.get(cell, 0)
                    scores[side] += 2 * weight if size == LARGE else weight
                if self.allow_moves and pieces:
                    largest_available[side] = max(largest_available[side], size)

            # Find the owner of the piece that would be revealed if this piece moved
            # Medium pieces reveal small pieces; large pieces reveal medium first.
            medium = visible[offset + 1]
            large = visible[offset + 2]
            no_medium = ~(board[1] | board[4])
            for underneath in (1, 2):
                base = (underneath - 1) * 3
                revealed[side][underneath] = (medium & board[base]) | (
                    large & (board[base + 1] | (no_medium & board[base])))

        # Score possible winning lines separately for each player.
        for side in (1, 2):
            other = 3 - side
            offset = (side - 1) * 3
            for line in self.lines:
                gaps = line & ~owners[side]
                n = gaps.bit_count()
                count = self.win_length - n
                blockers = gaps & owners[other]
                # Reduce the value of the line by a factor of 4 for each opposing
                # piece, since these pieces make completing the line more difficult.
                if not blockers or not any(blockers & sizes[size]
                                           for size in range(max(0, largest_available[side]), 3)):
                    scores[side] += LINE_WEIGHTS[count] // (4 ** blockers.bit_count())

                # Penalize opposing pieces that reveal friendly pieces in dangerous lines.
                if n in PIN_WEIGHTS:
                    scores[other] -= PIN_WEIGHTS[n] * (gaps & revealed[other][side]).bit_count()

                # A winning threat requires a line with exactly one missing square.
                if n != 1:
                    continue
                gap_size = 2 if gaps & sizes[2] else 1 if gaps & sizes[1] else 0 if gaps & sizes[0] else -1
                # A reserve placement cannot expose an opponent's piece.
                if largest_reserve[side] > gap_size:
                    if side == player:
                        return WIN_SCORE - 1 if side == self.our_player else -(WIN_SCORE - 1)
                    threats[side] |= gaps
                elif self.allow_moves:
                    # A piece may move from outside the line, or reveal a friendly
                    # piece within it. Conservatively exclude opposing reveals.
                    sources = (~line | revealed[side][side]) & ~revealed[side][other]
                    if any(visible[offset + size] & sources for size in range(gap_size + 1, 3)):
                        threats[side] |= gaps

            # Score each distinct threatened destination once.
            count = threats[side].bit_count()
            scores[side] += THREAT_SCORE * count
            if count >= 2:
                scores[side] += DOUBLE_THREAT_SCORE

        return scores[self.our_player] - scores[3 - self.our_player]

    def has_legal_move(self, board, reserves, player, destinations=None, visible=None):
        if destinations is None:
            destinations = destination_masks(board, self.obstacle)
        if visible is None:
            visible = visible_masks(board)
        offset = (player - 1) * 3
        # A destination strictly smaller than the moving piece cannot be its source.
        for size in range(3):
            if destinations[size] and (reserves[player][size] > 0 or
                    (self.allow_moves and visible[offset + size])):
                return True
        return False

    def check_endgame(self, board, reserves, player, ply):
        visible = visible_masks(board)
        own = visible[0] | visible[1] | visible[2]
        other = visible[3] | visible[4] | visible[5]
        if player == 2:
            own, other = other, own
        # The opponent of the last mover wins first if both players have a line.
        for line in self.lines:
            if own & line == line:
                return True, player
        for line in self.lines:
            if other & line == line:
                return True, 3 - player
        # Winning lines take precedence over the ply limit.
        if ply >= MAX_PLIES:
            return True, 0
        destinations = destination_masks(board, self.obstacle)
        if self.has_legal_move(board, reserves, player, destinations, visible):
            return False, 0
        # With board movements enabled, a player with no legal moves loses.
        if self.allow_moves:
            return True, 3 - player
        # With placements only, the game is a draw if neither player can move.
        if not self.has_legal_move(board, reserves, 3 - player, destinations, visible):
            return True, 0
        return False, 0

    def minimax(self, board, reserves, player, depth, alpha, beta, ply, moves=None):
        self.check_time()

        # We are MAX, the opponent is MIN
        our_player = self.our_player
        opponent = 3 - our_player

        # Generate the key for the current game state
        key = (*board, *reserves[1], *reserves[2], player, ply, self.obstacle)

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
                return WIN_SCORE - ply, None
            elif winner == opponent:
                return -(WIN_SCORE - ply), None
            else:
                return 0, None

        # Reached the search depth limit
        if depth == 0:
            # We use the evaluation function to determine the value at this position
            # since we cannot search it to determine its value
            value = self.evaluate(board, reserves, player)
            # An immediate reserve win detected by evaluate occurs one ply later.
            # Use absolute game ply so cached scores remain valid across turns.
            if value == WIN_SCORE - 1:
                value = WIN_SCORE - (ply + 1)
            elif value == -(WIN_SCORE - 1):
                value = -(WIN_SCORE - (ply + 1))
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
            moves = get_valid_moves(board, reserves, player, self.obstacle, self.allow_moves)
        if not moves:
            return self.minimax(board, reserves, 3 - player, depth - 1, alpha, beta, ply + 1)[0], None
        # Order valid moves, prioritizing the best move found for this position on a previous search of it,
        # if a previous search for it exists
        moves = self.order_moves(board, player, moves, ply, cached_move)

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
                    self.record_cutoff(player, move, depth, ply)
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
                    self.record_cutoff(player, move, depth, ply)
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