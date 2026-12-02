"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, check_winner,
                     has_line, random_move, top_view, LINES, state_key)
import constants
from constants import *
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
    

@register_agent("student_agent_14")          # do not change this string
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
            self.lines = [line for line in LINES[WIN_LENGTH] if all(board[r, c, 0] != OBSTACLE for r, c in line)]

            # Assign weights to cells based on how many potential winning lines they are apart of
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

        return best_move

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
        self.move_history[key] = self.move_history.get(key, 0) + (depth * depth)

    def order_moves(self, board, player, moves, ply, cached_move=None):
        self.check_time()
        opponent = 3 - player
        owners, _ = top_view(board)
        # Python lists are faster than NumPy arrays for individual lookups which this function does a lot
        owners = owners.tolist()

        # Find potential winning and blocking destinations for the current player
        winning_squares = set()
        blocking_squares = set()

        for line in self.lines:
            our_gaps = []
            opponent_gaps = []
            for cell in line:
                r, c = cell
                owner = owners[r][c]

                if owner != player:
                    our_gaps.append(cell)

                if owner != opponent:
                    opponent_gaps.append(cell)

            if len(our_gaps) == 1:
                winning_squares.add(our_gaps[0])
            if len(opponent_gaps) == 1:
                blocking_squares.add(opponent_gaps[0])

        # Killer moves are indexed by distance from the current root.
        killers = self.killer_moves.get(ply - self.ply, ())

        # Order the moves in order of the following criteria 
        return sorted(moves, key=lambda move: (
            # The move is the cached best move for this position
            move == cached_move,
            # The move targets a potential winning square
            move.dest in winning_squares,
            # The move targets a potential winning square for the opponent
            move.dest in blocking_squares,
            # The move previously caused pruning at this search ply
            move in killers,
            # The move has historically caused pruning for this player
            self.move_history.get((player, move), 0),
            # The move covers an opponent piece
            owners[move.dest[0]][move.dest[1]] == opponent,
            # The move places/moves a piece into a square that belongs to more potential winning lines
            self.cell_weight.get(move.dest, 0),
            # The move places/moves a larger piece
            move.size
        ), reverse=True)

    def evaluate(self, board, reserves, player):
        owners, sizes = top_view(board)
        owners, sizes = owners.tolist(), sizes.tolist()

        # We keep lists of size 3 so that we can access them using the player numbers (1, 2).
        # The values at index 0 of these lists are just dummy values added for convenience.

        # The scores of each player. We keep both and then return the difference.
        scores = [0, 0, 0]
        # The largest piece size each player has in their reserve
        largest_reserve = [-1, -1, -1]
        # The largest piece size each player has available to move (in reserve or on board)
        largest_available = [-1, -1, -1]
        # All visible pieces on the board for each player, storing their
        # coordinates, size, and the owner of the piece directly underneath.
        visible_pieces = [[], [], []]
        # Squares that can complete a winning line
        threats = [set(), set(), set()]

        # Score pieces in reserve and find the largest reserve piece for each player.
        for side in (1, 2):
            for size in range(NUM_SIZES):
                count = int(reserves[side, size])
                # Add points to the score for each piece in the reserve dependent on the size of the piece.
                # Larger pieces in reserve are more useful.
                scores[side] += count * RESERVE_SIZE_SCORES[size]
                if count > 0:
                    largest_reserve[side] = size
            largest_available[side] = largest_reserve[side]

        # Score each visible piece once, based on its positional advantage and size
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                side = owners[r][c]
                # Obstacle or empty square
                if side not in (1, 2):
                    continue

                size = sizes[r][c]
                weight = self.cell_weight.get((r, c), 0)
                # Large pieces are rewarded more since they are more secure (cannot be covered)
                scores[side] += BOARD_SIZE_SCORES[size] + (2 * weight if size == LARGE else weight)

                # Find the owner of the piece that would be revealed if this piece moved
                revealed_player = 0
                for smaller_size in range(size - 1, -1, -1):
                    revealed_player = int(board[r, c, smaller_size])
                    if revealed_player != 0:
                        break

                visible_pieces[side].append(((r, c), size, revealed_player))
                # If moving pieces already on the board is allowed, update the largest available piece
                # the given player has in play
                if ALLOW_MOVES:
                    largest_available[side] = max(largest_available[side], size)

        # Score possible winning lines separately for each player.
        for side in (1, 2):
            other = 3 - side
            for line in self.lines:
                # The cells that do not belong to the given player in the current line
                gaps = [cell for cell in line if owners[cell[0]][cell[1]] != side]
                # The number of cells that belong to the given player in the current line
                count = WIN_LENGTH - len(gaps)

                # The sizes of other's pieces in the current line
                blockers = [sizes[r][c] for r, c in gaps if owners[r][c] == other]
                # Only score the line if it contains no opposing pieces or if all
                # opposing pieces can potentially be covered by an available piece.
                # Reduce the value of the line by a factor of 4 for each opposing
                # piece, since these pieces make completing the line more difficult.
                if not blockers or max(blockers) < largest_available[side]:
                    scores[side] += LINE_WEIGHTS[count] // (4 ** len(blockers))

                # If given player is only one or two squares away from a winning line,
                # penalize the other player's pieces that are blocking this line since
                # moving their piece(s) would create a strong potential winning line for the given player.
                if len(gaps) in PIN_WEIGHTS:
                    for (r, c), size, player_revealed in visible_pieces[other]:
                        if (r, c) in gaps and player_revealed == side:
                            scores[other] -= PIN_WEIGHTS[len(gaps)]

                # A winning threat requires a line with exactly one missing square.
                if len(gaps) != 1:
                    continue

                # The only gap in the current line
                r, c = gaps[0]
                # The size of the piece in the sole gap (-1 if gap square is empty)
                gap_size = sizes[r][c]

                # A reserve placement cannot expose an opponent's piece.
                if largest_reserve[side] > gap_size:
                    # If the player whose line we are currently evaluating is the one
                    # whose turn it is to move right now, they are able to win on their next turn.
                    # We return a value slightly below an actual winning score to distinguish that
                    # one of the player's can imminently win, but the position itself is not currently a win.
                    if side == player:
                        # If the player who can win on their next move is the one our agent controls, 
                        # return a positive score, otherwise, return a negative score.
                        if side == self.our_player:
                            return WIN_SCORE - 1
                        else:
                            return -(WIN_SCORE - 1)
                    # If the player whose line we are evaluating is not the one whose turn it currently is,
                    # there is still a potential for this line to be blocked, so we record it as a threat.
                    # We simply record the square which represents the threat.
                    threats[side].add((r, c))

                # A visible piece outside the line may also be able to complete it, but it is not guarenteed like above.
                # Conservatively exclude moves that reveal an opposing piece.
                elif ALLOW_MOVES and any(
                    size > gap_size
                    and (cell not in line or player_revealed == side)
                    and player_revealed != other
                    for cell, size, player_revealed in visible_pieces[side]
                ):
                    threats[side].add((r, c))

            # Score the squares that could complete a winning line.
            # The score is based on the number of squares that could complete winning lines
            # since more immediate threats are harder for an opponent to block.
            scores[side] += THREAT_SCORE * len(threats[side])
            if len(threats[side]) >= 2:
                scores[side] += DOUBLE_THREAT_SCORE

        return scores[self.our_player] - scores[3 - self.our_player]


    def has_legal_move(self, owners, sizes, reserves, player):
        # Find the largest piece the player can use, starting with their reserve.
        largest_available = -1
        for size in range(NUM_SIZES - 1, -1, -1):
            if reserves[player, size] > 0:
                largest_available = size
                break

        # Find the smallest legal destination, ignoring the obstacle.
        smallest_destination = NUM_SIZES
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                owner = owners[r][c]
                if owner == OBSTACLE:
                    continue
                size = sizes[r][c]
                smallest_destination = min(smallest_destination, size)

                # Visible board pieces can also be moved when allowed.
                if constants.ALLOW_MOVES and owner == player:
                    largest_available = max(largest_available, size)

                # A strictly smaller destination must be different from the source.
                # As soon as we know a legal move exists, stop checking.
                if largest_available > smallest_destination:
                    return True

        return False

    def check_endgame(self, board, reserves, player, ply):
        # Compute the visible board only once for both terminal checks.
        owners, sizes = top_view(board)

        # The opponent of the last mover wins first if both players have a line.
        if has_line(owners, player):
            return True, player
        if has_line(owners, 3 - player):
            return True, 3 - player

        # Winning lines take precedence over the ply limit.
        if ply >= MAX_PLIES:
            return True, 0

        owners, sizes = owners.tolist(), sizes.tolist()
        if self.has_legal_move(owners, sizes, reserves, player):
            return False, 0

        # With board movements enabled, a player with no legal moves loses.
        if constants.ALLOW_MOVES:
            return True, 3 - player

        # With placements only, the game is a draw if neither player can move.
        if not self.has_legal_move(owners, sizes, reserves, 3 - player):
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
            moves = get_valid_moves(board, reserves, player)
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
