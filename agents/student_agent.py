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
LINE_WEIGHTS = [0, 3, 20, 500, 0]

# Scores for pieces buried underneath another piece belonging to the same player.
# Since large pieces can not be covered, their penalty is set to 0.
BURIED_SIZE_SCORES = [-300, -30, 0]

# Weight added to a cell for each potential winning line it is part of
CELL_WEIGHT = 2

# Penalties for having a piece that is pinned in place, where moving the piece would reveal either
# an opponent winning line, or an opponent line of 3, respectively
PIN_WEIGHTS = {1: 80, 2: 15}

# Bonus for each distinct square where a player could complete a winning line
THREAT_SCORE = 200

# Additional bonus for having two or more distinct winning threats
# since multiple simultaneous threats are harder to defend against
DOUBLE_THREAT_SCORE = 800

TIME_MARGIN = 0.3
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

# Integer bitmask with all board positions set to 1.
# Used to select all valid board positions during bitwise operations.
FULL_BOARD = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1

# Takes in a mask of the form 001001, for example, and extracts
# each set bit individually (yields 000001 followed by 001000).
def iter_bits(mask):
    # While there are still set bits to extract
    while mask:
        # Extract the least significant set bit
        bit = mask & -mask
        yield bit

        # Remove the bit from the mask i.e. change it from 1 to 0
        mask ^= bit

# For a 4x4 board, there are 16 squares, so 2^16 possible masks.
# We create a lookup table so that, for any given bit representation of the board,
# we can access the selected squares easily. Pre-computing it means we don't have to repeatedly
# call iter_bits inside minimax. This is a trade-off in terms of space though.
BIT_LOOKUP = tuple(tuple(iter_bits(mask)) for mask in range(FULL_BOARD + 1))


# Converts the original 4 × 4 × 3 (row x col x piece_size) NumPy array provided by the game simulator
# into the bitboard representation
def from_arrays(board, reserves):
    # 6 bitboards representing the pieces of each size belonging to each player.
    # e.g. bitboards[0] represents the locations of all of player 1's small pieces on the board
    # and bitboards[3] represents the same thing but for player 2.
    bitboards = [0] * 6
    # Bitboard representing the location of the obstacle
    obstacle = 0
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            # (r * BOARD_SIZE) + c computes the index of the current square in the range 0-15.
            # We create a bitmask with the bit of this square set to 1.
            square_mask = 1 << ((r * BOARD_SIZE) + c)
            for size in range(NUM_SIZES):
                owner = int(board[r, c, size])
                if owner in (1, 2):
                    # If given player has piece of given size in this square, update the corresponding bitboard
                    bitboards[(owner - 1) * 3 + size] |= square_mask
                # Update the position of the obstacle once found
                elif owner == OBSTACLE:
                    obstacle |= square_mask
    return bitboards, reserves.tolist(), obstacle


# Returns 6 bitboards representing only the visible pieces on the board
def visible_masks(board):
    # Get all large and medium pieces belonging to either player
    large = board[2] | board[5]
    medium = board[1] | board[4]
    # All squares with a medium or large piece
    small_would_be_covered = large | medium
    # (P1's uncovered small pieces, P1's uncovered medium pieces, P1's large pieces, P2's etc...)
    return (board[0] & ~small_would_be_covered, board[1] & ~large, board[2], 
            board[3] & ~small_would_be_covered, board[4] & ~large, board[5])

# Returns 3 bitboards representing all the squares where we can place a small, medium, and large piece, respectively
def destination_masks(board, obstacle):
    free = FULL_BOARD & ~obstacle
    small = board[0] | board[3]
    medium = board[1] | board[4]
    large = board[2] | board[5]
    
    medium_large = medium | large
    small_medium_large = small | medium_large
    # Can place a small piece on any empty square, a medium on any empty square or one with a small piece,
    # and a large on any square that doesn't contain another large piece or the obstacle.
    return (free & ~small_medium_large,
            free & ~medium_large, free & ~large)

# Gets all moves available to the current player for the given game state.
# Each move is represented as (source mask, destination mask, piece size).
# A source mask of 0 indicates a placement from the reserves.
def get_valid_moves(board, reserves, player, obstacle, allow_moves):
    # Get the bitmasks representing the squares where small, medium, and large pieces can be placed, respectively
    destinations = destination_masks(board, obstacle)
    # Extract the single bit bitmasks representing the available destination squares for each piece size
    available_squares_per_size = tuple(BIT_LOOKUP[mask] for mask in destinations)
    # Get the moves involving placing a piece from the reserve
    moves = [(0, dst, size) for size in range(3) if reserves[player][size] > 0 for dst in available_squares_per_size[size]]

    if allow_moves:
        offset = (player - 1) * 3
        visible = visible_masks(board)
        # Get the current player's visible pieces of each size
        small, medium, large = visible[offset:offset + 3]
        # Get a bitmask representing all the given player's visible pieces on the board
        all_visible_bitmask = small | medium | large

        # For each bitmask representing only a single visible piece, 
        # get all potential moves involving moving that piece
        for src in BIT_LOOKUP[all_visible_bitmask]:
            # Get the size of the piece
            size = 2 if src & large else 1 if src & medium else 0
            moves.extend((src, dst, size) for dst in available_squares_per_size[size])

    return moves


# Convert a move using our bit representations into a move object that the simulator recognizes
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


@register_agent("student_agent")          # do not change this string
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
        self.cell_weights = {}
        # Maps each square's single-bit mask to the possible winning
        # line masks that contain that square, excluding blocked lines.
        self.cell_lines = {}
        self.mask_weights = None
        # Remember two cutoff-causing moves per search ply
        self.killer_moves = {}
        # Track the historical cutoff success of each player's moves across all search plies
        self.move_history = {}
        # Best root move among the searches that have finished
        # in the current iterative deepening iteration
        self.partial_best_move = None
        # Value associated with the current partial_best_move
        self.partial_best_value = -float("inf")
        # Best move from the previous fully completed iteration of iterative deepening.
        # Stored so that we can explore this move first on the next iteration.
        self.prev_iteration_best_move = None

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        # Reset results between turns
        self.partial_best_move = None
        self.partial_best_value = -float("inf")
        self.prev_iteration_best_move = None

        # Initialized once at the beginning of the game
        if self.ply is None:
            self.ply = 0 if player == 1 else 1
            self.our_player = player

            # Game configurations
            self.allow_moves = constants.ALLOW_MOVES
            self.win_length = constants.WIN_LENGTH

        self.deadline = start + STEP_TIME_LIMIT - TIME_MARGIN

        board, reserves, self.obstacle = from_arrays(board, reserves)

        # Killer moves are relative to the current root so we keep them across iterations only, not across turns
        self.killer_moves.clear()
        # Reduce old history scores so recent cutoffs are more influential
        self.move_history = {key: score // 2 for key, score in self.move_history.items() if score > 1}

        if len(self.transposition_table) > TABLE_LIMIT:
            self.transposition_table.clear()

        # Determine possible winning lines by finding all lines that don't contain the obstacle.
        # The obstacle doesn't move throughout the game, so we only do this once at the start.
        if self.lines is None:
            # Lines are represented by bitmasks where only the bits corresponding
            # to the squares in the line are set to 1.
            self.lines = [sum(1 << (r * BOARD_SIZE + c) for r, c in line)
                          for line in LINES[self.win_length]]
            # We exclude the lines containing the obstacle since these can never be winning lines.
            self.lines = [line for line in self.lines if not line & self.obstacle]

            # Assign weights to cells based on how many potential winning lines they are apart of
            for line in self.lines:
                for cell in BIT_LOOKUP[line]:
                    self.cell_weights[cell] = self.cell_weights.get(cell, 0) + CELL_WEIGHT

            # Get the potential winning lines that go through each cell on the board
            self.cell_lines = {cell: tuple(line for line in self.lines if line & cell) for cell in BIT_LOOKUP[FULL_BOARD]}

            # Sum the positional weights for every possible set of squares.
            self.mask_weights = [0] * (FULL_BOARD + 1)
            for mask in range(1, FULL_BOARD + 1):
                # Get the least significant set bit
                bit = mask & -mask
                # Get the value of the mask excluding the current square and then add the positional weight of the current square
                self.mask_weights[mask] = (self.mask_weights[mask ^ bit] + self.cell_weights.get(bit, 0))

        # If we can immediately win from this position, return a winning move
        winning_move = self.find_winning_move(board, reserves, player)
        if winning_move is not None:
            self.ply += 2
            return to_move(winning_move)

        # Generate all possible moves
        moves = get_valid_moves(board, reserves, player, self.obstacle, self.allow_moves)

        # No possible moves
        if not moves:
            return None

        # Always have a legal fallback move.
        best_move = moves[0]

        try:
            # If the opponent will have another turn after us and they can win on their turn, find moves that
            # can block the opponent's imminent win, if possible
            if self.ply + 1 < MAX_PLIES and self.find_winning_move(board, reserves, opponent) is not None:
                moves, losing_move, _ = self.filter_defences(board, reserves, player, moves)
                # If no blocking move exists, return a move that delays the loss
                if not moves:
                    self.ply += 2
                    return to_move(losing_move)

                # Our fallback move should be one that blocks the opponent's imminent win
                best_move = moves[0]

            depth = 1

            # Keep increasing the search depth until we run out of time or until we reach the ply limit.
            while depth <= MAX_PLIES - self.ply:
                # Keep the previous completed iteration's best move and collect fresh partial results for this depth.
                self.prev_iteration_best_move = best_move if depth > 1 else None
                self.partial_best_move = None
                self.partial_best_value = -float("inf")

                alpha = -float("inf")
                beta = float("inf")

                iteration_best_value, iteration_best_move = self.minimax(board, reserves, player, depth, alpha, beta, self.ply, moves)

                # The best move found for this search depth should be the fallback for the next depth
                if iteration_best_move is not None:
                    best_move = iteration_best_move

                # Stop once we have a proven winning line of play.
                if iteration_best_value >= WIN_SCORE - MAX_PLIES:
                    break

                depth += 1

        except SearchTimeout:
            # If the current iteration times out, use the best root move
            # among those that have been fully searched at this depth.
            if self.partial_best_move is not None:
                best_move = self.partial_best_move

        # We only play every other turn
        self.ply += 2

        return to_move(best_move)

    # Find a winning move if one exists
    def find_winning_move(self, board, reserves, player):
        visible = visible_masks(board)
        offset = (player - 1) * 3
        other_offset = (2 - player) * 3
        small, medium, large = visible[offset:offset + 3]
        own = small | medium | large
        other_small, other_medium, other_large = visible[other_offset:other_offset + 3]
        other = other_small | other_medium | other_large
        all_large = board[2] | board[5]
        all_medium = board[1] | board[4]
        all_small = board[0] | board[3]
        own_reserves = reserves[player]
        own_visible = (small, medium, large)

        # Represent the squares with a visible friendly piece, 
        # which would reveal another friendly piece or an opponent piece, respectively, when moved.
        reveals_own = reveals_other = None
        for line in self.lines:
            gap = line & ~own
            # If the line is more than one square away from winning or it's one square away
            # but an opponent's large piece is filling that square, then given player cannot win with this line.
            if gap.bit_count() != 1 or gap & all_large:
                continue

            # Determine the size of the piece in the gap. 1 if medium, 0 if small, -1 if square is empty.
            gap_size = 1 if gap & all_medium else 0 if gap & all_small else -1

            # If there is a piece in this player's reserve large enough to place in the gap square,
            # return this as a winning move.
            for size in range(gap_size + 1, 3):
                if own_reserves[size] > 0:
                    return (0, gap, size)

            if not self.allow_moves:
                continue

            if reveals_own is None:
                medium_reveals_own_small = medium & board[offset]
                large_reveals_own_medium = large & board[offset + 1]
                large_reveals_own_small = large & board[offset] & ~all_medium

                reveals_own = (medium_reveals_own_small | large_reveals_own_medium | large_reveals_own_small)

                medium_reveals_other_small = medium & board[other_offset]
                large_reveals_other_medium = large & (board[other_offset + 1])
                large_reveals_other_small = large & board[other_offset] & ~all_medium

                reveals_other = medium_reveals_other_small | large_reveals_other_medium | large_reveals_other_small

            # Moving from inside the winning line is fine only if another
            # piece belonging to us is revealed at the source.
            sources = ~line | reveals_own
            for size in range(gap_size + 1, 3):
                candidates = own_visible[size] & sources
                # If no opponent piece is revealed, the move cannot give them a win.
                safe = candidates & ~reveals_other
                if safe:
                    return (safe & -safe, gap, size)

                # Otherwise the opponent gains the source square and loses the
                # destination if we cover them. Only lines through src can win.
                other_after = other & ~gap
                for src in BIT_LOOKUP[candidates & reveals_other]:
                    new_other = other_after | src
                    # If no line through src is a winning line for other, then the given player
                    # is safe to move their piece from src to complete a winning line.
                    if not any(new_other & ln == ln for ln in self.cell_lines[src]):
                        return (src, gap, size)
        return None

    # Find the winner after move has been made by player. Return 0 if the move does not result in a win for either player.
    def winner_after_move(self, board, player, move):
        src, dst, _ = move
        visible = visible_masks(board)
        offset = (player - 1) * 3
        other_offset = (2 - player) * 3
        other_squares = (visible[other_offset] | visible[other_offset + 1] | visible[other_offset + 2])
        # Check if the opponent wins first since they take precedence.
        if src & other_squares:
            for line in self.cell_lines[src]:
                if other_squares & line == line:
                    return 3 - player
        own_squares = visible[offset] | visible[offset + 1] | visible[offset + 2]
        for line in self.cell_lines[dst]:
            if own_squares & line == line:
                return player
        return 0

    # Returns all moves that do not result in an immediate win for the other player.
    # If all moves result in a loss, choose the losing move that delays the loss the longest
    # (i.e. prefer to lose on the other player's next turn rather than on the current turn by uncovering
    # one of the other player's winning lines).
    def filter_defences(self, board, reserves, player, moves):
        safe_moves = []
        losing_move = moves[0] if moves else None
        loss_distance = 1
        opponent = 3 - player
        for move in moves:
            self.check_time()
            do_move(board, reserves, player, move)
            try:
                winner = self.winner_after_move(board, player, move)
                if winner == player:
                    safe_moves.append(move)
                elif winner == opponent:
                    continue
                elif self.find_winning_move(board, reserves, opponent) is None:
                    safe_moves.append(move)
                elif loss_distance == 1:
                    losing_move = move
                    loss_distance = 2
            finally:
                undo_move(board, reserves, player, move)
        return safe_moves, losing_move, loss_distance

    # Update the killer and history heuristics when pruning occurs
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

        visible = visible_masks(board)
        offset = (player - 1) * 3
        other_offset = (2 - player) * 3

        own_squares = (visible[offset] | visible[offset + 1] | visible[offset + 2])

        other_squares = (visible[other_offset] | visible[other_offset + 1] | visible[other_offset + 2])

        # Find potential winning and blocking destinations for the current player
        winning_squares = 0
        blocking_squares = 0
        for line in self.lines:
            our_gaps = line & ~own_squares
            opponent_gaps = line & ~other_squares
            if our_gaps.bit_count() == 1:
                winning_squares |= our_gaps
            if opponent_gaps.bit_count() == 1:
                blocking_squares |= opponent_gaps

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
            bool(move[1] & other_squares),
            # The move places/moves a piece into a square that belongs to more potential winning lines
            self.cell_weights.get(move[1], 0),
            # The move places/moves a larger piece
            move[2]
        ), reverse=True)

    def evaluate(self, board, reserves):
        visible = visible_masks(board)
        owners = (0, visible[0] | visible[1] | visible[2], visible[3] | visible[4] | visible[5])
        sizes = (visible[0] | visible[3], visible[1] | visible[4], visible[2] | visible[5])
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
                # Score pieces buried underneath another piece of the same player.
                scores[side] += (board[offset + size] & owners[side] & ~pieces).bit_count() * BURIED_SIZE_SCORES[size]
                weight = self.mask_weights[pieces]
                scores[side] += weight
                if self.allow_moves and pieces:
                    largest_available[side] = max(largest_available[side], size)

            # Find the owner of the piece that would be revealed if this piece moved.
            # Medium pieces reveal small pieces. Large pieces reveal medium first.
            medium = visible[offset + 1]
            large = visible[offset + 2]
            no_medium = ~(board[1] | board[4])
            for underneath in (1, 2):
                base = (underneath - 1) * 3
                revealed[side][underneath] = (medium & board[base]) | (
                    large & (board[base + 1] | (no_medium & board[base])))

        # Occupied squares that cannot be covered by small, medium, and large pieces, respectively.
        uncoverable = (sizes[0] | sizes[1] | sizes[2], sizes[1] | sizes[2], sizes[2])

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
                if not blockers & uncoverable[max(0, largest_available[side])]:
                    scores[side] += LINE_WEIGHTS[count] >> (2 * blockers.bit_count())

                # Penalize opposing pieces that reveal friendly pieces in dangerous lines.
                if n in PIN_WEIGHTS:
                    scores[other] -= PIN_WEIGHTS[n] * (gaps & revealed[other][side]).bit_count()

                # A winning threat requires a line with exactly one missing square.
                if n != 1:
                    continue
                gap_size = 2 if gaps & sizes[2] else 1 if gaps & sizes[1] else 0 if gaps & sizes[0] else -1
                # A reserve placement cannot expose an opponent's piece.
                if largest_reserve[side] > gap_size:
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


    # Check whether a legal move exists for player
    def has_legal_move(self, board, reserves, player, destinations=None, visible=None):
        if destinations is None:
            destinations = destination_masks(board, self.obstacle)
        if visible is None:
            visible = visible_masks(board)
        offset = (player - 1) * 3
        
        for size in range(3):
            if destinations[size] and (reserves[player][size] > 0 or
                    (self.allow_moves and visible[offset + size])):
                return True
        return False

    # Checks whether the game is over and returns the winner, if one exists
    def check_endgame(self, board, reserves, player, ply, last_move=None):
        if last_move is not None:
            # The parent position was nonterminal, so only lines through the
            # last move's source or destination can have become winning lines.
            winner = self.winner_after_move(board, 3 - player, last_move)
            if winner:
                return True, winner
        else:
            # At the root, inspect all winning lines.
            visible = visible_masks(board)
            offset = (player - 1) * 3
            other_offset = (2 - player) * 3

            own_squares = visible[offset] | visible[offset + 1] | visible[offset + 2]
            other_squares = visible[other_offset] | visible[other_offset + 1] | visible[other_offset + 2]

            # The current player is the opponent of the last mover,
            # so their winning lines take precedence.
            for line in self.lines:
                if own_squares & line == line:
                    return True, player
            for line in self.lines:
                if other_squares & line == line:
                    return True, 3 - player
                
        # Winning lines take precedence over the ply limit.
        if ply >= MAX_PLIES:
            return True, 0
        
        if self.allow_moves:
            return False, 0
        
        destinations = destination_masks(board, self.obstacle)
        visible = visible_masks(board)
        if self.has_legal_move(board, reserves, player, destinations, visible):
            return False, 0
        
        # With placements only, the game is a draw if neither player can move.
        if not self.has_legal_move(board, reserves, 3 - player, destinations, visible):
            return True, 0
        
        return False, 0

    def minimax(self, board, reserves, player, depth, alpha, beta, ply, moves=None, last_move=None):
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
        is_over, winner = self.check_endgame(board, reserves, player, ply, last_move)

        if is_over:
            if winner == our_player:
                # No best_move returned because we are at a leaf. So no possible moves from here, the game is over.
                return WIN_SCORE - ply, None
            elif winner == opponent:
                return -(WIN_SCORE - ply), None
            else:
                return 0, None

        # Root tactics were already checked in step(). At every other node,
        # including depth-zero leaves, detect exact wins before evaluating.
        if moves is None:
            winning_move = self.find_winning_move(board, reserves, player)
            if winning_move is not None:
                value = WIN_SCORE - (ply + 1)
                if player != our_player:
                    value = -value
                self.transposition_table[key] = (MAX_PLIES - ply, value, EXACT, winning_move)
                return value, winning_move

        # Reached the search depth limit
        if depth == 0:
            value = self.evaluate(board, reserves)
            self.transposition_table[key] = (0, value, EXACT, None)
            return value, None

        # Save the search window before exploring children
        original_alpha = alpha
        original_beta = beta

        # Generate valid moves.
        # For the root position only, moves is passed in from step so that we can reuse the same available
        # move list across iterative deepening calls. For any other position, we re-call get_valid_moves()
        if moves is None:
            moves = get_valid_moves(board, reserves, player, self.obstacle, self.allow_moves)
            if moves and ply + 1 < MAX_PLIES:
                # Only filter if the opponent has an actual winning move now.
                # At the final ply there is no opponent reply to defend against.
                if self.find_winning_move(board, reserves, 3 - player) is not None:
                    moves, losing_move, loss_distance = self.filter_defences(board, reserves, player, moves)
                    if not moves:
                        value = WIN_SCORE - (ply + loss_distance)
                        if player == our_player:
                            value = -value
                        self.transposition_table[key] = (MAX_PLIES - ply, value, EXACT, losing_move)
                        return value, losing_move
        if not moves:
            # Placement-only games can require a pass. Keep this fallback for
            # non-tournament configurations and unexpected empty move lists.
            if self.allow_moves:
                value = WIN_SCORE - ply
                return (-value if player == our_player else value), None
            return self.minimax(board, reserves, 3 - player, depth - 1, alpha, beta, ply + 1)[0], None
        
        # Order valid moves, prioritizing the best move found for this position on a previous search of it,
        # if a previous search for it exists
        is_root = ply == self.ply
        if is_root and self.prev_iteration_best_move is not None:
            # Search the previous iteration's best move before alternatives,
            # so any new partial best has been compared against it.
            cached_move = self.prev_iteration_best_move

        moves = self.order_moves(board, player, moves, ply, cached_move)

        best_move = None

        # MAX
        if player == our_player:
            best_value = -float("inf")

            for move in moves:
                self.check_time()
                do_move(board, reserves, player, move)
                try:
                    value, _ = self.minimax(board, reserves, 3 - player, depth - 1, alpha, beta, ply + 1, last_move=move)
                finally:
                    # Restore the original state even if the recursive search times out.
                    undo_move(board, reserves, player, move)

                if value > best_value:
                    best_value = value
                    best_move = move

                    # Only record root moves whose recursive search returned.
                    # A timeout inside a child must not replace this result.
                    if is_root:
                        self.partial_best_move = best_move
                        self.partial_best_value = best_value

                alpha = max(alpha, best_value)

                # Alpha-beta pruning.
                if alpha >= beta:
                    self.record_cutoff(player, move, depth, ply)
                    break

        # MIN
        else:
            best_value = float("inf")

            for move in moves:
                self.check_time()
                do_move(board, reserves, player, move)
                try:
                    value, _ = self.minimax(board, reserves, 3 - player, depth - 1, alpha, beta, ply + 1, last_move=move)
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
