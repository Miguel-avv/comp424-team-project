"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES
import constants
from constants import *
import time

# Terminal outcomes should outweigh all heuristic evaluations.
WIN_SCORE = 1_000_000

# Scores for visible pieces on the board and pieces in reserve based on size
BOARD_SIZE_SCORES = [-179, 128, 44]
RESERVE_SIZE_SCORES = [-154, 146, 54]
# Scores for having 0, 1, 2, or 3 of our pieces in a line
LINE_WEIGHTS = [0, -34, -48, 123, 0]
BURIED_SIZE_SCORES = [-350, -15, 10]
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
        self.cell_weight = {}
        self.cell_lines = {}
        self.mask_weights = None
        # Remember two cutoff-causing moves per search ply, and their historical success.
        self.killer_moves = {}
        self.move_history = {}
        # Best fully searched root move in the current iteration.
        self.partial_best_move = None
        self.partial_best_value = -float("inf")
        self.root_preferred_move = None

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        # Never reuse partial results from a previous turn.
        self.partial_best_move = None
        self.partial_best_value = -float("inf")
        self.root_preferred_move = None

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
                for cell in BIT_LOOKUP[line]:
                    self.cell_weight[cell] = self.cell_weight.get(cell, 0) + 80

            # For a changed square, only these lines can become new wins.
            self.cell_lines = {
                cell: tuple(line for line in self.lines if line & cell)
                for cell in BIT_LOOKUP[FULL_BOARD]
            }

            # Sum the positional weights for every possible set of squares.
            # Removing one set bit gives a smaller mask whose sum is already known.
            self.mask_weights = [0] * (FULL_BOARD + 1)
            for mask in range(1, FULL_BOARD + 1):
                bit = mask & -mask
                self.mask_weights[mask] = (
                    self.mask_weights[mask ^ bit] + self.cell_weight.get(bit, 0)
                )

        # An immediate win is optimal; return it without iterative deepening.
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
        completed_depth = 0
        try:
            # Filter root moves once, rather than repeating the same work at
            # every iterative-deepening depth. Keep a safe fallback if possible.
            if self.ply + 1 < MAX_PLIES and self.find_winning_move(board, reserves, opponent) is not None:
                moves, losing_move, _ = self.filter_defences(
                    board, reserves, player, moves
                )
                if not moves:
                    # All legal moves lose; prefer one that delays the loss.
                    self.ply += 2
                    return to_move(losing_move)
                best_move = moves[0]

            depth = 1

            # Keep increasing the search depth until we run out of time or until we reach the ply limit.
            while depth <= MAX_PLIES - self.ply:
                # Keep the previous completed iteration's best move first,
                # and collect fresh partial results for this depth.
                self.root_preferred_move = best_move if depth > 1 else None
                self.partial_best_move = None
                self.partial_best_value = -float("inf")
                alpha = -float("inf")
                beta = float("inf")

                iteration_best_value, iteration_best_move = self.minimax(board, reserves, player, depth, alpha, beta, self.ply, moves)
                completed_depth = depth
                # Prefer the result of a completed iteration when available.
                if iteration_best_move is not None:
                    best_move = iteration_best_move

                # Stop once we have a proven winning line of play.
                if iteration_best_value >= WIN_SCORE - MAX_PLIES:
                    break

                depth += 1

        except SearchTimeout:
            # A completed root child can still provide useful information
            # even if the rest of this iteration did not finish.
            if self.partial_best_move is not None:
                best_move = self.partial_best_move

        # We only play every other turn
        self.ply += 2
        print(f"SEARCH_DEPTH {completed_depth}", flush=True)
        return to_move(best_move)

    def find_winning_move(self, board, reserves, player):
        """Return one exact winning move, or None, from a nonterminal board.

        A winning move must fill the only missing square of a winning line.
        A board move must also preserve that line at its source and must not
        uncover an opponent win (the opponent wins simultaneous lines).
        """
        visible = visible_masks(board)
        offset = (player - 1) * 3
        other_offset = (2 - player) * 3
        small, medium, large = visible[offset:offset + 3]
        own = small | medium | large
        other = (visible[other_offset] | visible[other_offset + 1]
                 | visible[other_offset + 2])
        all_large = board[2] | board[5]
        all_medium = board[1] | board[4]
        all_small = board[0] | board[3]
        own_reserves = reserves[player]
        own_visible = (small, medium, large)

        # The reveal masks are only needed if a board movement might win.
        reveals_own = reveals_other = None
        for line in self.lines:
            gap = line & ~own
            if gap.bit_count() != 1 or gap & all_large:
                continue
            # The winning line excludes the obstacle, and gap is a single bit.
            # A large piece cannot be covered; other sizes require a larger filler.
            gap_size = 1 if gap & all_medium else 0 if gap & all_small else -1

            for size in range(gap_size + 1, 3):
                if own_reserves[size] > 0:
                    return (0, gap, size)

            if not self.allow_moves:
                continue

            if reveals_own is None:
                # Moving a medium exposes a small piece. Moving a large exposes
                # a medium first, or a small if no medium is underneath it.
                reveals_own = ((medium & board[offset]) |
                               (large & (board[offset + 1] |
                                         (board[offset] & ~all_medium))))
                reveals_other = ((medium & board[other_offset]) |
                                 (large & (board[other_offset + 1] |
                                           (board[other_offset] & ~all_medium))))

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
                    if not any(new_other & ln == ln for ln in self.cell_lines[src]):
                        return (src, gap, size)
        return None

    def move_winner(self, board, player, move):
        """Winner after an applied move from a nonterminal position (0 if none)."""
        src, dst, _ = move
        visible = visible_masks(board)
        offset = (player - 1) * 3
        other_offset = (2 - player) * 3
        other = (visible[other_offset] | visible[other_offset + 1]
                 | visible[other_offset + 2])
        # Check the opponent first: uncovering their win takes precedence.
        if src & other:
            for line in self.cell_lines[src]:
                if other & line == line:
                    return 3 - player
        own = visible[offset] | visible[offset + 1] | visible[offset + 2]
        for line in self.cell_lines[dst]:
            if own & line == line:
                return player
        return 0

    def filter_defences(self, board, reserves, player, moves):
        """Keep all moves that avoid an immediate opponent win.

        Call only from a nonterminal position with at least two plies left.
        If no defence exists, return a legal losing move and how many plies
        until it loses (prefer losing on their next move to losing on ours).
        """
        safe_moves = []
        losing_move = moves[0] if moves else None
        loss_distance = 1
        opponent = 3 - player
        for move in moves:
            self.check_time()
            do_move(board, reserves, player, move)
            try:
                winner = self.move_winner(board, player, move)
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
        owners = (0, visible[0] | visible[1] | visible[2],visible[3] | visible[4] | visible[5])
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
                scores[side] += (board[offset + size] & owners[side] & ~pieces).bit_count() * BURIED_SIZE_SCORES[size] 
                weight = self.mask_weights[pieces]
                scores[side] += weight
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

        # Masks of pieces at least as large as a possible filler.
        # A piece of equal size cannot be covered either.
        uncoverable = (sizes[0] | sizes[1] | sizes[2],
                       sizes[1] | sizes[2], sizes[2])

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
                    # Exact immediate wins are handled in minimax, not by a
                    # special score from the heuristic evaluation.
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

    def check_endgame(self, board, reserves, player, ply, last_move=None):
        if last_move is not None:
            # The parent position was nonterminal, so only lines through the
            # last move's source or destination can have become winning lines.
            winner = self.move_winner(board, 3 - player, last_move)
            if winner:
                return True, winner
        else:
            # At the root (or after a pass), inspect all winning lines.
            visible = visible_masks(board)
            own = visible[0] | visible[1] | visible[2]
            other = visible[3] | visible[4] | visible[5]
            if player == 2:
                own, other = other, own
            # The opponent of the last mover wins first if both have a line.
            for line in self.lines:
                if own & line == line:
                    return True, player
            for line in self.lines:
                if other & line == line:
                    return True, 3 - player
        # Winning lines take precedence over the ply limit.
        if ply >= MAX_PLIES:
            return True, 0
        # With the project's fixed inventory and a single obstacle, a large
        # piece is always available (in reserve or visible) and there is always
        # a destination without a large piece. No legal-move check is needed.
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

        # Reached the search depth limit. Only the exact tactical test above
        # can return a winning score; ordinary evaluations remain heuristic.
        if depth == 0:
            value = self.evaluate(board, reserves, player)
            self.transposition_table[key] = (0, value, EXACT, None)
            return value, None

        # Save the search window before exploring children
        original_alpha = alpha
        original_beta = beta

        # Generate valid moves
        # For the root position only, moves is passed in from step so that we can reuse the same available
        # move list across iterative deepening calls. For any other position, we re-call get_valid_moves()
        if moves is None:
            moves = get_valid_moves(board, reserves, player, self.obstacle, self.allow_moves)
            if moves and ply + 1 < MAX_PLIES:
                # Only filter if the opponent has an actual winning move now.
                # At the final ply there is no opponent reply to defend against.
                if self.find_winning_move(board, reserves, 3 - player) is not None:
                    moves, losing_move, loss_distance = self.filter_defences(
                        board, reserves, player, moves
                    )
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
        if is_root and self.root_preferred_move is not None:
            # Search the previous iteration's best move before alternatives,
            # so any new partial best has been compared against it.
            cached_move = self.root_preferred_move
        moves = self.order_moves(board, player, moves, ply, cached_move)

        best_move = None

        # MAX: Our turn
        if player == our_player:
            best_value = -float("inf")

            for move in moves:
                self.check_time()
                do_move(board, reserves, player, move)
                try:
                    value, _ = self.minimax(
                        board, reserves, 3 - player, depth - 1, alpha, beta,
                        ply + 1, last_move=move
                    )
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

        # MIN: Opponent's turn.
        else:
            best_value = float("inf")

            for move in moves:
                self.check_time()
                do_move(board, reserves, player, move)
                try:
                    value, _ = self.minimax(
                        board, reserves, 3 - player, depth - 1, alpha, beta,
                        ply + 1, last_move=move
                    )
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