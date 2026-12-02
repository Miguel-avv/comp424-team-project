from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES
import constants
from constants import *
import random
import time
from operator import itemgetter

WIN_SCORE = 100000
BOARD_SIZE_SCORES = [20, 40, 60]
RESERVE_SIZE_SCORES = [15, 35, 60]
LINE_WEIGHTS = [0, 25, 200, 5000, 0]
PIN_WEIGHTS = {1: 80, 2: 15}
THREAT_SCORE = 100
DOUBLE_THREAT_SCORE = 3000
TIME_MARGIN = 0.25
TABLE_LIMIT = 200000
EVAL_CACHE_LIMIT = 300000

# All evaluation numbers in ONE list, so the tuning script can change them without touching the code.
#   0-2   reserve value per size      3-5   top-piece value per size      6-8  open line holding 1, 2, 3 pieces
#   9-10  pin penalty (line missing 1, 2 squares)    11 threat bonus    12 double-threat bonus
#   13    value per line through a square (small/medium piece)           14 same for a large piece
#   15    divisor applied per enemy blocker in a line (a line is worth 1/divisor per blocker)
DEFAULT_WEIGHTS = [10, 10, 20, 20, 40, 60, 25, 200, 5000, 0, 0, 3000, 5, 10, 5]
EXACT = "exact"
LOWER_BOUND = "lower"
UPPER_BOUND = "upper"

class SearchTimeout(Exception):
    pass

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


_BITS = {}


def bits_of(mask):
    """The single-bit masks of `mask` as a tuple, cached (a 16-bit mask has only 65536 values)."""
    r = _BITS.get(mask)
    if r is None:
        r = _BITS[mask] = tuple(iter_bits(mask))
    return r


# Zobrist keys (built in __init__): a position's hash is the XOR of one random number per piece on the
# board and per reserve count, so a move only has to XOR in what changed (instead of building a
# 20-number key for the transposition table).


def visible_masks(board):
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


def get_valid_moves(board, reserves, player, obstacle, allow_moves, destinations=None, visible=None):
    # Moves store single-bit source and destination masks; zero source means reserve.
    # `destinations` / `visible` can be passed in when the caller already computed them.
    if destinations is None:
        destinations = destination_masks(board, obstacle)
    targets = tuple(bits_of(mask) for mask in destinations)
    moves = [(0, dst, size) for size in range(3) if reserves[player][size] > 0
             for dst in targets[size]]
    if allow_moves:
        offset = (player - 1) * 3
        if visible is None:
            visible = visible_masks(board)
        small, medium, large = visible[offset:offset + 3]
        # Preserve the original helper's row-major source ordering.
        for src in bits_of(small | medium | large):
            size = 2 if src & large else 1 if src & medium else 0
            moves.extend((src, dst, size) for dst in targets[size])
    return moves


def to_move(move):
    src, dst, size = move
    return Move(divmod(src.bit_length() - 1, BOARD_SIZE) if src else None,
                divmod(dst.bit_length() - 1, BOARD_SIZE), size)


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent15"
        self.ply = None
        self.our_player = None
        self.deadline = None
        self.transposition_table = {}
        self.lines = None
        self.cell_weight = {}
        self.killer_moves = {}
        self.move_history = {}
        rng = random.Random(15)
        self.ZP = [[rng.getrandbits(62) for _ in range(BOARD_SIZE * BOARD_SIZE)] for _ in range(6)]
        self.ZR = [[[rng.getrandbits(62) for _ in range(12)] for _ in range(3)] for _ in range(3)]
        self.W = list(DEFAULT_WEIGHTS)     # evaluation weights (the tuner replaces this list)
        self.fixed_depth = None            # the tuner sets this to search to a fixed depth instead of a time limit
        self.store_leaves = False          # True reproduces the original's leaf table entries (used by tests)
        self.h = 0
        self.nodes = 0
        self.last_depth = 0
        self.cw_cache, self.ev_cache = {}, {}

    # Making and undoing moves also updates the Zobrist hash `self.h` incrementally.
    def do_move(self, board, reserves, player, move):
        src, dst, size = move
        index = (player - 1) * 3 + size
        h = self.h ^ self.ZP[index][dst.bit_length() - 1]
        if src:
            h ^= self.ZP[index][src.bit_length() - 1]
        else:
            c = reserves[player][size]
            h ^= self.ZR[player][size][c] ^ self.ZR[player][size][c - 1]
            reserves[player][size] = c - 1
        self.h = h
        board[index] = (board[index] & ~src) | dst

    def undo_move(self, board, reserves, player, move):
        src, dst, size = move
        index = (player - 1) * 3 + size
        h = self.h ^ self.ZP[index][dst.bit_length() - 1]
        board[index] = (board[index] & ~dst) | src
        if src:
            h ^= self.ZP[index][src.bit_length() - 1]
        else:
            c = reserves[player][size]
            h ^= self.ZR[player][size][c] ^ self.ZR[player][size][c + 1]
            reserves[player][size] = c + 1
        self.h = h

    def hash_state(self, board, reserves):
        """Zobrist hash of a position, computed once per turn; do_move/undo_move keep it current."""
        h = 0
        for index in range(6):
            for bit in bits_of(board[index]):
                h ^= self.ZP[index][bit.bit_length() - 1]
        for p in (1, 2):
            for s in range(3):
                h ^= self.ZR[p][s][reserves[p][s]]
        return h

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        if self.ply is None:
            self.ply = 0 if player == 1 else 1
        self.deadline = start + STEP_TIME_LIMIT - TIME_MARGIN
        if self.fixed_depth:
            self.deadline = start + 10 ** 6
        board, reserves, self.obstacle = from_arrays(board, reserves)
        self.h = self.hash_state(board, reserves)
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        if self.our_player != player:
            self.ev_cache.clear()                # cached scores are from our_player's point of view
        self.our_player = player
        self.killer_moves.clear()
        self.move_history = {key: score // 2 for key, score in self.move_history.items() if score > 1}
        if len(self.transposition_table) > TABLE_LIMIT:
            self.transposition_table.clear()
        if self.lines is None:
            self.lines = [sum(1 << (r * BOARD_SIZE + c) for r, c in line)
                          for line in LINES[self.win_length]]
            self.lines = [line for line in self.lines if not line & self.obstacle]
            for line in self.lines:
                for cell in iter_bits(line):
                    self.cell_weight[cell] = self.cell_weight.get(cell, 0) + 2
            self.cw_cache, self.ev_cache = {}, {}
        moves = get_valid_moves(board, reserves, player, self.obstacle, self.allow_moves)
        if not moves:
            return None
        best_move = moves[0]
        self.nodes = 0
        try:
            depth = 1
            self.last_depth = 0
            top = MAX_PLIES - self.ply
            if self.fixed_depth:
                top = min(top, self.fixed_depth)
            while depth <= top:
                alpha = -float("inf")
                beta = float("inf")
                iteration_best_value, iteration_best_move = self.minimax(board, reserves, player, depth, alpha, beta, self.ply, moves)
                if iteration_best_move is not None:
                    best_move = iteration_best_move
                self.last_depth = depth
                if iteration_best_value >= WIN_SCORE - MAX_PLIES:
                    break
                depth += 1
        except SearchTimeout:
            pass
        self.ply += 2
        return to_move(best_move)

    def record_cutoff(self, player, move, depth, ply):
        search_ply = ply - self.ply
        killers = self.killer_moves.get(search_ply, ())
        recent_moves = [move]
        for previous_move in killers:
            if previous_move != move:
                recent_moves.append(previous_move)
                break
        self.killer_moves[search_ply] = recent_moves
        key = (player, move)
        self.move_history[key] = min(self.move_history.get(key, 0) + depth * depth, 99_999_999)

    def order_moves(self, board, player, moves, ply, cached_move=None, visible=None):
        if visible is None:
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

        killers = self.killer_moves.get(ply - self.ply, ())
        history = self.move_history
        cell_weight = self.cell_weight

        # The same criteria as before in the same priority, packed into ONE integer per move so
        # sorting compares plain ints instead of building and comparing 8-element tuples:
        #   cached move > winning square > blocking square > killer > history > covers enemy
        #   > squares on more lines > bigger piece. (history < 10**8, cell weight < 100, size < 3)
        # Written as one list comprehension so there is no function call per move.
        hist_get = history.get
        cw_get = cell_weight.get
        keyed = [
            (((((((((mv == cached_move) * 2 + ((mv[1] & winning_squares) != 0)) * 2
                   + ((mv[1] & blocking_squares) != 0)) * 2 + (mv in killers)) * 100_000_000
                 + hist_get((player, mv), 0)) * 2 + ((mv[1] & other) != 0)) * 100
               + cw_get(mv[1], 0)) * 3 + mv[2]), mv)
            for mv in moves]
        keyed.sort(key=itemgetter(0), reverse=True)   # stable, like sorted(..., reverse=True)
        return [mv for _, mv in keyed]

    def cw(self, mask):
        """Sum of the per-square line counts over a mask of squares (cached)."""
        r = self.cw_cache.get(mask)
        if r is None:
            r = self.cw_cache[mask] = sum(self.cell_weight.get(b, 0) for b in bits_of(mask)) // 2
        return r

    def evaluate(self, board, reserves, player, visible=None):
        # The score depends only on the position, who is to move and which player we are, so repeated
        # leaves (reached by different move orders) are looked up instead of recomputed.
        ckey = (self.h, player)
        hit = self.ev_cache.get(ckey)
        if hit is not None:
            return hit
        value = self._evaluate(board, reserves, player, visible)
        if len(self.ev_cache) > EVAL_CACHE_LIMIT:
            self.ev_cache.clear()
        self.ev_cache[ckey] = value
        return value

    def _evaluate(self, board, reserves, player, visible=None):
        if visible is None:
            visible = visible_masks(board)
        W = self.W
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
        allow_moves = self.allow_moves
        cw_small, cw_large = W[13], W[14]

        for side in (1, 2):
            offset = (side - 1) * 3
            reserve = reserves[side]
            for size in range(3):
                count = reserve[size]
                scores[side] += count * W[size]
                if count > 0:
                    largest_reserve[side] = size
            largest_available[side] = largest_reserve[side]

            # Score each visible piece once: base value by size from a bit count, plus the per-square
            # bonus from a cached sum (instead of looping over every piece).
            for size in range(3):
                pieces = visible[offset + size]
                if pieces:
                    scores[side] += pieces.bit_count() * W[3 + size]
                    scores[side] += (cw_large if size == LARGE else cw_small) * self.cw(pieces)
                    if allow_moves and size > largest_available[side]:
                        largest_available[side] = size

            medium = visible[offset + 1]
            large = visible[offset + 2]
            no_medium = ~(board[1] | board[4])
            for underneath in (1, 2):
                base = (underneath - 1) * 3
                revealed[side][underneath] = (medium & board[base]) | (
                    large & (board[base + 1] | (no_medium & board[base])))

        line_w = (0, W[6], W[7], W[8], 0)
        divisor = W[15]
        win_length = self.win_length
        for side in (1, 2):
            other = 3 - side
            offset = (side - 1) * 3
            mine, theirs = owners[side], owners[other]
            # Enemy blockers only matter if one of them is at least as big as our largest piece:
            # one mask, computed once per side instead of once per line.
            la = largest_available[side]
            big_blockers = 0
            for size in range(max(0, la), 3):
                big_blockers |= sizes[size]
            for line in self.lines:
                gaps = line & ~mine
                n = gaps.bit_count()
                if n == win_length:
                    continue                      # none of our pieces in this line: it scores 0 for us
                blockers = gaps & theirs
                if not blockers:
                    scores[side] += line_w[win_length - n]
                else:
                    if not (blockers & big_blockers):
                        scores[side] += line_w[win_length - n] // (divisor ** blockers.bit_count())

                # Penalize opposing pieces that reveal friendly pieces in dangerous lines.
                if n == 1:
                    scores[other] -= W[9] * (gaps & revealed[other][side]).bit_count()
                elif n == 2:
                    scores[other] -= W[10] * (gaps & revealed[other][side]).bit_count()
                else:
                    continue
                if n != 1:
                    continue
                gap_size = 2 if gaps & sizes[2] else 1 if gaps & sizes[1] else 0 if gaps & sizes[0] else -1
                if largest_reserve[side] > gap_size:
                    if side == player:
                        return WIN_SCORE - 1 if side == self.our_player else -(WIN_SCORE - 1)
                    threats[side] |= gaps
                elif allow_moves:
                    sources = (~line | revealed[side][side]) & ~revealed[side][other]
                    if any(visible[offset + size] & sources for size in range(gap_size + 1, 3)):
                        threats[side] |= gaps

            count = threats[side].bit_count()
            scores[side] += W[11] * count
            if count >= 2:
                scores[side] += W[12]

        return scores[self.our_player] - scores[3 - self.our_player]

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

    def check_endgame(self, board, reserves, player, ply, visible=None, destinations=None):
        if visible is None:
            visible = visible_masks(board)
        own = visible[0] | visible[1] | visible[2]
        other = visible[3] | visible[4] | visible[5]
        if player == 2:
            own, other = other, own
        # The opponent of the last mover wins first if both players have a line.
        # A line needs win_length pieces, so skip the loops while a side has fewer visible pieces.
        if own.bit_count() >= self.win_length:
            for line in self.lines:
                if own & line == line:
                    return True, player
        if other.bit_count() >= self.win_length:
            for line in self.lines:
                if other & line == line:
                    return True, 3 - player
        # Winning lines take precedence over the ply limit.
        if ply >= MAX_PLIES:
            return True, 0
        if destinations is None:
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
        # Check the clock every 256 nodes instead of at every node and every move.
        self.nodes += 1
        if (self.nodes & 255) == 0:
            self.check_time()
        our_player = self.our_player
        opponent = 3 - our_player
        key = (self.h, player, ply)          # Zobrist hash instead of a 20-number tuple
        cached_move = None
        entry = self.transposition_table.get(key)
        if entry is not None:
            cached_depth, cached_value, cached_flag, cached_move = entry
            if cached_depth >= depth:
                if (cached_flag == EXACT) or (cached_flag == LOWER_BOUND and cached_value >= beta) or (cached_flag == UPPER_BOUND and cached_value <= alpha):
                    return cached_value, cached_move
        # Masks used by several of the steps below, computed once per node.
        visible = visible_masks(board)
        destinations = destination_masks(board, self.obstacle)
        is_over, winner = self.check_endgame(board, reserves, player, ply, visible, destinations)
        if is_over:
            if winner == our_player:
                return WIN_SCORE - ply, None
            elif winner == opponent:
                return -(WIN_SCORE - ply), None
            else:
                return 0, None
        if depth == 0:
            value = self.evaluate(board, reserves, player, visible)
            if value == WIN_SCORE - 1:
                value = WIN_SCORE - (ply + 1)
            elif value == -(WIN_SCORE - 1):
                value = -(WIN_SCORE - (ply + 1))
            self.transposition_table[key] = (0, value, EXACT, None)
            return value, None
        original_alpha = alpha
        original_beta = beta
        if moves is None:
            moves = get_valid_moves(board, reserves, player, self.obstacle, self.allow_moves, destinations, visible)
        if not moves:
            return self.minimax(board, reserves, 3 - player, depth - 1, alpha, beta, ply + 1)[0], None
        moves = self.order_moves(board, player, moves, ply, cached_move, visible)
        best_move = None
        if player == our_player:
            best_value = -float("inf")
            for move in moves:
                self.do_move(board, reserves, player, move)
                try:
                    value, _ = self.minimax(board, reserves, 3 - player, depth - 1, alpha, beta, ply + 1)
                finally:
                    self.undo_move(board, reserves, player, move)
                if value > best_value:
                    best_value = value
                    best_move = move
                alpha = max(alpha, best_value)
                if alpha >= beta:
                    self.record_cutoff(player, move, depth, ply)
                    break
        else:
            best_value = float("inf")
            for move in moves:
                self.do_move(board, reserves, player, move)
                try:
                    value, _ = self.minimax(board, reserves, 3 - player, depth - 1, alpha, beta, ply + 1)
                finally:
                    self.undo_move(board, reserves, player, move)
                if value < best_value:
                    best_value = value
                    best_move = move
                beta = min(beta, best_value)
                if alpha >= beta:
                    self.record_cutoff(player, move, depth, ply)
                    break
        if best_value <= original_alpha:
            flag = UPPER_BOUND
        elif best_value >= original_beta:
            flag = LOWER_BOUND
        else:
            flag = EXACT
        self.transposition_table[key] = (depth, best_value, flag, best_move)
        return best_value, best_move