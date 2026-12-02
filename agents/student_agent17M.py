"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES
import constants
from constants import *
import time

# Terminal outcomes should outweigh all heuristic evaluations.
WIN_SCORE = 1_000_000
INF = 10 ** 9

# The opponent agent's evaluation (opponent_agent.py): values of a piece on top, a piece buried under its
# owner's own piece and a piece in reserve, by size; scores of a line by the number of squares still missing
TOP_VALUES = (15, 35, 60)
BURIED_VALUES = (2, 5, 10)
RESERVE_VALUES = (5, 15, 40)
OPEN_LINE_SCORES = {1: 5000, 2: 180, 3: 25}

# Plies searched past the depth limit while the side to move must stop an immediate win
QUIESCENCE_DEPTH = 6
# Near the leaves, a move that threatens to win is searched one ply deeper, at most this often per line
MAX_EXTENSIONS = 6

# The course's alpha-beta baseline (agents/alphabeta_agent.py): its line weights and its win score. Once the
# opponent has played one of the baseline's choices MODEL_HITS times (and never anything else), we assume it
# always will: for its replies to our move, and for its forced defences up to MODEL_PLIES plies ahead.
MODEL_HITS = 4
MODEL_PLIES = 5
BASELINE_WEIGHTS = {4: (0, 1, 5, 25, 0), 3: (0, 1, 10, 0)}
BASELINE_WIN = 1_000_000

TIME_MARGIN = 0.3
SOFT_TIME_RATIO = 0.45     # do not start a deeper search after this fraction of the time
TABLE_LIMIT = 400000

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


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent16"
        self.ply = None
        self.deadline = None
        self.transposition_table = {}
        self.lines = None
        self.cell_weight = {}
        # Remember two cutoff-causing moves per search ply, and their historical success.
        self.killer_moves = {}
        self.move_history = {}
        self.nodes = 0
        # The opponent model: the position after our last move, matches of the baseline's choices, a miss
        self.after_ours, self.model_hits, self.model_off, self.model_on, self.predictions = None, 0, False, False, {}
        # Every position of this game so far, with the player to move: returning to one scores as a draw,
        # so that we keep making progress instead of moving pieces back and forth
        self.game_seen = set()

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()

        if self.ply is None:
            self.ply = 0 if player == 1 else 1

        self.deadline = start + STEP_TIME_LIMIT - TIME_MARGIN
        self.board, self.reserves, self.obstacle = from_arrays(board, reserves)
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        self.nodes = 0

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

            # The lines through each cell, and the total cell weight of every set of cells
            self.cell_lines = {cell: [line for line in self.lines if line & cell] for cell in iter_bits(FULL_BOARD)}
            self.weight_sum = [0] * (FULL_BOARD + 1)
            for cells in range(1, FULL_BOARD + 1):
                cell = cells & -cells
                self.weight_sum[cells] = self.weight_sum[cells ^ cell] + self.cell_weight.get(cell, 0)

        self.game_seen.add((*self.board, player))

        # Does the opponent play like the alpha-beta baseline?
        self.update_model(player)
        model_on = not self.model_off and self.model_hits >= MODEL_HITS
        if model_on != self.model_on:
            self.transposition_table.clear()
        self.model_on = model_on

        # Generate all possible moves
        moves = get_valid_moves(self.board, self.reserves, player, self.obstacle, self.allow_moves)

        # Always have a legal fallback move.
        best_move = moves[0]
        self.root_best = None

        try:
            depth = 1

            # Keep increasing the search depth until we run out of time or until we reach the ply limit.
            while depth <= MAX_PLIES - self.ply:
                # Do not start a deeper search that would probably not finish in time
                if depth > 1 and time.perf_counter() - start > SOFT_TIME_RATIO * (STEP_TIME_LIMIT - TIME_MARGIN):
                    break

                # With the model on, the opponent's replies are few, so the search goes one ply deeper
                iteration_best_value, iteration_best_move = self.negamax(depth + self.model_on, -INF, INF, self.ply, player)
                if iteration_best_move is not None:
                    best_move = iteration_best_move

                # Stop once the result of the game is proven.
                if abs(iteration_best_value) >= WIN_SCORE - MAX_PLIES:
                    break

                depth += 1

        except SearchTimeout:
            # An unfinished iteration searched the previous best move first, so its best move so far is at least as good
            if self.root_best is not None:
                best_move = self.root_best

        # Remember the position after our move, to check the opponent's reply against the model
        self.after_ours = (list(self.board), [list(row) for row in self.reserves])
        do_move(*self.after_ours, player, best_move)
        self.game_seen.add((*self.after_ours[0], 3 - player))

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

    def order_moves(self, player, moves, ply, cached_move=None):
        visible = visible_masks(self.board)
        own = visible[0] | visible[1] | visible[2]
        other = visible[3] | visible[4] | visible[5]
        if player == 2:
            own, other = other, own

        # Killer moves are indexed by distance from the current root.
        killers = self.killer_moves.get(ply - self.ply, ())

        scored = []
        for move in moves:
            src, dst, size = move
            # The move has historically caused pruning for this player, places a piece into a square
            # that belongs to more potential winning lines, and places a larger piece
            score = self.move_history.get((player, move), 0) + 50 * self.weight_sum[dst] + 30 * size
            # The move covers an opponent piece
            if dst & other:
                score += 3000 + 1000 * size
            # The move is the cached best move for this position
            if move == cached_move:
                score += 1 << 40
            # The move previously caused pruning at this search ply
            elif move in killers:
                score += 1 << 30
            scored.append((score, move))
        scored.sort(reverse=True)
        return [move for _, move in scored]

    def winner(self, player, move):
        """The winner right after player played move, or 0. If the move reveals a line of the
        opponent, the opponent wins first; only the lines through the move's squares can change."""
        src, dst, _ = move
        visible = visible_masks(self.board)
        own = visible[0] | visible[1] | visible[2]
        other = visible[3] | visible[4] | visible[5]
        if player == 2:
            own, other = other, own
        if src & other:
            for line in self.cell_lines[src]:
                if other & line == line:
                    return 3 - player
        for line in self.cell_lines[dst]:
            if own & line == line:
                return player
        return 0

    def threats(self, player, visible):
        """Yield (line, move) for every move with which player completes line right now."""
        board, reserves = self.board, self.reserves
        offset = (player - 1) * 3
        own = visible[offset] | visible[offset + 1] | visible[offset + 2]
        for line in self.lines:
            gap = line & ~own
            # Skip lines that miss more than one square
            if gap & (gap - 1):
                continue
            gap_size = 2 if gap & (board[2] | board[5]) else 1 if gap & (board[1] | board[4]) else 0 if gap & (board[0] | board[3]) else -1
            for size in range(gap_size + 1, 3):
                # A reserve placement cannot expose an opponent's piece.
                if reserves[player][size]:
                    yield line, (0, gap, size)
                elif self.allow_moves:
                    for src in iter_bits(visible[offset + size]):
                        move = (src, gap, size)
                        do_move(board, reserves, player, move)
                        won = self.winner(player, move) == player
                        undo_move(board, reserves, player, move)
                        if won:
                            yield line, move

    def threatens(self, player, dst):
        """True if player, who just moved a piece to dst, can now win with one more move."""
        visible = visible_masks(self.board)
        offset = (player - 1) * 3
        own = visible[offset] | visible[offset + 1] | visible[offset + 2]
        for line in self.cell_lines[dst]:
            gap = line & ~own
            if gap and not gap & (gap - 1):
                return next(self.threats(player, visible), None) is not None
        return False

    def defence_mask(self, player, visible):
        """The squares where player must move to stop every immediate win of the opponent (0 if the
        opponent cannot win next move): its threatened lines, the pieces it would move into them,
        and the lines through those pieces (covering them there makes lifting them reveal ours)."""
        mask = 0
        for line, (src, dst, size) in self.threats(3 - player, visible):
            mask |= line | src
            for pin in self.cell_lines.get(src, ()):
                mask |= pin
        return mask

    def evaluate(self, player):
        """The opponent agent's evaluation: material and squares, lines and threats of each player."""
        visible = visible_masks(self.board)
        owners = (0, visible[0] | visible[1] | visible[2], visible[3] | visible[4] | visible[5])
        large = visible[2] | visible[5]
        score = self.side_score(player, visible, owners) - self.side_score(3 - player, visible, owners)
        # Two squares where the opponent could complete a line are hard to defend
        opponent, gaps = 3 - player, 0
        for line in self.lines:
            gap = line & ~owners[opponent]
            if gap and not gap & (gap - 1) and not gap & large & owners[player]:
                gaps |= gap
        if gaps.bit_count() >= 2:
            score -= 22000
        return max(-80000, min(80000, score))

    def side_score(self, side, visible, owners):
        board, offset = self.board, (side - 1) * 3
        own, other = owners[side], owners[3 - side]
        score, threats = 0, 0
        for size in range(3):
            pieces = visible[offset + size]
            # A piece on top: its size and the lines through its square; a piece under its owner's top piece; a reserve piece
            score += (pieces.bit_count() * TOP_VALUES[size] + (5 + size) * (self.weight_sum[pieces] // 2)
                      + (board[offset + size] & own & ~pieces).bit_count() * BURIED_VALUES[size]
                      + self.reserves[side][size] * RESERVE_VALUES[size])
        sizes = (visible[offset], visible[offset + 1], visible[offset + 2])
        for line in self.lines:
            mine = own & line
            if not mine:
                continue
            count, blockers = mine.bit_count(), other & line
            size_sum = (sizes[0] & line).bit_count() + 2 * (sizes[1] & line).bit_count() + 3 * (sizes[2] & line).bit_count()
            blocker_large = blockers & (visible[2] | visible[5])
            if not blockers:
                score += OPEN_LINE_SCORES.get(self.win_length - count, 0) + 5 * size_sum
                threats += count == self.win_length - 1
            elif blockers.bit_count() == 1 and not blocker_large and count == self.win_length - 1:
                # The opponent blocks with a small or medium piece that we can still cover
                score += 900 + 2 * size_sum
                threats += 1
            elif blockers.bit_count() == 1 and not blocker_large and count == self.win_length - 2:
                score += 60 + size_sum
            elif blockers.bit_count() == 1 and blocker_large or count > blockers.bit_count():
                score += 5 * count
        return score + (2800 if threats >= 2 else 0)

    def negamax(self, depth, alpha, beta, ply, player, extensions=0):
        """Returns (value of the position for player to move, best move)."""
        self.nodes += 1
        if not self.nodes & 1023:
            self.check_time()

        # The game is a draw after MAX_PLIES plies; a position seen before in this game also scores as a draw
        if ply >= MAX_PLIES or (ply > self.ply and (*self.board, player) in self.game_seen):
            return 0, None

        # Generate the key for the current game state
        key = (*self.board, ply)

        cached_move = None

        # Check whether we have already searched this position
        entry = self.transposition_table.get(key)

        # (With the model on, the root and its replies are searched again: the table holds values without it)
        if entry is not None and not (self.model_on and ply <= self.ply + 1):
            cached_depth, cached_value, cached_flag, cached_move = entry

            # Only reuse the value if the previous search was deep enough
            if cached_depth >= depth:
                if (cached_flag == EXACT) or (cached_flag == LOWER_BOUND and cached_value >= beta) or (cached_flag == UPPER_BOUND and cached_value <= alpha):
                    return cached_value, cached_move

        # A player who can complete a line right now wins
        visible = visible_masks(self.board)
        for _, move in self.threats(player, visible):
            return WIN_SCORE - ply, move

        # When the opponent can win next move, only moves into its threatened lines can stop it.
        # Past the depth limit the search goes on only in that case.
        defence = self.defence_mask(player, visible)
        if depth <= 0 and (not defence or depth <= -QUIESCENCE_DEPTH):
            value = self.evaluate(player) - (200 if defence else 0)
            self.transposition_table[key] = (depth, value, EXACT, None)
            return value, None

        board, reserves = self.board, self.reserves
        if self.model_on and (ply == self.ply + 1 or (defence and ply - self.ply <= MODEL_PLIES and (ply - self.ply) % 2)):
            # The opponent replies to our move, and defends, as the baseline would
            self.check_time()
            moves = list(self.predicted(player, ply, defence if ply > self.ply + 1 else 0))
        else:
            moves = get_valid_moves(board, reserves, player, self.obstacle, self.allow_moves)
            if defence:
                moves = [move for move in moves if move[1] & defence]
        if not moves:
            if defence:
                return ply + 1 - WIN_SCORE, None
            # With board movements enabled, a player with no legal moves loses.
            if self.allow_moves:
                return ply - WIN_SCORE, None
            # With placements only, the game is a draw if neither player can move; otherwise the player passes.
            if not get_valid_moves(board, reserves, 3 - player, self.obstacle, False):
                return 0, None
            return -self.negamax(depth, -beta, -alpha, ply + 1, 3 - player, extensions)[0], None

        # Order valid moves, prioritizing the best move found for this position on a previous search of it,
        # if a previous search for it exists
        moves = self.order_moves(player, moves, ply, cached_move)

        # Save the search window before exploring children
        original_alpha = alpha
        best_value, best_move = -INF, None
        for move in moves:
            do_move(board, reserves, player, move)
            try:
                winner = self.winner(player, move)
                if winner:
                    value = WIN_SCORE - ply if winner == player else ply - WIN_SCORE
                else:
                    # A move that threatens to win is searched one ply deeper near the leaves
                    extend = extensions < MAX_EXTENSIONS and 0 < depth <= 2 and self.threatens(player, move[1])
                    child_depth = depth if extend else depth - 1
                    # After the first move, first check with a null window that a move cannot beat the best
                    # one so far (principal-variation search), and search it fully only if it can
                    if best_move is not None:
                        value = -self.negamax(child_depth, -alpha - 1, -alpha, ply + 1, 3 - player, extensions + extend)[0]
                    if best_move is None or alpha < value < beta:
                        value = -self.negamax(child_depth, -beta, -alpha, ply + 1, 3 - player, extensions + extend)[0]
            finally:
                # Restore the original state even if the recursive search times out.
                undo_move(board, reserves, player, move)

            if value > best_value:
                best_value = value
                best_move = move
                if ply == self.ply:
                    self.root_best = move

            alpha = max(alpha, best_value)

            # Alpha-beta pruning.
            if alpha >= beta:
                self.record_cutoff(player, move, depth, ply)
                break

        # Determine whether the result is exact or a bound

        # The true minimax value of this position is at most best_value.
        if best_value <= original_alpha:
            flag = UPPER_BOUND

        # The true minimax value of this position is at least best_value.
        elif best_value >= beta:
            flag = LOWER_BOUND

        # The value of this position for this search depth is fully determined.
        else:
            flag = EXACT

        # Store the search result and best move.
        self.transposition_table[key] = (depth, best_value, flag, best_move)

        return best_value, best_move

    # ------------------------------------------------------------------ model of the alpha-beta baseline
    def baseline_eval(self, player):
        """The baseline's evaluation: the open lines of player minus those of the opponent."""
        visible = visible_masks(self.board)
        own = visible[0] | visible[1] | visible[2]
        other = visible[3] | visible[4] | visible[5]
        if player == 2:
            own, other = other, own
        weights, score = BASELINE_WEIGHTS[self.win_length], 0
        for line in self.lines:
            if not other & line:
                score += weights[(own & line).bit_count()]
            elif not own & line:
                score -= weights[(other & line).bit_count()]
        return score

    def baseline_value(self, player, move, ply, bound=None):
        """The baseline's value of player's move: searched 1 ply deep, or 2 plies deep (bound given)
        with the baseline's alpha-beta cutoff at bound."""
        board, reserves, opponent = self.board, self.reserves, 3 - player
        do_move(board, reserves, player, move)
        try:
            winner = self.winner(player, move)
            if winner or ply + 1 >= MAX_PLIES:
                return BASELINE_WIN if winner == player else (-BASELINE_WIN if winner else 0)
            if bound is None:
                return self.baseline_eval(player)
            replies = get_valid_moves(board, reserves, opponent, self.obstacle, self.allow_moves)
            if not replies:
                return BASELINE_WIN - 1 if self.allow_moves else self.baseline_eval(player)
            value = INF
            for reply in replies:
                do_move(board, reserves, opponent, reply)
                winner = self.winner(opponent, reply)
                if winner:
                    score = BASELINE_WIN - 1 if winner == player else 1 - BASELINE_WIN
                else:
                    score = 0 if ply + 2 >= MAX_PLIES else self.baseline_eval(player)
                undo_move(board, reserves, opponent, reply)
                value = min(value, score)
                if value < bound:
                    break
            return value
        finally:
            undo_move(board, reserves, player, move)

    def predicted(self, player, ply, defence=0):
        """The moves the baseline (player to move) may choose here. It shuffles its moves, keeps the
        first best one of a 1-ply search, then searches 2 plies starting with that move. With a
        defence mask (the baseline must stop our win), only the defences need the 2-ply search."""
        key = (*self.board, ply, defence)
        if key not in self.predictions:
            if len(self.predictions) > 50000:
                self.predictions.clear()
            scored = sorted(((self.baseline_value(player, move, ply), move) for move in
                             get_valid_moves(self.board, self.reserves, player, self.obstacle, self.allow_moves)), reverse=True)
            top = scored[0][0] if scored else -INF
            first = choices = [move for value, move in scored if value == top]
            if abs(top) < BASELINE_WIN - 1000:
                best_value, second = -INF, []
                for _, move in scored:
                    if defence and not move[1] & defence:
                        continue
                    value = self.baseline_value(player, move, ply, best_value)
                    if value > best_value:
                        best_value, second = value, [move]
                    elif value == best_value:
                        second.append(move)
                # The 1-ply choice is kept when it is one of the best 2-ply moves (or when every defence loses)
                if (not defence or best_value > 1 - BASELINE_WIN) and not set(first) <= set(second):
                    choices = second
            self.predictions[key] = tuple(choices)
        return self.predictions[key]

    def update_model(self, player):
        """Check the opponent's last move against the baseline's choices. One miss turns the model
        off for the rest of the game; only free choices (not forced, few of many moves) count as hits."""
        if self.model_off or self.after_ours is None:
            return
        current, opponent = (self.board, self.reserves), 3 - player
        self.board, self.reserves = self.after_ours
        choices, played = self.predicted(opponent, self.ply - 1), False
        for move in choices:
            do_move(self.board, self.reserves, opponent, move)
            played |= self.board == current[0]
            undo_move(self.board, self.reserves, opponent, move)
        visible = visible_masks(self.board)
        forced = next(self.threats(opponent, visible), None) is not None or self.defence_mask(opponent, visible)
        free = not forced and len(choices) * 6 <= len(get_valid_moves(self.board, self.reserves, opponent, self.obstacle, self.allow_moves))
        self.board, self.reserves = current
        if not played:
            self.model_off = True
        elif free:
            self.model_hits += 1