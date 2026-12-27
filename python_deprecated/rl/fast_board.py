"""Ultra-fast, 100% rule-exact flat-array representation of Alphalcazar for RL rollouts and neural search.

Encodes the 5x5 board as a 25-element Python list (None/0 for empty, int bit-packed for pieces)
so that cloning + simulating all ~50 legal afterstates is ~10-15x faster than cloning Game objects.
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from game.constants import DIRECTION_MOVEMENT_OFFSETS, PLAY_AREA_SIZE, PLAYER_1_ID, PLAYER_2_ID
from game.enums import Direction, GameResult
from game.game import Game

# Cell index = x * 5 + y (0..24). Corners are 0, 4, 20, 24 (invalid).
CORNERS = frozenset((0, 4, 20, 24))
IS_PERIM = tuple(
    (x in (0, 4) or y in (0, 4)) and (x * 5 + y) not in CORNERS
    for x in range(5) for y in range(5)
)
PERIM_CELLS: Tuple[int, ...] = tuple(i for i in range(25) if IS_PERIM[i])
INNER_CELLS: Tuple[int, ...] = tuple(x * 5 + y for x in (1, 2, 3) for y in (1, 2, 3))
VALID_CELLS: Tuple[int, ...] = tuple(i for i in range(25) if i not in CORNERS)
VALID_CELL_TO_IDX = {c: idx for idx, c in enumerate(VALID_CELLS)}

# Direction indices: 0=north(0,+1), 1=south(0,-1), 2=east(+1,0), 3=west(-1,0)
DIR_DX = (0, 0, 1, -1)
DIR_DY = (1, -1, 0, 0)
DIR_DELTA = (1, -1, 5, -5)
ENUM_TO_DIR = {
    Direction.north: 0,
    Direction.south: 1,
    Direction.east: 2,
    Direction.west: 3,
}
DIR_TO_ENUM = (Direction.north, Direction.south, Direction.east, Direction.west)

# Legal placement direction per perimeter cell
PERIM_DIR = {}
for _c in PERIM_CELLS:
    _x, _y = divmod(_c, 5)
    if _x == 0:
        PERIM_DIR[_c] = 2  # east
    elif _x == 4:
        PERIM_DIR[_c] = 3  # west
    elif _y == 0:
        PERIM_DIR[_c] = 0  # north
    else:
        PERIM_DIR[_c] = 1  # south

# Next cell lookup: NEXT_CELL[cell * 4 + dir_idx] -> next_cell or -1 if off-board/corner
NEXT_CELL = [-1] * (25 * 4)
for _c in VALID_CELLS:
    _x, _y = divmod(_c, 5)
    for _d in range(4):
        _nx, _ny = _x + DIR_DX[_d], _y + DIR_DY[_d]
        if 0 <= _nx < 5 and 0 <= _ny < 5:
            _nc = _nx * 5 + _ny
            if _nc not in CORNERS:
                NEXT_CELL[_c * 4 + _d] = _nc
NEXT_CELL = tuple(NEXT_CELL)

# 8 winning lines in flat cell coordinates
WIN_LINES_FLAT: Tuple[Tuple[int, int, int], ...] = (
    (6, 7, 8), (11, 12, 13), (16, 17, 18),  # x=1,2,3
    (6, 11, 16), (7, 12, 17), (8, 13, 18),  # y=1,2,3
    (6, 12, 18), (8, 12, 16),               # diagonals
)

# Piece bit packing: owner_bit (0=P1, 1=P2) << 5 | ptype (1..5) << 2 | dir_idx (0..3)
# Empty cell is 0.
def pack_piece(owner_id: int, ptype: int, dir_idx: int) -> int:
    return ((0 if owner_id == PLAYER_1_ID else 1) << 5) | (ptype << 2) | dir_idx


# Feature vector layout (D4-equivariant!):
# - 21 valid cells * 14 channels (5 my piece, 5 opp piece, 4 dir) = 294
# - 8 win lines * 4 features (my_cnt/3, opp_cnt/3, my_threat, opp_threat) = 32
# - 13 globals (5 my hand, 5 opp hand, i_have_crown, opp_to_place, turn/55) = 13
# Total = 339
N_CELLS = 21
N_CH = 14
N_LINES = 8
N_LINE_CH = 4
N_GLOBAL = 13
FEAT_DIM = N_CELLS * N_CH + N_LINES * N_LINE_CH + N_GLOBAL  # 339
MAX_TURNS = 55


def _build_symmetries() -> List[np.ndarray]:
    """8 exact dihedral (D4) feature index permutations (rotations + reflections)."""
    mats = []
    for rot in range(4):
        for flip in (False, True):
            m = np.eye(2, dtype=int)
            r = np.array([[0, -1], [1, 0]], dtype=int)
            for _ in range(rot):
                m = r @ m
            if flip:
                m = np.array([[-1, 0], [0, 1]], dtype=int) @ m
            mats.append(m)

    line_sets = [frozenset(line) for line in WIN_LINES_FLAT]
    perms = []
    for m in mats:
        perm = np.arange(FEAT_DIM, dtype=np.int64)
        # Direction mapping
        dir_map = {}
        for d in range(4):
            nx, ny = m @ np.array([DIR_DX[d], DIR_DY[d]])
            for d2 in range(4):
                if DIR_DX[d2] == nx and DIR_DY[d2] == ny:
                    dir_map[d] = d2
                    break
        # Cell mapping
        cell_map = {}
        for c in VALID_CELLS:
            x, y = divmod(c, 5)
            nx, ny = (m @ np.array([x - 2, y - 2])) + 2
            nc = int(nx) * 5 + int(ny)
            cell_map[c] = nc
            i = VALID_CELL_TO_IDX[c]
            j = VALID_CELL_TO_IDX[nc]
            for k in range(10):
                perm[j * N_CH + k] = i * N_CH + k
            for k in range(4):
                perm[j * N_CH + 10 + dir_map[k]] = i * N_CH + 10 + k
        # Line mapping
        line_base = N_CELLS * N_CH
        for li, line in enumerate(WIN_LINES_FLAT):
            mapped = frozenset(cell_map[c] for c in line)
            lj = line_sets.index(mapped)
            for k in range(N_LINE_CH):
                perm[line_base + lj * N_LINE_CH + k] = line_base + li * N_LINE_CH + k
        perms.append(perm)
    return perms


SYMMETRIES: List[np.ndarray] = _build_symmetries()


class FastBoard:
    __slots__ = ("cells", "starting_pid", "first_move_executed", "turns")

    def __init__(
        self,
        cells: Optional[List[int]] = None,
        starting_pid: int = PLAYER_1_ID,
        first_move_executed: bool = False,
        turns: int = 0,
    ):
        self.cells: List[int] = cells if cells is not None else [0] * 25
        self.starting_pid: int = starting_pid
        self.first_move_executed: bool = first_move_executed
        self.turns: int = turns

    def copy(self) -> "FastBoard":
        return FastBoard(self.cells.copy(), self.starting_pid, self.first_move_executed, self.turns)

    @classmethod
    def from_game(cls, game: Game) -> "FastBoard":
        cells = [0] * 25
        for tile in game.board.tiles:
            p = tile.piece
            if p is not None:
                d = ENUM_TO_DIR[p.direction] if p.direction is not None else 0
                cells[tile.x * 5 + tile.y] = pack_piece(p.owner_id, int(p.type), d)
        return cls(cells, game.starting_player.id, game.first_move_executed, game.turns)

    def available_pieces(self, pid: int) -> List[int]:
        owner_bit = 0 if pid == PLAYER_1_ID else 1
        on_board = 0
        cells = self.cells
        for c in VALID_CELLS:
            v = cells[c]
            if v and ((v >> 5) == owner_bit):
                on_board |= 1 << ((v >> 2) & 7)
        return [pt for pt in (1, 2, 3, 4, 5) if not (on_board & (1 << pt))]

    def legal_moves(self, pid: int) -> List[Tuple[int, int]]:
        """Return list of (cell_idx, piece_type) legal placements."""
        avail = self.available_pieces(pid)
        if not avail:
            return []
        cells = self.cells
        moves = []
        for c in PERIM_CELLS:
            if cells[c] == 0:
                for pt in avail:
                    moves.append((c, pt))
        return moves

    def place(self, cell: int, pid: int, ptype: int):
        self.cells[cell] = pack_piece(pid, ptype, PERIM_DIR[cell])

    def execute_movements(self):
        cells = self.cells
        start_bit = 0 if self.starting_pid == PLAYER_1_ID else 1
        # Collect pieces with sort key: (ptype * 2 + (0 if owner == start else 1))
        # Store (key, piece_val, cell) - note piece may move or be removed before its turn!
        # Since each (owner, ptype) is unique on the board, we can track location by piece_id (owner_bit*5 + ptype - 1).
        loc = [-1] * 10
        order = []
        for c in VALID_CELLS:
            v = cells[c]
            if v:
                ob = v >> 5
                pt = (v >> 2) & 7
                pid_idx = ob * 5 + (pt - 1)
                loc[pid_idx] = c
                key = (pt << 1) | (0 if ob == start_bit else 1)
                order.append((key, pid_idx))
        order.sort()

        for _, pid_idx in order:
            c = loc[pid_idx]
            if c < 0:
                continue
            v = cells[c]
            if v == 0:
                continue
            pt = (v >> 2) & 7
            d = v & 3
            tc = NEXT_CELL[(c << 2) | d]
            tv = cells[tc]
            if tv == 0:
                cells[c] = 0
                if IS_PERIM[tc]:
                    loc[pid_idx] = -1
                else:
                    cells[tc] = v
                    loc[pid_idx] = tc
            elif pt == 4:
                # Bulldozer chain push
                chain = []
                sc = c
                ntc = tc
                while cells[sc] != 0:
                    chain.append((sc, ntc))
                    sc = ntc
                    if sc < 0:
                        break
                    ntc = NEXT_CELL[(sc << 2) | d]
                    if ntc < 0 and cells[sc] != 0:
                        chain.append((sc, -1))
                        break
                for src, dst in reversed(chain):
                    sv = cells[src]
                    if sv == 0:
                        continue
                    s_idx = (sv >> 5) * 5 + (((sv >> 2) & 7) - 1)
                    cells[src] = 0
                    if dst < 0 or IS_PERIM[dst]:
                        loc[s_idx] = -1
                    else:
                        cells[dst] = sv
                        loc[s_idx] = dst
            elif ((tv >> 2) & 7) == 1 and pt != 1:
                # Push piece 1 if space behind it is empty or off-board
                ptc = NEXT_CELL[(tc << 2) | d]
                if ptc < 0 or cells[ptc] == 0:
                    t_idx = (tv >> 5) * 5 + (((tv >> 2) & 7) - 1)
                    cells[tc] = 0
                    if ptc < 0 or IS_PERIM[ptc]:
                        loc[t_idx] = -1
                    else:
                        cells[ptc] = tv
                        loc[t_idx] = ptc
                    cells[c] = 0
                    if IS_PERIM[tc]:
                        loc[pid_idx] = -1
                    else:
                        cells[tc] = v
                        loc[pid_idx] = tc
                else:
                    if IS_PERIM[c]:
                        cells[c] = 0
                        loc[pid_idx] = -1
            else:
                if IS_PERIM[c]:
                    cells[c] = 0
                    loc[pid_idx] = -1

    def check_winner(self) -> Optional[int]:
        """Returns PLAYER_1_ID, PLAYER_2_ID, or None."""
        cells = self.cells
        p1_win = False
        p2_win = False
        for a, b, c in WIN_LINES_FLAT:
            va, vb, vc = cells[a], cells[b], cells[c]
            if va and vb and vc:
                oa = va >> 5
                if oa == (vb >> 5) == (vc >> 5):
                    if oa == 0:
                        p1_win = True
                    else:
                        p2_win = True
        if p1_win and not p2_win:
            return PLAYER_1_ID
        if p2_win and not p1_win:
            return PLAYER_2_ID
        return None

    def step_move(self, cell: int, pid: int, ptype: int) -> Optional[int]:
        """Apply one placement move. If 2nd move of turn, also resolve movements & advance turn.
        Returns winner_pid (1 or 2), 0 for max-turn draw, or None if game continues.
        """
        self.place(cell, pid, ptype)
        return self.step_pass()

    def step_pass(self) -> Optional[int]:
        """Advance half-turn without placing a piece (e.g. when player has all 5 pieces on board)."""
        if not self.first_move_executed:
            self.first_move_executed = True
            return None
        self.execute_movements()
        self.turns += 1
        self.starting_pid = PLAYER_2_ID if self.starting_pid == PLAYER_1_ID else PLAYER_1_ID
        self.first_move_executed = False
        w = self.check_winner()
        if w is not None:
            return w
        if self.turns >= MAX_TURNS:
            return 0
        return None

    def encode(self, me: int, opponent_to_place: bool) -> np.ndarray:
        f = np.zeros(FEAT_DIM, dtype=np.float32)
        cells = self.cells
        my_bit = 0 if me == PLAYER_1_ID else 1
        my_on = 0
        opp_on = 0

        for idx, c in enumerate(VALID_CELLS):
            v = cells[c]
            if v:
                base = idx * N_CH
                ob = v >> 5
                pt = (v >> 2) & 7
                d = v & 3
                if ob == my_bit:
                    f[base + (pt - 1)] = 1.0
                    my_on |= 1 << pt
                else:
                    f[base + 5 + (pt - 1)] = 1.0
                    opp_on |= 1 << pt
                f[base + 10 + d] = 1.0

        # Tactical 3-in-a-row line features (D4-equivariant!)
        lbase = N_CELLS * N_CH
        for li, (a, b, c) in enumerate(WIN_LINES_FLAT):
            mc = 0
            oc = 0
            for cell in (a, b, c):
                v = cells[cell]
                if v:
                    if (v >> 5) == my_bit:
                        mc += 1
                    else:
                        oc += 1
            off = lbase + li * N_LINE_CH
            f[off] = mc * (1.0 / 3.0)
            f[off + 1] = oc * (1.0 / 3.0)
            if mc == 2 and oc == 0:
                f[off + 2] = 1.0
            elif oc == 2 and mc == 0:
                f[off + 3] = 1.0

        # Globals
        g = lbase + N_LINES * N_LINE_CH
        for pt in (1, 2, 3, 4, 5):
            if not (my_on & (1 << pt)):
                f[g + (pt - 1)] = 1.0
            if not (opp_on & (1 << pt)):
                f[g + 5 + (pt - 1)] = 1.0
        f[g + 10] = 1.0 if self.starting_pid == me else 0.0
        f[g + 11] = 1.0 if opponent_to_place else 0.0
        f[g + 12] = min(self.turns / float(MAX_TURNS), 1.0)
        return f

    def afterstates(self, me: int) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
        """Compute all legal afterstates for `me`.
        Returns (moves, feats[N, FEAT_DIM], term[N]) where term is +1/-1/0 or NaN.
        """
        moves = self.legal_moves(me)
        n = len(moves)
        feats = np.zeros((n, FEAT_DIM), dtype=np.float32)
        term = np.full(n, np.nan, dtype=np.float32)
        second = self.first_move_executed
        base_cells = self.cells
        spid = self.starting_pid
        turns = self.turns

        for i, (cell, pt) in enumerate(moves):
            fb = FastBoard(base_cells.copy(), spid, second, turns)
            res = fb.step_move(cell, me, pt)
            if res is not None:
                if res == 0:
                    term[i] = 0.0
                else:
                    term[i] = 1.0 if res == me else -1.0
            feats[i] = fb.encode(me, opponent_to_place=(not second))
        return moves, feats, term
