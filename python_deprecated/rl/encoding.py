from typing import List, Tuple, Optional
import numpy as np

from game.constants import BOARD_SIZE, PLAY_AREA_SIZE, PERIMETER_COORDINATES, PLAYER_1_ID, PLAYER_2_ID
from game.enums import Direction, PieceType
from game.game import Game
from game.placement_move import PlacementMove
from game.player import Player

# Canonical ordering of the 12 perimeter tiles
PERIMETER_TILES: List[Tuple[int, int]] = [
    (x, y)
    for x in range(PLAY_AREA_SIZE)
    for y in range(PLAY_AREA_SIZE)
    if (x in PERIMETER_COORDINATES or y in PERIMETER_COORDINATES)
    and not (x in PERIMETER_COORDINATES and y in PERIMETER_COORDINATES)
]

PERIMETER_INDEX = {coord: idx for idx, coord in enumerate(PERIMETER_TILES)}

INNER_TILES: List[Tuple[int, int]] = [
    (x, y)
    for x in range(1, BOARD_SIZE + 1)
    for y in range(1, BOARD_SIZE + 1)
]

NUM_PERIMETER = len(PERIMETER_TILES)  # 12
NUM_PIECES = len(PieceType)           # 5
ACTION_DIM = NUM_PERIMETER * NUM_PIECES  # 60

# State dimensions:
# - 9 inner tiles * 15 features (5 my piece, 5 opp piece, 4 direction, 1 belongs_to_crown) = 135
# - 12 perimeter tiles * 10 features (5 my piece, 5 opp piece) = 120
# - 8 lines * 4 features (my_cnt/3, opp_cnt/3, my_threat, opp_threat) = 32
# - 13 global features (5 my hand, 5 opp hand, am_i_crown, is_second_mover, turn/60) = 13
STATE_DIM = 135 + 120 + 32 + 13  # 300

WIN_LINES: List[List[Tuple[int, int]]] = [
    [(1, 1), (1, 2), (1, 3)],
    [(2, 1), (2, 2), (2, 3)],
    [(3, 1), (3, 2), (3, 3)],
    [(1, 1), (2, 1), (3, 1)],
    [(1, 2), (2, 2), (3, 2)],
    [(1, 3), (2, 3), (3, 3)],
    [(1, 1), (2, 2), (3, 3)],
    [(1, 3), (2, 2), (3, 1)],
]

DIR_TO_IDX = {
    Direction.north: 0,
    Direction.south: 1,
    Direction.east: 2,
    Direction.west: 3,
}


def encode_state(game: Game, perspective_player_id: int) -> np.ndarray:
    """Encode the board and game state from `perspective_player_id`'s point of view."""
    obs = np.zeros(STATE_DIM, dtype=np.float32)
    coords = game.board.tiles_by_coordinates_dict
    opp_id = PLAYER_2_ID if perspective_player_id == PLAYER_1_ID else PLAYER_1_ID

    offset = 0
    crown_id = game.starting_player.id
    # 1. Inner 3x3 tiles (9 * 15 = 135)
    for x, y in INNER_TILES:
        piece = coords[x][y].piece
        if piece is not None:
            p_idx = int(piece.type) - 1
            if piece.owner_id == perspective_player_id:
                obs[offset + p_idx] = 1.0
            else:
                obs[offset + 5 + p_idx] = 1.0
            if piece.direction is not None:
                obs[offset + 10 + DIR_TO_IDX[piece.direction]] = 1.0
            if piece.owner_id == crown_id:
                obs[offset + 14] = 1.0
        offset += 15

    # 2. Perimeter 12 tiles (12 * 10 = 120)
    for x, y in PERIMETER_TILES:
        piece = coords[x][y].piece
        if piece is not None:
            p_idx = int(piece.type) - 1
            if piece.owner_id == perspective_player_id:
                obs[offset + p_idx] = 1.0
            else:
                obs[offset + 5 + p_idx] = 1.0
        offset += 10

    # 3. Tactical line features (8 * 4 = 32)
    for line in WIN_LINES:
        my_cnt = 0
        opp_cnt = 0
        for x, y in line:
            piece = coords[x][y].piece
            if piece is not None:
                if piece.owner_id == perspective_player_id:
                    my_cnt += 1
                else:
                    opp_cnt += 1
        obs[offset] = my_cnt / 3.0
        obs[offset + 1] = opp_cnt / 3.0
        obs[offset + 2] = 1.0 if (my_cnt == 2 and opp_cnt == 0) else 0.0
        obs[offset + 3] = 1.0 if (opp_cnt == 2 and my_cnt == 0) else 0.0
        offset += 4

    # 4. Hand & turn context (13)
    me = game.player_1 if perspective_player_id == PLAYER_1_ID else game.player_2
    opp = game.player_2 if perspective_player_id == PLAYER_1_ID else game.player_1
    for piece in me.pieces:
        if piece.tile is None:
            obs[offset + int(piece.type) - 1] = 1.0
    offset += 5
    for piece in opp.pieces:
        if piece.tile is None:
            obs[offset + int(piece.type) - 1] = 1.0
    offset += 5

    obs[offset] = 1.0 if game.starting_player.id == perspective_player_id else 0.0
    obs[offset + 1] = 1.0 if game.first_move_executed else 0.0
    obs[offset + 2] = min(game.turns / 60.0, 1.0)
    return obs


def compute_board_potential(game: Game, perspective_player_id: int) -> float:
    """Small potential function Phi(s) for potential-based reward shaping."""
    coords = game.board.tiles_by_coordinates_dict
    my_inner = 0
    opp_inner = 0
    for x, y in INNER_TILES:
        piece = coords[x][y].piece
        if piece is not None:
            if piece.owner_id == perspective_player_id:
                my_inner += 1
            else:
                opp_inner += 1

    my_threats = 0
    opp_threats = 0
    for line in WIN_LINES:
        my_c = 0
        opp_c = 0
        for x, y in line:
            piece = coords[x][y].piece
            if piece is not None:
                if piece.owner_id == perspective_player_id:
                    my_c += 1
                else:
                    opp_c += 1
        if my_c == 2 and opp_c == 0:
            my_threats += 1
        elif opp_c == 2 and my_c == 0:
            opp_threats += 1

    center_piece = coords[2][2].piece
    center_bonus = 0.0
    if center_piece is not None:
        center_bonus = 0.025 if center_piece.owner_id == perspective_player_id else -0.025

    return 0.03 * (my_inner - opp_inner) + 0.06 * (my_threats - opp_threats) + center_bonus


def get_legal_action_mask(game: Game, player_id: int) -> np.ndarray:
    """Return boolean mask of length ACTION_DIM (60) for legal (perimeter_tile, piece_type) moves."""
    mask = np.zeros(ACTION_DIM, dtype=np.bool_)
    player = game.player_1 if player_id == PLAYER_1_ID else game.player_2
    avail_indices = [int(p.type) - 1 for p in player.pieces if p.tile is None]
    if not avail_indices:
        return mask

    coords = game.board.tiles_by_coordinates_dict
    for tile_idx, (x, y) in enumerate(PERIMETER_TILES):
        if coords[x][y].piece is None:
            base = tile_idx * NUM_PIECES
            for p_idx in avail_indices:
                mask[base + p_idx] = True
    return mask


def action_to_placement_move(action_idx: int, player: Player) -> Optional[PlacementMove]:
    """Convert discrete action index (0..59) to a PlacementMove for `player`."""
    tile_idx = action_idx // NUM_PIECES
    piece_num = (action_idx % NUM_PIECES) + 1
    x, y = PERIMETER_TILES[tile_idx]
    tile = player.board.get_tile(x, y)
    piece = player.get_piece_by_type(piece_num)
    if tile is None or piece is None or not tile.is_placement_legal() or piece.is_on_board():
        return None
    return PlacementMove(piece, tile, player.board)


def action_to_label(action_idx: int) -> str:
    tile_idx = action_idx // NUM_PIECES
    piece_num = (action_idx % NUM_PIECES) + 1
    x, y = PERIMETER_TILES[tile_idx]
    return f"#{piece_num}@({x},{y})"
