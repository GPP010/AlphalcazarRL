import ctypes
import os
from time import sleep
from typing import Optional

from game.game import Game
from game.placement_move import PlacementMove
from game.player import Player

_LIB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "cpp_minmax", "libalphalcazar_minmax.dylib")
)

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        if not os.path.exists(_LIB_PATH):
            return None
        lib = ctypes.CDLL(_LIB_PATH)
        lib.compute_minmax_move.argtypes = [
            ctypes.c_int,                    # depth
            ctypes.c_int,                    # multithreaded
            ctypes.c_int,                    # player_id
            ctypes.c_int,                    # starting_player_id
            ctypes.c_int,                    # first_move_executed
            ctypes.c_int,                    # turn
            ctypes.c_int,                    # num_pieces
            ctypes.POINTER(ctypes.c_int),    # px
            ctypes.POINTER(ctypes.c_int),    # py
            ctypes.POINTER(ctypes.c_int),    # ptype
            ctypes.POINTER(ctypes.c_int),    # powner
            ctypes.POINTER(ctypes.c_int),    # pdir
            ctypes.POINTER(ctypes.c_int),    # out_x
            ctypes.POINTER(ctypes.c_int),    # out_y
            ctypes.POINTER(ctypes.c_int),    # out_piece_type
            ctypes.POINTER(ctypes.c_int),    # out_score
        ]
        lib.compute_minmax_move.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def is_cpp_minmax_available() -> bool:
    return _get_lib() is not None


def compute_best_move(game: Game, player: Player, depth: int = 3, multithreaded: bool = True) -> Optional[PlacementMove]:
    lib = _get_lib()
    if lib is None:
        return None

    board_pieces = game.board.get_board_pieces(exclude_perimeter=False)
    n = len(board_pieces)
    arr_t = ctypes.c_int * max(n, 1)
    px = arr_t()
    py = arr_t()
    ptype = arr_t()
    powner = arr_t()
    pdir = arr_t()

    for i, piece in enumerate(board_pieces):
        px[i] = int(piece.tile.x)
        py[i] = int(piece.tile.y)
        ptype[i] = int(piece.type)
        powner[i] = int(piece.owner_id)
        pdir[i] = int(piece.direction) if piece.direction is not None else 0

    out_x = ctypes.c_int(0)
    out_y = ctypes.c_int(0)
    out_pt = ctypes.c_int(0)
    out_score = ctypes.c_int(0)

    ok = lib.compute_minmax_move(
        int(depth),
        1 if multithreaded else 0,
        int(player.id),
        int(game.starting_player.id),
        1 if game.first_move_executed else 0,
        int(game.turns),
        n,
        px,
        py,
        ptype,
        powner,
        pdir,
        ctypes.byref(out_x),
        ctypes.byref(out_y),
        ctypes.byref(out_pt),
        ctypes.byref(out_score),
    )
    if not ok:
        return None

    tile = player.board.get_tile(out_x.value, out_y.value)
    piece = player.get_piece_by_type(out_pt.value)
    if tile is None or piece is None or not tile.is_placement_legal() or piece.is_on_board():
        return None
    return PlacementMove(piece, tile, player.board)


def build_cpp_minmax_strategy(depth: int = 3, multithreaded: bool = True, move_delay: float = 0.25):
    def cpp_minmax_strategy(player: Player, opponent: Player, is_starting: bool) -> Optional[PlacementMove]:
        if not player.get_legal_placement_moves():
            return None
        if move_delay > 0:
            sleep(move_delay)
        return compute_best_move(player.game, player, depth=depth, multithreaded=multithreaded)

    return cpp_minmax_strategy
