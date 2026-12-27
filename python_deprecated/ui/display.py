import sys
import threading
from typing import List, Optional, Set
import pygame

from game.constants import PLAY_AREA_SIZE, PLAYER_1_ID, PLAYER_2_ID
from game.enums import GameResult, PieceType
from game.game import Game
from game.piece import Piece
from game.placement_move import PlacementMove
from game.tile import Tile
from ui.constants import DX, DY, HEIGHT, SQRT_2, TILES_BORDER, WIDTH
from ui.selectables import SelectableEntity

# Board & piece palette for White (P1) vs Black (P2)
UI_BG = (226, 232, 240)
UI_TILE_INNER = (148, 163, 184)
UI_TILE_PERIM = (203, 213, 225)
WHITE_PIECE = (250, 250, 252)
WHITE_BORDER = (51, 65, 85)
BLACK_PIECE = (24, 28, 36)
BLACK_BORDER = (100, 116, 139)
TEXT_DARK = (15, 23, 42)
TEXT_LIGHT = (248, 250, 252)


class Display(object):
    def __init__(
        self,
        game: Game,
        screen: Optional[pygame.Surface] = None,
        human_player_ids: Optional[Set[int]] = None,
        p1_label: str = "Blanco",
        p2_label: str = "Negro",
    ):
        if not pygame.get_init():
            pygame.init()
        self.move_input_event = threading.Event()
        self.stop_requested = False

        self.screen = screen if screen is not None else pygame.display.set_mode((WIDTH, HEIGHT))
        self.screen.fill(UI_BG)

        self.piece_font = pygame.font.SysFont(None, 56)
        self.hud_font = pygame.font.SysFont("Menlo", 14, bold=True)
        self.btn_font = pygame.font.SysFont("Menlo", 13, bold=True)

        self.piece_type_image = self.build_piece_type_images(self.piece_font)
        self.game = game
        self.human_player_ids = human_player_ids if human_player_ids is not None else {PLAYER_1_ID, PLAYER_2_ID}
        self.p1_label = p1_label
        self.p2_label = p2_label
        self.selected_piece: Optional[Piece] = None
        self.selectable_pieces: List[SelectableEntity] = []
        self.selectable_tiles: List[SelectableEntity] = []
        self.consumable_move: Optional[PlacementMove] = None
        self.menu_btn_rect = pygame.Rect(WIDTH - 108, 10, 96, 28)

    @staticmethod
    def build_piece_type_images(font: pygame.font.Font):
        piece_type_image = {}
        for piece_type in PieceType:
            piece_type_image[(PLAYER_1_ID, piece_type)] = font.render(str(int(piece_type)), True, TEXT_DARK)
            piece_type_image[(PLAYER_2_ID, piece_type)] = font.render(str(int(piece_type)), True, TEXT_LIGHT)
        return piece_type_image

    @staticmethod
    def get_mouse_position_object(selectable_list: List[SelectableEntity]):
        x, y = pygame.mouse.get_pos()
        for ent in selectable_list:
            if ent.area.collidepoint(x, y):
                return ent.object
        return None

    def request_stop(self):
        self.stop_requested = True
        self.move_input_event.set()

    def create_board(self) -> str:
        clock = pygame.time.Clock()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.request_stop()
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self.request_stop()
                    return "MENU"
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if self.menu_btn_rect.collidepoint(event.pos):
                        self.request_stop()
                        return "MENU"
                    self.evaluate_click_collisions()
                if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    self.evaluate_drop()

            self.draw_board()
            clock.tick(60)

    def evaluate_click_collisions(self):
        if self.game.result is not None:
            return
        active_pid = self.game.get_active_player().id
        if active_pid not in self.human_player_ids:
            return
        piece = self.get_mouse_position_object(self.selectable_pieces)
        if piece is not None and piece.owner_id == active_pid:
            self.selected_piece = piece

    def evaluate_drop(self):
        if self.selected_piece is None:
            return
        drop_tile: Optional[Tile] = self.get_mouse_position_object(self.selectable_tiles)
        if drop_tile is not None:
            legal_moves = self.game.get_active_player().get_legal_placement_moves()
            move = PlacementMove(self.selected_piece, drop_tile, self.game.board)
            if move in legal_moves:
                self.consumable_move = move
                self.move_input_event.set()
        self.selected_piece = None

    def consume_move(self):
        self.move_input_event.clear()
        return self.consumable_move

    def draw_board(self):
        self.selectable_pieces.clear()
        self.selectable_tiles.clear()

        self.screen.fill(UI_BG)

        for tile in self.game.board.tiles:
            x = WIDTH * 0.15 + tile.x * WIDTH * 0.7 / PLAY_AREA_SIZE
            y = HEIGHT * 0.08 + tile.y * HEIGHT * 0.87 / PLAY_AREA_SIZE
            color = UI_TILE_PERIM if tile.is_perimeter() else UI_TILE_INNER
            rect = pygame.draw.rect(
                self.screen,
                color,
                (x + TILES_BORDER, y + TILES_BORDER, DX - 2 * TILES_BORDER, DY - 2 * TILES_BORDER),
                border_radius=5,
            )
            self.selectable_tiles.append(SelectableEntity(rect, tile))
            if tile.piece is not None:
                self.draw_piece(tile.piece, x, y)

        for available_piece in self.game.player_1.get_available_pieces():
            self.draw_available_piece(available_piece)
        for available_piece in self.game.player_2.get_available_pieces():
            self.draw_available_piece(available_piece)

        self._draw_hud()
        pygame.display.flip()

    def _draw_hud(self):
        # Top status text
        if self.game.result == GameResult.win:
            msg = f"GANADOR: BLANCO ({self.p1_label})!  [Menu para repetir]"
            col = (22, 101, 52)
        elif self.game.result == GameResult.loss:
            msg = f"GANADOR: NEGRO ({self.p2_label})!  [Menu para repetir]"
            col = (15, 23, 42)
        else:
            active_pid = self.game.get_active_player().id
            turn_color_name = "BLANCO" if active_pid == PLAYER_1_ID else "NEGRO"
            actor = self.p1_label if active_pid == PLAYER_1_ID else self.p2_label
            crown = "Blanco" if self.game.starting_player.id == PLAYER_1_ID else "Negro"
            msg = f"T{self.game.turns + 1} | {turn_color_name} ({actor}) | Corona: {crown}"
            col = TEXT_DARK

        surf = self.hud_font.render(msg, True, col)
        self.screen.blit(surf, (16, 15))

        # Menu button
        pygame.draw.rect(self.screen, (51, 65, 85), self.menu_btn_rect, border_radius=6)
        btn_s = self.btn_font.render("Menu [ESC]", True, TEXT_LIGHT)
        self.screen.blit(
            btn_s,
            (
                self.menu_btn_rect.centerx - btn_s.get_width() // 2,
                self.menu_btn_rect.centery - btn_s.get_height() // 2,
            ),
        )

    def draw_piece(self, piece: Piece, x, y):
        fill = WHITE_PIECE if piece.owner_id == PLAYER_1_ID else BLACK_PIECE
        border = WHITE_BORDER if piece.owner_id == PLAYER_1_ID else BLACK_BORDER
        cx, cy = x + DX / 2, y + DY / 2
        radius = DX * 0.3
        dir_x, dir_y = piece.get_movement_offsets()

        pygame.draw.polygon(self.screen, border, points=self.get_poli_points(x, y, DX, DY, dir_x, dir_y))
        pygame.draw.circle(self.screen, fill, (cx, cy), radius)
        pygame.draw.circle(self.screen, border, (cx, cy), radius, width=2)
        num = self.piece_type_image[(piece.owner_id, piece.type)]
        self.screen.blit(num, (cx - num.get_width() / 2, cy - num.get_height() / 2))

    def draw_available_piece(self, piece: Piece):
        if self.selected_piece == piece:
            x, y = pygame.mouse.get_pos()
            x -= DX / 2
            y -= DY / 2
        else:
            x = 6 if piece.owner_id == PLAYER_1_ID else WIDTH * 0.855
            y = HEIGHT * 0.08 + (int(piece.type) - 1) * HEIGHT * 0.87 / PLAY_AREA_SIZE

        fill = WHITE_PIECE if piece.owner_id == PLAYER_1_ID else BLACK_PIECE
        border = WHITE_BORDER if piece.owner_id == PLAYER_1_ID else BLACK_BORDER
        cx, cy = x + DX / 2, y + DY / 2
        radius = DX * 0.3

        pygame.draw.polygon(
            self.screen,
            border,
            points=self.get_poli_points(x, y, DX, DY, 1 if piece.owner_id == PLAYER_1_ID else -1, 0),
        )
        circle = pygame.draw.circle(self.screen, fill, (cx, cy), radius)
        pygame.draw.circle(self.screen, border, (cx, cy), radius, width=2)
        num = self.piece_type_image[(piece.owner_id, piece.type)]
        self.screen.blit(num, (cx - num.get_width() / 2, cy - num.get_height() / 2))

        self.selectable_pieces.append(SelectableEntity(circle, piece))

    @staticmethod
    def get_poli_points(x, y, dx, dy, dir_x, dir_y):
        return [
            (x + dx / 2 + dx * 0.3 / SQRT_2 + dir_x * (dx * 0.3 / SQRT_2), y + dy / 2 + dir_y * (dy * 0.3 / SQRT_2)),
            (x + dx / 2 + dir_x * (dx * 0.3 / SQRT_2), y + dy / 2 + dy * 0.3 / SQRT_2 + dir_y * (dy * 0.3 / SQRT_2)),
            (x + dx / 2 - dx * 0.3 / SQRT_2 + dir_x * (dx * 0.3 / SQRT_2), y + dy / 2 + dir_y * (dy * 0.3 / SQRT_2)),
            (x + dx / 2 + dir_x * (dx * 0.3 / SQRT_2), y + dy / 2 - dy * 0.3 / SQRT_2 + dir_y * (dy * 0.3 / SQRT_2)),
        ]
