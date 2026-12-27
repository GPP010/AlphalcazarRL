import os

# Must be set before importing numpy/Accelerate for optimal Apple Silicon multiprocessing
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from typing import List, Optional, Tuple
import pygame

from game.constants import PLAY_AREA_SIZE, PLAYER_1_ID, PLAYER_2_ID
from rl.simulator import ArenaState, RLSimulation

# Window & Layout
WIN_W, WIN_H = 1280, 780
GRID_PANEL_W = 890
SIDEBAR_X = 900
SIDEBAR_W = WIN_W - SIDEBAR_X - 12

# Theme Colors
BG_DARK = (13, 17, 24)
CARD_BG = (22, 28, 39)
CARD_HOVER = (28, 36, 50)
CARD_BORDER = (42, 53, 74)
SIDEBAR_BG = (18, 23, 33)

TILE_INNER = (46, 59, 82)
TILE_INNER_BORDER = (68, 86, 118)
TILE_PERIM = (27, 34, 48)
TILE_PERIM_BORDER = (44, 55, 76)

P1_COLOR = (34, 197, 94)    # Emerald Green
P2_COLOR = (56, 189, 248)   # Sky Blue
GOLD = (250, 204, 21)
AMBER = (245, 158, 11)
ROSE = (244, 63, 94)
CYAN = (34, 211, 238)
TEXT_MAIN = (236, 242, 248)
TEXT_MUTED = (140, 155, 178)
TEXT_DIM = (88, 102, 124)

SPEED_MODES = [
    ("1x", "Ver (1x)"),
    ("FAST", "Rapido"),
    ("TURBO", "M4 Turbo"),
]


class Button:
    def __init__(self, rect: pygame.Rect, label: str, key: str, accent: Tuple[int, int, int] = (59, 130, 246)):
        self.rect = rect
        self.label = label
        self.key = key
        self.accent = accent

    def draw(self, screen: pygame.Surface, font: pygame.font.Font, active: bool = False, hovered: bool = False):
        if active:
            bg, border, txt_col = self.accent, self.accent, (10, 14, 20)
        elif hovered:
            bg, border, txt_col = (45, 57, 79), (90, 112, 148), TEXT_MAIN
        else:
            bg, border, txt_col = (30, 38, 54), CARD_BORDER, TEXT_MAIN

        pygame.draw.rect(screen, bg, self.rect, border_radius=6)
        pygame.draw.rect(screen, border, self.rect, width=1, border_radius=6)
        surf = font.render(self.label, True, txt_col)
        screen.blit(surf, (self.rect.centerx - surf.get_width() // 2, self.rect.centery - surf.get_height() // 2))


class RLArenaApp:
    def __init__(self):
        self.sim = RLSimulation(num_arenas=6, use_workers=True)

        pygame.init()
        pygame.display.set_caption("AlphalcazarRL // RL Self-Play Lab (Apple M4)")
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        self.clock = pygame.time.Clock()

        # Fonts
        self.f_title = pygame.font.SysFont("Menlo", 18, bold=True)
        self.f_sub = pygame.font.SysFont("Menlo", 13, bold=True)
        self.f_small = pygame.font.SysFont("Menlo", 11)
        self.f_tiny = pygame.font.SysFont("Menlo", 10)
        self.f_piece_md = pygame.font.SysFont("Arial", 18, bold=True)
        self.f_piece_lg = pygame.font.SysFont("Arial", 30, bold=True)

        self.speed_idx = 2  # Default: M4 Turbo
        self.paused = False
        self.focused_arena_id: Optional[int] = None
        self.frame_count = 0

        # Precompute 6 arena cards (3 cols x 2 rows)
        self.arena_rects: List[pygame.Rect] = []
        cols, rows = 3, 2
        pad_x, pad_y, gap = 14, 14, 12
        card_w = (GRID_PANEL_W - 2 * pad_x - (cols - 1) * gap) // cols
        card_h = (WIN_H - 2 * pad_y - (rows - 1) * gap) // rows
        for r in range(rows):
            for c in range(cols):
                x = pad_x + c * (card_w + gap)
                y = pad_y + r * (card_h + gap)
                self.arena_rects.append(pygame.Rect(x, y, card_w, card_h))

        # Speed pills (3 modes)
        self.speed_buttons: List[Button] = []
        btn_y = 132
        bw = (SIDEBAR_W - 24 - 12) // 3
        for idx, (key, label) in enumerate(SPEED_MODES):
            bx = SIDEBAR_X + 12 + idx * (bw + 6)
            self.speed_buttons.append(Button(pygame.Rect(bx, btn_y, bw, 30), label, key, accent=CYAN))

        # Action buttons (3 clean actions)
        ctrl_y = 170
        cw = (SIDEBAR_W - 24 - 12) // 3
        self.ctrl_buttons: List[Button] = [
            Button(pygame.Rect(SIDEBAR_X + 12 + 0 * (cw + 6), ctrl_y, cw, 30), "Pausar", "PAUSE", accent=AMBER),
            Button(pygame.Rect(SIDEBAR_X + 12 + 1 * (cw + 6), ctrl_y, cw, 30), "Exportar IA", "EXPORT", accent=GOLD),
            Button(pygame.Rect(SIDEBAR_X + 12 + 2 * (cw + 6), ctrl_y, cw, 30), "Reiniciar", "RESET", accent=ROSE),
        ]
        self.back_button = Button(pygame.Rect(26, 22, 140, 32), "< Volver al Grid", "BACK", accent=P2_COLOR)

    def run(self):
        try:
            while True:
                self.frame_count += 1
                mouse_pos = pygame.mouse.get_pos()

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    elif event.type == pygame.KEYDOWN:
                        self._handle_key(event.key)
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self._handle_click(mouse_pos)

                self._sync_worker_pause()
                if not self.paused:
                    self._step_by_speed()

                self._draw(mouse_pos)
                pygame.display.flip()
                self.clock.tick(60)
        finally:
            self.sim.stop_workers()
            pygame.quit()

    def _sync_worker_pause(self):
        # Pause background workers when paused or watching slow 1x
        should_pause = self.paused or (self.speed_idx == 0)
        self.sim.set_workers_paused(should_pause)

    def _handle_key(self, key: int):
        if key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_1:
            self.speed_idx = 0
        elif key == pygame.K_2:
            self.speed_idx = 1
        elif key == pygame.K_3:
            self.speed_idx = 2
        elif key == pygame.K_e:
            self.sim.export_best_model()
        elif key == pygame.K_s:
            self.sim.save_checkpoint()
        elif key == pygame.K_l:
            self.sim.load_checkpoint()
        elif key == pygame.K_r:
            self._reset_sim()
        elif key == pygame.K_ESCAPE:
            self.focused_arena_id = None

    def _reset_sim(self):
        self.sim.stop_workers()
        self.sim = RLSimulation(num_arenas=6, use_workers=True, auto_resume=False)

    def _handle_click(self, pos: Tuple[int, int]):
        for idx, btn in enumerate(self.speed_buttons):
            if btn.rect.collidepoint(pos):
                self.speed_idx = idx
                return

        for btn in self.ctrl_buttons:
            if btn.rect.collidepoint(pos):
                if btn.key == "PAUSE":
                    self.paused = not self.paused
                elif btn.key == "EXPORT":
                    self.sim.export_best_model()
                elif btn.key == "RESET":
                    self._reset_sim()
                return

        if self.focused_arena_id is not None:
            if self.back_button.rect.collidepoint(pos):
                self.focused_arena_id = None
            return

        for idx, rect in enumerate(self.arena_rects):
            if rect.collidepoint(pos):
                self.focused_arena_id = idx
                return

    def _step_by_speed(self):
        mode = SPEED_MODES[self.speed_idx][0]
        if mode == "1x":
            if self.frame_count % 20 == 0:
                self.sim.step_simulation(subphase_only=True, focus_arena_id=self.focused_arena_id)
        elif mode == "FAST":
            self.sim.poll_workers(max_batches=8)
            if self.frame_count % 5 == 0:
                self.sim.step_simulation(turns_per_arena=1, focus_arena_id=self.focused_arena_id)
        elif mode == "TURBO":
            self.sim.poll_workers(max_batches=48)
            if self.frame_count % 2 == 0:
                self.sim.step_simulation(turns_per_arena=1, focus_arena_id=self.focused_arena_id)

    def _draw(self, mouse_pos: Tuple[int, int]):
        self.screen.fill(BG_DARK)
        if self.focused_arena_id is not None:
            self._draw_focused_arena(self.sim.arenas[self.focused_arena_id], mouse_pos)
        else:
            for idx, arena in enumerate(self.sim.arenas):
                rect = self.arena_rects[idx]
                self._draw_mini_arena(arena, rect, hovered=rect.collidepoint(mouse_pos))
        self._draw_sidebar(mouse_pos)

    def _draw_board(self, arena: ArenaState, origin_x: int, origin_y: int, board_px: int, piece_font: pygame.font.Font):
        cell = board_px / PLAY_AREA_SIZE
        pad = max(2, int(cell * 0.07))
        game = arena.game

        for tile in game.board.tiles:
            tx = origin_x + tile.x * cell
            ty = origin_y + tile.y * cell
            rect = pygame.Rect(int(tx + pad), int(ty + pad), int(cell - 2 * pad), int(cell - 2 * pad))
            is_perim = tile.is_perimeter()
            bg = TILE_PERIM if is_perim else TILE_INNER
            bd = TILE_PERIM_BORDER if is_perim else TILE_INNER_BORDER
            pygame.draw.rect(self.screen, bg, rect, border_radius=max(3, int(cell * 0.1)))
            pygame.draw.rect(self.screen, bd, rect, width=1, border_radius=max(3, int(cell * 0.1)))

            if is_perim and tile.piece is None and tile.legal_placement_direction is not None:
                dx, dy = {1: (0, 1), 2: (0, -1), 3: (1, 0), 4: (-1, 0)}[int(tile.legal_placement_direction)]
                cx, cy = rect.centerx + dx * cell * 0.18, rect.centery + dy * cell * 0.18
                pygame.draw.circle(self.screen, (60, 74, 98), (int(cx), int(cy)), max(2, int(cell * 0.06)))

            if tile.piece is not None:
                self._draw_piece(tile.piece, rect.centerx, rect.centery, cell, piece_font)

    def _draw_piece(self, piece, cx: int, cy: int, cell: float, font: pygame.font.Font):
        color = P1_COLOR if piece.owner_id == PLAYER_1_ID else P2_COLOR
        radius = cell * 0.34
        dx, dy = piece.get_movement_offsets()

        tip_dist = radius * 1.38
        side_dist = radius * 0.72
        px, py = -dy, dx
        pts = [
            (cx + dx * tip_dist, cy + dy * tip_dist),
            (cx + px * side_dist, cy + py * side_dist),
            (cx - px * side_dist, cy - py * side_dist),
        ]
        pygame.draw.polygon(self.screen, color, pts)
        pygame.draw.circle(self.screen, color, (int(cx), int(cy)), int(radius))

        if int(piece.type) == 4:
            pygame.draw.circle(self.screen, GOLD, (int(cx), int(cy)), int(radius), width=2)
        elif int(piece.type) == 1:
            pygame.draw.circle(self.screen, (230, 245, 255), (int(cx), int(cy)), int(radius * 0.86), width=1)

        num_surf = font.render(str(int(piece.type)), True, (12, 16, 22))
        self.screen.blit(num_surf, (cx - num_surf.get_width() // 2, cy - num_surf.get_height() // 2))

    def _draw_mini_arena(self, arena: ArenaState, rect: pygame.Rect, hovered: bool):
        bg = CARD_HOVER if hovered else CARD_BG
        border_col = CARD_BORDER
        if arena.flash_frames > 0:
            if arena.last_winner_id == PLAYER_1_ID:
                border_col = P1_COLOR
            elif arena.last_winner_id == PLAYER_2_ID:
                border_col = P2_COLOR
            else:
                border_col = AMBER

        pygame.draw.rect(self.screen, bg, rect, border_radius=10)
        pygame.draw.rect(self.screen, border_col, rect, width=2 if arena.flash_frames > 0 else 1, border_radius=10)

        # Header
        p1_name = arena.p1_kind
        p2_name = arena.p2_kind
        p1_crown = "*" if arena.game.starting_player.id == PLAYER_1_ID else ""
        p2_crown = "*" if arena.game.starting_player.id == PLAYER_2_ID else ""

        p1_surf = self.f_small.render(f"{p1_crown}{p1_name}", True, P1_COLOR)
        vs_surf = self.f_small.render("vs", True, TEXT_DIM)
        p2_surf = self.f_small.render(f"{p2_crown}{p2_name}", True, P2_COLOR)
        turn_surf = self.f_small.render(f"T{arena.game.turns:02d}", True, TEXT_MUTED)

        self.screen.blit(p1_surf, (rect.x + 12, rect.y + 10))
        self.screen.blit(vs_surf, (rect.x + 16 + p1_surf.get_width(), rect.y + 10))
        self.screen.blit(p2_surf, (rect.x + 20 + p1_surf.get_width() + vs_surf.get_width(), rect.y + 10))
        self.screen.blit(turn_surf, (rect.right - turn_surf.get_width() - 12, rect.y + 10))

        # 5x5 board (larger and clearer!)
        board_px = min(rect.width - 28, rect.height - 68)
        bx = rect.x + (rect.width - board_px) // 2
        by = rect.y + 34
        self._draw_board(arena, bx, by, board_px, self.f_piece_md)

        # Bottom hands status
        hand_y = rect.bottom - 24
        p1_avail = {int(p.type) for p in arena.game.player_1.pieces if p.tile is None}
        p2_avail = {int(p.type) for p in arena.game.player_2.pieces if p.tile is None}
        for i in range(1, 6):
            c1 = P1_COLOR if i in p1_avail else (42, 54, 68)
            self.screen.blit(self.f_small.render(str(i), True, c1), (rect.x + 14 + (i - 1) * 14, hand_y))
            c2 = P2_COLOR if i in p2_avail else (42, 54, 68)
            self.screen.blit(self.f_small.render(str(i), True, c2), (rect.right - 82 + (i - 1) * 14, hand_y))

        if arena.flash_frames > 0:
            banner_col = P1_COLOR if arena.last_winner_id == PLAYER_1_ID else (P2_COLOR if arena.last_winner_id == PLAYER_2_ID else AMBER)
            b_rect = pygame.Rect(rect.x + 24, rect.centery - 15, rect.width - 48, 30)
            pygame.draw.rect(self.screen, (12, 16, 24), b_rect, border_radius=6)
            pygame.draw.rect(self.screen, banner_col, b_rect, width=1, border_radius=6)
            txt = self.f_sub.render(arena.last_result_text, True, banner_col)
            self.screen.blit(txt, (b_rect.centerx - txt.get_width() // 2, b_rect.centery - txt.get_height() // 2))

    def _draw_focused_arena(self, arena: ArenaState, mouse_pos: Tuple[int, int]):
        panel = pygame.Rect(14, 14, GRID_PANEL_W - 28, WIN_H - 28)
        pygame.draw.rect(self.screen, CARD_BG, panel, border_radius=10)
        pygame.draw.rect(self.screen, CARD_BORDER, panel, width=1, border_radius=10)

        self.back_button.draw(self.screen, self.f_small, hovered=self.back_button.rect.collidepoint(mouse_pos))

        p1_name = arena.p1_kind
        p2_name = arena.p2_kind
        title = self.f_title.render(f"Arena #{arena.arena_id + 1}  |  {p1_name} vs {p2_name}  |  T{arena.game.turns}", True, TEXT_MAIN)
        self.screen.blit(title, (186, 27))

        board_px = 500
        bx, by = 52, 96
        self._draw_board(arena, bx, by, board_px, self.f_piece_lg)

        ix = bx + board_px + 26
        iw = panel.right - ix - 22
        info_rect = pygame.Rect(ix, by, iw, 500)
        pygame.draw.rect(self.screen, BG_DARK, info_rect, border_radius=8)
        pygame.draw.rect(self.screen, CARD_BORDER, info_rect, width=1, border_radius=8)

        y = info_rect.y + 18
        self.screen.blit(self.f_sub.render("INSPECTOR NEURAL", True, CYAN), (ix + 14, y))
        y += 28

        val = max(-1.0, min(1.0, arena.last_value_est))
        self.screen.blit(self.f_small.render(f"Valor V(s): {val:+.2f}", True, TEXT_MAIN), (ix + 14, y))
        y += 20
        bar_bg = pygame.Rect(ix + 14, y, iw - 28, 12)
        pygame.draw.rect(self.screen, (30, 38, 52), bar_bg, border_radius=4)
        fill_w = int(((val + 1.0) * 0.5) * (iw - 28))
        pygame.draw.rect(self.screen, P1_COLOR if val >= 0 else ROSE, (bar_bg.x, bar_bg.y, max(2, fill_w), 12), border_radius=4)
        y += 32

        self.screen.blit(self.f_small.render("Top 3 Jugadas:", True, TEXT_MUTED), (ix + 14, y))
        y += 24
        acting_col = P1_COLOR if arena.last_acting_pid == PLAYER_1_ID else P2_COLOR
        for lbl, prob in arena.last_top_moves:
            self.screen.blit(self.f_small.render(f"{lbl:<12} {prob*100:5.1f}%", True, TEXT_MAIN), (ix + 14, y))
            pygame.draw.rect(self.screen, acting_col, (ix + 14, y + 17, int((iw - 28) * min(1.0, prob)), 6), border_radius=3)
            y += 34

    def _draw_sidebar(self, mouse_pos: Tuple[int, int]):
        sb = pygame.Rect(SIDEBAR_X, 14, SIDEBAR_W, WIN_H - 28)
        pygame.draw.rect(self.screen, SIDEBAR_BG, sb, border_radius=10)
        pygame.draw.rect(self.screen, CARD_BORDER, sb, width=1, border_radius=10)

        # Header
        self.screen.blit(self.f_title.render("ALPHALCAZAR RL", True, TEXT_MAIN), (SIDEBAR_X + 14, 24))
        st_txt = "PAUSADO" if self.paused else f"M4 · {self.sim.num_workers} CORES"
        st_col = AMBER if self.paused else P1_COLOR
        st_rect = pygame.Rect(sb.right - 108, 22, 94, 22)
        pygame.draw.rect(self.screen, (22, 32, 44), st_rect, border_radius=11)
        pygame.draw.rect(self.screen, st_col, st_rect, width=1, border_radius=11)
        st_surf = self.f_tiny.render(st_txt, True, st_col)
        self.screen.blit(st_surf, (st_rect.centerx - st_surf.get_width() // 2, st_rect.centery - st_surf.get_height() // 2))

        # 3 Clean KPIs
        kpis = [
            ("PARTIDAS", f"{self.sim.total_games:,}", TEXT_MAIN),
            ("VELOCIDAD", f"{self.sim.games_per_sec:.0f} g/s", P1_COLOR),
            ("ITER", f"#{self.sim.iteration}", GOLD),
        ]
        kw = (SIDEBAR_W - 24 - 12) // 3
        for i, (k_lbl, k_val, k_col) in enumerate(kpis):
            kx = SIDEBAR_X + 12 + i * (kw + 6)
            ky = 64
            pygame.draw.rect(self.screen, CARD_BG, (kx, ky, kw, 52), border_radius=6)
            self.screen.blit(self.f_tiny.render(k_lbl, True, TEXT_MUTED), (kx + 8, ky + 7))
            self.screen.blit(self.f_sub.render(k_val, True, k_col), (kx + 8, ky + 25))

        # Speed & Control buttons
        for idx, btn in enumerate(self.speed_buttons):
            btn.draw(self.screen, self.f_small, active=(idx == self.speed_idx), hovered=btn.rect.collidepoint(mouse_pos))

        self.ctrl_buttons[0].label = "Reanudar" if self.paused else "Pausar"
        for btn in self.ctrl_buttons:
            is_act = (btn.key == "PAUSE" and self.paused)
            btn.draw(self.screen, self.f_small, active=is_act, hovered=btn.rect.collidepoint(mouse_pos))

        # Main Chart: Winrate vs Random
        c1_rect = pygame.Rect(SIDEBAR_X + 12, 214, SIDEBAR_W - 24, 180)
        self._draw_winrate_chart(c1_rect)

        # Leaderboard (Top 8)
        lb_rect = pygame.Rect(SIDEBAR_X + 12, 406, SIDEBAR_W - 24, 294)
        self._draw_leaderboard(lb_rect)

        # Clean 2-line Footer (Curriculum stage + latest event)
        ev_rect = pygame.Rect(SIDEBAR_X + 12, 710, SIDEBAR_W - 24, 42)
        pygame.draw.rect(self.screen, CARD_BG, ev_rect, border_radius=6)
        self.screen.blit(self.f_tiny.render(self.sim.curriculum_label[:46], True, CYAN), (ev_rect.x + 10, ev_rect.y + 6))
        last_ev = list(self.sim.events)[-1] if self.sim.events else "Listo"
        self.screen.blit(self.f_tiny.render(f"> {last_ev[:44]}", True, TEXT_MAIN), (ev_rect.x + 10, ev_rect.y + 22))

    def _draw_winrate_chart(self, rect: pygame.Rect):
        pygame.draw.rect(self.screen, CARD_BG, rect, border_radius=6)
        pygame.draw.rect(self.screen, CARD_BORDER, rect, width=1, border_radius=6)

        h_d1 = list(self.sim.winrate_vs_mm1_history)
        h_d2 = list(self.sim.winrate_vs_mm2_history)
        h_d3 = list(self.sim.winrate_vs_mm3_history)
        h_d4 = list(self.sim.winrate_vs_mm4_history)
        latest_d3 = h_d3[-1][1] if h_d3 else 0.0
        val_col = P1_COLOR if latest_d3 >= 50.0 else (AMBER if latest_d3 >= 30.0 else ROSE)
        self.screen.blit(self.f_small.render("Winrate vs D1 / D2 / D3 / D4", True, TEXT_MAIN), (rect.x + 10, rect.y + 8))
        val_s = self.f_sub.render(f"D3:{latest_d3:.0f}%", True, val_col)
        self.screen.blit(val_s, (rect.right - val_s.get_width() - 10, rect.y + 7))

        px, py = rect.x + 30, rect.y + 32
        pw, ph = rect.width - 42, rect.height - 46

        for pct_v, col in [(25, (35, 44, 60)), (50, (95, 110, 140)), (75, (35, 44, 60)), (100, (35, 44, 60))]:
            gy = py + ph - int((pct_v / 100.0) * ph)
            pygame.draw.line(self.screen, col, (px, gy), (px + pw, gy), 1)
            self.screen.blit(self.f_tiny.render(f"{pct_v}", True, TEXT_DIM), (rect.x + 5, gy - 6))

        for hist, col in [(h_d1, P1_COLOR), (h_d2, CYAN), (h_d3, GOLD), (h_d4, ROSE)]:
            if len(hist) >= 2:
                pts = [
                    (px + int(i / (len(hist) - 1) * pw), py + ph - int(max(0.0, min(100.0, wr)) / 100.0 * ph))
                    for i, (_, wr) in enumerate(hist)
                ]
                pygame.draw.lines(self.screen, col, False, pts, 2)
                pygame.draw.circle(self.screen, col, pts[-1], 3)

    def _draw_leaderboard(self, rect: pygame.Rect):
        pygame.draw.rect(self.screen, CARD_BG, rect, border_radius=6)
        pygame.draw.rect(self.screen, CARD_BORDER, rect, width=1, border_radius=6)

        self.screen.blit(self.f_small.render("ALPHAZERO BENCHMARKS (Eval Externo)", True, TEXT_MAIN), (rect.x + 10, rect.y + 8))

        ev = self.sim.last_eval
        def _pct(wld):
            tot = sum(wld)
            return ((wld[0] + 0.5 * wld[2]) / tot * 100.0) if tot > 0 else 0.0

        def _std_txt(wld):
            return f"{wld[0]}-{wld[1]}" if sum(wld) > 0 else "--"

        rows = [
            ("vs MM-D1", _pct(ev.get("mm1_rnd", [0, 0, 0])), _std_txt(ev.get("mm1_std", [0, 0, 0])), P1_COLOR),
            ("vs MM-D2", _pct(ev.get("mm2_rnd", [0, 0, 0])), _std_txt(ev.get("mm2_std", [0, 0, 0])), CYAN),
            ("vs MM-D3", _pct(ev.get("mm3_rnd", [0, 0, 0])), _std_txt(ev.get("mm3_std", [0, 0, 0])), GOLD),
            ("vs MM-D4", _pct(ev.get("mm4_rnd", [0, 0, 0])), _std_txt(ev.get("mm4_std", [0, 0, 0])), ROSE),
        ]

        y = rect.y + 36
        for lbl, val, std_s, col in rows:
            self.screen.blit(self.f_small.render(f"{lbl} (std {std_s})", True, TEXT_MAIN), (rect.x + 12, y))
            vs = self.f_small.render(f"{val:5.1f}%", True, col)
            self.screen.blit(vs, (rect.right - vs.get_width() - 12, y))
            bar_x, bar_y, bar_w = rect.x + 12, y + 18, rect.width - 24
            pygame.draw.rect(self.screen, (30, 38, 52), (bar_x, bar_y, bar_w, 7), border_radius=3)
            pygame.draw.rect(self.screen, col, (bar_x, bar_y, max(2, int(bar_w * min(1.0, val / 100.0))), 7), border_radius=3)
            pygame.draw.line(self.screen, TEXT_MUTED, (bar_x + bar_w // 2, bar_y - 1), (bar_x + bar_w // 2, bar_y + 8), 1)
            y += 39

        y += 8
        self.screen.blit(
            self.f_tiny.render(f"Pol Loss: {self.sim.last_pol_loss:.3f}  |  Val MSE: {self.sim.last_val_loss:.3f}", True, TEXT_MUTED),
            (rect.x + 12, y),
        )
        y += 18
        self.screen.blit(
            self.f_tiny.render(f"Buffer: {self.sim.buf_n:,}  |  D4 Symmetry: 8x", True, TEXT_MUTED),
            (rect.x + 12, y),
        )
        y += 18
        self.screen.blit(
            self.f_tiny.render("100% Self-Play (sin Minimax en train)", True, P1_COLOR),
            (rect.x + 12, y),
        )
        y += 18
        self.screen.blit(
            self.f_tiny.render("Auto-exporta mejor IA a best_model.npz", True, CYAN),
            (rect.x + 12, y),
        )


if __name__ == "__main__":
    RLArenaApp().run()
