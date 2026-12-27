import logging
import sys
import threading
from time import sleep
from typing import Optional
import pygame

from game.constants import PLAYER_1_ID, PLAYER_2_ID
from game.game import Game
from game.placement_move import PlacementMove
from game.player import Player
from rl.encoding import action_to_placement_move, encode_state, get_legal_action_mask
from rl.simulator import RLAgent, load_exported_model
from strategies.cpp_minmax import build_cpp_minmax_strategy, is_cpp_minmax_available
from strategies.ui_input.strategy import build_ui_input_strategy
from ui.constants import HEIGHT, WIDTH
from ui.display import Display

FORMAT = "[%(asctime)s] [%(levelname)s] %(message)s"
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format=FORMAT)

MENU_BG = (15, 23, 42)
CARD_BG = (30, 41, 59)
CARD_BORDER = (71, 85, 105)
ACCENT = (56, 189, 248)
GREEN = (34, 197, 94)
AMBER = (245, 158, 11)
PURPLE = (168, 85, 247)
TEXT_LIGHT = (248, 250, 252)
TEXT_MUTED = (148, 163, 184)

PLAYER_TYPES = [
    ("HUMAN", "Humano", "Juegas tu", ACCENT),
    ("RL", "IA RL", "Red neuronal", GREEN),
    ("MINIMAX", "Minimax C++", "Original M4", PURPLE),
]


def build_rl_ai_strategy(agent: RLAgent, ui: Display, move_delay: float = 0.4):
    def rl_ai_strategy(player: Player, opponent: Player, is_starting: bool) -> Optional[PlacementMove]:
        if ui.stop_requested:
            return None
        if move_delay > 0:
            sleep(move_delay)
        if ui.stop_requested:
            return None
        return agent.act_tactical(player.game, player.id, top_k=6, temperature=0.35)

    return rl_ai_strategy


def build_stoppable_minmax_strategy(depth: int, ui: Display, move_delay: float = 0.25):
    inner = build_cpp_minmax_strategy(depth=depth, multithreaded=True, move_delay=move_delay)

    def wrapped(player: Player, opponent: Player, is_starting: bool) -> Optional[PlacementMove]:
        if ui.stop_requested:
            return None
        return inner(player, opponent, is_starting)

    return wrapped


def draw_option_button(
    screen: pygame.Surface,
    rect: pygame.Rect,
    title: str,
    subtitle: str,
    font_main: pygame.font.Font,
    font_sub: pygame.font.Font,
    selected: bool = False,
    disabled: bool = False,
    accent_color=ACCENT,
):
    if disabled:
        bg, border, t_col = (22, 29, 44), (45, 55, 72), (100, 116, 139)
    elif selected:
        bg, border, t_col = (30, 52, 82), accent_color, TEXT_LIGHT
    else:
        bg, border, t_col = CARD_BG, CARD_BORDER, TEXT_LIGHT

    pygame.draw.rect(screen, bg, rect, border_radius=10)
    pygame.draw.rect(screen, border, rect, width=2 if selected else 1, border_radius=10)

    t_surf = font_main.render(title, True, t_col)
    if subtitle:
        s_surf = font_sub.render(subtitle, True, TEXT_MUTED if not disabled else (82, 96, 116))
        screen.blit(t_surf, (rect.centerx - t_surf.get_width() // 2, rect.y + 12))
        screen.blit(s_surf, (rect.centerx - s_surf.get_width() // 2, rect.y + 38))
    else:
        screen.blit(t_surf, (rect.centerx - t_surf.get_width() // 2, rect.centery - t_surf.get_height() // 2))


def run_menu(screen: pygame.Surface):
    clock = pygame.time.Clock()
    f_title = pygame.font.SysFont("Menlo", 32, bold=True)
    f_sec = pygame.font.SysFont("Menlo", 14, bold=True)
    f_btn = pygame.font.SysFont("Menlo", 16, bold=True)
    f_sub = pygame.font.SysFont("Menlo", 11)

    exported_agent = load_exported_model()
    minmax_ok = is_cpp_minmax_available()

    p1_type = "HUMAN"
    p2_type = "RL" if exported_agent is not None else ("MINIMAX" if minmax_ok else "HUMAN")
    minmax_depth = 3

    # Button layout
    bw, bh, gap = 200, 62, 16
    start_x = (WIDTH - (3 * bw + 2 * gap)) // 2

    p1_btns = [(t[0], pygame.Rect(start_x + i * (bw + gap), 148, bw, bh)) for i, t in enumerate(PLAYER_TYPES)]
    p2_btns = [(t[0], pygame.Rect(start_x + i * (bw + gap), 262, bw, bh)) for i, t in enumerate(PLAYER_TYPES)]

    depth_vals = [1, 2, 3, 4, 5]
    dw, dh, dgap = 78, 42, 12
    d_start_x = (WIDTH - (len(depth_vals) * dw + (len(depth_vals) - 1) * dgap)) // 2
    depth_btns = [(d, pygame.Rect(d_start_x + i * (dw + dgap), 378, dw, dh)) for i, d in enumerate(depth_vals)]

    btn_play = pygame.Rect(WIDTH // 2 - 150, 470, 300, 54)

    while True:
        exported_agent = load_exported_model()
        if exported_agent is None:
            if p1_type == "RL":
                p1_type = "HUMAN"
            if p2_type == "RL":
                p2_type = "HUMAN"

        uses_minmax = (p1_type == "MINIMAX" or p2_type == "MINIMAX")

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = event.pos
                for code, rect in p1_btns:
                    if rect.collidepoint(pos):
                        if code == "RL" and exported_agent is None:
                            continue
                        if code == "MINIMAX" and not minmax_ok:
                            continue
                        p1_type = code
                for code, rect in p2_btns:
                    if rect.collidepoint(pos):
                        if code == "RL" and exported_agent is None:
                            continue
                        if code == "MINIMAX" and not minmax_ok:
                            continue
                        p2_type = code
                if uses_minmax:
                    for d, rect in depth_btns:
                        if rect.collidepoint(pos):
                            minmax_depth = d
                if btn_play.collidepoint(pos):
                    return p1_type, p2_type, minmax_depth, exported_agent

        screen.fill(MENU_BG)

        title_s = f_title.render("ALPHALCAZAR RL", True, TEXT_LIGHT)
        screen.blit(title_s, (WIDTH // 2 - title_s.get_width() // 2, 30))

        if exported_agent is not None:
            info_txt = f"IA RL lista: {exported_agent.name} (Elo {exported_agent.elo:.0f}, Gen {exported_agent.generation})"
        else:
            info_txt = "Sin modelo RL exportado (entrena en ./train.sh y pulsa Exportar IA)"
        sub_s = f_sub.render(info_txt, True, TEXT_MUTED)
        screen.blit(sub_s, (WIDTH // 2 - sub_s.get_width() // 2, 74))

        # Section 1: White (starts first)
        screen.blit(f_sec.render("1. BLANCO (Empieza primero)", True, TEXT_LIGHT), (start_x, 122))
        for (code, rect), (_, label, sub, acc) in zip(p1_btns, PLAYER_TYPES):
            disabled = (code == "RL" and exported_agent is None) or (code == "MINIMAX" and not minmax_ok)
            draw_option_button(screen, rect, label, sub, f_btn, f_sub, selected=(p1_type == code), disabled=disabled, accent_color=acc)

        # Section 2: Black (goes second)
        screen.blit(f_sec.render("2. NEGRO (Juega segundo)", True, AMBER), (start_x, 236))
        for (code, rect), (_, label, sub, acc) in zip(p2_btns, PLAYER_TYPES):
            disabled = (code == "RL" and exported_agent is None) or (code == "MINIMAX" and not minmax_ok)
            draw_option_button(screen, rect, label, sub, f_btn, f_sub, selected=(p2_type == code), disabled=disabled, accent_color=acc)

        # Section 3: Minimax Depth
        d_col = PURPLE if uses_minmax else (71, 85, 105)
        screen.blit(f_sec.render("3. PROFUNDIDAD MINIMAX (C++17 Multihilo)", True, d_col), (start_x, 350))
        for d, rect in depth_btns:
            draw_option_button(
                screen,
                rect,
                f"D{d}",
                "",
                f_btn,
                f_sub,
                selected=(uses_minmax and minmax_depth == d),
                disabled=(not uses_minmax),
                accent_color=PURPLE,
            )

        d_hint = "D1-D3: <0.1s por turno  |  D4: ~2-8s  |  D5: muy profundo (lento)"
        dh_s = f_sub.render(d_hint, True, TEXT_MUTED if uses_minmax else (60, 72, 92))
        screen.blit(dh_s, (WIDTH // 2 - dh_s.get_width() // 2, 430))

        # Play button
        pygame.draw.rect(screen, GREEN, btn_play, border_radius=12)
        play_s = f_btn.render("JUGAR", True, (10, 18, 12))
        screen.blit(play_s, (btn_play.centerx - play_s.get_width() // 2, btn_play.centery - play_s.get_height() // 2))

        hint = f_sub.render("Puedes enfrentar Humano, IA RL y Minimax C++ en cualquier combinacion", True, TEXT_MUTED)
        screen.blit(hint, (WIDTH // 2 - hint.get_width() // 2, 545))

        pygame.display.flip()
        clock.tick(60)


def _label_for(ptype: str, depth: int, agent: Optional[RLAgent]) -> str:
    if ptype == "HUMAN":
        return "Humano"
    if ptype == "RL":
        return f"RL {agent.name}" if agent else "IA RL"
    return f"Minimax D{depth}"


def play_match(screen: pygame.Surface, p1_type: str, p2_type: str, minmax_depth: int, agent: Optional[RLAgent]):
    human_ids = set()
    if p1_type == "HUMAN":
        human_ids.add(PLAYER_1_ID)
    if p2_type == "HUMAN":
        human_ids.add(PLAYER_2_ID)

    is_ai_vs_ai = (len(human_ids) == 0)

    def on_player_moves_executed():
        sleep(0.55 if is_ai_vs_ai else 0.8)

    game = Game(on_player_moves_executed)
    ui = Display(
        game,
        screen=screen,
        human_player_ids=human_ids,
        p1_label=_label_for(p1_type, minmax_depth, agent),
        p2_label=_label_for(p2_type, minmax_depth, agent),
    )

    def make_strat(ptype: str):
        if ptype == "HUMAN":
            return build_ui_input_strategy(ui)
        if ptype == "RL" and agent is not None:
            return build_rl_ai_strategy(agent, ui, move_delay=0.35 if is_ai_vs_ai else 0.4)
        return build_stoppable_minmax_strategy(minmax_depth, ui, move_delay=0.25)

    p1_strat = make_strat(p1_type)
    p2_strat = make_strat(p2_type)

    def thread_function():
        while game.result is None and not ui.stop_requested:
            game.first_move_executed = False
            game.execute_player_moves(p1_strat, p2_strat)
            if ui.stop_requested:
                break
            if game.on_player_moves_executed is not None:
                game.on_player_moves_executed()
            if ui.stop_requested:
                break
            game.board.execute_board_movements(game.starting_player.id)
            game.turns += 1
            game.switch_starting_player()
            game.result = game.get_current_result()

    game_logic = threading.Thread(target=thread_function, daemon=True)
    game_logic.start()
    ui.create_board()


def main():
    pygame.init()
    pygame.display.set_caption("AlphalcazarRL")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    while True:
        p1_type, p2_type, minmax_depth, agent = run_menu(screen)
        play_match(screen, p1_type, p2_type, minmax_depth, agent)


if __name__ == "__main__":
    main()
