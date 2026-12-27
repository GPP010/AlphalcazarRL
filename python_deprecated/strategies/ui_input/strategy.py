from game.player import Player
from game.placement_move import PlacementMove
from typing import Optional
from ui.display import Display


def build_ui_input_strategy(display: Display):
    def ui_input_strategy(player: Player, opponent: Player, is_starting: bool) -> Optional[PlacementMove]:
        if not player.get_legal_placement_moves():
            return None
        display.move_input_event.wait()
        if display.stop_requested:
            return None
        return display.consume_move()
    return ui_input_strategy
