"""Capture native Seed Mode screens using SDL's offscreen dummy driver."""
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from riftnet.adapter import _load_engine
from riftnet.gui import _link_assets, _load_view
from riftnet.install import discover


ROOT = Path(__file__).resolve().parents[1]
KOREAN_MOD = "RW3KoreanSanzuRiverr"
CODE = "3754U3PX5U"


def main(language):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ["SDL_RENDER_DRIVER"] = "software"
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    sys.dont_write_bytecode = True
    installation = discover()
    workspace = ROOT / "workspace" / f"gui-{language}"
    workspace.mkdir(parents=True, exist_ok=True)
    if not (workspace / "rl_data").exists():
        _link_assets(workspace, installation)
    mods = workspace / "mods"
    mods.mkdir(exist_ok=True)

    if not (mods / "SeedMode").exists():
        _link_assets(mods, SimpleNamespace(path=ROOT / "mods"), "SeedMode")
    if language == "ko" and not (mods / KOREAN_MOD).exists():
        _link_assets(mods, SimpleNamespace(path=installation.path / "mods"), KOREAN_MOD)

    def protect_install(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path, mode, flags = args
        mutating = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        if flags & mutating and Path(os.fsdecode(path)).resolve().is_relative_to(installation.path):
            raise PermissionError(f"Attempted write to game installation: {path}")

    sys.addaudithook(protect_install)
    os.chdir(workspace)
    sys.path.insert(0, str(installation.path))
    sys.argv = [str(workspace / "RiftWizard3.py"), "windowed", "nosound"]

    import pygame
    _load_engine(installation)
    module = sys.modules["RiftWizard3"] = ModuleType("RiftWizard3")
    ui = _load_view(installation, workspace, module)
    enabled = [KOREAN_MOD, "SeedMode"] if language == "ko" else ["SeedMode"]
    with open("options2.dat", "wb") as options:
        ui["pickle"].dump({"lang": language, "enabled_mods": enabled}, options)
    Path("seedmode.json").write_text("{}", encoding="utf-8")
    ui["ModHandler"].load_mods(enabled)
    assert not ui["ModHandler"].get_load_errors(), ui["ModHandler"].get_load_errors()
    ui["make_bestiary"]()
    ui["set_visual_mode"](True)
    view = ui["main_view"] = ui["PyGameView"]()
    assert pygame.display.get_driver() == "dummy"
    assert ui["loc"].get_locale() == language
    local = sys.modules["mods.SeedMode.ui"]
    if language == "ko":
        assert local.label(view, "mode") == "일반 게임 (시드로 시작)"
    else:
        assert local.label(view, "mode") == "Normal game (start with seed)"

    def capture(name, draw):
        view.screen.fill((0, 0, 0))
        view.ui_rects = []
        draw()
        target = ROOT / "screenshots" / f"{language}-{name}.png"
        pygame.image.save(view.screen, target)
        print(target)

    try:
        view.mouse_dx = view.mouse_dy = 0
        view.state = ui["STATE_PICK_MODE"]
        view.examine_target = ui["GAME_MODE_NORMAL"]
        view.events = [pygame.event.Event(pygame.KEYDOWN, key=view.key_binds[ui["KEY_BIND_DOWN"]][0])]
        view.process_pick_mode_input()
        assert view.examine_target == local.MODE
        capture("mode-menu", view.draw_pick_mode)
        view.events = [pygame.event.Event(pygame.KEYDOWN, key=view.key_binds[ui["KEY_BIND_CONFIRM"]][0])]
        view.process_pick_mode_input()
        assert view._seed_mode_prompt
        value = "연습용 시드" if language == "ko" else "practice run"
        view.events = [pygame.event.Event(pygame.TEXTINPUT, text=value)]
        view.process_pick_mode_input()
        assert view._seed_mode_text == value
        capture("seed-input", view.draw_pick_mode)
        view.events = [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)]
        view.process_pick_mode_input()
        seed_mode = sys.modules["mods.SeedMode.SeedMode"]
        state = seed_mode.seed_state(view.game)
        assert state.code == seed_mode.canonical_seed(value)
        assert state.code in view.message
        if language == "ko":
            assert state.code == CODE

        view.open_options()
        view.examine_target = local.SETTINGS
        view.events = [pygame.event.Event(pygame.KEYDOWN, key=view.key_binds[ui["KEY_BIND_CONFIRM"]][0])]
        view.process_options_input()
        assert view._seed_mode_settings_open
        view.examine_target = local.HUD
        view.process_options_input()
        assert state.show_seed
        assert local._read_options()["show_seed"]
        view.state = ui["STATE_LEVEL"]
        view._seed_mode_settings_open = False
        view.game.autosave_enabled = False
        view.game.p1.cur_hp = 0
        view.game.check_triggers()
        assert view.game.gameover
        view.gameover_frames = 300
        view.gameover_tiles = []
        capture("death", view.draw_gameover)
        assert view._seed_mode_copy_rect
        view.events = [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c)]
        view.process_level_input()
        assert view._seed_mode_copy_status in {"copied", "copy_error"}

        view.game.victory = True
        view._seed_mode_copy_status = None
        capture("victory", view.draw_gameover)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main(sys.argv[1])
