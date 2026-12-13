"""Drive replays through the installed GUI in a disposable workspace."""

from contextlib import nullcontext
import importlib
from itertools import count
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

from .adapter import (Action, EngineError, HeadlessSession, _load_engine, action_slot,
                      at_boundary, bind_rift, can_reroll_rifts, craft_components, legal_actions, preview_open_rifts, shop_item, starting_spell_item,
                      BONUS_ACTIONS, CRAFT_ACTIONS, DECISION_ACTIONS, SHOP_ACTIONS, SHRINE_ACTIONS,
                      buy_bonus, preserve_shop_slots, shrine_options, shrine_slots, shrine_under_player)
from .install import Installation
from .replay import (append_step, fixed_frame_deadline, new_trace, require_matching_engine, reroll_previews,
                     settle_replay_phases, snapshot)
from .unit_hashes import install_unit_hashes, unit_hash_scope


def _link_assets(root: Path, installation: Installation, name: str = "rl_data") -> None:
    source = installation.path / name
    target = root / name
    if not source.is_dir():
        raise FileNotFoundError(f"GUI assets are missing: {source}")
    if os.name == "nt":
        # Junctions work for ordinary Windows users without symlink privileges.
        env = {**os.environ, "RIFTNET_ASSETS_LINK": str(target), "RIFTNET_ASSETS_SOURCE": str(source)}
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                        "$ErrorActionPreference = 'Stop'; New-Item -ItemType Junction "
                        "-Path $env:RIFTNET_ASSETS_LINK -Target $env:RIFTNET_ASSETS_SOURCE | Out-Null"],
                       env=env, check=True)
    else:
        target.symlink_to(source, target_is_directory=True)


def _load_view(installation: Installation, workspace: Path, module=None) -> dict:
    source_path = installation.path / "RiftWizard3.py"
    source = source_path.read_text(encoding="utf-8-sig")
    definitions, marker, _ = source.partition("\nstartup_options = load_saved_options()")
    if not marker:
        raise EngineError("The GUI startup entry point changed in this build.")

    # The original script chdirs to __file__ and launches its view at import time.
    # Load its definitions with a sandbox path, then own the view's startup and shutdown.
    namespace = vars(module) if module is not None else {"__name__": "riftnet_native_view"}
    namespace["__file__"] = str(workspace / source_path.name)
    exec(compile(definitions, str(source_path), "exec"), namespace)
    return namespace


def play_gui(installation: Installation, expected: dict, *, isolate_ui_rng: bool = False) -> dict:
    require_matching_engine(installation, expected)
    with HeadlessSession(installation) as session, session.scope():
        # On Windows pygame and tcod both load SDL2.dll. Load pygame's version first.
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        try:
            importlib.import_module("pygame")
        except (ImportError, RuntimeError) as exc:
            raise EngineError(f"Could not load pygame. Install the gui extra and use a fresh process: {exc}") from exc
        engine = _load_engine(installation)
        engine.Level.set_visual_mode(True)
        frame_scope = fixed_frame_deadline(engine) if expected.get("fixed_frame_deadline") else nullcontext()
        if expected.get("pin_unit_hashes"):
            install_unit_hashes(engine.Level.Unit)
        with frame_scope:
            return _run_gui(installation, engine, expected, isolate_ui_rng)


def _run_gui(installation, engine, expected, isolate_ui_rng) -> dict:
    with TemporaryDirectory(prefix="riftnet-gui-") as directory:
        workspace = Path(directory)
        _link_assets(workspace, installation)
        cwd, args = Path.cwd(), sys.argv
        sys.argv = [str(installation.path / "RiftWizard3.py"), "windowed", "nosound"]
        try:
            try:
                ui = _load_view(installation, workspace)
            except ImportError as exc:
                raise EngineError(f"Could not load the GUI. Install the gui extra: {exc}") from exc
            source = "gui"
            if isolate_ui_rng:
                # The view imports the engine's random module. Keep its cosmetic draws separate.
                ui["random"] = random.Random(expected["seed"])
                source = "gui-isolated-rng"
            try:
                return _drive_view(ui, installation, engine, expected, source)
            finally:
                ui["pygame"].quit()
        finally:
            os.chdir(cwd)
            sys.argv = args


def _drive_view(ui, installation, engine, expected, source) -> dict:
    ui["make_bestiary"]()
    view = ui["PyGameView"]()
    ui["main_view"] = view
    view.options["save_screenshots"] = False
    if expected.get("pin_unit_hashes"):
        # Bestiary and view setup instantiate units outside the game.
        with unit_hash_scope(count()):
            return _drive_game(view, ui, installation, engine, expected, source)
    return _drive_game(view, ui, installation, engine, expected, source)


def _drive_game(view, ui, installation, engine, expected, source):
    view.new_game(seed=expected["seed"])
    view.state = ui["STATE_LEVEL"]
    view.options["spell_speed"] = 3
    view.game.autosave_enabled = False

    trace = None
    pending = None
    frames = 0
    chosen_rift, previewed = None, set()
    build_choice = expected.get("build_choice", False)
    shrines = expected.get("shrines", False)
    shop_anytime = expected.get("shop_anytime", False)
    craft_choice = expected.get("craft_choice", False)

    rift_reroll = expected.get("rift_reroll", False)

    def state(action=None):
        selection_view = view if view.state == ui["STATE_SHOP"] and view.shop_type == ui["SHOP_TYPE_COMPONENT_SELECTION"] else None
        result = snapshot(view.game, engine, build_choice=build_choice, shrines=shrines,
                          craft_choice=craft_choice, rift_reroll=rift_reroll, view=selection_view)
        if action is not None and action.kind == "reroll_rifts":
            result["reroll_previews"] = reroll_previews(view.game, engine)
        return result

    draw_screen = view.draw_screen

    def frame():
        nonlocal frames
        frames += 1
        if frames > 120 + 20 * len(expected["steps"]):
            raise EngineError("The GUI stopped reaching replay decision boundaries.")
        draw_screen()

    def decision():
        nonlocal trace, pending, chosen_rift
        game = view.game
        if not at_boundary(game):
            return
        if trace is None:
            spell = starting_spell_item(game, engine, expected.get("start_spell"))
            view.open_shop(ui["SHOP_TYPE_SPELLS"])
            view.chosen_purchase = spell
            view.confirm_buy()
            if shrines:
                preserve_shop_slots(game)
            trace = new_trace(installation, expected["seed"], source,
                              state())
            if "rift_choice" in expected or "build_choice" in expected:
                trace.update(rift_choice=expected.get("rift_choice", False), build_choice=build_choice)
            for key in ("start_spell", "shop_anytime", "shrines", "bonus_practice", "craft_choice", "fixed_frame_deadline", "rift_reroll", "pin_unit_hashes"):
                if key in expected:
                    trace[key] = expected[key]
        if pending is not None:
            if pending.kind == "deploy":
                chosen_rift = None
                previewed.clear()
            elif pending.kind == "reroll_rifts":
                chosen_rift = None
                previewed.clear()
                preview_open_rifts(game, engine.Level, previewed)
            elif game.deploying:
                previewed.add(game.cur_level.cur_portal)
            if pending.kind not in DECISION_ACTIONS:
                settle_replay_phases(game, engine, expected, previewed)
            append_step(trace, pending, state(pending))
            pending = None

        index = len(trace["steps"])
        if index == len(expected["steps"]):
            view.running = False
            return
        action = Action(**expected["steps"][index]["action"])
        if action.kind in BONUS_ACTIONS:
            legal = buy_bonus(game, action)
        elif action.kind in SHRINE_ACTIONS:
            legal = action_slot(action) in shrine_slots(game, engine)
        elif action.kind in CRAFT_ACTIONS:
            legal = (craft_choice and view.state == ui["STATE_SHOP"]
                     and view.shop_type == ui["SHOP_TYPE_COMPONENT_SELECTION"])
            if legal and action.kind == "component_pick":
                components = game.p1.components
                legal = (0 <= action.x < len(components)
                         and components[action.x] not in view.shop_craft_component_ingredients
                         and view.is_valid_component(components[action.x]))
        elif action.kind == "reroll_rifts":
            legal = rift_reroll and view.state == ui["STATE_LEVEL"] and can_reroll_rifts(game)
        elif shop_anytime and action.kind in SHOP_ACTIONS:
            legal = not game.cur_level.cur_shop and action.kind != "shop_done" and game.can_shop(shop_item(game, action))
        else:
            legal = action_slot(action) in legal_actions(game, engine, shopping=action.kind in SHOP_ACTIONS,
                                                        choosing_rift=action.kind == "choose_rift",
                                                        chosen_rift=chosen_rift)
        if not legal:
            trace["error"] = f"GUI rejected action {index + 1}: {action}"
            view.running = False
            return
        if action.kind in BONUS_ACTIONS:
            pass  # The free practice grant was applied above.
        elif action.kind in SHRINE_ACTIONS:
            _send_shrine(view, ui, engine, action)
        elif action.kind == "reroll_rifts":
            _send_reroll(view, ui)
        elif action.kind == "choose_rift":
            chosen_rift = (action.x, action.y)
            bind_rift(game, engine, chosen_rift)
        elif action.kind == "shop_done":
            pass
        elif action.kind in CRAFT_ACTIONS or (craft_choice and action.kind == "craft"):
            _send_craft(view, ui, action)
        elif action.kind in SHOP_ACTIONS:
            item = shop_item(game, action)
            if action.kind == "craft":
                view.open_shop(ui["SHOP_TYPE_COMPONENT_SELECTION"], equipment=item)
                view.shop_craft_component_ingredients = craft_components(game, engine, item)
            elif action.kind == "buy_spell":
                view.open_shop(ui["SHOP_TYPE_SPELLS"])
            else:
                view.open_shop(ui["SHOP_TYPE_SPELL_UPGRADES"], spell=game.p1.spells[action.spell])
            view.chosen_purchase = item
            view.confirm_buy()
        else:
            _send_action(view, ui["Point"], engine, action)
        pending = action

    view.draw_screen = frame
    view.process_level_input = decision
    if shrines or craft_choice:
        view.process_shop_input = decision
    view.run()
    if trace is None or pending is not None or (len(trace["steps"]) != len(expected["steps"]) and "error" not in trace):
        raise EngineError("The GUI closed before recording the replay.")
    return trace


def _send_reroll(view, ui):
    view.try_char_panel_menu_interaction(ui["REROLL_PORTALS_TARGET"])


def _send_action(view, point, engine, action):
    x, y = action.x, action.y
    if action.kind == "move":
        view.try_move((x, y))
    elif action.kind == "pass":
        view.game.try_pass()
    elif action.kind == "cast":
        view.cur_spell = view.game.p1.spells[action.spell]
        view.cur_spell_target = point(x, y)
        view.cast_cur_spell()
    elif action.kind == "deploy":
        view.deploy_target = point(x, y)
        view.deploy(view.deploy_target)
    elif action.kind == "abort_deploy":
        view.deploy_target = None
        view.examine_target = None
        view.game.try_abort_deploy()
        view.play_sound("menu_abort")


def _send_shrine(view, ui, engine, action):
    game = view.game
    shop = game.cur_level.cur_shop
    if action.kind == "shrine_open":
        shop = shrine_under_player(game, engine)
        shop.on_player_enter(game.p1)
        view.open_shop(ui["SHOP_TYPE_SHOP"])
    elif action.kind in ("shrine_prev", "shrine_next"):
        _, page, _ = shrine_options(game)
        shop._riftnet_page = page + (1 if action.kind == "shrine_next" else -1)
        return
    elif action.kind == "shrine_back":
        view.close_shop()
    else:
        options, _, _ = shrine_options(game)
        view.examine_target = options[action.x]
        view.try_buy_shop_selection(prompt=False)
    shop._riftnet_page = 0


def _send_craft(view, ui, action):
    if action.kind == "craft_cancel":
        view.close_shop()
    elif action.kind == "component_pick":
        view.examine_target = view.game.p1.components[action.x]
        view.try_buy_shop_selection()
        if not view.shop_craft_remaining_tags:
            while view.craft_animation_playing:
                view.update_craft_animation()
            view.confirm_buy()
    else:
        item = shop_item(view.game, action)
        view.open_shop(ui["SHOP_TYPE_COMPONENT_SELECTION"], equipment=item)
        if not view.shop_craft_remaining_tags:
            view.open_buy_prompt(item)
            view.confirm_buy()
