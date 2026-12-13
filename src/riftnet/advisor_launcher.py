"""Launch Rift Wizard 3 in-process with an isolated, persistent play directory."""

from contextlib import contextmanager
import importlib
import math
import os
from pathlib import Path
import stat
import sys
from types import ModuleType

from .adapter import EngineError, _load_engine
from .gui import _link_assets, _load_view


DEFAULT_WORKSPACE = Path(__file__).resolve().parents[2] / "play"
_SEED_SETTINGS = ("key_binds", "sound_volume", "music_volume", "window_mode", "windowed_size",
                  "lang", "enabled_mods", "spell_speed")


def _prepare_workspace(workspace, installation, *, allow_local_mods=False):
    install = installation.path.resolve()
    if workspace.is_relative_to(install) or install.is_relative_to(workspace):
        raise ValueError("Choose an advisor workspace separate from the game installation.")
    workspace.mkdir(parents=True, exist_ok=True)
    linked = {"rl_data", "mods"}
    # A pre-existing save or options junction must not redirect native writes into the install.
    pending = [workspace]
    while pending:
        directory = pending.pop()
        for path in directory.iterdir():
            if directory == workspace and path.name in linked:
                continue
            info = path.lstat()
            if path.is_symlink() or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError(f"Advisor writable workspace contains a link: {path}")
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif info.st_nlink > 1:
                raise ValueError(f"Advisor writable workspace contains a hard-linked file: {path}")
    for name in sorted(linked):
        target, source = workspace / name, install / name
        if os.path.lexists(target):
            local_mods = name == "mods" and target.resolve() == target and (allow_local_mods or not source.exists())
            if not target.is_dir() or (target.resolve() != source.resolve() and not local_mods):
                raise ValueError(f"Unexpected advisor asset directory: {target}")
        elif source.is_dir() or name == "rl_data":
            _link_assets(workspace, installation, name)
        else:
            target.mkdir()


def _seed_options(ui, installation, workspace):
    source = installation.path / "options2.dat"
    target = workspace / source.name
    if target.exists() or not source.is_file():
        return
    with source.open("rb") as file:
        installed = ui["pickle"].load(file)
    options = {key: installed[key] for key in _SEED_SETTINGS if key in installed}
    with target.open("xb") as file:
        ui["pickle"].dump(options, file)


def _configure_mod_menu(view, ui):
    actions = view.get_mod_menu_actions
    workshop = {ui["MOD_MENU_BROWSE"], ui["MOD_MENU_UPLOAD"]}

    def workshop_offline(*_):
        view.mods_menu_status = "Workshop is unavailable in Rift Advisor."

    def restart():
        view.save_options()
        print("Relaunch Rift Advisor to apply the updated mod settings.")
        view.running = False

    view.get_mod_menu_actions = lambda: [action for action in actions() if action not in workshop]
    view.open_mod_upload_picker = view.launch_mod_uploader = workshop_offline
    view.restart_modded_game = restart


@contextmanager
def advisor_view(installation, checkpoint, workspace=None, *, top_k=5, greedy=False, speed=0.3, no_mods=False,
                 start_stats=None, seed_mode=None, enable_seed_mode=True, prior_weight=None):
    if speed <= 0 or not math.isfinite(speed):
        raise ValueError("--speed must be a finite positive number of seconds.")
    if prior_weight is not None and not 0 <= prior_weight <= 1:
        raise ValueError("prior_weight must be between 0 and 1")
    if seed_mode is not None and not enable_seed_mode:
        raise ValueError("--seed-mode cannot be combined with --no-seed-mode.")
    load_seed = enable_seed_mode or seed_mode is not None
    workspace = (workspace or DEFAULT_WORKSPACE).resolve()
    checkpoint = checkpoint.resolve(strict=True)
    start_stats = start_stats.resolve() if start_stats is not None else None
    _prepare_workspace(workspace, installation, allow_local_mods=load_seed)
    cwd, args, bytecode = Path.cwd(), sys.argv, sys.dont_write_bytecode
    engine_path = str(installation.path)
    module = ModuleType("RiftWizard3")
    if module.__name__ in sys.modules:
        raise EngineError("The native Rift Wizard view is already loaded. Start a fresh process.")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    pygame = None
    try:
        os.chdir(workspace)
        sys.dont_write_bytecode = True
        sys.argv = [str(workspace / "RiftWizard3.py")]
        sys.path.insert(0, engine_path)
        # Load pygame's SDL library before the engine imports tcod on Windows.
        pygame = importlib.import_module("pygame")
        engine = _load_engine(installation)
        from .advisor_gui import AdvisorView
        from .advisor_start import load_start_stats

        stats = load_start_stats(start_stats)
        sys.modules[module.__name__] = module
        ui = _load_view(installation, workspace, module)
        _seed_options(ui, installation, workspace)
        ui["can_enable_cheats"] = False
        ui["cheats_enabled"] = False
        startup_options = ui["load_saved_options"]()
        if not no_mods:
            ui["ModHandler"].load_mods(startup_options["enabled_mods"])
            for error in ui["ModHandler"].get_load_errors():
                print(f"Rift Advisor mod: {error}", file=sys.stderr)
        if load_seed:
            from .seed_mode import load_seed_mode

            load_seed_mode(module)
        for tag in ui["Tags"]:
            ui["tooltip_colors"].setdefault(tag.name.lower(), tag.color)
        ui["make_bestiary"]()
        ui["set_visual_mode"](True)
        ui["can_enable_cheats"] = ui["cheats_enabled"] = False
        view = ui["main_view"] = ui["PyGameView"]()
        _configure_mod_menu(view, ui)
        hooks = AdvisorView(view, ui, engine, checkpoint, workspace, top_k=top_k, greedy=greedy, speed=speed,
                            start_stats=stats, prior_weight=prior_weight)
        with hooks.installed():
            if seed_mode is not None:
                # The native start can take a screenshot before run() initializes these.
                view.mouse_dx = view.mouse_dy = 0
                view.mouse_pos = view.get_mouse_pos()
                view.start_seed_mode(seed_mode)
            yield view, hooks
    finally:
        if pygame is not None:
            pygame.quit()
        sys.modules.pop(module.__name__, None)
        sys.path.remove(engine_path)
        sys.argv = args
        sys.dont_write_bytecode = bytecode
        os.chdir(cwd)


def launch(installation, checkpoint, *, workspace=None, top_k=5, greedy=False, speed=0.3, no_mods=False,
           start_stats=None, seed_mode=None, enable_seed_mode=True, prior_weight=None):
    with advisor_view(installation, checkpoint, workspace, top_k=top_k, greedy=greedy,
                      speed=speed, no_mods=no_mods, start_stats=start_stats, seed_mode=seed_mode,
                      enable_seed_mode=enable_seed_mode, prior_weight=prior_weight) as (view, hooks):
        view.run()
        return {"workspace": str(hooks.workspace), "advisor_actions": hooks.actions_taken}
