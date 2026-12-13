"""Native pygame menus and locale support for Seed Mode."""

from contextlib import contextmanager
import ctypes
from functools import lru_cache, wraps
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import Localisation as loc


LANG_DIR = Path(__file__).with_name("lang")
MODE = "seed_mode"
SETTINGS = "seed_mode_settings"
ACHIEVEMENTS = "seed_mode_achievements"
HUD = "seed_mode_hud"
OPTIONS_FILENAME = "seedmode.json"


@lru_cache(maxsize=32)
def _translations(locale):
    if not locale or not all(char.isascii() and (char.isalnum() or char == "-") for char in locale):
        return {}
    try:
        result = json.loads((LANG_DIR / f"{locale}.json").read_text(encoding="utf-8"))
        return result if isinstance(result, dict) else {}
    except (OSError, ValueError):
        return {}


def _can_render(font, value):
    try:
        return all(metric is not None for metric in font.metrics(value))
    except (AttributeError, UnicodeError, ValueError):
        return value.isascii()


def label(view, key, **values):
    locale = loc.get_locale().replace("_", "-")
    for language in dict.fromkeys((locale, locale.lower(), locale.split("-")[0].lower(), "en")):
        template = _translations(language).get(key)
        if not isinstance(template, str):
            continue
        try:
            value = template.format(**values)
        except (KeyError, ValueError):
            continue
        if _can_render(view.font, value):
            return value
    return _translations("en")[key].format(**values)


def _read_options():
    try:
        settings = json.loads(Path(OPTIONS_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        settings = {}
    if not isinstance(settings, dict):
        settings = {}
    return {entry: type(settings.get(entry)) is bool and settings[entry]
            for entry in ("achievements", "show_seed")}


def _write_options(settings):
    path = Path(OPTIONS_FILENAME)
    file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                              prefix=".seedmode-", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(json.dumps(settings, indent=2) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _without_events(view, consumed):
    events = view.events
    view.events = [event for index, event in enumerate(events) if index not in consumed]
    try:
        yield
    finally:
        view.events = events


def _line(view, key, y, *, action=None, **values):
    view.draw_string(label(view, key, **values), view.screen, 0, y,
                     center=True, content_width=view.screen.get_width(),
                     mouse_content=action, pre_resolved=True)


def _clipboard(view, pygame, value=None):
    try:
        if not pygame.scrap.get_init():
            pygame.scrap.init()
        if value is None:
            data = pygame.scrap.get(pygame.SCRAP_TEXT)
            if data:
                return data.rstrip(b"\0").decode("utf-8", errors="replace")
        else:
            pygame.scrap.put(pygame.SCRAP_TEXT, value.encode("ascii") + b"\0")
            return True
    except (AttributeError, pygame.error, NotImplementedError):
        pass
    sdl = getattr(view, "sdl", None)
    if sdl is None:
        return "" if value is None else False
    if value is not None:
        sdl.SDL_SetClipboardText.argtypes = [ctypes.c_char_p]
        sdl.SDL_SetClipboardText.restype = ctypes.c_int
        return sdl.SDL_SetClipboardText(value.encode("ascii")) == 0
    sdl.SDL_GetClipboardText.restype = ctypes.c_void_p
    sdl.SDL_free.argtypes = [ctypes.c_void_p]
    pointer = sdl.SDL_GetClipboardText()
    try:
        return ctypes.string_at(pointer).decode("utf-8", errors="replace") if pointer else ""
    finally:
        if pointer:
            sdl.SDL_free(pointer)


def install(main, seed_mode):
    cls = main.PyGameView
    if getattr(cls, "_seed_mode_installed", False):
        return
    pygame = main.pygame

    def pressed(view, event, key):
        return event.type == pygame.KEYDOWN and event.key in view.key_binds[key]

    def selected(view, event, option):
        return event.type == pygame.MOUSEBUTTONDOWN and event.button == pygame.BUTTON_LEFT and any(
            action == option and rect.collidepoint(view.get_mouse_pos()) for rect, action in view.ui_rects
        )

    def open_prompt(view):
        view._seed_mode_prompt = True
        view._seed_mode_text = ""
        view._seed_mode_composition = ""
        view.examine_target = None
        pygame.key.start_text_input()

    def close_prompt(view):
        pygame.key.stop_text_input()
        view._seed_mode_prompt = False
        view.examine_target = MODE

    def start(view, raw_seed):
        state = seed_mode.SeedState(seed_mode.canonical_seed(raw_seed), **_read_options())
        with seed_mode.requesting_start(state):
            view.new_game()
        view.message += "\n\n" + label(view, "seed", code=state.code)

    cls.start_seed_mode = start

    def draw_prompt(view):
        view.screen.fill((0, 0, 0))
        view.ui_rects = []
        y = view.screen.get_height() // 2 - view.linesize * 4
        _line(view, "prompt", y)
        _line(view, "empty", y + view.linesize)
        box = pygame.Rect(view.screen.get_width() // 8, y + view.linesize * 3,
                          view.screen.get_width() * 3 // 4, view.linesize * 2)
        pygame.draw.rect(view.screen, (30, 33, 43), box)
        pygame.draw.rect(view.screen, (130, 140, 171), box, 2)
        pygame.key.set_text_input_rect(box)
        value = view._seed_mode_text + view._seed_mode_composition
        value = "".join(char if _can_render(view.font, char) else "?" for char in value[-256:])
        while value and view.font.size(value + "|")[0] > box.width - 16:
            value = value[1:]
        view.draw_string(value + "|", view.screen, box.x + 8, box.y + view.linesize // 2,
                         pre_resolved=True, cache_ok=False)
        _line(view, "start", box.bottom + view.linesize, action="seed_mode_start")
        _line(view, "back", box.bottom + view.linesize * 2, action="seed_mode_back")

    def process_prompt(view):
        for event in view.events:
            if event.type == pygame.TEXTINPUT:
                view._seed_mode_text += event.text
                view._seed_mode_composition = ""
            elif event.type == pygame.TEXTEDITING:
                view._seed_mode_composition = event.text
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_BACKSPACE:
                view._seed_mode_text = view._seed_mode_text[:-1]
            elif (event.type == pygame.KEYDOWN and event.key == pygame.K_v
                  and getattr(event, "mod", 0) & pygame.KMOD_CTRL):
                view._seed_mode_text += _clipboard(view, pygame)
            elif (selected(view, event, "seed_mode_start") or
                  (event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER)
                   and not view._seed_mode_composition)):
                close_prompt(view)
                start(view, view._seed_mode_text)
                return
            elif (selected(view, event, "seed_mode_back") or
                  (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)):
                close_prompt(view)
                return

    original_mode_draw = cls.draw_pick_mode

    @wraps(original_mode_draw)
    def draw_pick_mode(view):
        if getattr(view, "_seed_mode_prompt", False):
            return draw_prompt(view)
        draw = view.draw_string
        normal = main.GAME_MODE_NORMAL
        row_y = None

        def insert(value, surface, x, y, *args, **kwargs):
            nonlocal row_y
            option = kwargs.get("mouse_content")
            if surface is view.screen:
                if option == normal:
                    row_y = y
                elif row_y is not None and y > row_y:
                    y += view.linesize
            draw(value, surface, x, y, *args, **kwargs)
            if option == normal:
                draw(label(view, "mode"), surface, x, y + view.linesize,
                     mouse_content=MODE, pre_resolved=True)

        existing = view.__dict__.get("draw_string")
        view.draw_string = insert
        try:
            return original_mode_draw(view)
        finally:
            if existing is None:
                del view.draw_string
            else:
                view.draw_string = existing

    original_mods_draw = cls.draw_mods_menu

    @wraps(original_mods_draw)
    def draw_mods_menu(view):
        mod = view.mods_menu_catalog_by_name.get("SeedMode")
        if view.examine_target != "SeedMode" or mod is None:
            return original_mods_draw(view)
        original_description = mod["description"]
        mod["description"] = label(view, "description")
        try:
            return original_mods_draw(view)
        finally:
            mod["description"] = original_description

    original_mode_input = cls.process_pick_mode_input

    @wraps(original_mode_input)
    def process_pick_mode_input(view):
        if getattr(view, "_seed_mode_prompt", False):
            return process_prompt(view)
        consumed = set()
        for index, event in enumerate(view.events):
            target = view.examine_target
            if selected(view, event, MODE) or (target == MODE and pressed(view, event, main.KEY_BIND_CONFIRM)):
                view.play_sound("menu_confirm")
                open_prompt(view)
                return
            if pressed(view, event, main.KEY_BIND_DOWN) and target in (main.GAME_MODE_NORMAL, MODE):
                view.examine_target = MODE if target == main.GAME_MODE_NORMAL else main.GAME_MODE_TRIALS
            elif pressed(view, event, main.KEY_BIND_UP) and target in (main.GAME_MODE_TRIALS, MODE):
                view.examine_target = MODE if target == main.GAME_MODE_TRIALS else main.GAME_MODE_NORMAL
            else:
                continue
            view.play_sound("menu_confirm")
            consumed.add(index)
        with _without_events(view, consumed):
            return original_mode_input(view)

    original_options_entries = cls.get_options_entries

    @wraps(original_options_entries)
    def options_entries(view):
        return [*original_options_entries(view), SETTINGS]

    original_options_draw = cls.draw_options_menu

    @wraps(original_options_draw)
    def draw_options(view):
        if not getattr(view, "_seed_mode_settings_open", False):
            original_options_draw(view)
            y = max((rect.bottom for rect, _ in view.ui_rects), default=view.screen.get_height() // 2)
            view.draw_string(label(view, "settings"), view.screen, view.options_menu_x, y,
                             mouse_content=SETTINGS, pre_resolved=True)
            return
        view.screen.fill((0, 0, 0))
        view.ui_rects = []
        y = view.screen.get_height() // 2 - view.linesize * 3
        _line(view, "settings", y)
        settings = view._seed_mode_settings
        current = seed_mode.seed_state(view.game)
        for offset, action, key in ((2, ACHIEVEMENTS, "achievements"), (3, HUD, "show_seed")):
            enabled = getattr(current, key) if current is not None else settings[key]
            _line(view, key, y + view.linesize * offset, action=action,
                  status=label(view, "on" if enabled else "off"))
        _line(view, "back", y + view.linesize * 5, action="seed_mode_back")
        if getattr(view, "_seed_mode_settings_error", False):
            _line(view, "settings_error", y + view.linesize * 6)

    original_options_input = cls.process_options_input

    @wraps(original_options_input)
    def process_options(view):
        choices = (ACHIEVEMENTS, HUD, "seed_mode_back")
        if not getattr(view, "_seed_mode_settings_open", False):
            if any(selected(view, event, SETTINGS) or
                   (view.examine_target == SETTINGS and pressed(view, event, main.KEY_BIND_CONFIRM))
                   for event in view.events):
                view._seed_mode_settings_open = True
                view._seed_mode_settings = _read_options()
                view._seed_mode_settings_error = False
                view.examine_target = choices[0]
                view.play_sound("menu_confirm")
                return
            return original_options_input(view)
        for event in view.events:
            target = view.examine_target
            for option in choices:
                if selected(view, event, option):
                    target = option
                    break
            else:
                if pressed(view, event, main.KEY_BIND_ABORT):
                    target = choices[-1]
                elif pressed(view, event, main.KEY_BIND_DOWN) or pressed(view, event, main.KEY_BIND_UP):
                    offset = 1 if pressed(view, event, main.KEY_BIND_DOWN) else -1
                    index = choices.index(target) if target in choices else 0
                    view.examine_target = choices[(index + offset) % len(choices)]
                    continue
                elif not pressed(view, event, main.KEY_BIND_CONFIRM):
                    continue
            if target == choices[-1]:
                view._seed_mode_settings_open = False
                view.examine_target = SETTINGS
                return
            if target not in choices:
                continue
            key = "achievements" if target == ACHIEVEMENTS else "show_seed"
            current = seed_mode.seed_state(view.game)
            settings = view._seed_mode_settings
            value = not (getattr(current, key) if current is not None else settings[key])
            try:
                _write_options({**settings, key: value})
            except OSError:
                view._seed_mode_settings_error = True
                continue
            settings[key] = value
            if current is not None:
                setattr(current, key, value)
            view.examine_target = target
            view._seed_mode_settings_error = False
            view.play_sound("menu_confirm")

    original_new_game = cls.new_game
    original_abandon = cls.confirm_abandon

    @wraps(original_new_game)
    def new_game(view, *args, **kwargs):
        with seed_mode.recording_loss_for(seed_mode.saved_run_state()):
            return original_new_game(view, *args, **kwargs)

    @wraps(original_abandon)
    def abandon(view, *args, **kwargs):
        with seed_mode.recording_loss_for(seed_mode.saved_run_state()):
            return original_abandon(view, *args, **kwargs)

    original_gameover_draw = cls.draw_gameover

    @wraps(original_gameover_draw)
    def draw_gameover(view):
        original_gameover_draw(view)
        state = seed_mode.seed_state(view.game)
        view._seed_mode_copy_rect = None
        if state is None or view.gameover_tiles is None or view.gameover_tiles:
            return
        y = view.screen.get_height() - view.linesize * 4
        _line(view, "seed", y, code=state.code)
        key = getattr(view, "_seed_mode_copy_status", None) or "copy"
        caption = label(view, key)
        width = view.font.size(caption)[0]
        view._seed_mode_copy_rect = pygame.Rect(
            (view.screen.get_width() - width) // 2, y + view.linesize, width, view.linesize
        )
        _line(view, key, y + view.linesize, action="seed_mode_copy")

    original_level_input = cls.process_level_input

    @wraps(original_level_input)
    def process_level(view):
        rect = getattr(view, "_seed_mode_copy_rect", None)
        state = seed_mode.seed_state(view.game)
        if not rect or state is None:
            return original_level_input(view)
        consumed = set()
        for index, event in enumerate(view.events):
            if ((event.type == pygame.KEYDOWN and event.key == pygame.K_c) or
                (event.type == pygame.MOUSEBUTTONDOWN and event.button == pygame.BUTTON_LEFT
                 and rect.collidepoint(view.get_mouse_pos()))):
                view._seed_mode_copy_status = "copied" if _clipboard(view, pygame, state.code) else "copy_error"
                consumed.add(index)
        with _without_events(view, consumed):
            return original_level_input(view)

    original_portal_draw = cls.draw_examine_portal

    @wraps(original_portal_draw)
    def draw_examine_portal(view):
        with seed_mode.portal_preview(view.examine_target):
            return original_portal_draw(view)

    original_character_draw = cls.draw_character

    @wraps(original_character_draw)
    def draw_character(view):
        original_character_draw(view)
        state = seed_mode.seed_state(view.game)
        if state is not None and state.show_seed and view.gameover_frames < 8:
            surface = view.character_display
            line = label(view, "seed", code=state.code)
            x = view.border_margin
            y = surface.get_height() - view.linesize - view.border_margin
            width = view.font.size(line)[0] + 8
            surface.fill((0, 0, 0), pygame.Rect(x, y, width, view.linesize))
            view.draw_string(line, surface, x + 4, y, pre_resolved=True)

    original_title = cls.return_to_title

    @wraps(original_title)
    def return_to_title(view):
        view._seed_mode_copy_status = None
        view._seed_mode_copy_rect = None
        return original_title(view)

    cls.draw_pick_mode = draw_pick_mode
    cls.draw_mods_menu = draw_mods_menu
    cls.process_pick_mode_input = process_pick_mode_input
    cls.get_options_entries = options_entries
    cls.draw_options_menu = draw_options
    cls.process_options_input = process_options
    cls.new_game = new_game
    cls.confirm_abandon = abandon
    cls.draw_gameover = draw_gameover
    cls.process_level_input = process_level
    cls.draw_examine_portal = draw_examine_portal
    cls.draw_character = draw_character
    cls.return_to_title = return_to_title
    cls._seed_mode_installed = True
