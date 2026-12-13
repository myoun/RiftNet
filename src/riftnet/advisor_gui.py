"""Pygame hooks for the live advisor. The launcher and future mods can share these hooks."""

from contextlib import contextmanager
from functools import partial
from pathlib import Path
import random
import sys
from time import monotonic

from .adapter import (CRAFT_ACTIONS, SHRINE_ACTIONS, SHRINE_PAGE_SIZE, Action, CraftSelection,
                      EngineError, SHOP_ACTIONS, craft_components, decode, shrine_options, shop_item)
from .advisor import (AdvisorPolicy, LiveAdvisorState, action_label, load_checkpoint,
                      model_observation_options)
from .advisor_start import rank_starting_spells
from .gui import _send_action, _send_craft, _send_reroll, _send_shrine


DELAYS = (0.1, 0.3, 1.0)
_PHASES = {
    "combat": ("Combat", "전투"), "travel": ("Travel", "이동"),
    "deploy": ("Deployment", "배치"), "shop": ("Shop", "쇼핑"),
    "rift": ("Rift choice", "균열 선택"), "shrine": ("Shrine", "신전"),
    "craft": ("Craft components", "제작 재료 선택"),
    "start": ("Choose a starting spell", "시작 주문 선택"),
    "unsupported": ("Untrained mode (trial or mutators)", "학습 안 된 모드 (시험·변형)"),
}


class AdvisorView:
    def __init__(self, view, ui, engine, checkpoint, workspace, *, top_k=5, greedy=False, speed=0.3,
                 start_stats=None, prior_weight=None):
        self.view, self.ui, self.engine = view, ui, engine
        self.checkpoint, self.workspace = checkpoint, workspace
        self.policy = AdvisorPolicy(load_checkpoint(checkpoint, workspace), top_k)
        self.greedy = greedy
        self.rng = random.Random()
        self.delay = speed
        self.next_action = 0.0
        self.autoplay = False
        self.visible = True
        self.status = ""
        self.state = None
        self.game = None
        self.actions_taken = 0
        self.fonts = {}
        self._craft_key = self._craft = None
        self._shop_hint = None
        self._advisor_step = False
        self.start_stats = start_stats
        self.prior_weight = prior_weight
        self._reset_start_advice()

    @property
    def hotkeys(self):
        pg = self.ui["pygame"]
        keys = (pg.K_F6, pg.K_F7, pg.K_F8, pg.K_F9, pg.K_F10)
        model = self.policy.model
        return (pg.K_F5, *keys) if model.build_choice and not model.shop_anytime else keys

    def _warn_key_collisions(self):
        pg = self.ui["pygame"]
        for bind, keys in self.view.key_binds.items():
            for key in self.hotkeys:
                if key in keys:
                    name = self.ui.get("key_names", {}).get(bind, bind)
                    print(f"Rift Advisor: {pg.key.name(key).upper()} is also bound to {name}.",
                          file=sys.stderr)

    @contextmanager
    def installed(self):
        """Wrap the native view for the duration of its run."""
        view = self.view
        portal_type = self.engine.Level.Portal
        enter = portal_type.on_player_enter
        draw, level_input, shop_input, confirm, close, page_adjust, page_reset = (
            view.draw_screen, view.process_level_input, view.process_shop_input,
            view.confirm_buy, view.close_shop, view.shop_page_adjust, view.reset_shop_page)
        self._warn_key_collisions()

        def portal_enter(portal, player):
            # Equivalent to binding the other entries, scoped to advisor-driven turns and this realm.
            # No portal instance acquires an override that could be persisted in a save.
            target = self.state.chosen_rift if self.state is not None else None
            if ((self.autoplay or self._advisor_step) and target is not None and view.game is self.game
                    and player is view.game.p1 and portal.level is view.game.cur_level
                    and not portal.locked and target != (portal.x, portal.y)):
                return
            return enter(portal, player)

        def draw_screen():
            if view.state not in (self.ui["STATE_LEVEL"], self.ui["STATE_SHOP"]):
                self._hotkeys()
            if not view.window_minimized:
                self._draw()
            return draw()

        def confirm_buy():
            game, item = view.game, view.chosen_purchase
            kind = None
            shop = game.cur_level.cur_shop
            repeatable = (self.state is not None and self.state.shrines and shop
                          and getattr(shop, "stage", 1) > 1 and getattr(shop, "max_purchases", 1) > 1)
            if self.state is not None and game is self.game and not game.cur_level.cur_shop:
                if isinstance(item, self.ui["Equipment"]):
                    kind = "craft"
                elif isinstance(item, self.ui["Upgrade"]):
                    kind = "buy_upgrade"
                elif isinstance(item, self.ui["Spell"]):
                    kind = "buy_spell"
            result = confirm()
            if repeatable and shop in game.cur_level.props:
                # The native confirm screen closes the shop. A reusable staged shrine
                # returns to its first stage in the policy environment.
                shop.regress_stage(game.p1)
                shop._riftnet_page = 0
                view.open_shop(self.ui["SHOP_TYPE_SHOP"])
            if kind is not None:
                self.state.note_action(Action(kind))
            return result

        def close_shop():
            selection = self._native_craft() if self.state and self.state.craft_choice else None
            shop = view.game.cur_level.cur_shop if self._in_shop("SHOP_TYPE_SHOP") else None
            result = close()
            if selection is not None:
                self.state.note_action(Action("craft_cancel"))
            if shop is not None:
                shop._riftnet_page = 0
            return result

        def shop_page_adjust(change):
            old_page = view.shop_page
            result = page_adjust(change)
            if (view.shop_page != old_page and self.state and self.state.shrines
                    and self._in_shop("SHOP_TYPE_SHOP")):
                shop = view.game.cur_level.cur_shop
                if shop and view.examine_target in shop.items:
                    shop._riftnet_page = shop.items.index(view.examine_target) // SHRINE_PAGE_SIZE
            return result

        def reset_shop_page():
            if self._in_shop("SHOP_TYPE_SHOP") and (shop := view.game.cur_level.cur_shop):
                shop._riftnet_page = 0
            return page_reset()

        view.draw_screen = draw_screen
        view.process_level_input = partial(self._input, level_input)
        view.process_shop_input = partial(self._input, shop_input)
        view.confirm_buy = confirm_buy
        view.close_shop = close_shop
        view.shop_page_adjust = shop_page_adjust
        view.reset_shop_page = reset_shop_page
        portal_type.on_player_enter = portal_enter
        try:
            yield self
        finally:
            view.draw_screen, view.process_level_input = draw, level_input
            view.process_shop_input, view.confirm_buy = shop_input, confirm
            view.close_shop, view.shop_page_adjust = close, page_adjust
            view.reset_shop_page = page_reset
            portal_type.on_player_enter = enter

    def _reload(self):
        # Keep serving advice from the current weights if a writer is midway through saving.
        try:
            model = load_checkpoint(self.checkpoint, self.workspace)
        except EngineError as exc:
            print(f"Rift Advisor: {exc}", file=sys.stderr)
            self.status = "reload_error"
            return
        if self.state and self.state.options != model_observation_options(model):
            self.state = None
        self.policy = AdvisorPolicy(model, self.policy.top_k)
        self._reset_start_advice()
        self.status = "reloaded"

    def _hotkeys(self):
        view, pg = self.view, self.ui["pygame"]
        remaining, pressed = [], set()
        for event in view.events:
            if event.type == pg.KEYDOWN and event.key in self.hotkeys:
                pressed.add(event.key)
                view.repeat_keys.pop(event.key, None)
            else:
                remaining.append(event)
        view.events = remaining
        shop, once, auto, speed, overlay, reload = pg.K_F5, pg.K_F6, pg.K_F7, pg.K_F8, pg.K_F9, pg.K_F10
        if auto in pressed:
            self.autoplay = not self.autoplay
            self.next_action = monotonic() + self.delay
            view.path = []
        if any(event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE for event in remaining):
            self.autoplay = False
        if speed in pressed:
            self.delay = next((delay for delay in DELAYS if delay > self.delay + 1e-9), DELAYS[0])
            self.next_action = monotonic() + self.delay
        if overlay in pressed:
            self.visible = not self.visible
        if reload in pressed:
            self._reload()
        return once in pressed, shop in pressed

    def _live_phase(self, *, attach):
        game = self.view.game
        if game is not self.game:
            self.game, self.state = game, None
            self._craft_key = self._craft = self._shop_hint = None
            self._advisor_step = False
            self._reset_start_advice()
        if not game:
            return None
        if game.trial_name or any(type(mutator).__name__ != "BonusComponentTagAppearance"
                                  for mutator in game.mutators):
            return "unsupported"
        if (not game.p1.spells and self.state is None and not hasattr(game, "_riftnet_shop_catalogs")
                and game.level_num == 1 and not (game.level_cleared or game.deploying or game.gameover)
                and not game.cur_level.cur_shop):
            return "start"
        self._start_work = None
        if self.state is None and attach:
            self.state = LiveAdvisorState(game, self.engine, self.policy.model,
                                          craft_selection=self._native_craft, prior_weight=self.prior_weight)
        if self.state is not None and attach:
            self.state.sync()
        return "shrine" if game.cur_level.cur_shop else self.state.phase if self.state else None

    def _ready(self):
        view, ui = self.view, self.ui
        game = view.game
        if (not game or not view.running or game.gameover or game.victory or not game.is_awaiting_input()
                or game.cur_level.active_spells or game.victory_evt or view.window_minimized
                or not view.can_execute_inputs()):
            return False
        if view.state == ui["STATE_LEVEL"]:
            if view.effects or view.effect_queue:
                return False
            for unit in view.get_display_level().units:
                anim = unit.Transform_Anim if unit.transform_asset else unit.Anim
                if unit.transform_flicker_frames or (anim and anim.anim == ui["ANIM_ATTACK"] and not unit.channeling):
                    return False
            return True
        return view.state == ui["STATE_SHOP"] and not (
            view.craft_animation_playing or view.is_list_only_shop())

    def _advice(self, korean, shopping=None):
        observation, mask = self.state.snapshot(shopping)
        label = partial(action_label, self.game, korean=korean, translate=self.ui["resolve_text"])
        return self.policy.advise(observation, mask, label,
                                  key=(self.state, self.state.revision, korean, shopping))

    def _views(self, korean):
        """Return the main ranking and any legacy shop advice with its training-phase flag."""
        if self.autoplay or self.state.shop_anytime or self.state.phase in ("craft", "shrine"):
            return self._advice(korean), None, True
        state, view, ui = self.state, self.view, self.ui
        shop, trained = None, False
        if state.build_choice and not self.game.cur_level.cur_shop:
            trained = state.shop_moment
            if trained or view.state == ui["STATE_SHOP"]:
                shop = self._advice(korean, True)
                trained = trained and state.shop_moment  # nothing affordable ends the moment
                if shop and shop.ranked[0].action.kind not in SHOP_ACTIONS:
                    shop = None  # nothing affordable: the mask fell back to play decisions
        main = self._advice(korean, False)
        if view.state == ui["STATE_SHOP"] and shop:
            main = shop
        return main, shop, trained

    def _input(self, native):
        view = self.view
        once, shop_once = self._hotkeys()
        ready = self._ready()
        game = view.game
        phase = self._live_phase(attach=bool(game and game.is_awaiting_input()))
        if phase not in (None, "start", "unsupported") and not (game.gameover or game.victory):
            pg, ui = self.ui["pygame"], self.ui
            aborting = any(event.type == pg.KEYDOWN and event.key in view.key_binds[ui["KEY_BIND_ABORT"]]
                           for event in view.events)
            if aborting:
                self.autoplay = False
            if ready and not aborting:
                automatic = self.autoplay and monotonic() >= self.next_action
                trained_shrine = phase != "shrine" or self.state.shrines
                if not trained_shrine and automatic and self._in_shop("SHOP_TYPE_SHOP"):
                    view.close_shop()
                    self.next_action = monotonic() + self.delay
                    return
                if trained_shrine and (once or shop_once or automatic):
                    main, shop, _ = self._views(self._korean())
                    advice = main if once or automatic else shop
                    if advice and (once or automatic or advice.ranked[0].action.kind != "shop_done"):
                        sampled = automatic and not once and not self.greedy
                        slot = advice.sample(self.rng) if sampled else advice.ranked[0].slot
                        if self.execute(slot):
                            self.actions_taken += 1
                            self.next_action = monotonic() + self.delay
                            return
            taking_input = view.state == ui["STATE_LEVEL"] or phase in ("shop", "shrine", "craft")
            if self.autoplay and taking_input and not view.is_list_only_shop():
                # Let the native lockout age without letting input submit a turn.
                if view.cast_fail_frames:
                    view.cast_fail_frames -= 1
                return

        was_waiting = game is not None and game.is_awaiting_input()
        if was_waiting:
            self._advisor_step = False
        result = native()
        if (self.state is not None and view.game is game and was_waiting
                and not game.is_awaiting_input()):
            self.state.note_combat()
        return result

    def _in_shop(self, kind):
        return self.view.state == self.ui["STATE_SHOP"] and self.view.shop_type == self.ui[kind]

    def _native_craft(self):
        view = self.view
        if not self._in_shop("SHOP_TYPE_COMPONENT_SELECTION") or not view.shop_craft_remaining_tags:
            self._craft_key = self._craft = None
            return None
        item = view.shop_craft_equipment
        components = tuple(view.game.p1.components)
        picked = tuple(view.shop_craft_component_ingredients)
        key = item, components, picked
        if key != self._craft_key:
            selection = CraftSelection(view.game, self.engine, item)
            for component in picked:
                selection.pick(components.index(component))
            self._craft_key, self._craft = key, selection
        return self._craft

    def execute(self, slot):
        """Translate a still-legal slot through the native UI."""
        view, ui, state = self.view, self.ui, self.state
        if state is None or view.game is not self.game or not self._ready():
            return False
        if not 0 <= slot < len(state._mask):
            return False
        action = decode(slot)
        kind = action.kind
        shopping = kind in SHOP_ACTIONS
        # Shopping is allowed at any time, as in the game; check against the matching view.
        _, mask = state.snapshot(shopping)
        if not mask[slot]:
            return False
        if kind in CRAFT_ACTIONS:
            allowed = self._in_shop("SHOP_TYPE_COMPONENT_SELECTION")
        elif kind in SHRINE_ACTIONS and kind != "shrine_open":
            allowed = self._in_shop("SHOP_TYPE_SHOP")
        else:
            allowed = view.state == ui["STATE_LEVEL"] or (shopping and view.state == ui["STATE_SHOP"])
        if not allowed:
            return False
        view.path = []
        view.fast_forward = False
        if kind in SHRINE_ACTIONS:
            _send_shrine(view, ui, self.engine, action)
            if kind in ("shrine_prev", "shrine_next"):
                shop = self.game.cur_level.cur_shop
                index = shop._riftnet_page * SHRINE_PAGE_SIZE
                view.shop_page = index // view.get_shop_rows_per_page()
                view.examine_target = shop.items[index]
            state.note_action(action)
        elif kind in CRAFT_ACTIONS:
            _send_craft(view, ui, action)
        elif kind == "reroll_rifts":
            _send_reroll(view, ui)
            state.note_action(action)
        elif shopping:
            if not self._execute_shop(action):
                return False
            if kind == "shop_done":
                state.note_action(action)
        else:
            if kind in ("move", "pass"):
                view.cur_spell = None
                view.cur_spell_target = None
                view.targetable_tiles = None
            if kind in ("move", "cast", "pass"):
                self._advisor_step = True
            if kind != "choose_rift":
                _send_action(view, ui["Point"], self.engine, action)
            state.note_action(action)
        return True

    def _execute_shop(self, action):
        view, ui, game = self.view, self.ui, self.game
        if action.kind == "craft" and not self.state.craft_choice:
            item = shop_item(game, action)
            components = craft_components(game, self.engine, item)
            if components is None:
                return False
        if view.state == ui["STATE_SHOP"]:
            view.leave_shop_context()
            view.close_shop()
            view.state = ui["STATE_LEVEL"]
        if action.kind == "shop_done":
            return True
        if action.kind == "craft" and self.state.craft_choice:
            _send_craft(view, ui, action)
            return True
        item = shop_item(game, action)
        if action.kind == "craft":
            view.open_shop(ui["SHOP_TYPE_COMPONENT_SELECTION"], equipment=item)
            view.shop_craft_component_ingredients = components
        elif action.kind == "buy_upgrade":
            view.open_shop(ui["SHOP_TYPE_SPELL_UPGRADES"], spell=game.p1.spells[action.spell])
        else:
            view.open_shop(ui["SHOP_TYPE_SPELLS"])
        view.chosen_purchase = item
        view.confirm_buy()
        return True

    def _korean(self):
        return self.ui["loc"].get_locale().split("-", 1)[0] == "ko"

    def _font(self, korean, size):
        key = korean, size
        if key not in self.fonts:
            pg = self.ui["pygame"]
            font = Path("mods") / "RW3KoreanSanzuRiverr" / "NanumGothic-Bold.ttf"
            if korean and font.is_file():
                self.fonts[key] = pg.font.Font(str(font), size)
            elif korean:
                self.fonts[key] = pg.font.SysFont(("malgungothic", "notosanscjkkr", "gulim"), size)
            else:
                self.fonts[key] = pg.font.Font(None, size)
        return self.fonts[key]

    def _reset_start_advice(self):
        self._start_work = self._start_ranking = None
        self._start_error = False

    def _advance_start_advice(self):
        if self._start_ranking is not None or self._start_error:
            return
        if self._start_work is None:
            # Let the first calculation message draw before capturing the board.
            self._start_work = rank_starting_spells(self.game, self.engine, self.policy, self.start_stats,
                                                    prior_weight=self.prior_weight)
            return
        try:
            next(self._start_work)
        except StopIteration as done:
            self._start_ranking = done.value
            self._start_work = None
        except Exception as exc:
            self._start_error = True
            self._start_work = None
            print(f"Rift Advisor: Could not rank starting spells: {exc}", file=sys.stderr)

    def _start_lines(self, korean):
        language = int(korean)
        if self._start_error:
            text = ("Starting spell advice unavailable", "시작 주문 추천을 불러올 수 없음")[language]
            return [(text, (255, 215, 131))]
        if self._start_ranking is None:
            text = ("Calculating starting spells…", "시작 주문 계산 중…")[language]
            return [(text, (156, 184, 202))]
        if not self._start_ranking:
            text = ("No affordable starting spells", "구매 가능한 시작 주문 없음")[language]
            return [(text, (156, 184, 202))]
        header = (("Long value", "장기 가치") if self.policy.model.long_value else ("Model value", "모델 가치"))
        text = header[language]
        if self.start_stats is not None:
            text += ("  |  Eval mean realm", "  |  평가 평균 층")[language]
        lines = [(text, (207, 223, 235))]
        for rank, entry in enumerate(self._start_ranking, 1):
            scores = f"{entry.value:+.3f}"
            if self.start_stats is not None:
                mean = "—" if entry.mean_realm is None else f"{entry.mean_realm:.2f}"
                scores += f"  |  {mean}"
            name = self.ui["resolve_text"](entry.name)
            lines.append((f"{rank:>2}   {scores}   {name}",
                          (121, 242, 203) if rank == 1 else (222, 233, 240)))
        return lines

    def _draw(self):
        view, ui = self.view, self.ui
        if not self.visible or view.state not in (ui["STATE_LEVEL"], ui["STATE_SHOP"]):
            return
        ready = self._ready()
        phase = self._live_phase(attach=ready)
        if phase is None:
            return
        korean = self._korean()
        language = int(korean)
        advice = shop = None
        trained = False
        untrained_shrine = phase == "shrine" and not self.policy.model.shrines
        if ready and phase not in ("start", "unsupported") and not untrained_shrine:
            advice, shop, trained = self._views(korean)
            # Building the mask can end a shop phase with nothing affordable; show the phase it used.
            phase = self.state.phase
            if phase == "shop" and not self.autoplay:
                phase = "travel" if self.game.level_cleared else "combat"
        if advice and view.state == ui["STATE_LEVEL"]:
            self._draw_marks(advice, korean)
        elif advice and phase in ("shrine", "craft"):
            self._draw_shop_hint(advice.ranked[0], korean)
        else:
            self._shop_hint = None
        mode = ("Auto", "자동")[language]
        enabled = (("off", "꺼짐"), ("on", "켜짐"))[self.autoplay][language]
        lines = [("Rift Advisor", (232, 249, 255)),
                 (f"{_PHASES[phase][language]}  ·  {mode} {enabled}  ·  {self.delay:g}s", (207, 223, 235)),
                 (self.checkpoint.name, (156, 184, 202))]
        seed_state = getattr(self.game, "_seed_mode", None)
        if seed_state is not None:
            seed_label = ("Seed", "시드")[language]
            lines.append((f"{seed_label} {seed_state.code}", (156, 184, 202)))
        if phase == "start":
            if self.game.is_awaiting_input():
                self._advance_start_advice()
            lines.extend(self._start_lines(korean))
        if untrained_shrine:
            lines.append((("Untrained choice (shrine)", "학습 안 된 선택 (신전)")[language], (255, 215, 131)))
        if shop and shop is not advice:
            top = shop.ranked[0]
            if top.action.kind == "shop_done":
                text = ("Shop: nothing to buy ({:.0%})", "상점: 살 것 없음 ({:.0%})")[language]
                lines.append((text.format(top.probability), (156, 184, 202)))
            else:
                # Probability first: a long item name is what gets cut at the panel edge.
                text = ("Shop (F5): {1:.0%} {0}", "상점 추천 (F5): {1:.0%} {0}")[language]
                lines.append((text.format(top.label, top.probability), (255, 215, 131)))
        if shop and not trained:
            # The shop head only learned to buy at realm start and right after a clear.
            lines.append((("Shop advice outside trained moments", "상점 추천: 학습된 시점 밖")[language],
                          (156, 184, 202)))
        if self.status:
            text = {"reloaded": ("Checkpoint reloaded", "체크포인트 다시 불러옴"),
                    "reload_error": ("Reload failed · previous weights active", "불러오기 실패 · 이전 가중치 사용 중")}
            lines.append((text[self.status][language], (255, 215, 131)))
        if advice:
            value = ("Value", "가치")[language]
            if advice.value_long is not None:
                value = f"{value} {advice.value:+.3f}  ·  V(long) {advice.value_long:+.3f}"
            else:
                value = f"{value} {advice.value:+.3f}"
            lines.append((value, (207, 223, 235)))
            for rank, entry in enumerate(advice.ranked, 1):
                lines.append((f"{rank:>2}   {entry.probability:5.1%}   {entry.label}",
                              (121, 242, 203) if rank == 1 else (222, 233, 240)))
        self._draw_panel(lines, korean)

    def _draw_shop_hint(self, suggestion, korean):
        view, ui = self.view, self.ui
        pg = ui["pygame"]
        action = suggestion.action
        kind = action.kind
        target = None
        row = kind in ("shrine_pick", "component_pick")
        if kind == "shrine_pick":
            target = shrine_options(self.game)[0][action.x]
        elif kind == "component_pick":
            target = self.game.p1.components[action.x]
        elif kind == "shrine_next":
            target = ui["TOOLTIP_NEXT"]
        elif kind == "shrine_prev":
            target = ui["TOOLTIP_PREV"]

        color = (100, 255, 185)
        panel = view.middle_menu_display
        center = pg.Rect(view.get_surface_pos(panel), panel.get_size())
        hint = (self.state, self.state.revision, action)
        if target is not None:
            for rect, item in view.ui_rects:
                if item is target and center.collidepoint(rect.center):
                    pg.draw.rect(view.screen, color, rect.inflate(6, 2), 2, 4)
                    self._shop_hint = hint
                    return
            if row and hint != self._shop_hint and target in view.get_shop_options():
                # The native page size depends on the window height and shrine description.
                view.shop_page = view.get_shop_options().index(target) // view.get_shop_rows_per_page()
        self._shop_hint = hint
        label = ("Recommended", "추천")[int(korean)]
        text = self._font(korean, 22).render(f"{label} · F6  {suggestion.label}", True, color, (14, 23, 34))
        rect = text.get_rect(bottomleft=(center.left + view.border_margin + 8, center.bottom - 16))
        view.screen.blit(text, rect)
        pg.draw.rect(view.screen, color, rect.inflate(12, 6), 1, 4)

    def _draw_panel(self, lines, korean):
        view, pg = self.view, self.ui["pygame"]
        font = self._font(korean, 22)
        row = font.get_linesize() + 5
        width = min(view.h_margin - 24, 396)
        if width <= 0:
            return
        lines = lines[:max(1, (view.screen.get_height() - 44) // row)]
        panel = pg.Surface((width, row * len(lines) + 18), pg.SRCALPHA)
        panel.fill((14, 23, 34, 232))
        pg.draw.rect(panel, (106, 149, 174, 245), panel.get_rect(), 1, 8)
        panel.set_clip(panel.get_rect().inflate(-18, 0))
        for index, (line, color) in enumerate(lines):
            fitted = self.ui["fit_text_to_width"](font, self.ui["Raw"](line), width - 20)
            panel.blit(font.render(str(fitted), True, color), (10, 9 + row * index))
        view.screen.blit(panel, (view.screen.get_width() - width - 12,
                                 view.screen.get_height() - panel.get_height() - 14))

    def _pass_label(self, korean):
        pg, ui = self.ui["pygame"], self.ui
        key = next((key for key in self.view.key_binds.get(ui["KEY_BIND_PASS"], ()) if key), None)
        name = ("Pass", "대기")[int(korean)]
        return f"{name} ({pg.key.name(key).upper()})" if key else name

    def _draw_marks(self, advice, korean):
        view, pg, size = self.view, self.ui["pygame"], self.ui["SPRITE_SIZE"]
        board = view.level_display
        p = self.game.p1
        font = self._font(korean, 19)
        badge_font = self._font(False, 20)
        targets, text_only = {}, []
        for rank, entry in enumerate(advice.ranked, 1):
            action = entry.action
            if action.kind == "move":
                target = p.x + action.x, p.y + action.y
            elif action.kind in ("cast", "deploy", "choose_rift"):
                target = action.x, action.y
            elif action.kind in ("pass", "shrine_open"):
                # Mark the wizard's own tile, like any other tile target.
                target = p.x, p.y
            else:
                if action.kind == "abort_deploy":
                    text_only.append((rank, entry.label))
                continue
            targets.setdefault(target, []).append((rank, action))
        for (x, y), entries in targets.items():
            rank, _ = entries[0]
            color = (100, 255, 185) if rank == 1 else (128, 171, 197)
            rect = pg.Rect(x * size + 2, y * size + 2, size - 4, size - 4)
            pg.draw.rect(board, color, rect, 4 if rank == 1 else 2, 5)
            move_rank = next((number for number, action in entries if action.kind == "move"), None)
            if move_rank is not None:
                arrow_color = (100, 255, 185) if move_rank == 1 else (128, 171, 197)
                start = pg.Vector2((p.x + 0.5) * size, (p.y + 0.5) * size)
                end = pg.Vector2(rect.center)
                direction = (end - start).normalize()
                tail = end - direction * 13
                wing = direction.rotate(90) * 7
                pg.draw.line(board, arrow_color, start, end, 4 if move_rank == 1 else 2)
                pg.draw.polygon(board, arrow_color, (end, tail + wing, tail - wing))
            # Name only the top suggestion's spell on the board; neighbouring labels would overlap.
            cast = next((action for number, action in entries if action.kind == "cast" and number == 1), None)
            if cast is not None:
                name = self.ui["resolve_text"](p.spells[cast.spell].name)
                text = font.render(name, True, color, (14, 23, 34))
                left = min(rect.left, board.get_width() - text.get_width())
                top = rect.bottom if rect.bottom + text.get_height() < board.get_height() else rect.top - text.get_height()
                board.blit(text, (left, top))
            if any(number == 1 and action.kind == "pass" for number, action in entries):
                # Name the top-ranked wait and its key above the tile (a self-cast label goes below).
                text = font.render(self._pass_label(korean), True, color, (14, 23, 34))
                left = min(max(0, rect.centerx - text.get_width() // 2), board.get_width() - text.get_width())
                top = rect.top - text.get_height() if rect.top >= text.get_height() else rect.bottom
                board.blit(text, (left, top))
            ranks = " ".join(str(number) for number, _ in entries)
            badge = badge_font.render(ranks, True, color, (14, 23, 34))
            board.blit(badge, (rect.left + 4, rect.top + 4))
        for index, (rank, label) in enumerate(text_only, 1):
            color = (100, 255, 185) if rank == 1 else (128, 171, 197)
            text = font.render(f"{rank}  {label}", True, color, (14, 23, 34))
            board.blit(text, (10, board.get_height() - index * font.get_linesize() - 8))
