"""Run the native Pygame loop under SDL's dummy drivers for advisor integration checks."""

import argparse
from dataclasses import replace
import importlib
import os
from pathlib import Path
import random
import stat
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from riftnet.adapter import (MOVES, PASS_SLOT, Action, action_slot, decode, open_rifts, shop_item,
                            starting_spell_item, starting_spell_pool)
from riftnet.advisor_launcher import advisor_view
from riftnet.install import discover


ANYTIME_FLAGS = dict(shop_anytime=True, shrines=True, craft_choice=True, build_choice=True, full_info=True,
                     portal_info=True, auto_preview=True, rift_choice=True, monster_info=True, distance_maps=True)
ANYTIME_CONFIG = dict(ANYTIME_FLAGS, width=8, depth=1, prior_build="summoner", prior_mix=0.5)
ANYTIME_STEPS = (
    ("buy_spell", "Wolf"), ("buy_upgrade", None),
    ("craft", "Blazing Wand"), ("component_pick", "Burning Ember"), ("craft_cancel", None),
    ("craft", "Blazing Wand"), *(("component_pick", "Burning Ember"),) * 4,
    ("shrine_open", None), ("shrine_next", None), ("shrine_prev", None), ("shrine_pick", "Burning Ember"),
    ("shrine_back", None), ("shrine_pick", "Burning Ember"), ("shrine_pick", None), ("shrine_back", None),
)


def assert_observation_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in actual:
        a, b = actual[key], expected[key]
        if key == "rift_previews":
            assert len(a) == len(b)
            for left, right in zip(a, b):
                assert_observation_equal(left, right)
        else:
            np.testing.assert_array_equal(a, b, err_msg=key)


def fund_anytime_game(game, *, paginated=True):
    components = importlib.import_module("Components")
    rewards = importlib.import_module("LevelRewards")
    game.p1.xp = 20
    inventory = ((components.BurningEmber, 38), (components.ElementalIce, 2)) if paginated else (
        (components.BurningEmber, 6), (components.ElementalIce, 1),
        (components.Wildflower, 1), (components.Drakentooth, 1))
    for factory, count in inventory:
        for _ in range(count):
            game.p1.add_component(factory())
    game.cur_level.add_prop(rewards.TransmutationShrine(), game.p1.x, game.p1.y)


def anytime_decision(game, mask, request, rng):
    from riftnet.adapter import shrine_options

    kind, name = request
    legal = []
    for slot in np.flatnonzero(mask).tolist():
        action = decode(slot)
        if action.kind != kind:
            continue
        if name is not None:
            if kind == "shrine_pick":
                item = shrine_options(game)[0][action.x]
            elif kind == "component_pick":
                item = game.p1.components[action.x]
            else:
                item = shop_item(game, action)
            if item.name != name:
                continue
        legal.append(slot)
    assert legal, (request, tuple({decode(slot).kind for slot in np.flatnonzero(mask)}))
    return rng.choice(legal)


def install_listing(root):
    records = {".": (root.stat().st_mtime_ns, 0)}
    directories = [root]
    while directories:
        directory = directories.pop()
        for entry in directory.iterdir():
            info = entry.lstat()
            records[str(entry.relative_to(root))] = (info.st_mtime_ns, info.st_size)
            if stat.S_ISDIR(info.st_mode) and not (
                    entry.is_symlink() or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                directories.append(entry)
    return records


def catalog_snapshot(game):
    return (tuple((type(s), s.name, tuple(tag.name for tag in s.tags),
                   tuple(u.name for u in s.spell_upgrades)) for s in game.all_player_spells),
            tuple((type(i), i.name, tuple((tag.name, n) for tag, n in i.recipe))
                  for i in game.all_player_items),
            tuple((type(unit), unit.name) for unit in game.cur_level.units))


def start_game(view, hooks, seed, fund=False):
    """Drive title, normal-mode picker, and intro through the game's event handlers."""
    ui, pg = hooks.ui, hooks.ui["pygame"]
    if view.state == ui["STATE_TITLE"]:
        assert ui["TITLE_SELECTION_NEW"] in view.get_title_menu_entries()
        view.examine_target = ui["TITLE_SELECTION_NEW"]
    elif view.state == ui["STATE_PICK_MODE"]:
        view.examine_target = ui["GAME_MODE_NORMAL"]
        native = view.new_game

        def seeded_new_game():
            view.new_game = native
            view.options["spell_speed"] = 3
            view.options["save_screenshots"] = False
            native(seed=seed)
            if fund:
                view.game.p1.xp += 9
                components = importlib.import_module("Components")
                for component in (components.BurningEmber(), components.ElementalIce(),
                                  components.Wildflower(), components.Drakentooth()):
                    view.game.p1.add_component(component)

        view.new_game = seeded_new_game
    else:
        assert view.state == ui["STATE_MESSAGE"], view.state
    confirm = next(key for key in view.key_binds[ui["KEY_BIND_CONFIRM"]] if key)
    view.events.append(pg.event.Event(pg.KEYDOWN, key=confirm))


def buy_starting_spell(view, hooks):
    ui, game = hooks.ui, view.game
    assert hooks._live_phase(attach=True) == "start"
    spell = starting_spell_item(game, hooks.engine, "Magic Missile")
    view.open_shop(ui["SHOP_TYPE_SPELLS"])
    view.chosen_purchase = spell
    view.confirm_buy()
    assert game.p1.spells == [spell]


def run_start(installation, checkpoint, workspace, *, start_stats=None, screenshots=None, korean=False):
    with advisor_view(installation, checkpoint, workspace, top_k=2, no_mods=not korean,
                      start_stats=start_stats) as (view, hooks):
        ui, pg = hooks.ui, hooks.ui["pygame"]
        ui["loc"].set_locale("ko" if korean else "en")
        draw, advance = view.draw_screen, hooks._advance_start_advice
        started, slices = None, []
        ranking, purchased = None, False
        frames = 0

        def timed_advance():
            nonlocal started
            before = perf_counter()
            advance()
            slices.append(perf_counter() - before)
            if started is None:
                started = before
                assert hooks._start_ranking is None
                assert hooks._start_lines(korean)[0][0] == (
                    "시작 주문 계산 중…" if korean else "Calculating starting spells…")

        def frame():
            nonlocal frames, ranking, purchased
            draw()
            frames += 1
            assert frames <= 400
            game = view.game
            if game is None or view.state == ui["STATE_MESSAGE"]:
                start_game(view, hooks, 100003)
                return
            if purchased:
                if not hooks._ready():
                    return
                assert hooks._live_phase(attach=True) != "start"
                assert hooks._advice(korean) is not None
                pg.event.post(pg.event.Event(pg.QUIT))
                return
            if hooks._start_ranking is None:
                assert not hooks._start_error
                return
            if ranking is None:
                ranking = hooks._start_ranking
                offered = starting_spell_pool(game)
                assert len(ranking) == len(offered) > hooks.policy.top_k
                assert {entry.name for entry in ranking} == set(offered)
                assert all(left.value >= right.value for left, right in zip(ranking, ranking[1:]))
                assert all(entry.mean_realm == (hooks.start_stats or {}).get(entry.name) for entry in ranking)
                assert game.p1.xp == 1 and not game.p1.spells
                lines = hooks._start_lines(korean)
                assert len(lines) == len(ranking) + 1
                if start_stats is not None:
                    assert "Eval mean realm" in hooks._start_lines(False)[0][0]
                    assert "평가 평균 층" in hooks._start_lines(True)[0][0]
                if screenshots:
                    pg.image.save(view.screen, str(screenshots / "advisor-start.png"))
                print(f"Ranked {len(ranking)} starting spells in {perf_counter() - started:.3f}s "
                      f"(longest calculation slice {max(slices) * 1000:.0f}ms).")
                return
            assert hooks._start_ranking is ranking and hooks._start_work is None
            buy_starting_spell(view, hooks)
            purchased = True

        hooks._advance_start_advice = timed_advance
        view.draw_screen = frame
        view.run()
        assert ranking and purchased
        print("Native start overlay, cached ranking, and post-purchase advice verified.")


def run_smoke(installation, checkpoint, workspace, count, korean):
    catalog = None
    if korean:
        # Establish a native catalog and a same-seed board before loading the translation mod.
        with advisor_view(installation, checkpoint, workspace, no_mods=True) as (view, hooks):
            state = random.getstate()
            catalog = catalog_snapshot(hooks.engine.Game(seed=100003, save_enabled=False))
            random.setstate(state)

    with advisor_view(installation, checkpoint, workspace, speed=0.001, no_mods=not korean) as (view, hooks):
        ui, pg = hooks.ui, hooks.ui["pygame"]
        assert view.state == ui["STATE_TITLE"]
        assert not ui["can_enable_cheats"] and not ui["cheats_enabled"]
        if korean:
            assert "RW3KoreanSanzuRiverr" in ui["ModHandler"].get_loaded_mod_names()
            ui["loc"].set_locale("ko")
            assert hooks._font(True, 22).metrics("마법")[0] is not None
        draw = view.draw_screen
        frame_count = 0
        runs = 1

        def frame():
            nonlocal frame_count, runs
            draw()
            frame_count += 1
            if frame_count > 1000:
                raise AssertionError((view.state, hooks.actions_taken, hooks.state and hooks.state.phase))
            game = view.game
            if game is None or view.state == ui["STATE_MESSAGE"]:
                if game is not None and catalog is not None and runs == 1:
                    assert catalog_snapshot(game) == catalog
                    assert ui["resolve_text"]("Magic Missile") != "Magic Missile"
                start_game(view, hooks, 100003 + runs - 1)
            elif hooks.actions_taken >= count:
                hooks.autoplay = False
                pg.event.post(pg.event.Event(pg.QUIT))
            elif game.gameover or game.victory:
                view.return_to_title()
                runs += 1
            elif view.state == ui["STATE_LEVEL"] and game.is_awaiting_input() and not game.p1.spells:
                before = hooks.actions_taken
                buy_starting_spell(view, hooks)
                assert hooks.actions_taken == before
                if not hooks.autoplay:
                    pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_F7))

        view.draw_screen = frame
        view.run()
        print(f"{checkpoint.name}: {hooks.actions_taken} decisions, {runs} run(s), "
              f"{frame_count} frames, full_info={hooks.policy.model.full_info}, Korean={korean}")
        assert hooks.actions_taken >= count


def run_translation(installation, checkpoint, workspace):
    from riftnet.ppo import build
    import torch

    configuration = dict(width=8, distance_maps=True, monster_info=True, portal_info=True,
                         auto_preview=True, rift_choice=True, rift_reroll=True, build_choice=True, full_info=True)
    model = build(configuration)
    with torch.no_grad():
        model.rift_reroll_head.bias.fill_(100)
    torch.save({"config": configuration, "model": model.state_dict()}, checkpoint)
    with advisor_view(installation, checkpoint, workspace, speed=0.001, no_mods=True) as (view, hooks):
        ui, pg = hooks.ui, hooks.ui["pygame"]
        assert getattr(ui["PyGameView"], "_seed_mode_installed", False)
        assert view.state == ui["STATE_TITLE"]
        view.open_mods()
        assert set(view.get_mod_menu_actions()).isdisjoint({ui["MOD_MENU_UPLOAD"], ui["MOD_MENU_BROWSE"]})
        view.return_to_title()
        draw = view.draw_screen
        expected = ["buy_spell", "buy_upgrade", "craft", "shop_done", "cast", "move", "pass", "shortcuts",
                    "shrine", "shop_done", "choose_rift", "reroll_once", "reroll_auto", "choose_rift",
                    "chokepoint_step", "enter", "abort_deploy", "enter", "deploy", "manual_combat"]
        completed = []
        frames = 0
        hotkey_slots = []
        manual_pass_requested = False
        reroll_turn = None
        reroll_portals = None
        chokepoint_state = None

        def frame():
            nonlocal frames, manual_pass_requested, reroll_turn, reroll_portals, chokepoint_state
            draw()
            frames += 1
            if frames > 600:
                raise AssertionError((view.state, expected, completed, view.effects, view.effect_queue))
            game = view.game
            if game is None or view.state == ui["STATE_MESSAGE"]:
                start_game(view, hooks, 100003, fund=True)
                return
            if not expected:
                pg.event.post(pg.event.Event(pg.QUIT))
                return
            if view.state not in (ui["STATE_LEVEL"], ui["STATE_SHOP"]) or not hooks._ready():
                return
            if not game.p1.spells:
                buy_starting_spell(view, hooks)
                return
            hooks._live_phase(attach=True)
            kind = expected[0]
            level = game.cur_level
            engine = hooks.engine

            if kind == "shortcuts":
                if not hotkey_slots:
                    recommend = hooks._advice(hooks._korean()).ranked[0].slot
                    execute = hooks.execute

                    def record(slot):
                        hooks.execute = execute
                        assert slot == recommend
                        hotkey_slots.append(slot)
                        return execute(slot)

                    hooks.execute = record
                    view.events.extend(pg.event.Event(pg.KEYDOWN, key=key) for key in
                                       (pg.K_F6, pg.K_F8, pg.K_F9, pg.K_F10))
                    return
                assert hooks.actions_taken == 1 and hooks.status == "reloaded"
                assert not hooks.visible and hooks.delay == 0.1
                view.events.append(pg.event.Event(pg.KEYDOWN, key=pg.K_F9))
            elif kind == "manual_combat":
                if not manual_pass_requested:
                    # Shopping never blocks play: the trained shop moment is open, yet the
                    # combat view already offers a pass, and a manual pass ends the moment.
                    assert hooks.state.phase == "shop" and hooks.state.shop_moment
                    _, play_mask = hooks.state.snapshot(False)
                    assert play_mask[PASS_SLOT]
                    main, shop, trained = hooks._views(hooks._korean())
                    assert trained and main.slots == tuple(map(int, play_mask.nonzero()[0]))
                    key = next(key for key in view.key_binds[ui["KEY_BIND_PASS"]] if key)
                    view.events.append(pg.event.Event(pg.KEYDOWN, key=key))
                    manual_pass_requested = True
                    return
                assert hooks.state.phase == "combat"
            elif kind == "shrine":
                if view.state != ui["STATE_SHOP"] and not hooks.autoplay:
                    shrine = engine.Level.Shop()
                    level.cur_shop = shrine
                    view.open_shop(ui["SHOP_TYPE_SHOP"])
                    assert hooks._live_phase(attach=True) == "shrine"
                    pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_F7))
                    return
                if level.cur_shop:
                    return
                hooks.autoplay = False
                # Set up an ordinary level clear so the GUI enters its normal victory/portal flow.
                for unit in tuple(level.units):
                    if engine.Level.are_hostile(game.p1, unit):
                        level.remove_obj(unit)
                for prop in level.props:
                    if isinstance(prop, engine.Level.Portal):
                        prop.unlock()
                game.check_triggers()
                game.rift_rerolls += 1  # Exercise a second charge as granted by equipment.
            elif kind in ("reroll_once", "reroll_auto"):
                expected_count = 2 if kind == "reroll_once" else 1
                if reroll_turn is None:
                    assert game.rift_rerolls == expected_count
                    reroll_turn = level.turn_no
                    reroll_portals = {level.tiles[x][y].prop for x, y in open_rifts(game, engine)}
                    advice = hooks._views(False)[0]
                    assert advice.ranked[0].action.kind == "reroll_rifts"
                    assert advice.ranked[0].label == "Reroll Rifts"
                    if kind == "reroll_once":
                        view.events.append(pg.event.Event(pg.KEYDOWN, key=pg.K_F6))
                    else:
                        hooks.autoplay = True
                        hooks.next_action = 0
                    return
                assert game.rift_rerolls == expected_count - 1
                assert level.turn_no == reroll_turn and hooks.state.chosen_rift is None
                assert reroll_portals.isdisjoint(level.props)
                assert all(level.tiles[x][y].prop.next_level for x, y in open_rifts(game, engine))
                hooks.autoplay = False
                reroll_turn = reroll_portals = None
            elif kind == "chokepoint_step":
                if chokepoint_state is None:
                    target = hooks.state.chosen_rift
                    assert target is not None
                    rifts = open_rifts(game, engine)
                    other = next(rift for rift in rifts if rift != target)
                    ox, oy = other
                    for tx in range(level.width):
                        for ty in range(level.height):
                            if not level.tiles[tx][ty].is_floor():
                                level.make_floor(tx, ty)
                    px, py = next(
                        (ox - dx, oy - dy) for dx, dy in MOVES
                        if 0 <= ox - dx < level.width and 0 <= oy - dy < level.height
                        and (ox - dx, oy - dy) not in rifts
                        and level.tiles[ox - dx][oy - dy].unit is None
                        and max(abs(ox - dx - target[0]), abs(oy - dy - target[1])) >= 2
                    )
                    level.act_move(game.p1, px, py, teleport=True)
                    portal = level.tiles[ox][oy].prop
                    hooks.autoplay = False
                    hooks._advisor_step = False
                    portal.on_player_enter(game.p1)
                    assert level.cur_portal is portal
                    level.cur_portal = None
                    walled = []
                    for dx, dy in MOVES:
                        nx, ny = px + dx, py + dy
                        if 0 <= nx < level.width and 0 <= ny < level.height and (nx, ny) != other:
                            if not level.tiles[nx][ny].is_wall():
                                walled.append((nx, ny))
                                level.make_wall(nx, ny)
                    hooks.state.invalidate()
                    slot = MOVES.index((ox - px, oy - py))
                    assert hooks.execute(slot) and hooks._advisor_step
                    chokepoint_state = (other, portal, walled)
                    return
                other, portal, walled = chokepoint_state
                assert (game.p1.x, game.p1.y) == other
                assert not game.deploying and level.cur_portal is None
                assert "on_player_enter" not in vars(portal)
                for nx, ny in walled:
                    level.make_floor(nx, ny)
                hooks.state.invalidate()
                chokepoint_state = None
            elif kind == "enter":
                assert not hooks._advisor_step
                target = hooks.state.chosen_rift
                assert target is not None
                for dx, dy in MOVES:
                    x, y = target[0] - dx, target[1] - dy
                    if level.can_stand(x, y, game.p1):
                        level.act_move(game.p1, x, y, teleport=True)
                        slot = action_slot(Action("move", dx, dy))
                        assert hooks.execute(slot)
                        break
                else:
                    raise AssertionError("No adjacent tile for the selected rift")
            else:
                _, mask = hooks.state.snapshot()
                legal = [slot for slot, enabled in enumerate(mask) if enabled and decode(slot).kind == kind]
                assert legal, (kind, hooks.state.phase)
                if kind == "choose_rift":
                    assert len(open_rifts(game, engine)) >= 2 and len(legal) >= 2
                assert hooks.execute(legal[0])
                if kind == "choose_rift":
                    other = decode(legal[1])
                    portal = level.tiles[other.x][other.y].prop
                    portal.on_player_enter(game.p1)
                    assert level.cur_portal is portal
                    level.cur_portal = None
                    hooks.autoplay = True
                    portal.on_player_enter(game.p1)
                    assert level.cur_portal is None
                    hooks.autoplay = False
                    assert "on_player_enter" not in vars(portal)
                elif kind == "cast":
                    assert game.last_manual_cast is not None
                elif kind == "abort_deploy":
                    assert not game.deploying
                elif kind == "deploy":
                    assert game.level_num == 2 and not game.deploying
                    game.p1.xp = 5
            completed.append(expected.pop(0))

        view.draw_screen = frame
        view.run()
        print("Native actions:", ", ".join(completed))
        print("Workspace files:", ", ".join(sorted(path.name for path in workspace.iterdir())))
        assert not expected
        assert (workspace / "options2.dat").is_file()
        assert any((workspace / "saves").iterdir())
    with advisor_view(installation, checkpoint, workspace, no_mods=True) as (view, hooks):
        assert hooks.ui["can_continue_game"]()
        view.load_game()
        assert view.game.level_num == 2


def run_anytime(installation, checkpoint, workspace, *, use_checkpoint=False, screenshots=None, korean=False):
    import torch
    from riftnet.advisor import Suggestion, action_label, model_observation_options
    from riftnet.adapter import SHOP_ACTIONS, shrine_options
    from riftnet.env import RiftEnv
    from riftnet.ppo import build

    if not use_checkpoint:
        torch.manual_seed(123)
        model = build(ANYTIME_CONFIG)
        torch.save({"config": ANYTIME_CONFIG, "model": model.state_dict()}, checkpoint)
    steps = ANYTIME_STEPS if not screenshots else tuple(
        step for step in ANYTIME_STEPS if step[0] not in ("shrine_prev", "shrine_next"))
    with advisor_view(installation, checkpoint, workspace, speed=0.001, no_mods=not korean) as (view, hooks):
        ui, pg = hooks.ui, hooks.ui["pygame"]
        ui["loc"].set_locale("ko" if korean else "en")
        if korean:
            assert "RW3KoreanSanzuRiverr" in ui["ModHandler"].get_loaded_mod_names()
        options = model_observation_options(hooks.policy.model)
        assert options["shop_anytime"] and options["shrines"] and options["craft_choice"]
        assert pg.K_F5 not in hooks.hotkeys
        default_prior = 0.0 if hooks.policy.model.observe_prior_weight else 1.0
        env = RiftEnv(**options, until_realm=None, prior_weight=default_prior)
        env.reset(seed=100003)
        with env.session.scope():
            fund_anytime_game(env.session.game, paginated=not screenshots)
        env._observation_revision += 1
        env._update_mask()
        expected_observation, expected_mask = env._observation(), env.action_masks()
        rng = random.Random(100003)
        draw = view.draw_screen
        views = hooks._views
        frames = 0
        completed = []
        pending = None
        saved = set()

        def directed_views(korean):
            advice, shop, trained = views(korean)
            assert shop is None
            if pending is None or hooks.actions_taken > len(completed):
                return advice, shop, trained
            slot = pending
            assert advice and slot in advice.slots
            action = decode(slot)
            label = action_label(view.game, action, korean=korean, translate=ui["resolve_text"])
            entry = Suggestion(slot, action, label, 1.0)
            return replace(advice, ranked=(entry,), slots=(slot,), cumulative=np.ones(1)), None, trained

        def capture(advice):
            if not screenshots or not advice:
                return True
            top = advice.ranked[0].action
            state = hooks.state.phase
            name, target = None, None
            if state == "combat" and any(entry.action.kind in SHOP_ACTIONS for entry in advice.ranked):
                name = "combat-shop"
            elif state == "shrine" and top.kind == "shrine_pick":
                name, target = "shrine-choice", shrine_options(view.game)[0][top.x]
            elif state == "craft" and top.kind == "component_pick":
                name, target = "craft-components", view.game.p1.components[top.x]
            if name and name not in saved:
                if target is not None and not any(item is target for _, item in view.ui_rects):
                    # The advisor scrolls an offscreen recommendation into view on the next frame.
                    return False
                pg.image.save(view.screen, str(screenshots / f"{name}.png"))
                saved.add(name)
            return True

        def frame():
            nonlocal frames, pending, expected_observation, expected_mask
            draw()
            frames += 1
            if frames > 600:
                raise AssertionError((view.state, pending, completed))
            game = view.game
            if game is None or view.state == ui["STATE_MESSAGE"]:
                start_game(view, hooks, 100003)
                return
            if not hooks._ready():
                return
            if not game.p1.spells:
                buy_starting_spell(view, hooks)
                fund_anytime_game(game, paginated=not screenshots)
                return
            hooks._live_phase(attach=True)
            if pending is not None:
                if hooks.actions_taken == len(completed):
                    return
                assert hooks.actions_taken == len(completed) + 1
                hooks.autoplay = False
                completed.append(decode(pending).kind)
                expected_observation, _, ended, truncated, info = env.step(pending)
                assert not (ended or truncated)
                expected_mask = info["action_mask"]
                pending = None

            actual_observation, actual_mask = hooks.state.snapshot()
            assert hooks.state.prior_weight == default_prior
            if not use_checkpoint:
                assert hooks.state.prior_weight == 0.0
            assert_observation_equal(actual_observation, expected_observation)
            np.testing.assert_array_equal(actual_mask, expected_mask)
            assert all(env._counts[name] == count for name, count in hooks.state._counts.items())
            assert not hasattr(game, "_riftnet_craft")
            assert game.cur_level.turn_no == env.session.game.cur_level.turn_no
            if len(completed) == len(steps):
                pg.event.post(pg.event.Event(pg.QUIT))
                return
            if screenshots and not capture(views(hooks._korean())[0]):
                return
            pending = anytime_decision(game, actual_mask, steps[len(completed)], rng)
            key = pg.K_F7 if len(completed) in (1, 3, len(steps) - 2) else pg.K_F6
            view.events.append(pg.event.Event(pg.KEYDOWN, key=key))

        hooks._views = directed_views
        view.draw_screen = frame
        try:
            view.run()
        finally:
            env.close()
        assert completed == [kind for kind, _ in steps]
        assert view.state == ui["STATE_LEVEL"]
        assert any(item.name == "Blazing Wand" for item in view.game.p1.equipment)
        if screenshots:
            assert saved == {"combat-shop", "shrine-choice", "craft-components"}, saved
        print("Native anytime actions with headless observation/mask parity:", ", ".join(completed))


def run_seed_mode(installation, checkpoint, disabled_workspace, workspace):
    from riftnet.advisor import model_observation_options
    from riftnet.env import RiftEnv

    with advisor_view(installation, checkpoint, disabled_workspace, no_mods=True,
                      enable_seed_mode=False) as (view, hooks):
        assert not getattr(hooks.ui["PyGameView"], "_seed_mode_installed", False)
        assert view.game is None

    with advisor_view(installation, checkpoint, workspace, speed=0.001, no_mods=True,
                      seed_mode="3754U3PX5U") as (view, hooks):
        ui, pg = hooks.ui, hooks.ui["pygame"]
        assert getattr(ui["PyGameView"], "_seed_mode_installed", False)
        assert view.game is not None and view.game._seed_mode.code == "3754U3PX5U"
        draw, draw_panel, advance = view.draw_screen, hooks._draw_panel, hooks._advance_start_advice
        panel_lines = []
        frames = 0
        verified = False

        def capture_panel(lines, korean):
            panel_lines[:] = [text for text, _ in lines]
            return draw_panel(lines, korean)

        def checked_advance():
            state = view.game._seed_mode
            before = (state.code, state.combat.getstate(), list(state.combat_ids),
                      dict(state.rerolls), dict(state.events))
            advance()
            after = (state.code, state.combat.getstate(), list(state.combat_ids),
                     dict(state.rerolls), dict(state.events))
            assert after == before

        def frame():
            nonlocal frames, verified
            draw()
            frames += 1
            assert frames <= 400
            if view.state == ui["STATE_MESSAGE"]:
                confirm = next(key for key in view.key_binds[ui["KEY_BIND_CONFIRM"]] if key)
                view.events.append(pg.event.Event(pg.KEYDOWN, key=confirm))
                return
            seed_word = "시드" if hooks._korean() else "Seed"
            seed_line = f"{seed_word} 3754U3PX5U"
            assert seed_line in panel_lines, panel_lines
            panel_text_width = min(view.h_margin - 24, 396) - 20
            fitted_seed = ui["fit_text_to_width"](
                hooks._font(hooks._korean(), 22), ui["Raw"](seed_line), panel_text_width
            )
            assert str(fitted_seed) == seed_line, str(fitted_seed)
            if hooks._start_ranking is not None and not verified:
                verified = True
                buy_starting_spell(view, hooks)
                assert hooks._live_phase(attach=True) != "start"
                actual_obs, actual_mask = hooks.state.snapshot()
                assert hooks.state.prior_weight == 0.0
                options = model_observation_options(hooks.policy.model)
                env = RiftEnv(**options, seed_mode=True, until_realm=None, prior_weight=0.0)
                try:
                    expected_obs, info = env.reset(seed=1, options={"seed_mode": "3754U3PX5U"})
                finally:
                    env.close()
                assert info["seed_mode"] == "3754U3PX5U"
                assert_observation_equal(actual_obs, expected_obs)
                np.testing.assert_array_equal(actual_mask, info["action_mask"])
                pg.event.post(pg.event.Event(pg.QUIT))

        hooks._draw_panel = capture_panel
        hooks._advance_start_advice = checked_advance
        view.draw_screen = frame
        view.run()
        assert verified
        print("Native Seed Mode UI, panel seed display, start ranking, and parity verified.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--decisions", type=int, default=50, help="smoke decisions, or 0 for screenshots only")
    parser.add_argument("--korean", action="store_true")
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--start-only", action="store_true", help="exercise the starting spell overlay")
    parser.add_argument("--start-stats", type=Path, help="baseline report for --start-only")
    args = parser.parse_args()
    if args.start_only and args.checkpoint is None:
        parser.error("--start-only requires --checkpoint")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    # Load pygame before importing ppo/env, which import tcod.
    importlib.import_module("pygame")

    installation = discover()
    root = Path(__file__).resolve().parents[1]
    screenshots = args.screenshots and args.screenshots.resolve()
    if screenshots:
        screenshots.mkdir(parents=True, exist_ok=True)
    before = install_listing(installation.path)
    with TemporaryDirectory(prefix="advisor-test-", dir=root) as directory:
        temporary = Path(directory)
        workspace = temporary / "play"
        if args.start_only:
            run_start(installation, args.checkpoint, workspace, start_stats=args.start_stats,
                      screenshots=screenshots, korean=args.korean)
        elif args.checkpoint:
            if args.decisions:
                run_smoke(installation, args.checkpoint, workspace, args.decisions, args.korean)
            if screenshots:
                run_anytime(installation, args.checkpoint, temporary / "anytime", use_checkpoint=True,
                            screenshots=screenshots, korean=args.korean)
        else:
            run_translation(installation, temporary / "test.pt", workspace)
            run_anytime(installation, temporary / "anytime.pt", temporary / "anytime", screenshots=screenshots)
            run_seed_mode(installation, temporary / "anytime.pt", temporary / "noseed", temporary / "seedmode")
    after = install_listing(installation.path)
    assert after == before, {
        "added": sorted(after.keys() - before.keys()), "removed": sorted(before.keys() - after.keys()),
        "changed": sorted(key for key in before.keys() & after.keys() if before[key] != after[key]),
    }
    print(f"Install unchanged ({len(before)} entries).")


if __name__ == "__main__":
    main()
