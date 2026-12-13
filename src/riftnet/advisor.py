"""Live decision state and checkpoint inference for Rift Advisor."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import pickle
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from time import sleep
from types import SimpleNamespace

import numpy as np

from .adapter import (CRAFT_ACTIONS, SHRINE_ACTIONS, SHOP_ACTIONS, SPELL_CATALOG_SIZE, Action, EngineError,
                      action_count, decode, open_rifts, preserve_shop_slots,
                      preview_open_rifts, shrine_options, shop_item)
from .desc_tags import DescIndex
from .env import MAX_SHOP_ACTIONS, SHOP_COUNTS, RiftEnv, observation_space


def model_observation_options(model):
    # Match baseline evaluation: prior-aware models default to zero prior weight, while legacy models keep 1.0.
    from .ppo import PRIOR_BUILDS

    auto_preview = model.portal_info and getattr(model, "auto_preview", model.rift_choice)
    if model.rift_choice and not auto_preview:
        raise ValueError("rift_choice requires portal_info and auto_preview")
    return dict(distance_maps=model.distance, monster_info=model.monster_info,
                portal_info=model.portal_info, auto_preview=auto_preview,
                rift_choice=model.rift_choice, rift_reroll=model.rift_reroll, build_choice=model.build_choice, full_info=model.full_info,
                shop_anytime=model.shop_anytime, shrines=model.shrines, craft_choice=model.craft_choice,
                observe_prior_weight=model.observe_prior_weight,
                desc_tags=getattr(model, "desc_tags", False),
                build=PRIOR_BUILDS[getattr(model, "prior_build", "fixed")],
                prior_rule=getattr(model, "prior_rule", "list"))


class LiveAdvisorState:
    """Observe an existing Game without owning its loop, RNG, or episode limits."""

    _banned = frozenset()  # spell bans are a training feature; a human's shop has none
    _hidden_spells = frozenset()
    _hidden_upgrades = frozenset()
    _hidden_equipment = frozenset()
    id_dropout = 0.0
    id_dropout_p = None
    _set_legal_mask = RiftEnv._set_legal_mask
    _refresh_shop = RiftEnv._refresh_shop
    _start_realm = RiftEnv._start_realm
    _hostile_fractions = RiftEnv._hostile_fractions
    _observation = RiftEnv._observation
    _observe_rift_previews = RiftEnv._observe_rift_previews
    _board_distances = RiftEnv._board_distances
    _observe_board = RiftEnv._observe_board
    _observe_units = RiftEnv._observe_units
    _observe_portals = RiftEnv._observe_portals
    _spawn_id = RiftEnv._spawn_id

    def __init__(self, game, engine, model, *, craft_selection=None, prior_weight=None):
        if prior_weight is not None and not 0 <= prior_weight <= 1:
            raise ValueError("prior_weight must be between 0 and 1")
        self.session = SimpleNamespace(game=game, engine=engine, scope=nullcontext)
        self.options = model_observation_options(model)
        self.__dict__.update(self.options)
        self.prior_weight = (float(prior_weight) if prior_weight is not None
                             else (0.0 if self.observe_prior_weight else 1.0))
        self._craft_selection = craft_selection
        self.observation_space = observation_space(
            distance_maps=self.distance_maps, monster_info=self.monster_info, portal_info=self.portal_info,
            rift_choice=self.rift_choice, rift_reroll=self.rift_reroll, build_choice=self.build_choice, full_info=self.full_info,
            observe_prior_weight=self.observe_prior_weight, shrines=self.shrines, craft_choice=self.craft_choice,
            desc_tags=self.desc_tags)
        self._mask = np.zeros(action_count(portal_info=self.portal_info, rift_choice=self.rift_choice,
                                           rift_reroll=self.rift_reroll,
                                           build_choice=self.build_choice, shop_anytime=self.shop_anytime,
                                           shrines=self.shrines, craft_choice=self.craft_choice), dtype=bool)
        if self.shrines and not hasattr(game, "_riftnet_shop_catalogs"):
            preserve_shop_slots(game)
        self._desc_index = DescIndex.from_game(game) if self.desc_tags else None
        self._shop_upgrade_desc = None
        self._shop_id_hidden = None
        catalog = (game._riftnet_shop_catalogs[0] if self.shrines else game.all_player_spells)
        if len(catalog) >= SPELL_CATALOG_SIZE:
            raise ValueError(f"The spell catalog has {len(catalog)} spells; raise SPELL_CATALOG_SIZE.")
        self._catalog = {spell.name: index for index, spell in enumerate(catalog, 1)}
        self._tactical = None
        self._observation_revision = 0
        self._shop_signature = None
        self._counts = dict.fromkeys(SHOP_COUNTS, 0)
        self._previewed = set()
        self._spawn_ids = {}
        self._shopping = False
        self._shop_actions = 0
        self._rift_choices = 0
        self._chosen_rift = None
        self._choosing_rift = False
        self._realm = None
        self._cleared = False
        self._deploying = False
        self._rifts = ()
        self._rift_portals = {}
        self._signature = None
        self._snapshots = {}

    def craft_selection(self):
        if not self.craft_choice:
            return None
        if self._craft_selection is not None:
            return self._craft_selection()
        return getattr(self.session.game, "_riftnet_craft", None)

    @contextmanager
    def _observe_native_craft(self, selection):
        game = self.session.game
        if self._craft_selection is None or selection is None:
            yield
        else:
            game._riftnet_craft = selection
            try:
                yield
            finally:
                del game._riftnet_craft

    @property
    def phase(self):
        game = self.session.game
        if self.craft_selection() is not None:
            return "craft"
        if game.cur_level.cur_shop:
            return "shrine"
        if game.deploying:
            return "deploy"
        if self._shopping:
            return "shop"
        if self._choosing_rift:
            return "rift"
        return "travel" if game.level_cleared else "combat"

    @property
    def chosen_rift(self):
        return self._chosen_rift

    @property
    def revision(self):
        return self._observation_revision

    @property
    def shop_moment(self):
        """True where training opened a shop phase (realm start, right after a clear)."""
        return self._shopping

    def invalidate(self):
        self._observation_revision += 1
        self._snapshots = {}

    def note_action(self, action):
        """Record a completed GUI purchase or an accepted decision."""
        kind = action.kind
        if kind in (*SHOP_ACTIONS, *CRAFT_ACTIONS):
            if self.craft_selection() is not None:
                self.invalidate()
                return
            if self._shopping:
                self._shop_actions += 1
                self._shopping = kind != "shop_done" and self._shop_actions < MAX_SHOP_ACTIONS
            if kind not in ("shop_done", "craft_cancel"):
                purchase = "craft" if kind == "component_pick" else kind
                self._counts[SHOP_COUNTS[SHOP_ACTIONS.index(purchase)]] += 1
                self._shop_signature = None
        elif kind == "choose_rift":
            self._choose_rift((action.x, action.y))
        elif kind == "reroll_rifts":
            self._chosen_rift = None
            self._choosing_rift = len(open_rifts(self.session.game, self.session.engine)) >= 2
        elif kind in SHRINE_ACTIONS:
            self._shop_signature = None
        else:
            self._shopping = False
        self.invalidate()

    def note_combat(self):
        self._shopping = False
        self.invalidate()

    def _choose_rift(self, target):
        if target != self._chosen_rift:
            self._rift_choices += 1
        self._chosen_rift = target
        self._choosing_rift = False

    def sync(self):
        """Track phase changes from the live game at an input boundary."""
        game, engine = self.session.game, self.session.engine
        level, player = game.cur_level, game.p1
        new_realm = self._realm != game.level_num
        just_cleared = game.level_cleared and (not self._cleared or new_realm)
        rifts = open_rifts(game, engine) if game.level_cleared else ()
        if new_realm:
            self._start_realm()
            self._chosen_rift = None
            self._choosing_rift = False
        realm_start = new_realm and (self._realm is not None or level.turn_no <= 1)
        if self.build_choice and not self.shop_anytime and (realm_start or just_cleared) and not game.deploying:
            self._shopping = True
            self._shop_actions = 0
        rifts_replaced = False
        if self.rift_reroll:
            portals = {(x, y): level.tiles[x][y].prop for x, y in rifts}
            rifts_replaced = portals != self._rift_portals
            if rifts_replaced and self._rift_portals.get(self._chosen_rift) is not portals.get(self._chosen_rift):
                self._chosen_rift = None
            self._previewed.intersection_update(portals.values())
            self._rift_portals = portals
        if self.rift_choice and not game.deploying and (just_cleared or rifts != self._rifts or rifts_replaced):
            if self._chosen_rift not in rifts:
                self._chosen_rift = None
            self._choosing_rift = self._chosen_rift is None and len(rifts) >= 2
        if game.deploying and (not self._deploying or new_realm):
            portal = level.cur_portal
            if portal is not None:
                self._shopping = False
                if self.portal_info:
                    self._previewed.add(portal)
                if self.rift_choice and (self._chosen_rift is not None or len(rifts) >= 2):
                    self._choose_rift((portal.x, portal.y))
        if self.auto_preview and game.level_cleared and not (game.deploying or game.gameover or game.victory):
            preview_open_rifts(game, engine.Level, self._previewed)
        if game.gameover or game.victory:
            self._shopping = self._choosing_rift = False

        signature = (level, level.turn_no, game.next_level, level.cur_shop, rifts,
                     game.level_cleared, game.deploying, game.gameover, game.victory,
                     game.is_awaiting_input(),
                     player.x, player.y, player.cur_hp, player.xp,
                     tuple((spell, spell.cur_charges) for spell in player.spells),
                     tuple(player.buffs), tuple(player.equipment), tuple(player.components))
        if self.rift_reroll:
            signature += (getattr(game, "rift_rerolls", 0), tuple(self._rift_portals.values()))
        if self.shrines:
            shop = level.cur_shop
            signature += (getattr(shop, "stage", None), getattr(shop, "purchases", None),
                          getattr(shop, "selected_component", None),
                          getattr(shop, "_riftnet_page", None), tuple(shop.items) if shop else (),
                          tuple(game.all_player_spells), tuple(game.all_player_items))
        if selection := self.craft_selection():
            signature += (selection.item, tuple(selection.picked), tuple(selection.remaining))
        if signature != self._signature:
            self.invalidate()
            self._signature = signature
        self._realm, self._cleared, self._deploying = game.level_num, game.level_cleared, game.deploying
        self._rifts = rifts

    def snapshot(self, shopping=None):
        """Return the shared observation and mask for the current input boundary.

        ``shopping=None`` follows the env's phase. ``False`` is the decision right after the env's
        ``shop_done`` (combat, rift choice, ...); ``True`` asks the shop head, as in a shop phase.
        Players can shop at any time, so the GUI shows both instead of blocking on a shop phase.
        """
        game = self.session.game
        self.sync()
        if self.shop_anytime:
            shopping = None
        if shopping not in self._snapshots:
            saved = self._shopping
            if shopping is not None:
                self._shopping = bool(shopping and self.build_choice)
            try:
                self._mask.fill(False)
                with self._observe_native_craft(self.craft_selection()):
                    if (game.is_awaiting_input() and not (game.gameover or game.victory)
                            and (self.shrines or not game.cur_level.cur_shop)):
                        self._set_legal_mask()
                    result = self._observation(), self._mask.copy()
            finally:
                # Nothing affordable ends a trained shop phase, exactly as the env does.
                closed = bool(shopping) and saved and not self._shopping
                if shopping is not None:
                    self._shopping = saved and not closed
            if closed:
                self._snapshots = {}
            self._snapshots[shopping] = result
        return self._snapshots[shopping]


def load_checkpoint(path: Path, workspace: Path):
    """Read a stable private copy while a trainer may be rewriting the source."""
    import torch
    from .ppo import load

    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="advisor-model-", dir=workspace) as directory:
        snapshot = Path(directory) / "checkpoint.pt"
        for attempt in range(3):
            try:
                before = path.stat()
                shutil.copyfile(path, snapshot)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise OSError("checkpoint changed during the copy")
                return load(snapshot)
            except (OSError, RuntimeError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
                if attempt == 2:
                    raise EngineError(f"Could not load checkpoint {path}: {exc}") from exc
                sleep(0.05)


@dataclass(frozen=True)
class Suggestion:
    slot: int
    action: Action
    label: str
    probability: float


@dataclass(frozen=True)
class Advice:
    ranked: tuple[Suggestion, ...]
    value: float
    value_long: float | None
    slots: tuple[int, ...]
    cumulative: np.ndarray

    def sample(self, rng: random.Random) -> int:
        return self.slots[min(int(np.searchsorted(self.cumulative, rng.random(), side="right")),
                              len(self.slots) - 1)]


class AdvisorPolicy:
    def __init__(self, model, top_k=5):
        import torch

        if torch.get_num_threads() != 1:
            torch.set_num_threads(1)
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self.model = model
        self.top_k = top_k
        self._cache = {}

    def predict(self, observation, mask):
        import torch

        with torch.inference_mode():
            inputs = {name: torch.as_tensor(observation[name][None]) for name in self.model.obs_keys}
            previews = [(0, preview) for preview in observation.get("rift_previews", ())]
            return self.model(
                inputs, include_long=self.model.long_value,
                preview_delta=self.model.preview_scores(inputs, previews),
                mask=torch.as_tensor(mask[None]) if self.model.shop_anytime or self.model.shrines else None)

    def advise(self, observation, mask, label, *, key=None):
        if key is not None and key in self._cache:
            return self._cache[key]
        slots = np.flatnonzero(mask)
        advice = None
        if slots.size:
            logits, value, *long = self.predict(observation, mask)
            legal = logits[0].double().cpu().numpy()[slots]
            weights = np.exp(legal - legal.max())
            probabilities = weights / weights.sum()
            indices = np.argsort(-probabilities, kind="stable")[:self.top_k]
            ranked = []
            for index in indices:
                slot = int(slots[index])
                action = decode(slot)
                ranked.append(Suggestion(slot, action, label(action), float(probabilities[index])))
            advice = Advice(tuple(ranked), value.item(), long[0].item() if long else None,
                            tuple(map(int, slots)), np.cumsum(probabilities))
        if key is not None:
            # A few views (env phase, combat, shop) per decision; drop stale decisions wholesale.
            if len(self._cache) >= 8:
                self._cache.clear()
            self._cache[key] = advice
        return advice


_DIRECTIONS = {
    (-1, -1): ("northwest", "북서"), (0, -1): ("north", "북"), (1, -1): ("northeast", "북동"),
    (-1, 0): ("west", "서"), (1, 0): ("east", "동"),
    (-1, 1): ("southwest", "남서"), (0, 1): ("south", "남"), (1, 1): ("southeast", "남동"),
}


def action_label(game, action, *, korean=False, translate=str):
    kind, x, y = action.kind, action.x, action.y
    target = f"({x + 1}, {y + 1})"
    language = int(korean)
    if kind == "move":
        direction = _DIRECTIONS[x, y][language]
        return f"이동 {direction}" if korean else f"Move {direction}"
    if kind == "cast":
        spell = translate(game.p1.spells[action.spell].name)
        return f"{spell} → {target}"
    if kind in ("deploy", "choose_rift"):
        prefix = ("Deploy", "배치") if kind == "deploy" else ("Choose rift", "균열 선택")
        return f"{prefix[language]} {target}"
    if kind in ("buy_spell", "buy_upgrade", "craft"):
        item = shop_item(game, action)
        label = translate(item.name)
        if kind == "buy_upgrade":
            label = f"{translate(game.p1.spells[action.spell].name)} · {label}"
        prefix = {"buy_spell": ("Buy", "구매"), "buy_upgrade": ("Upgrade", "강화"),
                  "craft": ("Craft", "제작")}[kind][language]
        return f"{prefix} {label}"
    if kind == "shrine_pick":
        item = shrine_options(game)[0][x]
        return f"{('Choose', '선택')[language]} {translate(item.name)}"
    if kind == "component_pick":
        return f"{('Use', '사용')[language]} {translate(game.p1.components[x].name)}"
    return {"pass": ("Pass", "대기"), "abort_deploy": ("Cancel deployment", "배치 취소"),
            "reroll_rifts": ("Reroll Rifts", "균열 다시 굴리기"),
            "shop_done": ("Finish shopping", "쇼핑 종료"), "shrine_open": ("Open shrine", "신전 열기"),
            "shrine_prev": ("Previous shrine page", "신전 이전 페이지"),
            "shrine_next": ("Next shrine page", "신전 다음 페이지"),
            "shrine_back": ("Back", "뒤로"), "craft_cancel": ("Cancel crafting", "제작 취소")}[kind][language]
