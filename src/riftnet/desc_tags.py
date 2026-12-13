"""Description tag extraction, structured metadata, and deterministic lookup index (Step 15).

Reads descriptions and runtime attributes directly from loaded game objects (never commits or writes
raw description text to disk or checkpoints). Kept free of torch so actor processes never load it.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import blake2b
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from .adapter import EQUIPMENT_OFFSET, SHOP_DONE, SHOP_OFFSET, SPELL_CATALOG_SIZE

MAX_EQUIPMENT = 32
DESC_EMBED_DIM = 64
DESC_SYN_DIM = 32
DESC_CACHE_DIR = Path("artifacts/desc")

_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_SENTENCE_BREAKS = ".!?\n;"
_NEG_RESIST_RE = re.compile(r"\b(?:immune(?:\s+to)?|immunity(?:\s+to)?|resists?)\b", re.I)
_NEG_CANT_RE = re.compile(r"\b(?:cannot(?:\s+be)?|can't(?:\s+be)?|prevent(?:s|ing)?|no\s+longer)\b", re.I)

KEYWORD_SYNONYMS = {
    "stunned": "stun",
    "stuns": "stun",
    "frozen": "freeze",
    "freezes": "freeze",
    "poisoned": "poison",
    "poisons": "poison",
    "blinded": "blind",
    "blinds": "blind",
    "feared": "fear",
    "petrified": "petrify",
    "berserked": "berserk",
    "silenced": "silence",
    "bleeds": "bleed",
    "sleeping": "sleep",
    "glassified": "glassed",
}

STATUS_KEYWORDS = frozenset({
    "stun", "freeze", "poison", "blind", "fear", "petrify", "berserk",
    "silence", "sleep", "bleed", "necrosis", "glassed",
})

# Trigger classes mapped from runtime owner_triggers / global_triggers.
# Note: EventOnUnitAdded in owner_triggers fires when the wizard enters a level;
# EventOnUnitAdded in global_triggers fires when units/allies spawn on the level.
TRIGGER_CLASS_MAP = {
    "EventOnSpellCast": "trig_on_cast",
    "EventOnDeath": "trig_on_kill",
    "EventOnDamaged": "trig_on_damage",
    "EventOnPreDamaged": "trig_on_damage",
    "EventOnLevelComplete": "trig_on_level",
    "EventOnMoved": "trig_on_move",
    "EventOnBuffApply": "trig_on_buff",
    "EventOnBuffAttemptApply": "trig_on_buff",
    "EventOnSpendHP": "trig_on_spend_hp",
    "EventOnHealed": "eff_heal",
    "EventOnPass": "trig_each_turn",
}

_STATUS_PATTERN = re.compile(
    r"\b(?:stuns?|stunned|freezes?|frozen|poisons?|poisoned|blinds?|blinded|petrif(?:y|ies|ied)|"
    r"berserks?|berserked|fears?|feared|silences?|silenced|sleeps?|sleeping|bleeds?|necrosis|"
    r"glassif(?:y|ies|ied)|glassed|slows?|curses?|hex(?:es|ed)?)\b",
    re.I,
)

STRUCT_RULES = {
    "trig_on_cast": re.compile(r"\b(?:when(?:ever)? you cast|on cast|casting this|each time you cast)\b", re.I),
    "trig_on_kill": re.compile(r"\b(?:when(?:ever)? .*?\b(?:dies?|slain|killed)|on (?:kill|death)|kills? an? (?:enemy|unit)|is killed|is slain|upon dying)\b", re.I),
    "trig_on_damage": re.compile(r"\b(?:when(?:ever)? [^.!?;\n]{0,45}?(?:takes? [^.!?;\n]{0,25}?damage|is damaged)|after taking [^.!?;\n]{0,25}?damage|upon taking [^.!?;\n]{0,25}?damage)\b", re.I),
    "trig_each_turn": re.compile(r"\b(?:each turn|every turn|per turn|at the (?:start|end) of (?:each|your|its) turn|every \d+ turns?)\b", re.I),
    "trig_on_level": re.compile(r"\b(?:start of each (?:level|realm)|entering a (?:new )?(?:level|realm)|clear(?:s|ing)? a (?:level|realm)|upon entering|at the start of each|each (?:level|realm)|when you complete|enter(?:s|ing)? the next)\b", re.I),
    "trig_on_move": re.compile(r"\b(?:when(?:ever)? you (?:move|step|teleport)|after (?:moving|teleporting)|on move|pass(?:es|ing)? through)\b", re.I),
    "trig_on_hit": re.compile(r"\b(?:on hit|struck|hits? an? (?:enemy|target|unit))\b", re.I),
    "trig_on_buff": re.compile(r"\b(?:when(?:ever)? .*?(?:buff|status|applied|inflicted|gained|affected by))\b", re.I),
    "trig_on_spend_hp": re.compile(r"\b(?:spend(?:s|ing)? .*?hp|pay(?:s|ing)? .*?hp|lose(?:s|ing)? hp|hp cost)\b", re.I),
    "trig_on_summon": re.compile(r"\b(?:when(?:ever)? (?:you )?summon|when(?:ever)? an? ally (?:is summoned|enters|spawns))\b", re.I),
    "eff_damage": re.compile(r"\b(?:deals?|dealing|inflicts?|blasts?|strikes?|beams?|bolts?|missiles?|explodes?|burn(?:s|ing)?|smites?)\b.*?\bdamage\b|\bdamages?\b", re.I),
    "eff_summon": re.compile(r"\b(?:summons?|spawns?|creates? an? (?:ally|minion)|raises?|conjures?|reincarnat(?:e|es|ed|ing))\b", re.I),
    "eff_casts_spell": re.compile(r"\b(?:casts? your|casts? [A-Z][a-z]+|triggers? your|fires? your|also casts?|casts? a copy)\b"),
    "eff_minion_learns": re.compile(r"\b(?:allies? (?:learn|gain|cast)|minions? (?:learn|gain|cast)|summoned .*? (?:learn|gain|cast|have)|gains? the ability|teaches? you)\b", re.I),
    "eff_replace": re.compile(r"\binstead\b|\breplaces?\b", re.I),
    "eff_recast": re.compile(r"\b(?:recast|cast(?:s|ing)? .*?again|twice|additional time|echo|chains? to|bounce(?:s|ing)?|repeat(?:s|ed|ing)?|extra attack|attacks? .*?twice|additional (?:target|projectile|beam|bolt|strike|swipe|attack)s?)\b", re.I),
    "eff_consume_charges": re.compile(r"\b(?:consumes? .*?charges?|spends? .*?charges?|all remaining charges?|regains? .*?charges?|refunds? .*?charges?|gains? .*?charges?|charges?)\b", re.I),
    "eff_terrain": re.compile(r"\b(?:clouds?|chasm|lava|ice tiles?|melts?|melting|destroy(?:s|ing)? walls?|creates? .*?walls?|walls? of|turns? .*?(?:walls?|floor|chasm|tiles?)|through walls?|impassable|travers)\b", re.I),
    "eff_displace": re.compile(r"\b(?:teleports?|blinks?|pulls?|pushes?|knocks? back|swaps?|slides?|drags?|moves? .*?toward|moves? .*?away|movement speed|move speed|extra step|free move)\b", re.I),
    "eff_heal": re.compile(r"\b(?:heals?|healing|restores? .*?hp|regain(?:s|ing)? .*?hp|life\s*drain|lifesteal|regenerat(?:e|es|ion)|gains? [^.!?;\n]{0,20}max hp)\b", re.I),
    "eff_shield": re.compile(r"\b(?:shields?|sh\b|blocks? damage|invulnerab)\b", re.I),
    "eff_resist_up": re.compile(r"\b(?:gains? .*?resist|increases? .*?resist|\+\d+%? .*?resist|immune to)\b", re.I),
    "eff_resist_down": re.compile(r"\b(?:reduces? .*?resist|loses? .*?resist|-\d+%? .*?resist|vulnerab|penetrates? resist|ignores? resist|shreds?)\b", re.I),
    "eff_convert": re.compile(r"\b(?:converts?|charms?|mind control|turns? .*?into|transforms?|polymorph|allies? with you|fights? for you)\b", re.I),
    "eff_sacrifice": re.compile(r"\b(?:sacrifices?|kills? an? ally|destroys? an? ally|consumes? an? ally)\b", re.I),
    "eff_buff_stat": re.compile(r"\b(?:gains? \+|bonus |increases? |doubled|tripled|halved|multiplied|grants? |extra |additional |more damage|pierc(?:e|es|ing)|penetrat(?:e|es|ing))\b", re.I),
    "eff_speed_quick": re.compile(r"\b(?:quick ?cast|doesn't end (?:your )?turn|does not end (?:your )?turn|free action|cooldown|takes? half of your turn|half a turn)\b", re.I),
    "eff_permanent": re.compile(r"\b(?:permanent(?:ly)?|for the rest of the (?:level|realm|game)|indefinitely)\b", re.I),
    "eff_temporary": re.compile(r"\b(?:for \d+ turns?|temporary|temporarily|lasts? \d+ turns?|duration)\b", re.I),
    "tgt_self": re.compile(r"\b(?:yourself|the wizard|you gain|you heal|you teleport|on yourself|around you)\b", re.I),
    "tgt_allies": re.compile(r"\b(?:allies|ally|minions?|friendly|summoned)\b", re.I),
    "tgt_enemies": re.compile(r"\b(?:enemies|enemy|foes?|hostile)\b", re.I),
    "tgt_random": re.compile(r"\b(?:random(?:ly)?)\b", re.I),
    "tgt_los": re.compile(r"\b(?:line of sight|los|anywhere|no line of sight)\b", re.I),
    "lim_once_per_level": re.compile(r"\b(?:once per (?:level|realm)|first time each (?:level|realm))\b", re.I),
    "lim_hp_cost": re.compile(r"\b(?:costs? .*?hp|hp cost|lose \d+ hp|takes? \d+ .*?damage)\b", re.I),
    "lim_drawback": re.compile(r"\b(?:cannot|can't|no longer|loses? |reduces? your|unable to|only be cast|forbidden)\b", re.I),
}

STRUCT_VOCAB = tuple(sorted([*STRUCT_RULES.keys(), "eff_status"]))

TRACKED_BONUS_ATTRS = (
    "damage", "radius", "range", "duration", "num_targets", "num_summons", "max_charges",
    "minion_health", "minion_damage", "minion_range", "minion_duration", "max_channel",
    "hp_cost", "requires_los", "quick_cast", "shot_cooldown", "shields",
    "bonus_damage", "lives", "other",
)

TRACKED_PCT_ATTRS = (
    "damage", "range", "duration", "num_targets", "num_summons", "max_charges",
    "minion_health", "minion_damage", "minion_range", "minion_duration", "max_channel", "hp_cost",
)

SCHOOL_TAGS = (
    "Arcane", "Blood", "Chaos", "Conjuration", "Dark", "Dragon", "Enchantment", "Eye",
    "Fire", "Holy", "Ice", "Lightning", "Metallic", "Nature", "Orb", "Ritual", "Slime",
    "Sorcery", "Translocation", "Word",
)

RESIST_TAGS = ("Fire", "Ice", "Lightning", "Dark", "Holy", "Arcane", "Poison", "Physical")

META_VOCAB = (
    "meta_kind_spell",
    "meta_kind_upgrade",
    "meta_kind_equipment",
    *(f"meta_attr_{attr}" for attr in TRACKED_BONUS_ATTRS),
    *(f"meta_val_{attr}" for attr in TRACKED_BONUS_ATTRS),
    *(f"meta_pct_{attr}" for attr in TRACKED_PCT_ATTRS),
    *(f"meta_tag_{tag.lower()}" for tag in SCHOOL_TAGS),
    *(f"meta_resist_{tag.lower()}" for tag in RESIST_TAGS),
)


def _sentence_prefix(text: str, pos: int, window: int = 35) -> str:
    snippet = text[max(0, pos - window):pos]
    cut = max((snippet.rfind(ch) for ch in _SENTENCE_BREAKS), default=-1)
    return snippet[cut + 1:] if cut >= 0 else snippet


def _symlog_scaled(value: float) -> float:
    scaled = math.copysign(math.log1p(abs(value)), value) / 4.0
    return max(-1.0, min(1.0, scaled))


class DescIndex:
    """Lightweight deterministic catalog key -> row mapping (row 0 is reserved for padding)."""

    def __init__(self, spell_names: tuple[str, ...], upgrade_keys: tuple[tuple[str, str], ...],
                 equipment_names: tuple[str, ...], catalog_spells: tuple[str, ...],
                 catalog_equipment: tuple[str, ...]):
        self.spell_names = tuple(sorted(set(spell_names)))
        self.upgrade_keys = tuple(sorted(set(upgrade_keys)))
        self.equipment_names = tuple(sorted(set(equipment_names)))
        self.catalog_spells = tuple(catalog_spells)
        self.catalog_equipment = tuple(catalog_equipment)

        offset = 1
        self.spell_to_row = {name: offset + i for i, name in enumerate(self.spell_names)}
        offset += len(self.spell_names)
        self.upgrade_to_row = {key: offset + i for i, key in enumerate(self.upgrade_keys)}
        offset += len(self.upgrade_keys)
        self.equipment_to_row = {name: offset + i for i, name in enumerate(self.equipment_names)}
        self.num_rows = offset + len(self.equipment_names)

    @classmethod
    def from_game(cls, game) -> "DescIndex":
        originals = getattr(game, "_riftnet_shop_catalogs", None)
        spells, equipment = originals if originals is not None else (game.all_player_spells, game.all_player_items)
        spell_names = tuple(spell.name for spell in spells)
        upgrade_keys = tuple((spell.name, upgrade.name) for spell in spells for upgrade in spell.spell_upgrades)
        equipment_names = tuple(item.name for item in equipment)
        return cls(spell_names, upgrade_keys, equipment_names, spell_names, equipment_names)

    def spell_row(self, name: str) -> int:
        return self.spell_to_row.get(name, 0)

    def upgrade_row(self, spell_name: str, upgrade_name: str) -> int:
        return self.upgrade_to_row.get((spell_name, upgrade_name), 0)

    def equipment_row(self, name: str) -> int:
        return self.equipment_to_row.get(name, 0)

    def ordered_keys(self) -> tuple[tuple[str, ...], ...]:
        return (
            *(("spell", name) for name in self.spell_names),
            *(("upgrade", spell_name, upg_name) for spell_name, upg_name in self.upgrade_keys),
            *(("equipment", name) for name in self.equipment_names),
        )

    def spell_id_to_desc(self, spell_names=None) -> np.ndarray:
        names = self.catalog_spells if spell_names is None else spell_names
        mapping = np.zeros(SPELL_CATALOG_SIZE, dtype=np.int64)
        for index, name in enumerate(names, 1):
            if index >= SPELL_CATALOG_SIZE:
                break
            mapping[index] = self.spell_row(name)
        return mapping

    def shop_fixed_desc(self, spell_names=None, equipment_names=None) -> np.ndarray:
        spells = self.catalog_spells if spell_names is None else spell_names
        equipment = self.catalog_equipment if equipment_names is None else equipment_names
        mapping = np.zeros(SHOP_DONE - SHOP_OFFSET + 1, dtype=np.int64)
        for index, name in enumerate(spells):
            if index >= SPELL_CATALOG_SIZE - 1:
                break
            mapping[index] = self.spell_row(name)
        eq_start = EQUIPMENT_OFFSET - SHOP_OFFSET
        for index, name in enumerate(equipment):
            if eq_start + index >= SHOP_DONE - SHOP_OFFSET:
                break
            mapping[eq_start + index] = self.equipment_row(name)
        return mapping


def render_description(obj, Level, parent=None) -> str:
    """Resolve an engine Spell / Upgrade / Equipment tooltip string in English."""
    raw = obj.get_description()
    if raw is None:
        return ""
    loc_mod = sys.modules.get("Localisation")
    prev_locale = None
    switched = False
    if loc_mod is not None and hasattr(loc_mod, "get_locale"):
        prev_locale = loc_mod.get_locale()
        if prev_locale != loc_mod.ENGLISH:
            loc_mod.set_locale(loc_mod.ENGLISH)
            switched = True
    try:
        fmt = {}
        if parent is not None and hasattr(parent, "fmt_dict"):
            fmt.update(parent.fmt_dict() or {})
        if hasattr(obj, "fmt_dict"):
            fmt.update(obj.fmt_dict() or {})
        if isinstance(raw, list):
            parts = [Level.resolve_text(part, fmt=fmt) for part in raw if part]
            return "\n".join(part for part in parts if part)
        return Level.resolve_text(raw, fmt=fmt)
    finally:
        if switched and loc_mod is not None:
            loc_mod.set_locale(prev_locale)


def strip_markup(text: str) -> str:
    """Replace `[display:key]` with `display` and `[key]` with `key`."""
    return _BRACKET_RE.sub(lambda m: m.group(1).split(":")[0], text)


def _is_numeric_token(token: str) -> bool:
    cleaned = token.replace(".", "").replace("-", "").replace("+", "").replace("%", "")
    return not cleaned or cleaned.isdigit() or (token.startswith("{") and token.endswith("}"))


def extract_highlight_keywords(text: str) -> tuple[set[str], set[str]]:
    """Extract canonical highlighted `[...:key]` keywords plus negation-derived structural tags."""
    keywords: set[str] = set()
    neg_struct: set[str] = set()
    for match in _BRACKET_RE.finditer(text):
        key = match.group(1).split(":")[-1].strip().lower()
        if _is_numeric_token(key):
            continue
        key = KEYWORD_SYNONYMS.get(key, key)
        if key in STATUS_KEYWORDS:
            prefix = _sentence_prefix(text, match.start())
            if _NEG_RESIST_RE.search(prefix):
                neg_struct.add("eff_resist_up")
                continue
            if _NEG_CANT_RE.search(prefix):
                neg_struct.add("lim_drawback")
                continue
        keywords.add(key)
    return keywords, neg_struct


def extract_structural_tags(plain_text: str, *, owner_triggers=(), global_triggers=()) -> set[str]:
    """Extract structural mechanism tags from stripped text and optional runtime triggers."""
    tags: set[str] = set()
    for name, pattern in STRUCT_RULES.items():
        if pattern.search(plain_text):
            tags.add(name)
    for match in _STATUS_PATTERN.finditer(plain_text):
        prefix = _sentence_prefix(plain_text, match.start())
        if _NEG_RESIST_RE.search(prefix):
            tags.add("eff_resist_up")
        elif _NEG_CANT_RE.search(prefix):
            tags.add("lim_drawback")
        else:
            tags.add("eff_status")
    for is_global, trigger_map in ((False, owner_triggers), (True, global_triggers)):
        for event in trigger_map or ():
            event_name = event.__name__ if hasattr(event, "__name__") else str(event)
            if event_name == "EventOnUnitAdded":
                tags.add("trig_on_summon" if is_global else "trig_on_level")
                continue
            mapped = TRIGGER_CLASS_MAP.get(event_name)
            if mapped:
                tags.add(mapped)
    return tags


def _iter_attr_bonuses(mapping):
    if not mapping:
        return
    for key, value in mapping.items():
        if isinstance(value, dict):
            for attr, amount in value.items():
                if isinstance(amount, (int, float)):
                    yield attr, amount
        elif isinstance(value, (int, float)):
            yield key, value


def extract_structured_meta(obj, kind: str) -> tuple[dict[str, float], bool]:
    """Extract structured runtime metadata (non-text) and whether meaningful meta exists."""
    features: dict[str, float] = {f"meta_kind_{kind}": 1.0}
    meaningful = False
    tracked_set = set(TRACKED_BONUS_ATTRS) - {"other"}
    pct_tracked_set = set(TRACKED_PCT_ATTRS)
    school_set = {tag.lower() for tag in SCHOOL_TAGS}
    resist_set = {tag.lower() for tag in RESIST_TAGS}

    if kind != "spell":
        attr_sums: dict[str, float] = {}
        pct_sums: dict[str, float] = {}
        for attr_name in ("spell_bonuses", "global_bonuses", "tag_bonuses"):
            for attr, amount in _iter_attr_bonuses(getattr(obj, attr_name, None)):
                meaningful = True
                canonical = attr if attr in tracked_set else "other"
                attr_sums[canonical] = attr_sums.get(canonical, 0.0) + float(amount)
        for attr_name in ("spell_bonuses_pct", "global_bonuses_pct", "tag_bonuses_pct"):
            for attr, amount in _iter_attr_bonuses(getattr(obj, attr_name, None)):
                meaningful = True
                canonical = attr if attr in pct_tracked_set else "other"
                if canonical in pct_tracked_set:
                    pct_sums[canonical] = pct_sums.get(canonical, 0.0) + float(amount)
                else:
                    features["meta_attr_other"] = 1.0
        for attr, total in attr_sums.items():
            features[f"meta_attr_{attr}"] = 1.0
            features[f"meta_val_{attr}"] = _symlog_scaled(total)
        for attr, total in pct_sums.items():
            features[f"meta_attr_{attr}"] = 1.0
            features[f"meta_pct_{attr}"] = _symlog_scaled(total)

        for attr_name in ("tag_bonuses", "tag_bonuses_pct"):
            mapping = getattr(obj, attr_name, None) or {}
            for tag in mapping:
                tag_name = getattr(tag, "name", str(tag)).lower()
                if tag_name in school_set:
                    features[f"meta_tag_{tag_name}"] = 1.0

        for tag in getattr(obj, "tags", None) or ():
            tag_name = getattr(tag, "name", str(tag)).lower()
            if tag_name in school_set:
                features[f"meta_tag_{tag_name}"] = 1.0

        resists = getattr(obj, "resists", None) or {}
        for tag, value in resists.items():
            tag_name = getattr(tag, "name", str(tag)).lower()
            if tag_name in resist_set and isinstance(value, (int, float)):
                meaningful = True
                features[f"meta_resist_{tag_name}"] = max(-1.0, min(1.0, float(value) / 100.0))

        if getattr(obj, "spells", None):
            meaningful = True

    return features, meaningful


@dataclass(frozen=True)
class DescCatalog:
    index: DescIndex
    vocab: tuple[str, ...]
    table: np.ndarray
    spell_id_to_desc: np.ndarray
    shop_fixed_desc: np.ndarray
    desc_hash: str
    coverage: dict


def build_desc_catalog(game, Level) -> DescCatalog:
    """Build the deterministic numeric feature table and coverage stats from the live catalog."""
    index = DescIndex.from_game(game)
    originals = getattr(game, "_riftnet_shop_catalogs", None)
    spells, equipment = originals if originals is not None else (game.all_player_spells, game.all_player_items)
    spell_by_name = {spell.name: spell for spell in spells}
    upgrade_by_key = {(spell.name, u.name): (spell, u) for spell in spells for u in spell.spell_upgrades}
    equip_by_name = {item.name: item for item in equipment}

    records = []
    kw_freq = Counter()
    for key in index.ordered_keys():
        kind = key[0]
        if kind == "spell":
            obj, parent = spell_by_name[key[1]], None
        elif kind == "upgrade":
            parent, obj = upgrade_by_key[(key[1], key[2])]
        else:
            obj, parent = equip_by_name[key[1]], None
        raw_text = render_description(obj, Level, parent=parent)
        plain = strip_markup(raw_text)
        kw_set, neg_struct = extract_highlight_keywords(raw_text)
        struct_set = extract_structural_tags(
            plain,
            owner_triggers=getattr(obj, "owner_triggers", ()) if kind != "spell" else (),
            global_triggers=getattr(obj, "global_triggers", ()) if kind != "spell" else (),
        ) | neg_struct
        meta_dict, meaningful_meta = extract_structured_meta(obj, kind)
        for kw in kw_set:
            kw_freq[kw] += 1
        records.append((key, kw_set, struct_set, meta_dict, meaningful_meta))

    frequent_kw = sorted(kw for kw, count in kw_freq.items() if count >= 3)
    frequent_kw_set = set(frequent_kw)
    vocab = tuple([*(f"kw_{kw}" for kw in frequent_kw), "kw_other", *STRUCT_VOCAB, *META_VOCAB])
    col_of = {name: col for col, name in enumerate(vocab)}

    table = np.zeros((index.num_rows, len(vocab)), dtype=np.float32)
    counts = {kind: {"total": 0, "covered": 0, "uncovered": []} for kind in ("spell", "upgrade", "equipment")}

    for row, (key, kw_set, struct_set, meta_dict, meaningful_meta) in enumerate(records, 1):
        kind = key[0]
        counts[kind]["total"] += 1
        if struct_set or meaningful_meta:
            counts[kind]["covered"] += 1
        else:
            counts[kind]["uncovered"].append(":".join(key[1:]))
        for kw in kw_set:
            col_name = f"kw_{kw}" if kw in frequent_kw_set else "kw_other"
            table[row, col_of[col_name]] = 1.0
        for st in struct_set:
            table[row, col_of[st]] = 1.0
        for mk, mv in meta_dict.items():
            table[row, col_of[mk]] = mv

    coverage = {}
    for kind, info in counts.items():
        total = info["total"]
        coverage[kind] = {
            "total": total,
            "covered": info["covered"],
            "rate": round(info["covered"] / total, 4) if total else 1.0,
            "uncovered_keys": info["uncovered"],
        }

    digest = blake2b(digest_size=16)
    header = json.dumps({"vocab": vocab, "keys": index.ordered_keys()}, separators=(",", ":"), ensure_ascii=True)
    digest.update(header.encode("utf-8"))
    digest.update(np.ascontiguousarray(table).tobytes())

    return DescCatalog(
        index=index,
        vocab=vocab,
        table=table,
        spell_id_to_desc=index.spell_id_to_desc(),
        shop_fixed_desc=index.shop_fixed_desc(),
        desc_hash=digest.hexdigest(),
        coverage=coverage,
    )


def save_desc_cache(catalog: DescCatalog, directory: Path = DESC_CACHE_DIR) -> tuple[Path, Path]:
    """Persist numeric table and coverage stats locally (never raw descriptions)."""
    directory.mkdir(parents=True, exist_ok=True)
    meta_path = directory / "desc_meta.json"
    table_path = directory / "desc_table.npz"

    meta = {
        "desc_hash": catalog.desc_hash,
        "shape": list(catalog.table.shape),
        "vocab": list(catalog.vocab),
        "keys": [list(key) for key in catalog.index.ordered_keys()],
        "coverage": catalog.coverage,
    }
    meta_tmp = directory / "desc_meta.json.tmp"
    meta_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    meta_tmp.replace(meta_path)

    table_tmp = directory / "desc_table.npz.tmp"
    with table_tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            table=catalog.table,
            spell_id_to_desc=catalog.spell_id_to_desc,
            shop_fixed_desc=catalog.shop_fixed_desc,
        )
    table_tmp.replace(table_path)
    return meta_path, table_path
