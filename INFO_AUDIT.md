# Information audit

| Visible information | GUI path | Current input | Full-info encoding or omission |
| --- | --- | --- | --- |
| Floor, wall, chasm, walkability, board extent | draw_level, draw_cached_terrain | board walkable and transparent | Existing geometry distinguishes base terrain. Decoration omitted. |
| LOS, legal targets, impacted tiles, enemy threat overlays | draw_targeting, draw_los, draw_threat | terrain, range, legal-action mask, optional distance | Adds the all-hostile threat overlay and player-origin LOS. Selected-unit, cursor-origin and spell impact overlays are omitted. |
| Portal location, lock, spawn families, bosses, components, deployment preview | draw_examine_portal, draw_level | board, portals aggregates/IDs, current deployment board | During rift choice, every open rift includes its cached deployment board. Individual portal tooltip details remain partial. |
| Shrines, shops, orbs, hearts, item/component pickups, vaults | draw_prop, try_examine_tile, draw_examine_shop, draw_examine_component | board classes and managed shop rows | Prop and payload identity. Arbitrary shrine offers and descriptions omitted. |
| Clouds, fires, webs, secondary ground effects | draw_cloud, try_examine_tile, draw_examine_misc | absent | Identity, duration and damage as available in public description. Animations omitted. |
| Unit identity, allegiance, HP, shields, resistances, tags, lifetime, flight, stationary, burrowing, lair/boss | draw_unit, draw_examine_unit, draw_character | board allegiance and HP ratio, optional units/unit_ids for nonplayer | Unit stats, identity, tags and resistances including player. |
| Passive abilities, buffs/debuffs, duration, stacks, stack rules, stun, tooltips | draw_examine_unit, draw_character | indirect effects on stats and mask | Status channels and hashed buff identities. Free-form mechanics represented by identity. |
| Monster spell name, range, area, damage/type, cooldown and remaining cooldown, quick cast, HP cost, summons, grantor | draw_examine_unit, draw_examine_spell, get_extra_examine_targets | optional peak damage and range | Per-ability stats, identity, targeting flags and summon count when defined. Recursive unit previews and grantor omitted. |
| Player HP, SP, shields, realm, turn, quick-cast half step, clear/deploy state | draw_character, draw_turn_stats, draw_level | partial player HUD | Turn, quick-cast state, and extended player unit stats. |
| Player spell charges/max, range, radius, damage/types/tags, level, cooldown, LOS, shape, quick cast, HP cost, upgrades | draw_character, draw_char_sheet, draw_examine_spell, draw_examine_upgrade | spells, spell_ids, partial shop ownership | Spell stats, types/tags and upgrade identity. Arbitrary description fields and exact shape omitted. |
| Skills, equipment, consumables, components/tag totals, wishlist, recipes | draw_character, draw_char_sheet, draw_examine_equipment_list, draw_examine_component | partial shop ownership and tag totals | Inventory identities/counts. GUI wishlist and complete prospective recipes omitted. |
| Shop prices, stock, availability, requirements, recipes, search, filters, confirmation | draw_shop, draw_char_sheet, draw_examine_upgrade, draw_examine_shop | managed shop rows and state | Existing rows. Arbitrary shrine stock, full requirements and GUI preferences omitted. |
| Combat log, last action, damage and healing summaries, bestiary and unlocks, run history | draw_turn_stats, draw_combat_log, draw_level_stats, draw_gameover, draw_bestiary_shop, draw_reminisce | snapshot only | Log, account and historical screens omitted. |

Existing wrapper inputs outside the GUI include build priors and mixture weight, managed or forced shop availability, wrapper action-mask constraints, and locks imposed on unchosen portals. Distance maps and summary portal stats derive from visible/previewable information. New groups do not inspect RNG or unpreviewed future realms.

## GUI details and coverage boundaries

| Visible detail | GUI path | Current and new coverage |
| --- | --- | --- |
| Last move, cast, channel, wait or stun; damage dealt by source, self/ally damage, healing and kills | draw_turn_stats, draw_combat_log | No history input. Current state and current effects are encoded. |
| Timed-mode countdown and animation speed | draw_character, draw_options_menu | Omitted. The headless runs use turn-based decisions. |
| Unit movement frame, facing, affiliation markers, spell/equipment flash, selection cursor and visual effects | draw_unit, draw_character, draw_level | Unit allegiance and positions are encoded. Display and animation state are omitted. |
| Actual occupied cells of large units, melee reach relative to footprint, and deploy/cast mask | draw_unit, draw_targeting | Occupied cells already share board features. New per-unit data follow the same footprint; exact action legality remains in the action mask. |
| Faction changes and timed summons | draw_examine_unit | Board allegiance follows current hostility. New unit lifetime, current status and identity features apply to allies as well. Owning summoner and original faction are omitted. |
| Alternate tooltips for monster previews, component tags, equipment produced, descriptions, modifier values and triggered effects | get_extra_examine_targets, draw_examine_component, draw_examine_upgrade, draw_examine_equipment_list | Tags, learned spell values, ownership and identities are structured. Nested previews and exact text/modifier-by-source lists are omitted. |
| Unit spell damage displayed by type, random damage ranges, minion previews and custom attributes such as healing, duration, or number of targets | draw_examine_unit, draw_examine_spell | Damage/ability IDs, effective common stats, damage-type flags and existing example summon IDs are encoded. Random ranges, individual typed damage amounts and custom attributes beyond the fixed schema are omitted. |
| Cloud effect details such as trigger probability, damage type, secondary proc, destruction conditions | draw_examine_misc, draw_cloud | Identity, duration and direct numeric damage where the engine exposes it as a field. The installed build exposes one persistent cloud slot per tile. Cloud descriptions and conditional effects are omitted. |
| Component crafting ingredients and available item recipes, projected equipped effects, selected filters and wishlist | draw_shop, draw_char_sheet, draw_examine_upgrade, draw_character | Owned component and tag counts, managed shop features, and equipped identities are encoded. With `--craft-choice`, the active recipe, outstanding tag counts and per-component selection state are encoded. Projected effects, filters and wishlist are omitted. |
| Optional vault examine and encounter category, visible portal roster and loot | draw_examine_vault_portal, draw_examine_portal | Existing portal IDs and counts require portal_info. At rift choice, full-info encodes every open rift's cached deployment board without reading further realms. |
| Remaining rift rerolls | draw_character | With `--rift-reroll`, one float32 stores the remaining count. The button implies one use and displays the quantity when it exceeds one. |
| Bestiary entries and slain gating, archives, achievements, run results, settings and challenge selection | draw_bestiary_shop, draw_reminisce, draw_level_stats, draw_gameover, draw_wardrobe_shop, draw_options_menu, draw_pick_trial, draw_setup_custom | Omitted. The headless observation describes current play rather than account, past-run or setup state. |

The fixed encoder keeps four abilities per tile, eight distinct buff names per unit, six upgrades per player spell and 48 distinct inventory entries. Named status aggregates still scan all buffs. Hashed identities can collide, and finite normalization caps reduce precision for unusually large values. Those limits can hide details the GUI lists in full. There is no separately activatable player consumable inventory in this installed build. Components are inventory consumables used by the existing crafting actions.

## Observation field map

| Group | Values |
| --- | --- |
| unit_detail, detail_ids | Per-tile absolute current and maximum HP with log scaling, shields, flying/stationary/burrowing, lair/boss markers, summon lifetime, tags and signed resistances. IDs identify the unit, prop and cloud. |
| status, buff_detail, buff_ids | Named status pairs hold longest remaining duration and count. Individual buff rows hold longest duration, count by name, numeric damage where available and stack rule. Positive count with zero duration indicates an indefinite effect. Duration uses a 30-turn scale and counts use an eight-stack scale. |
| abilities, ability_ids, summon_ids | Per-slot range, radius, damage, cooldown, turns remaining, melee/ranged/summon flags, summon count, LOS, quick cast, HP cost, current/max charges, level, empty/self-targeting flags, damage type and tags. Summon ID is present where the spell exposes an example unit. |
| tactical | All-hostile threat, distinct hostile count divided by 20, maximum exposed single-ability damage divided by 200, and player-origin LOS. Counts and damage are clipped at one. |
| clouds | Expiration on a 30-turn scale and direct damage on a 200-damage scale. |
| player_detail, player_buff_ids | The player's extended unit and status values remain present during rift deployment. The HUD turn uses log scaling and a separate quick-cast flag. |
| spell_detail, spell_upgrades | Extended spell stats and hashes of purchased upgrades for each spell slot. |
| inventory, inventory_ids, component_tags | Item kind, count, name identity and component tag totals. The kind distinguishes equipment, item entries, components and upgrades/skills. |

## Tactical overlays

The threat mask uses the unhighlighted rule in `draw_threat`. Hostile centers always count. On walkable or flyable tiles, the engine evaluates each hostile's spells and buffs with custom threat predicates. The damage channel uses the largest numeric ability damage available on a reaching ability, before resistance and shields. Effects described only in text or implemented as conditional or sequential damage without a numeric damage stat contribute no damage value. Occupying a tile contributes to its count, and contributes damage only if an ability reaches it.

Player-origin LOS calls the same symmetric `Level.can_see` as `draw_los`. During deployment it uses the displayed preview terrain and the player's current coordinates. The GUI can move the LOS origin to the cursor or deploy target and can highlight one enemy at a time.

The observation caches each decision's channels. Across decisions, it reuses LOS by origin and terrain generation and reuses ability footprints when their known dependencies match. For the stock `SimpleBurst` predicate, the encoder generates the engine's impacted tiles once and applies the same radius check. Other custom threat predicates run directly.

## Rift choice previews

At rift choice, `rift_previews` is indexed by the current realm's rift tiles. Each record uses the same board, unit, distance and full-info tile encoders as the deployment view, with LOS anchored at the rift entrance. The sparse sequence contains only open, previewed rifts. Missing tiles and inactive decisions have zero preview contribution. The encoder consumes the immediate realm already generated by auto-preview. It leaves deeper portal data out.

The ordinary generator requests up to three exits. The engine also supports the portal-count mutator and runtime portals from equipment and pickups. There can be at most one portal per tile, so the variable-length representation covers every open portal on the 18×18 board without a three-exit cap.

The actor sends the variable data through its pipe only at rift choice. Rollouts hold sparse records for those decisions. Inference encodes just those boards outside the fixed CUDA graph and stages their logit offsets into it. PPO encodes the relevant records on each minibatch with the same board trunk and keeps gradients through the preview score.

### Rift reroll

The action is available at a cleared realm's input boundary while a charge remains and the
level view is accessible. Deployment, game over, victory, and open shopping, shrine or
crafting phases mask it. Reroll uses the engine's `try_reroll_rifts` and costs zero turns,
zero realm-budget steps and zero reward. The old binding is cleared, and the replacements
are previewed in engine prop order through the same path as rifts after a clear. That path
uses each destination generator's `make_level`, which native deployment uses on first entry.

The optional logit uses the shared rift-choice context and `log1p` of the visible count.
Its weights start at zero with a trainable bias of −6. Older action indices and the shape
of the rift-choice head are preserved. Snapshots preserve the engine's remaining charges and
used realms along with the environment's per-episode count and realms where reroll was legal.

GUI replay uses the character-panel button handler. It compares the remaining count, portal
positions and a digest of every replacement preview. `record` and `validate` accept
`--pin-unit-hashes` for replay diagnostics involving engine unit sets.

## Step 9 shop and shrine audit

Checked the installed build 24995190 in `RiftWizard3.py`, `Game.py`, `Level.py`, `LevelRewards.py`, `LevelGen.py`, and `Vaults.py`.

### Spellbook and crafting

- `process_level_input` gates actionable input on `can_execute_inputs`. The spellbook and crafting bindings are available when it is the wizard's input boundary and deployment animations have settled. Enemies can be alive or adjacent. The bindings also work after a clear, before walking to a rift, and during deployment targeting. `Game.is_awaiting_input` returns true while a next realm is selected.
- The spellbook opens an owned spell's upgrades, also accessible from the character sheet. `Game.can_buy_upgrade` checks ownership, the prerequisite spell, two purchased upgrades per spell, the spell-slot limit and SP. Shrine-specific effects use their own checks.
- Crafting opens component selection, accounts for required tags, and spends the chosen components on confirmation. The engine checks unique equipment, spellbook capacity, and recipe costs. The default craft action uses the deterministic ingredient solver. With `--craft-choice`, the craft slot opens selection. The wizard can choose any unpicked component that shares a required tag or when Any remains, or cancel. Components are listed in inventory order, including duplicates. The final pick completes the animation and confirmation implicitly. The GUI replay drives the native component handler and confirms the resulting prompt.
- The selection observation uses full-info identity hashing and tag channels. The target has exact per-tag recipe and remaining counts. Component slots carry identities, tag membership, picked flags and legal flags. The 256 individual slots supplement the 48 distinct-entry inventory encoder and raise an error on overflow. Normal realm generation places up to three components per realm after the first, plus components obtained through other game systems.
- The component prior is a deterministic advisory computation from the visible recipe, remaining tags and inventory. Its learnable weight starts at 8 logits. No projected component-hook effects enter observations or rewards. Effect metrics compare the equipment's gameplay fields before and after each hook in the engine purchase.
- `confirm_buy` calls `Game.try_shop`. It changes the inventory and spends SP or components without requesting a level action. The simulation turn stays fixed. A local shrine menu is modal and uses that prop's inventory.

### Realm rewards and vault props

`LevelGen` rolls from the reward table in `LevelRewards`. Vault maps additionally place the Spider, Necromancy and Perfection shrines, an Equipment Chest, a fixed Slime/Eye/Chaos Bookshelf, and Ruby Hearts. The Ruby Heart and rolled rare components are automatic pickups. Vault portals use ordinary portal interaction. Bestiary, wardrobe and other account menus have no board shop action.

`try_examine_tile` gives examination priority to another unit, then a cloud, then a prop. `draw_examine_shop` shows a name, icon and description when the offer list is empty. If offers are already present, it lists their names and icons. Static generated offers are therefore visible on the board and in deployment previews. The dynamic shrines populate their offers on entry. The GUI can reopen a closed shop with Interact while standing on it. Confirm advances to the next stage or applies the selected offer. Back at stage two returns to stage one. Back at stage one closes the menu and leaves the prop. Confirming a reusable shrine uses the same close or back logic, so surviving two-stage shrines return to their first list.

| Prop | Offers, cost and result |
| --- | --- |
| Duplication Shrine | Choose owned crafted equipment. Creates a copy and reapplies its craft inputs for free. Consumed. |
| Shrine of Reformation | Choose an owned spell or crafted equipment. Permanently removes and bans it from the catalog, refunding the spell's SP and upgrade SP or the equipment's craft components. Reusable. |
| Shrine of Knowledge | Choose a component with a matching unowned spell. Spends it to learn a random matching spell with random upgrades based on the number of component tags. Consumed. |
| Evolution Shrine | Choose a compatible component, then an owned spell with an available upgrade. Spends the component for a random missing upgrade. Three uses. |
| Dissolution Shrine | Choose an owned spell to permanently remove and ban along with its upgrades. Spawns components with matching tags based on the total original SP cost. Reusable. |
| Spellgraft Shrine | Choose a component, then an owned spell missing one of its tags. Spends the component to add a random missing tag from it. Consumed. |
| Chronomancy Shrine | Choose a charged spell. Replaces its charge cost with a cooldown increased by its spell level. Free and consumed. |
| Shrine of Offering | Choose a component, then one of its tags. Spends the component to increase the frequency of the tag in future realm component drops. Consumed. |
| Shrine of Haste | Choose an owned spell to grant quickcast. Free and consumed. |
| Transmutation Shrine | Choose a component, then a different component with a shared tag. Trades one for the other. Three uses. |
| Scroll of Spells | Four generated spells, shown on examine. Choose one unowned spell for free. Consumed. |
| Tavern | Three generated permanent companions, shown on examine. Choose one for free. Consumed. |
| Bookshelf | Up to four generated tomes, shown on examine. Choose one for free. Consumed. |
| Equipment Chest | Four mini idols, shown on examine. Choose one for free. Consumed. |
| Shrine of Perfection | Automatic. A random owned spell with missing upgrades gains all its upgrades. Consumed when a spell can benefit. |
| Shrine of Spiders | Automatic. Equips Spider Carapace Robe for the Spider tag, web generation and web interactions. Consumed. |
| Shrine of Necromancy | Automatic. Equips Necromancer's Locket for the Undead tag, Dark and Holy resistance changes, Dark charges and SP refunds. Consumed. |

### Policy and evaluation

The policy scores board and purchase slots in one masked categorical distribution. At a mixed decision it normalizes the shop group against the legal board log-mass, then applies a trainable log-odds gate. The gate starts at -4.6 plus 1.6 times the current prior weight if the recommended purchase is legal. That gives roughly 1% initial purchase probability without a recommended item and 4.7% with a full-weight recommendation. Conditional item ranks keep the checkpoint's shop logits and prior. Long advantages, the shop entropy coefficient, and off-prior statistics use selected purchase transitions in anytime mode. The same purchase head keeps its original shape for checkpoint growth.

Shrine offers use hashed item IDs shared with full-info, plus an item kind and an owned spell slot if applicable. The menu records the shrine ID, stage, selected component and remaining uses. The board records shrine IDs, remaining uses and generated static offers, including the immediate rift previews. The active menu uses pages of 32 slots, Back, and page controls. Shop purchases and shrine actions count toward decision budgets. Catalog holes stay stable after a shrine permanently removes something.

Practice rolls once per episode. Active episodes get one random eligible spell and one random eligible upgrade at each trigger. Phase mode triggers at reset, clear and deployment. Anytime mode triggers at reset and deployment. The normal spell-slot and upgrade eligibility rules still apply. The environment temporarily funds each purchase, restores the policy's previous SP, and records it separately. Equipment practice is omitted. Practice can occupy a spell or upgrade slot.

Pickup rates count pickups on realms the wizard finished, including a cleared current realm at termination. The denominator is the unique pickups observed on the ground or emitted through the pickup event. A removed prop without a pickup event is uncollected. Cast rates use one opportunity per decision with at least one legal target for that spell. Shrine and equipment spell grants have an additional source category. Replay validation for new flags uses the comparison tool's deterministic frame deadline. It retains the original Pygame loop and removes wall-clock-dependent delay before the game checks death.

The engine's shrine purchase rules can bypass its ordinary spell cap. If a shrine grants an eleventh spell, the current ten-slot model cannot target casts with that extra spell. Crafting chooses one valid ingredient set per recipe slot. Different valid ingredient sets can produce different equipment effects in the GUI.

### Miniboss practice

`train --boss-practice P` changes the distribution of training resets. Capture happens at the
first player input after deployment when a placed enemy's name matches a factory in
`RareMonsters.minibosses`. The training actor builds this name set once, on first use. The
installed factories leave the engine RNG unchanged, and inspection units are outside the unit
hash sequence. Only normal games add entries to the per-actor buffer of eight.

The in-memory snapshot preserves the actual game, active and original shop catalogs, shrine and
craft state, event subscriptions, and the environment's phase and reward state. Cache and
animation state can be rebuilt or discarded at this input boundary. The learner sees the usual
observation, legal-action mask, and rewards for the restored board. It uses practice transitions
for PPO and uses full games for existing episode metrics and adaptive starting-spell weights.
The engine's game-local level and generation RNG objects are restored with their original states
and references. Module-level random draws use the actor's continuing engine RNG stream.
