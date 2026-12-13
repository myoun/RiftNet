# Seed Mode

Copy the entire `SeedMode` folder into Rift Wizard 3's `mods` folder. Enable **SeedMode** in the game's Mods menu and restart. Choose **New Game → Normal game (start with seed)**. Enter any text or leave the field blank to generate a seed. Share the ten-character code shown at the start and on the death and victory screens. Click **Copy seed** or press **C** on either end screen.

The same code on the same game and mod versions generates the same normal rift options, reroll batches, and levels for a matching rift choice. Choose the same deployments, purchases, moves, and casts to reproduce the combat draws and outcomes. A rift created by equipment, a pickup, or a boss is a consequence of that action. Rerolls place their offers on the current terrain, and handmade vaults have their own exits. Native saves retain the seed and RNG states. Continue uses the game's native save boundary for in-progress turns.

**Options → Seed Mode settings** controls achievements and HUD display. Both default to off. The working directory's `seedmode.json` holds the defaults and each seeded save keeps its own values. Toggling a setting in a seeded run also updates that run.

Seed Mode does not change any game rule or content table: reward odds, spell slot and companion limits, the Shrine of Offering, spell scrolls (four unowned spells in the realm's level band) and reroll counts all follow the base game. Where the base game itself lets your choices shape what comes next (for example an offering, or which spells you already own), the result depends on the seed *and* that choice, and is identical for identical choices.

## Translations

Add a UTF-8 JSON object in `lang/<locale>.json`, using the keys in `lang/en.json`. Keep placeholders such as `{code}` and `{status}`. A missing entry or glyph falls back through the exact locale, the base language, and English. For example, a missing `zh-CN` entry falls back to `zh`. The game's language setting selects the catalog and the active game font supplies its glyphs.

## Workshop

Before uploading, place your own `preview.png` in this folder and keep it under 1 MB.
