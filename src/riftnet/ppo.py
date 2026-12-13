"""Masked PPO with spatial, spell-conditioned action heads for RiftEnv."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
from dataclasses import asdict
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import sys
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import threading
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .config import PRIOR_SCALE, Config
from .fileio import atomic_torch_save
from .spell_bans import purchase_diversity
from .adapter import CRAFT_CANCEL, CRAFT_METRICS, CRAFT_OFFSET, EQUIPMENT_OFFSET, REROLL_METRICS, REROLL_RIFTS, FIXED_BUILD, LEVEL_SIZE, MOVES, SHOP_DONE, SHOP_OFFSET, SHRINE_CONTROLS, SUMMONER_BUILD, TILES, UPGRADE_OFFSET, action_count
from .desc_tags import DESC_EMBED_DIM, DESC_SYN_DIM
from .env import (craft_rates, BOARD_CHANNELS, DISTANCE_CHANNELS, MONSTER_ID_BUCKETS, PLAYER_FEATURES, PORTAL_FEATURES,
                  SHOP_COUNTS, SHOP_FEATURES, SHOP_TAGS, SPELL_CATALOG_SIZE, SPELL_FEATURES, UNIT_FEATURES,
                  RiftEnv, observation_space, validate_forced_options)


from .full_info import (TAGS, craft_space, ABILITY_SIZE, GLOBAL_FIELDS, GLOBAL_IDS, ID_BUCKETS, SPATIAL_FIELDS,
                        SPATIAL_IDS, SHRINE_TILE_FIELDS, SHRINE_ITEM_FIELDS, SHRINE_MENU_FIELDS, UPGRADE_SLOTS, full_info_space, shrine_space)


from .tactical import OVERLAY_CHANNELS


PLAYER_CHANNEL = BOARD_CHANNELS.index("player")
MASKED = -1e9
OBS_KEYS = ("board", "player", "spells", "spell_ids")
MONSTER_EMBED_DIM = 16


class _SparseIdEmbedding(nn.Embedding):
    """padding_idx=0 table whose training backward only visits the nonzero ids.

    The id inputs are 95-99.9% padding, and PyTorch's dense embedding backward sorts and scans every
    index. Gathering the nonzero ids first gives the same forward values and bit-identical gradients:
    padding is always topped up to 3073 indices, since at <= 3072 the CUDA backward switches to a kernel
    with a different summation order. Inference (no_grad, CUDA graphs: nonzero() syncs) stays dense.
    """

    def forward(self, ids):
        if not (torch.is_grad_enabled() and ids.is_cuda and self.padding_idx == 0):
            return super().forward(ids)
        if ids.numel() <= 3072:  # dense backward already takes the small-index kernel; padding up would change its order
            return super().forward(ids)
        flat = ids.reshape(-1)
        nonzero = flat.nonzero().squeeze(1)
        picked_ids = flat.index_select(0, nonzero)
        short = 3073 - picked_ids.numel()
        if short > 0:
            picked_ids = torch.cat([picked_ids, picked_ids.new_zeros(short)])
        picked = F.embedding(picked_ids, self.weight, padding_idx=0)[:nonzero.numel()]
        # Zero ids give the (detached) padding row, exactly like the dense lookup.
        out = self.weight[0].detach().expand(flat.numel(), self.embedding_dim).contiguous().index_copy(0, nonzero, picked)
        return out.view(*ids.shape, self.embedding_dim)


class SpatialPolicy(nn.Module):
    """Scores every action on the board it acts on.

    Each spell slot becomes a query vector (from its catalog id and stats); a cast's logit is that
    query dotted with the features of the target tile. Deploy tiles come from a 1x1 convolution,
    moves read a second tile map at the player's 8 neighbours, and the pass logit and value come
    from the features under the player, the board average and the owned spells.
    """

    def __init__(self, width: int = 64, depth: int = 4, spell_dim: int = 32, context: int = 16, *,
                 distance: bool = False,
                 monster_info: bool = False, portal_info: bool = False,
                 rift_choice: bool = False, build_choice: bool = False, rift_reroll: bool = False,
                 prior_scale: float = PRIOR_SCALE, observe_prior_weight: bool = False,
                 long_value: bool = False, full_info: bool = False,
                 shop_anytime: bool = False, shrines: bool = False, craft_choice: bool = False,
                 desc_tags: bool = False, desc_rows: int = 0, desc_dim: int = 0, desc_hash: str | None = None):
        super().__init__()
        if rift_choice and not portal_info:
            raise ValueError("rift_choice requires portal_info")
        self.width = width
        self.distance = distance
        self.monster_info = monster_info
        self.portal_info = portal_info
        if rift_reroll and not rift_choice:
            raise ValueError("rift_reroll requires rift_choice")
        self.rift_choice = rift_choice
        self.rift_reroll = rift_reroll
        build_choice = self.build_choice = build_choice or shop_anytime or craft_choice
        self.shop_anytime = shop_anytime
        self.shrines = shrines
        self.craft_choice = craft_choice
        self.prior_scale = prior_scale
        self.observe_prior_weight = observe_prior_weight and build_choice
        self.long_value = long_value
        self.full_info = full_info
        self.desc_tags = desc_tags
        self.desc_hash = desc_hash
        self.preview_rifts = full_info and rift_choice
        self.obs_keys = OBS_KEYS + (("distance",) if distance else ())
        self.spell_embed = nn.Embedding(SPELL_CATALOG_SIZE, spell_dim)
        spell_in = spell_dim + len(SPELL_FEATURES)
        self.spell_context = nn.Sequential(nn.Linear(spell_in, context), nn.ReLU())
        self.spell_query = nn.Sequential(nn.Linear(spell_in, width), nn.ReLU(), nn.Linear(width, width + 1))
        # Optional features follow the original inputs, in observation order.
        channels = len(BOARD_CHANNELS) + len(PLAYER_FEATURES) + context + (len(DISTANCE_CHANNELS) if distance else 0)
        self.legacy_channels = channels
        if monster_info or portal_info:
            self.monster_embed = _SparseIdEmbedding(MONSTER_ID_BUCKETS, MONSTER_EMBED_DIM, padding_idx=0)
        if monster_info:
            self.obs_keys += ("units", "unit_ids")
            channels += len(UNIT_FEATURES) + MONSTER_EMBED_DIM
        if portal_info:
            self.obs_keys += ("portals", "portal_ids")
            channels += len(PORTAL_FEATURES) + 2 * MONSTER_EMBED_DIM
        layers = []
        for index in range(depth):
            layers += [nn.Conv2d(channels if index == 0 else width, width, 3, padding=1), nn.ReLU()]
        self.trunk = nn.Sequential(*layers)
        self.mix = nn.Conv2d(2 * width, width, 1)
        self.tile_heads = nn.Conv2d(width, 2, 1)  # move destination, deploy tile
        self.summary = nn.Sequential(nn.Linear(2 * width + context, 128), nn.ReLU())
        self.pass_head = nn.Linear(128, 1)
        self.value_head = nn.Linear(128, 1)
        if portal_info:
            self.abort_head = nn.Linear(128, 1)
            nn.init.zeros_(self.abort_head.weight)
            nn.init.constant_(self.abort_head.bias, -2.0)
        if rift_choice:
            self.obs_keys += ("rift_choice",)
            self.rift_context = nn.Linear(width + 3, width)
            self.rift_head = nn.Conv2d(width, 1, 1)
            nn.init.zeros_(self.rift_head.weight)
            nn.init.zeros_(self.rift_head.bias)
        if build_choice:
            self.obs_keys += ("shop_items", "shop_state")
            shop_width = 32
            self.shop_context = nn.Linear(width + len(PLAYER_FEATURES) + context + 2 + len(SHOP_TAGS), shop_width)
            if self.observe_prior_weight:
                # Keep the original projection shape and accumulation order for exact growth.
                self.shop_weight_context = nn.Linear(1, shop_width, bias=False)
                nn.init.zeros_(self.shop_weight_context.weight)
            self.shop_features = nn.Linear(len(SHOP_FEATURES) - 1, shop_width)
            self.shop_identity = nn.Parameter(torch.empty(SHOP_DONE - SHOP_OFFSET + 1, shop_width))
            nn.init.normal_(self.shop_identity, std=0.1)
            self.shop_head = nn.Linear(shop_width, 1)
            nn.init.zeros_(self.shop_head.weight)
            nn.init.zeros_(self.shop_head.bias)
        if shop_anytime:
            self.shop_gate = nn.Linear(128, 1)
            nn.init.zeros_(self.shop_gate.weight)
            nn.init.constant_(self.shop_gate.bias, -4.6)
            self.shop_gate_prior = nn.Parameter(torch.tensor(1.6))
        if shrines:
            self.obs_keys += tuple(shrine_space())
            id_width = 4
            self.shrine_embed = _SparseIdEmbedding(ID_BUCKETS, id_width, padding_idx=0)
            self.shrine_board = nn.Conv2d(SHRINE_TILE_FIELDS * id_width, width, 1, bias=False)
            nn.init.zeros_(self.shrine_board.weight)
            self.shrine_context = nn.Linear(128 + SHRINE_MENU_FIELDS * id_width, 32)
            self.shrine_features = nn.Linear(SHRINE_ITEM_FIELDS * id_width, 32)
            self.shrine_head = nn.Linear(32, 1)
            self.shrine_controls = nn.Linear(32, len(SHRINE_CONTROLS))
        if craft_choice:
            self.obs_keys += tuple(craft_space())
            self.craft_embed = _SparseIdEmbedding(ID_BUCKETS, 8, padding_idx=0)
            self.craft_context = nn.Linear(128 + 8 + 3 * len(TAGS), 32)
            self.craft_keys = nn.Linear(8 + len(TAGS) + 2, 32)
            self.craft_head = nn.Linear(32, 1)
            self.craft_cancel = nn.Linear(32, 1)
            self.craft_prior = nn.Parameter(torch.tensor(8.0))
        self.register_buffer("moves", torch.tensor(MOVES), persistent=False)
        for head in (self.tile_heads, self.pass_head, self.spell_query[-1]):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

        if long_value:
            self.value_long = nn.Linear(128, 1)
            nn.init.zeros_(self.value_long.weight)
            nn.init.zeros_(self.value_long.bias)

        if full_info:
            self.obs_keys += tuple(full_info_space())
            id_width = 4
            self.details_embedding = _SparseIdEmbedding(ID_BUCKETS, id_width, padding_idx=0)
            self.details_board = nn.Conv2d(sum(SPATIAL_FIELDS.values()) + id_width * sum(SPATIAL_IDS.values()),
                                           width, 1, bias=False)
            self.details_tactical = nn.Conv2d(len(OVERLAY_CHANNELS), width, 1, bias=False)
            self.details_global = nn.Linear(sum(GLOBAL_FIELDS.values()) + id_width * sum(GLOBAL_IDS.values()),
                                            width, bias=False)
            self.details_spell_query = nn.Linear(ABILITY_SIZE + id_width * UPGRADE_SLOTS, width + 1, bias=False)
            self.details_spell_context = nn.Linear(ABILITY_SIZE + id_width * UPGRADE_SLOTS, context, bias=False)
            for projection in (self.details_board, self.details_tactical, self.details_global, self.details_spell_query,
                               self.details_spell_context):
                nn.init.zeros_(projection.weight)
        if self.preview_rifts:
            self.rift_preview = nn.Linear(width, 1, bias=False)
            nn.init.zeros_(self.rift_preview.weight)
        if self.rift_reroll:
            self.obs_keys += ("rift_rerolls",)
            self.rift_reroll_head = nn.Linear(width + 1, 1)
            nn.init.zeros_(self.rift_reroll_head.weight)
            nn.init.constant_(self.rift_reroll_head.bias, -6.0)
        if self.desc_tags:
            if desc_rows < 2 or desc_dim < 1:
                raise ValueError(f"desc_tags requires valid catalog dimensions, got ({desc_rows}, {desc_dim})")
            self.obs_keys += ("spell_upgrade_desc", "equipment_desc_ids", "spell_id_hidden")
            if build_choice:
                self.obs_keys += ("upgrade_desc_ids", "shop_id_hidden")
            self.register_buffer("desc_table", torch.zeros((desc_rows, desc_dim), dtype=torch.float32))
            self.register_buffer("desc_spell_id_to_row", torch.zeros((SPELL_CATALOG_SIZE,), dtype=torch.long))
            if build_choice:
                self.register_buffer("desc_shop_fixed_row", torch.zeros((SHOP_DONE - SHOP_OFFSET + 1,), dtype=torch.long))
            self.register_buffer("_desc_cache", torch.zeros((desc_rows, DESC_EMBED_DIM), dtype=torch.float32), persistent=False)
            self.desc_mlp = nn.Sequential(
                nn.Linear(desc_dim, DESC_EMBED_DIM),
                nn.GELU(),
                nn.Linear(DESC_EMBED_DIM, DESC_EMBED_DIM),
            )
            self.desc_spell_context = nn.Linear(2 * DESC_EMBED_DIM, context, bias=False)
            self.desc_spell_query = nn.Linear(2 * DESC_EMBED_DIM, width + 1, bias=False)
            self.desc_global = nn.Linear(DESC_EMBED_DIM, width, bias=False)
            zero_inits = [self.desc_spell_context, self.desc_spell_query, self.desc_global]
            if build_choice:
                self.desc_shop = nn.Linear(DESC_EMBED_DIM, shop_width, bias=False)
                self.desc_build = nn.Linear(DESC_EMBED_DIM, shop_width, bias=False)
                self.desc_syn_item = nn.Linear(DESC_EMBED_DIM, DESC_SYN_DIM, bias=False)
                self.desc_syn_build = nn.Linear(DESC_EMBED_DIM, DESC_SYN_DIM, bias=False)
                zero_inits.extend((self.desc_shop, self.desc_build, self.desc_syn_item))
            for layer in zero_inits:
                nn.init.zeros_(layer.weight)

    def set_desc_catalog(self, catalog) -> None:
        if not self.desc_tags:
            raise ValueError("set_desc_catalog requires desc_tags=True")
        device = self.desc_table.device
        table = torch.as_tensor(catalog.table, dtype=torch.float32, device=device)
        if table.shape != self.desc_table.shape:
            raise ValueError(f"desc_table shape mismatch: expected {tuple(self.desc_table.shape)}, got {tuple(table.shape)}")
        with torch.no_grad():
            self.desc_table.copy_(table)
            self.desc_spell_id_to_row.copy_(torch.as_tensor(catalog.spell_id_to_desc, dtype=torch.long, device=device))
            if self.build_choice:
                self.desc_shop_fixed_row.copy_(torch.as_tensor(catalog.shop_fixed_desc, dtype=torch.long, device=device))
        self.desc_hash = catalog.desc_hash
        if not self.training:
            self.refresh_desc_cache()

    @torch.no_grad()
    def refresh_desc_cache(self) -> None:
        if not self.desc_tags:
            return
        self._desc_cache[0].zero_()
        self._desc_cache[1:].copy_(self.desc_mlp(self.desc_table[1:]))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.desc_tags and not mode:
            self.refresh_desc_cache()
        return self

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        if self.desc_tags and not self.training:
            self.refresh_desc_cache()
        return result

    def _encode_desc_table(self) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled():
            return self._desc_cache
        encoded = self.desc_mlp(self.desc_table[1:])
        return torch.cat([encoded.new_zeros((1, DESC_EMBED_DIM)), encoded], dim=0)

    @staticmethod
    def _masked_desc_mean(rows: torch.Tensor, desc_e: torch.Tensor) -> torch.Tensor:
        emb = desc_e[rows]
        valid = (rows != 0).to(emb.dtype).unsqueeze(-1)
        return (emb * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def _desc_build_summary(self, obs: dict, desc_e: torch.Tensor) -> torch.Tensor:
        spell_rows = self.desc_spell_id_to_row[obs["spell_ids"]]
        upg_rows = obs["spell_upgrade_desc"].long().flatten(1)
        eq_rows = obs["equipment_desc_ids"].long()
        return (self._masked_desc_mean(spell_rows, desc_e)
                + self._masked_desc_mean(upg_rows, desc_e)
                + self._masked_desc_mean(eq_rows, desc_e))

    def _spell_context(self, obs, desc_e=None):
        spell_emb = self.spell_embed(obs["spell_ids"])
        if self.desc_tags:
            spell_emb = torch.where(obs["spell_id_hidden"][..., None], 0.0, spell_emb)
        spell_in = torch.cat([spell_emb, obs["spells"]], -1)  # (batch, K, in)
        owned = obs["spells"][..., :1]
        spell_context = self.spell_context(spell_in)
        if self.full_info:
            upgrades = self.details_embedding(obs["spell_upgrades"].int()).flatten(2)
            spell_details = torch.cat([obs["spell_detail"], upgrades], 2)
            spell_context = spell_context + self.details_spell_context(spell_details)
        else:
            spell_details = None
        if self.desc_tags:
            e_spell = desc_e[self.desc_spell_id_to_row[obs["spell_ids"]]]
            e_upgs = desc_e[obs["spell_upgrade_desc"].long()].sum(dim=2)
            spell_desc_in = torch.cat([e_spell, e_upgs], dim=-1)
            spell_context = spell_context + self.desc_spell_context(spell_desc_in)
        else:
            spell_desc_in = None
        context = (spell_context * owned).sum(1) / owned.sum(1).clamp(min=1)
        return spell_in, spell_details, spell_desc_in, context

    def _encode_board(self, obs, context, desc_build=None):
        board, player = obs["board"], obs["player"]
        size = LEVEL_SIZE
        globals_ = torch.cat([player, context], 1)[:, :, None, None].expand(-1, -1, size, size)
        inputs = [board, globals_]
        if self.distance:
            inputs.append(obs["distance"])
        trunk_input = torch.cat(inputs, 1)
        if self.monster_info or self.portal_info:
            extra = []
            if self.monster_info:
                extra.extend((obs["units"], self.monster_embed(obs["unit_ids"]).permute(0, 3, 1, 2)))
            if self.portal_info:
                embedded = self.monster_embed(obs["portal_ids"]).permute(0, 1, 4, 2, 3).flatten(1, 2)
                extra.extend((obs["portals"], embedded))
            # Keep the old convolution's dimensions and accumulation order even when the
            # kernel gains channels. A wider convolution can round differently with zero weights.
            first = self.trunk[0]
            weights = first.weight
            h = F.conv2d(trunk_input, weights[:, :self.legacy_channels].contiguous(), first.bias, padding=1)
            h = h + F.conv2d(torch.cat(extra, 1), weights[:, self.legacy_channels:].contiguous(), padding=1)
            for layer in list(self.trunk)[1:]:
                h = layer(h)
        else:
            h = self.trunk(trunk_input)
        if self.full_info:
            spatial = [obs[key].to(h.dtype) for key in SPATIAL_FIELDS]
            spatial += [self.details_embedding(obs[key].int()).permute(0, 1, 4, 2, 3).flatten(1, 2)
                        for key in SPATIAL_IDS]
            global_info = [obs[key] for key in GLOBAL_FIELDS]
            global_info += [self.details_embedding(obs[key].int()).flatten(1) for key in GLOBAL_IDS]
            h = h + self.details_board(torch.cat(spatial, 1))
            h = h + self.details_tactical(obs["tactical"].to(h.dtype))
            h = h + self.details_global(torch.cat(global_info, 1))[:, :, None, None]
        if self.desc_tags:
            h = h + self.desc_global(desc_build)[:, :, None, None]
        h = torch.relu(self.mix(torch.cat([h, h.mean((2, 3), keepdim=True).expand_as(h)], 1)))
        if self.shrines:
            shrine_tiles = self.shrine_embed(obs["shrine_tiles"].long())
            shrine_tiles = shrine_tiles.permute(0, 1, 4, 2, 3).flatten(1, 2)
            h = h + self.shrine_board(shrine_tiles)
        return h

    def preview_scores(self, obs, previews):
        """Encode only the supplied (batch row, preview) pairs."""
        if not previews:
            return None
        device = obs["board"].device
        rows = torch.tensor([row for row, _ in previews], device=device)
        tiles = torch.tensor([preview["tile"] for _, preview in previews], device=device)
        encoded = {
            key: torch.as_tensor(np.stack([preview[key] for _, preview in previews]), device=device)
            for key in previews[0][1] if key != "tile"
        }
        copy_keys = ["player", "spells", "spell_ids", "spell_detail", "spell_upgrades", *GLOBAL_FIELDS, *GLOBAL_IDS]
        if self.desc_tags:
            copy_keys.extend(("spell_id_hidden", "spell_upgrade_desc", "equipment_desc_ids"))
        for key in copy_keys:
            encoded[key] = obs[key].index_select(0, rows)
        # Portal details would describe exits beyond the displayed preview.
        for key in ("portals", "portal_ids"):
            encoded[key] = obs[key].new_zeros((len(previews), *obs[key].shape[1:]))
        desc_e = self._encode_desc_table() if self.desc_tags else None
        desc_build = self._desc_build_summary(encoded, desc_e) if self.desc_tags else None
        _, _, _, context = self._spell_context(encoded, desc_e)
        scores = self.rift_preview(self._encode_board(encoded, context, desc_build).mean((2, 3))).squeeze(1)
        return scores.new_zeros((obs["board"].shape[0], TILES)).index_put((rows, tiles), scores)

    def forward(self, obs: dict, *, include_long: bool = False, preview_delta=None, mask=None) -> tuple[torch.Tensor, ...]:
        board, player = obs["board"], obs["player"]
        size = LEVEL_SIZE
        desc_e = self._encode_desc_table() if self.desc_tags else None
        desc_build = self._desc_build_summary(obs, desc_e) if self.desc_tags else None
        spell_in, spell_details, spell_desc_in, context = self._spell_context(obs, desc_e)
        h = self._encode_board(obs, context, desc_build)
        flat = h.flatten(2)  # (batch, width, size * size), index y * size + x
        query = self.spell_query(spell_in)
        if self.full_info:
            query = query + self.details_spell_query(spell_details)
        if self.desc_tags:
            query = query + self.desc_spell_query(spell_desc_in)
        cast = torch.einsum("bkc,bcn->bkn", query[..., :-1], flat) / math.sqrt(self.width) + query[..., -1:]
        tiles = self.tile_heads(h).flatten(2)
        here = board[:, PLAYER_CHANNEL].flatten(1)
        position = here.argmax(1, keepdim=True)
        nx = (position % size + self.moves[:, 0]).clamp(0, size - 1)
        ny = (position // size + self.moves[:, 1]).clamp(0, size - 1)
        move = tiles[:, 0].gather(1, ny * size + nx)
        at_player = (flat * here[:, None]).sum(2)
        z = self.summary(torch.cat([at_player, h.mean((2, 3)), context], 1))
        heads = [move, self.pass_head(z), cast.flatten(1), tiles[:, 1]]
        if self.portal_info:
            heads.append(self.abort_head(z))
        if (self.build_choice or self.shrines) and not self.portal_info:
            heads.append(z.new_zeros((z.shape[0], 1)))  # reserved abort slot
        if self.rift_choice:
            global_rift = self.rift_context(torch.cat([h.mean((2, 3)), obs["rift_choice"]], 1))
            rift_logits = self.rift_head(torch.relu(h + global_rift[:, :, None, None])).flatten(1)
            if preview_delta is not None:
                rift_logits = rift_logits + preview_delta
            heads.append(rift_logits)
            if self.rift_reroll:
                reroll = self.rift_reroll_head(torch.cat([global_rift, obs["rift_rerolls"].log1p()], 1))
        elif self.build_choice or self.shrines:
            heads.append(z.new_zeros((z.shape[0], TILES)))  # reserved rift slots
        if self.build_choice:
            items = obs["shop_items"]
            state = obs["shop_state"]
            shop_state = state[:, :-1] if self.observe_prior_weight else state
            global_shop = self.shop_context(torch.cat([h.mean((2, 3)), player, context, shop_state], 1))
            if self.observe_prior_weight:
                global_shop = global_shop + self.shop_weight_context(state[:, -1:])
            if self.desc_tags:
                global_shop = global_shop + self.desc_build(desc_build)
            shop_id = torch.where(obs["shop_id_hidden"][..., None], 0.0, self.shop_identity) if self.desc_tags else self.shop_identity
            shop_pre = self.shop_features(items[..., :-1]) + shop_id + global_shop[:, None]
            if self.desc_tags:
                upg_start = UPGRADE_OFFSET - SHOP_OFFSET
                upg_end = EQUIPMENT_OFFSET - SHOP_OFFSET
                batch_size = items.shape[0]
                shop_rows = torch.cat([
                    self.desc_shop_fixed_row[:upg_start].unsqueeze(0).expand(batch_size, -1),
                    obs["upgrade_desc_ids"].long(),
                    self.desc_shop_fixed_row[upg_end:].unsqueeze(0).expand(batch_size, -1),
                ], dim=1)
                e_item = desc_e[shop_rows]
                shop = torch.relu(shop_pre + self.desc_shop(e_item))
                synergy = torch.einsum("brd,bd->br", self.desc_syn_item(e_item), self.desc_syn_build(desc_build)) / math.sqrt(DESC_SYN_DIM)
                scores = (self.shop_head(shop).squeeze(-1) + self.prior_scale * items[..., -1]) + synergy
            else:
                shop = torch.relu(shop_pre)
                scores = self.shop_head(shop).squeeze(-1) + self.prior_scale * items[..., -1]
            if self.shop_anytime:
                scores = scores[:, :-1]
                if mask is not None:
                    board = torch.cat(heads, 1)
                    legal_board = board.masked_fill(~mask[:, :SHOP_OFFSET], MASKED)
                    legal_shop = scores.masked_fill(~mask[:, SHOP_OFFSET:SHOP_DONE], MASKED)
                    if self.rift_reroll:
                        legal_reroll = reroll.masked_fill(~mask[:, REROLL_RIFTS:REROLL_RIFTS + 1], MASKED)
                        legal_board = torch.cat([legal_board, legal_reroll], 1)
                    board_mass = legal_board.logsumexp(1, keepdim=True)
                    shop_mass = legal_shop.logsumexp(1, keepdim=True)
                    prior = (items[:, :-1, -1] * mask[:, SHOP_OFFSET:SHOP_DONE]).amax(1, keepdim=True)
                    gate = self.shop_gate(z) + (self.prior_scale / PRIOR_SCALE) * self.shop_gate_prior * prior
                    scores = scores + (board_mass - shop_mass + gate)
            heads.append(scores)
        if self.shrines:
            if not self.build_choice or self.shop_anytime:
                gap = 1 if self.shop_anytime else SHOP_DONE - SHOP_OFFSET + 1
                heads.append(z.new_zeros((z.shape[0], gap)))
            menu = self.shrine_embed(obs["shrine_menu"].long()).flatten(1)
            context = self.shrine_context(torch.cat([z, menu], 1))
            offers = self.shrine_embed(obs["shrine_items"].long()).flatten(2)
            items = torch.relu(self.shrine_features(offers) + context[:, None])
            controls = self.shrine_controls(torch.relu(context))
            if mask is not None:
                # When inspecting a closed shrine, keep its interact action on the board scale.
                board = torch.cat(heads, 1)[:, :SHOP_OFFSET]
                mass = board.masked_fill(~mask[:, :SHOP_OFFSET], MASKED).logsumexp(1)
                controls = torch.cat([controls[:, :1], controls[:, 1:2] + mass[:, None] - 4.6,
                                      controls[:, 2:]], 1)
            heads.extend([self.shrine_head(items).squeeze(-1), controls])
        if self.craft_choice:
            if not self.shrines:
                gap = CRAFT_OFFSET - SHOP_DONE - int(not self.shop_anytime)
                heads.append(z.new_zeros((z.shape[0], gap)))
            ids = self.craft_embed(obs["craft_ids"].long())
            target = obs["craft_target"].flatten(1)
            craft_context = self.craft_context(torch.cat([z, ids[:, 0], target], 1))
            component_keys = self.craft_keys(torch.cat([ids[:, 1:], obs["craft_components"]], 2))
            scores = self.craft_head(torch.relu(component_keys + craft_context[:, None])).squeeze(-1)
            heads.extend([scores + self.craft_prior * obs["craft_prior"],
                          self.craft_cancel(torch.relu(craft_context))])
        logits = torch.cat(heads, 1)
        if self.rift_reroll:
            logits = torch.cat([logits, z.new_zeros((z.shape[0], REROLL_RIFTS - logits.shape[1])), reroll], 1)
        outputs = logits, self.value_head(z).squeeze(1)
        return (*outputs, self.value_long(z).squeeze(1)) if include_long else outputs

    def distribution(self, obs: dict, mask: torch.Tensor, *, include_long: bool = False, previews=()):
        logits, *values = self(obs, include_long=include_long, preview_delta=self.preview_scores(obs, previews), mask=mask)
        # Validation would sync with the GPU while holding the GIL, stalling the acting thread.
        return Categorical(logits=logits.masked_fill(~mask, MASKED), validate_args=False), *values


def _with_craft_actions(shop_mask, actions):
    """Mark craft picks and cancel as shop-like; REROLL_RIFTS sits just above CRAFT_CANCEL and is not one."""
    craft = (actions >= CRAFT_OFFSET) & (actions <= CRAFT_CANCEL)
    return craft if shop_mask is None else shop_mask | craft


PRIOR_BUILDS = {"fixed": FIXED_BUILD, "summoner": SUMMONER_BUILD}


START_WINDOW = 200  # recent episodes per start that set its sampling weight


def start_weights(pool: tuple[str, ...], recent: dict, alpha: float) -> np.ndarray:
    """Draw probabilities proportional to mean realm^-alpha; starts with no episodes yet share the mean weight."""
    known = {name: float(np.mean(realms)) ** -alpha for name, realms in recent.items() if realms}
    default = float(np.mean(list(known.values()))) if known else 1.0
    weights = np.array([known.get(name, default) for name in pool], dtype=np.float64)
    return weights / weights.sum()


def build(config: dict) -> SpatialPolicy:
    """The model a saved config describes (older checkpoints predate the optional parts)."""
    if config.get("wide"):
        raise ValueError("This checkpoint uses the dilated 'wide' blocks, which were removed from RiftNet")
    model = SpatialPolicy(config["width"], distance=config.get("distance_maps", False),
                          monster_info=config.get("monster_info", False),
                          portal_info=config.get("portal_info", False), rift_choice=config.get("rift_choice", False),
                          build_choice=config.get("build_choice", False), rift_reroll=config.get("rift_reroll", False),
                          shop_anytime=config.get("shop_anytime", False), shrines=config.get("shrines", False),
                          craft_choice=config.get("craft_choice", False),
                          prior_scale=config.get("prior_scale", PRIOR_SCALE),
                          observe_prior_weight=config.get("prior_mix", 0.0) > 0,
                          long_value=config.get("shop_gamma") is not None, full_info=config.get("full_info", False),
                          desc_tags=config.get("desc_tags", False), desc_rows=config.get("desc_rows", 0),
                          desc_dim=config.get("desc_dim", 0), desc_hash=config.get("desc_hash"))
    model.auto_preview = config.get("auto_preview", False)  # how the env was set up, not a weight
    model.prior_build = config.get("prior_build", "fixed")
    model.prior_rule = config.get("prior_rule", "list")
    model.prior_mix = config.get("prior_mix", 0.0)
    return model


def load(path: Path, device: str | torch.device = "cpu") -> SpatialPolicy:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build(checkpoint["config"]).to(device)
    state = checkpoint["model"]
    if model.full_info and "details_tactical.weight" not in state:
        state = {**state, "details_tactical.weight": model.details_tactical.weight.detach()}
    if model.preview_rifts and "rift_preview.weight" not in state:
        state = {**state, "rift_preview.weight": model.rift_preview.weight.detach()}
    model.load_state_dict(state)
    model.eval()
    return model


def load_into(model: SpatialPolicy, state: dict, *, refresh_desc: bool = False) -> None:
    """Start `model` from a checkpoint of the same model with fewer optional parts.

    Shared weights are copied. The first convolution's extra input channels are
    zeroed, and new dilated blocks already output zero, so the result computes exactly what the
    checkpoint did until training moves the new weights.
    """
    own = model.state_dict()
    # The channel groups are independently optional, so adding a group can shift an existing one.
    target_groups = (len(DISTANCE_CHANNELS) if model.distance else 0,
                     len(UNIT_FEATURES) + MONSTER_EMBED_DIM if model.monster_info else 0,
                     len(PORTAL_FEATURES) + 2 * MONSTER_EMBED_DIM if model.portal_info else 0)
    target_weight = own["trunk.0.weight"]
    source_weight = state["trunk.0.weight"]
    base = target_weight.shape[1] - sum(target_groups)
    source_groups = (len(DISTANCE_CHANNELS), len(UNIT_FEATURES) + MONSTER_EMBED_DIM,
                     len(PORTAL_FEATURES) + 2 * MONSTER_EMBED_DIM)
    portal = "abort_head.weight" in state
    remaining = source_weight.shape[1] - base - (source_groups[2] if portal else 0)
    monsters = "monster_embed.weight" in state and remaining >= source_groups[1]
    remaining -= source_groups[1] if monsters else 0
    if remaining not in (0, source_groups[0]):
        raise ValueError("Checkpoint has incompatible trunk input channels")
    source_groups = (remaining, source_groups[1] if monsters else 0, source_groups[2] if portal else 0)
    if any(source and source != target for source, target in zip(source_groups, target_groups)):
        raise ValueError("Checkpoint uses observations disabled in the target model")
    skip_desc = {"desc_table", "desc_spell_id_to_row", "desc_shop_fixed_row"} if refresh_desc else ()
    with torch.no_grad():
        for key, value in state.items():
            if key in skip_desc:
                continue
            target = own[key]
            if key == "trunk.0.weight" and source_groups != target_groups:
                target.zero_()
                target[:, :base] = value[:, :base]
                src = dst = base
                for old, new in zip(source_groups, target_groups):
                    target[:, dst:dst + old] = value[:, src:src + old]
                    src += old
                    dst += new
            elif target.shape == value.shape:
                target.copy_(value)
            else:
                raise ValueError(f"Cannot start from this checkpoint: {key} {tuple(value.shape)} vs {tuple(target.shape)}")
    missing = set(own) - set(state)
    if any(not key.startswith(("monster_embed.", "abort_head.", "rift_", "shop_", "value_long.", "details_", "shrine_", "craft_", "desc_")) for key in missing):
        raise ValueError(f"Checkpoint lacks {sorted(missing)}")
    if model.desc_tags and not model.training:
        model.refresh_desc_cache()


def as_tensors(observation: dict, device) -> dict:
    return {key: torch.as_tensor(value, device=device) for key, value in observation.items()
            if key != "rift_previews"}


class _Tally:
    """Episode and aiming statistics between two log lines."""

    def __init__(self, *, curriculum=False):
        self.curriculum = curriculum
        self.bought = Counter()
        self.realms_by_ban = {True: [], False: []}
        self.bans_per_episode = []
        self.pickups = Counter()
        self.exam_items = {}  # item id -> [times granted, times used]
        self.outcomes, self.floor_clears, self.episodes = {}, 0, 0
        self.casts = self.hits = self.steps = 0
        self.lengths, self.realms = [], []
        self.phase_counts = {}
        self.shop_decisions = self.shop_deviations = 0
        self.prior_weights = []
        self.realms_by_prior = {}
        self.realms_by_start = {}
        self.realms_by_forced = {True: [], False: []}
        self.affordable_decisions = self.purchases = 0
        self.practice_realms = {}
        self.practice_usage = {}
        self.hidden_stats = np.zeros(6, dtype=np.int64)  # hidden/visible buys & casts

    def summary(self) -> dict:
        n = self.episodes
        prior_metrics = {}
        if self.prior_weights:
            prior_metrics["mean_prior_weight"] = round(float(np.mean(self.prior_weights)), 4)
            prior_metrics["mean_realm_by_prior_weight"] = {
                bucket: round(float(np.mean(realms)), 2) for bucket, realms in self.realms_by_prior.items()
            }
        for active, realms in self.practice_realms.items():
            label = "with" if active else "without"
            prior_metrics[f"mean_realm_{label}_practice"] = round(float(np.mean(realms)), 2)
            prior_metrics[f"episodes_{label}_practice"] = len(realms)
            opportunities, casts = self.practice_usage[active][0]
            prior_metrics[f"cast_usage_{label}_practice"] = round(casts / opportunities, 4) if opportunities else None
            if active:
                opportunities, casts = self.practice_usage[active][1]
                prior_metrics["bonus_spell_cast_usage"] = round(casts / opportunities, 4) if opportunities else None
        if self.affordable_decisions:
            prior_metrics["purchase_rate_when_affordable"] = round(self.purchases / self.affordable_decisions, 4)
        extra = {}
        if self.realms_by_ban[True] or self.realms_by_ban[False]:
            diversity = purchase_diversity(self.bought)
            banned, free = self.realms_by_ban[True], self.realms_by_ban[False]
            extra.update(
                distinct_spells_bought=diversity["distinct"],
                top10_purchase_share=round(diversity["top10_share"], 4) if diversity["top10_share"] is not None else None,
                purchase_entropy=round(diversity["entropy"], 4) if diversity["entropy"] is not None else None,
                episodes_banned=len(banned), episodes_unbanned=len(free),
                mean_realm_banned_episodes=round(float(np.mean(banned)), 2) if banned else None,
                mean_realm_unbanned_episodes=round(float(np.mean(free)), 2) if free else None,
                mean_bans_per_banned_episode=round(float(np.mean([c for c in self.bans_per_episode if c])), 2)
                if any(self.bans_per_episode) else None)
        if self.pickups:
            extra["pickups_per_episode"] = {kind: round(count / n, 4) for kind, count in sorted(self.pickups.items())} if n else {}
        if self.exam_items:
            granted = sum(grants for grants, _ in self.exam_items.values())
            used = sum(used for _, used in self.exam_items.values())
            extra.update(exam_practice_grants=granted, exam_practice_use_rate=round(used / granted, 4),
                         exam_practice_by_item={name: {"grants": grants, "used": used}
                                                for name, (grants, used) in sorted(self.exam_items.items())})
        if self.hidden_stats.any():
            h_buys, v_buys, h_opps, h_casts, v_opps, v_casts = map(int, self.hidden_stats)
            if h_buys + v_buys:
                extra["hidden_buy_share"] = round(h_buys / (h_buys + v_buys), 4)
            if h_opps:
                extra["hidden_cast_rate"] = round(h_casts / h_opps, 4)
            if v_opps:
                extra["visible_cast_rate"] = round(v_casts / v_opps, 4)
        return {"episodes": n,
                **{f"{k}_rate": round(self.outcomes.get(k, 0) / n, 4) if n else None
                   for k in ("clear", "victory", "death", "step_limit")},
                **({"engine_errors": self.outcomes["engine_error"]} if self.outcomes.get("engine_error") else {}),
                **extra,
                "floor_clear_rate": round(self.floor_clears / n, 4) if n else None,
                "mean_realm": round(float(np.mean(self.realms)), 2) if self.realms else None,
                "max_realm": max(self.realms) if self.realms else None,
                "mean_length": round(float(np.mean(self.lengths)), 1) if self.lengths else None,
                "cast_fraction": round(self.casts / self.steps, 4) if self.steps else None,
                "cast_on_enemy": round(self.hits / self.casts, 4) if self.casts else None,
                **({"shop_off_prior": round(self.shop_deviations / self.shop_decisions, 4)}
                   if self.shop_decisions else {}),
                **prior_metrics,
                **craft_rates(self.phase_counts),
                **({"reroll_use_rate_when_available": (
                    round(self.phase_counts["rerolled_realms"] / self.phase_counts["reroll_available_realms"], 4)
                    if self.phase_counts["reroll_available_realms"] else None)}
                   if "reroll_available_realms" in self.phase_counts else {}),
                "mean_realm_by_start_spell": {
                    name: round(float(np.mean(realms)), 2) for name, realms in self.realms_by_start.items()
                },
                "forced_buy_fraction": round(len(self.realms_by_forced[True]) / n, 4) if n else None,
                **{f"mean_realm_{label}_forced_buys": round(float(np.mean(realms)), 2) if realms else None
                   for label, realms in (("with", self.realms_by_forced[True]),
                                         ("without", self.realms_by_forced[False]))},
                **{f"{key}_per_episode": round(value / n, 4) for key, value in self.phase_counts.items()}}

    def add(self, result: dict) -> None:
        if result["done"] and "exam_item" in result:
            item = result["exam_item"]
            record = self.exam_items.setdefault(item["id"], [0, 0])
            record[0] += 1
            record[1] += bool(item["used"])
        if self.curriculum and result.get("curriculum_practice"):
            return  # practice episodes start mid-run: keep them out of the normal-game metrics
        self.steps += 1
        self.affordable_decisions += result.get("affordable", False)
        self.purchases += result.get("purchase", False)
        if "shop_off_prior" in result:
            self.shop_decisions += 1
            self.shop_deviations += result["shop_off_prior"]
        if result["cast"]:
            self.casts += 1
            self.hits += bool(result["cast_on_enemy"])
        if result["done"]:
            self.episodes += 1
            self.outcomes[result["outcome"]] = self.outcomes.get(result["outcome"], 0) + 1
            self.realms.append(int(result["realm"]))
            self.realms_by_start.setdefault(result["start_spell"], []).append(result["realm"])
            self.realms_by_forced[result["had_forced_buys"]].append(result["realm"])
            if "prior_weight" in result:
                weight = result["prior_weight"]
                self.prior_weights.append(weight)
                bucket = "[0, 0.5)" if weight < 0.5 else "[0.5, 1)" if weight < 1 else "1"
                self.realms_by_prior.setdefault(bucket, []).append(result["realm"])
            self.floor_clears += result["realm"] >= 2 or bool(result["level_cleared"])
            self.lengths.append(int(result["length"]))
            if "bought_spells" in result:
                self.bought.update(result["bought_spells"])
                self.realms_by_ban[bool(result["ban_active"])].append(result["realm"])
                self.bans_per_episode.append(len(result["banned_spells"]))
            if "pickups" in result:
                self.pickups.update(result["pickups"])
            if "practice_episode" in result:
                active = result["practice_episode"]
                self.practice_realms.setdefault(active, []).append(result["realm"])
                self.practice_usage.setdefault(active, np.zeros((2, 2), dtype=np.int64))
                self.practice_usage[active] += result["practice_usage"]
            if "hidden_metrics" in result:
                self.hidden_stats += result["hidden_metrics"]
            for key in (*SHOP_COUNTS, *CRAFT_METRICS, "rift_choices", "shrine_visits", "shrine_purchases",
                        "bonus_spells", "bonus_upgrades", *REROLL_METRICS):
                if key in result:
                    self.phase_counts[key] = self.phase_counts.get(key, 0) + result[key]


from .actor import _ObservationSlot, _actor  # noqa: E402,F401  (re-exported for callers and tests)


class _Sampler:
    """Samples actions for up to `capacity` games in one call.

    The policy is tiny, so an eager forward pass costs ~3 ms of kernel-launch overhead whatever the
    batch size. On CUDA the forward pass and Gumbel-max sampling are captured once as a graph at a
    fixed padded batch and replayed (~0.9 ms). Weights must be updated in place (load_state_dict
    does), so the graph keeps reading the current parameters.

    Calls average ~3 rows out of 16 and the padded capacity-16 graph costs ~2x a small one, so on CUDA
    the sampler also owns a smaller lane (itself a `_Sampler`, built with `lanes=False`) per power of
    two below `capacity`; a call goes to the smallest lane that fits.
    """

    def __init__(self, model: SpatialPolicy, capacity: int, device: torch.device, example: dict, action_count: int,
                 *, lanes: bool = True, stream: torch.cuda.Stream | None = None):
        self.model, self.capacity = model, capacity
        pinned = device.type == "cuda"
        fields = {key: ((capacity, *example[key].shape), torch.from_numpy(example[key]).dtype)
                  for key in model.obs_keys}
        fields["mask"] = ((capacity, action_count), torch.bool)

        if pinned:
            # A single transfer stages the padded batch. Typed views share the same
            # layout on both sides, so the graph can read them directly.
            offsets = {}
            size = 0
            for key, (shape, dtype) in fields.items():
                width = dtype.itemsize
                size = (size + width - 1) // width * width
                offsets[key] = size, size + math.prod(shape) * width
                size = offsets[key][1]

            def views(buffer):
                return {key: buffer[begin:end].view(dtype).view(shape)
                        for key, (shape, dtype) in fields.items()
                        for begin, end in (offsets[key],)}

            self.host_batch = torch.zeros(size, dtype=torch.uint8, pin_memory=True)
            self.device_batch = self.host_batch.to(device)
            host_inputs = views(self.host_batch)
            self.inputs = views(self.device_batch)
        else:
            self.inputs = {key: torch.zeros(shape, dtype=dtype) for key, (shape, dtype) in fields.items()}
            host_inputs = self.inputs.copy()
        self.mask = self.inputs.pop("mask")
        self.preview_delta = torch.zeros((capacity, TILES), device=device) if model.preview_rifts else None
        self.had_previews = False
        self.host_masks = host_inputs.pop("mask").numpy()
        self.host_rows = {key: value.numpy() for key, value in host_inputs.items()}
        self.host_tails = {key: torch.empty_like(value, device="cpu", pin_memory=pinned)
                           for key, value in self.inputs.items()}
        self.tail_rows = {key: value.numpy() for key, value in self.host_tails.items()}
        self.device_tails = {key: torch.empty_like(value) for key, value in self.inputs.items()} if pinned else {}
        self.graph_size = (4 if model.long_value else 3) * capacity
        self.host_out = torch.empty(self.graph_size + (2 if model.long_value else 1) * capacity,
                                    pin_memory=True) if pinned else None
        self.graph = self.stream = None
        if device.type == "cuda":
            # High priority lets acting kernels overtake queued learner kernels. The graph is
            # captured on this stream so its kernels carry the priority.
            self.stream = stream or torch.cuda.Stream(device, priority=-1)
            self.stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(self.stream), torch.no_grad():
                for _ in range(3):  # warm-up outside capture, as CUDA graphs require
                    self._sample()
            torch.cuda.current_stream(device).wait_stream(self.stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream), torch.no_grad():
                self.out = self._sample()
        # Every lane captures its own graph in a private memory pool and shares the stream.
        small = [1 << i for i in range(capacity.bit_length()) if (1 << i) < capacity] if lanes and pinned else []
        self.lanes = [_Sampler(model, size, device, example, action_count, lanes=False, stream=self.stream)
                      for size in small] + [self]

    def _sample(self) -> torch.Tensor:
        logits, *values = self.model(self.inputs, include_long=self.model.long_value,
                                     preview_delta=self.preview_delta, mask=self.mask)
        logp = torch.log_softmax(logits.masked_fill(~self.mask, MASKED), 1)
        gumbel = -torch.log(-torch.log(torch.rand_like(logp).clamp_(1e-10, 1.0)))
        action = (logp + gumbel).argmax(1)
        return torch.cat([action.float(), logp.gather(1, action[:, None])[:, 0], *values])

    def _scope(self):
        return torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()

    def __call__(self, observations: list, masks: list, tails: list | None = None, *, previews=()):
        """Return action, log probability and value for each row, plus any requested tail values."""
        m = len(observations)
        lane = next((lane for lane in self.lanes if lane.capacity >= max(m, len(tails or ()))), self)
        if lane is not self:
            return lane(observations, masks, tails, previews=previews)
        c = self.capacity
        pinned = self.graph is not None
        for row, (obs, mask) in enumerate(zip(observations, masks)):
            for key, target in self.host_rows.items():
                np.copyto(target[row], obs[key], casting="no")
            np.copyto(self.host_masks[row], mask)
        self.host_masks[m:] = False
        with self._scope(), torch.no_grad():
            if pinned:
                self.device_batch.copy_(self.host_batch, non_blocking=True)
            if previews:
                self.preview_delta.copy_(self.model.preview_scores(self.inputs, previews))
            elif self.had_previews:
                self.preview_delta.zero_()
            self.had_previews = bool(previews)
            if pinned:
                self.graph.replay()
                out = self.out
            else:
                out = self._sample()
            if tails:
                # These use the same eager batch shape as the original bootstrap evaluation.
                # A separate staging buffer keeps the sampled rows alive until the stream is done.
                tail_inputs = {}
                for key in self.inputs:
                    host = self.host_tails[key][:len(tails)]
                    for row, obs in enumerate(tails):
                        np.copyto(self.tail_rows[key][row], obs[key], casting="no")
                    if pinned:
                        tail_inputs[key] = self.device_tails[key][:len(tails)]
                        tail_inputs[key].copy_(host, non_blocking=True)
                    else:
                        tail_inputs[key] = host
                _, *tail_values = self.model(tail_inputs, include_long=self.model.long_value)
                out = torch.cat((out, *tail_values))
            if pinned:
                readback = self.host_out[:out.numel()]
                readback.copy_(out, non_blocking=True)
                self.stream.synchronize()
                out = readback.numpy()
            else:
                out = out.numpy()
        sampled = out[:m].astype(np.int64), out[c:c + m], out[2 * c:2 * c + m]
        if not self.model.long_value:
            return (*sampled, out[self.graph_size:]) if tails is not None else sampled
        sampled = (*sampled, out[3 * c:3 * c + m])
        if tails is None:
            return sampled
        tail_end = self.graph_size + len(tails)
        return (*sampled, out[self.graph_size:tail_end], out[tail_end:])


class _Segment:
    """Reusable storage for consecutive transitions of one game."""

    def __init__(self, rollout: int, example: dict, action_count: int, long_value: bool = False, *, curriculum=False):
        self.obs = {key: np.empty((rollout, *value.shape), dtype=value.dtype)
                    for key, value in example.items()}
        if curriculum:
            self.practice_realms = np.zeros(rollout, dtype=np.int64)  # start realm of a practice episode, else 0
        self.masks = np.empty((rollout, action_count), dtype=np.bool_)
        self.actions = np.empty(rollout, dtype=np.int64)
        self.logps = np.empty(rollout, dtype=np.float32)
        self.values = np.empty(rollout, dtype=np.float32)
        self.rewards = np.empty(rollout, dtype=np.float32)
        self.dones = np.empty(rollout, dtype=np.float32)
        self.next_value = 0.0
        if long_value:
            self.long_values = np.empty_like(self.values)
            self.base_rewards = np.empty_like(self.rewards)
            self.next_long_value = 0.0

    def reset(self, version: int):
        self.previews = {}
        self.version = version
        self.length = 0


def _entropy_bonus(entropies, entropy: float, shop_entropy: float | None, shop_mask=None):
    if shop_entropy is None or shop_mask is None or shop_entropy == entropy:
        return entropy * entropies.mean()
    coefficients = torch.where(shop_mask, shop_entropy, entropy)
    return (entropies * coefficients).mean()


def _advantages(rewards, values, dones, next_value, gamma: float, gae_lambda: float):
    """Compute GAE per decision. Truncation bootstraps are folded into rewards by the collector."""
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(len(rewards), device=rewards.device)
    t_max = rewards.shape[1]
    for t in reversed(range(t_max)):
        following = next_value if t == t_max - 1 else values[:, t + 1]
        live = 1.0 - dones[:, t]
        delta = rewards[:, t] + gamma * following * live - values[:, t]
        gae = delta + gamma * gae_lambda * live * gae
        advantages[:, t] = gae
    return advantages


def id_dropout_probability(target: float, ramp_steps: int, cumulative_steps: int) -> float:
    if target <= 0.0:
        return 0.0
    if ramp_steps <= 0:
        return float(target)
    return float(target) * min(1.0, max(0, cumulative_steps) / ramp_steps)


def train(game_dir: str | None, config: Config, out_dir: Path, log=print, *, resume: dict | None = None,
          refresh_desc_table: bool = False) -> dict:
    """Asynchronous PPO: every game runs at its own pace in its own process.

    ``resume`` continues an interrupted run in the same directory: ``config`` then describes the remaining
    segment (``total_steps`` left, ``lr`` at its current value, ``init`` the checkpoint to continue from) and
    ``resume`` holds ``steps``/``updates`` already done, the original ``total_steps``, ``lr`` and ``init``, and
    ``index`` (how many resumes this makes). Logged and saved step counts then stay cumulative, ``metrics.jsonl``
    is appended to, and the episode and torch seeds differ from the earlier segments.

    The main thread answers whichever games are waiting with one batched forward pass of a copy of
    the policy, so a slow reset never stalls the others. Finished segments go to a learner thread
    that runs the PPO update while collection continues; it then copies its weights into the
    acting copy. Segments can therefore be one update behind, which the clipped ratio against the
    behaviour log-probabilities absorbs.
    """
    validate_forced_options(config.build_choice or config.shop_anytime or config.craft_choice, config.forced_prob, config.forced_max)
    if config.start_alpha < 0:
        raise ValueError("start_alpha must be non-negative")
    if config.start_alpha and config.start_spell != "random":
        raise ValueError("start_alpha requires start_spell random")
    if not 0 <= config.curriculum <= 1:
        raise ValueError("curriculum must be between 0 and 1")
    if config.curriculum and config.until_realm is not None:
        raise ValueError("curriculum requires --full-run")
    if config.curriculum and config.curriculum_span < 1:
        raise ValueError("curriculum_span must be positive")
    if config.spell_bans and not (config.build_choice or config.shop_anytime or config.craft_choice):
        raise ValueError("spell_bans require build_choice, shop_anytime or craft_choice")
    if not 0 <= config.ban_episode_frac <= 1:
        raise ValueError("ban_episode_frac must be between 0 and 1")
    if config.exam_practice is not None and not config.curriculum:
        raise ValueError("exam_practice needs curriculum episodes to grant items in")
    if config.pickup_reward < 0 or not math.isfinite(config.pickup_reward):
        raise ValueError("pickup_reward must be a non-negative number")
    if config.rift_choice and not (config.portal_info and config.auto_preview):
        raise ValueError("rift_choice requires portal_info and auto_preview")
    for name, value in (("prior_mix", config.prior_mix), ("prior_weight", config.prior_weight),
                        ("shop_gamma", config.shop_gamma), ("shop_lambda", config.shop_lambda)):
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if not 0 <= config.id_dropout <= 1:
        raise ValueError("id_dropout must be between 0 and 1")
    if config.id_dropout_ramp < 0:
        raise ValueError("id_dropout_ramp must be non-negative")
    if config.id_dropout and not config.desc_tags:
        raise ValueError("id_dropout requires desc_tags")
    if sys.platform == "win32":
        # Measured ~4% of main-thread time: some library calls this on every inference.
        windows_version = sys.getwindowsversion()
        sys.getwindowsversion = lambda: windows_version
    out_dir.mkdir(parents=True, exist_ok=True)
    resume = resume or {}
    steps_done, updates_done, resumes = resume.get("steps", 0), resume.get("updates", 0), resume.get("index", 0)
    torch.manual_seed(config.seed + 10_007 * resumes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = asdict(config)
    if not config.rift_reroll:
        del model_config["rift_reroll"]
    if resume:
        # The checkpoint describes the whole run, as a run started in one piece would.
        model_config.update(total_steps=resume["total_steps"], lr=resume["lr"], init=resume["init"])
    desc_catalog = None
    if config.desc_tags:
        from .adapter import HeadlessSession
        from .desc_tags import build_desc_catalog, save_desc_cache
        from .install import discover

        with HeadlessSession(discover(game_dir)) as session:
            session.reset(0)
            desc_catalog = build_desc_catalog(session.game, session.engine.Level)
        save_desc_cache(desc_catalog, out_dir / "desc")
        model_config.update(desc_rows=int(desc_catalog.table.shape[0]), desc_dim=int(desc_catalog.table.shape[1]),
                            desc_hash=desc_catalog.desc_hash)
    init_checkpoint = None
    if config.init:
        init_checkpoint = torch.load(config.init, map_location=device, weights_only=True)
        if config.desc_tags and init_checkpoint["config"].get("desc_tags"):
            stored_hash = init_checkpoint["config"].get("desc_hash")
            if stored_hash != desc_catalog.desc_hash and not refresh_desc_table:
                raise ValueError(
                    f"Checkpoint {config.init} has desc_hash={stored_hash}, current catalog is {desc_catalog.desc_hash}; "
                    "pass --refresh-desc-table to rebuild the description table"
                )
    model = build(model_config).to(device)
    if config.desc_tags:
        model.set_desc_catalog(desc_catalog)
    if init_checkpoint is not None:
        load_into(model, init_checkpoint["model"], refresh_desc=refresh_desc_table)
        if config.desc_tags and (refresh_desc_table or not init_checkpoint["config"].get("desc_tags")):
            model.set_desc_catalog(desc_catalog)
    acting = copy.deepcopy(model).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, eps=1e-5)
    n, t_max = config.envs, config.rollout
    batch = n * t_max
    updates = max(1, config.total_steps // batch)
    metrics_path = out_dir / "metrics.jsonl"
    if not resume:
        metrics_path.write_text("", encoding="utf-8")
    weights_lock = threading.Lock()
    sampler: _Sampler | None = None  # built from the first observation the games send
    version = 0
    batch_buffers: dict[str, torch.Tensor] = {}  # device copies of the update batch, filled by learn()

    def learn(segments: list[_Segment], update: int) -> dict:
        nonlocal version
        began = time.perf_counter()
        for group in optimizer.param_groups:
            group["lr"] = config.lr * (1 - (update - 1) / updates)
        def flatten(parts):
            return torch.as_tensor(np.concatenate(parts), device=device)

        def upload(key, parts):
            # The big arrays go straight into reused device buffers: np.concatenate would copy ~2 GB on
            # the CPU while holding the GIL. Learn calls never overlap, and the buffers are only read here.
            buffer = batch_buffers.get(key)
            if buffer is None:
                buffer = batch_buffers[key] = torch.empty((len(parts) * t_max, *parts[0].shape[1:]),
                                                          dtype=torch.from_numpy(parts[0]).dtype, device=device)
            for i, part in enumerate(parts):
                buffer[i * t_max:(i + 1) * t_max].copy_(torch.from_numpy(part))
            return buffer

        b_obs = {key: upload(key, [s.obs[key] for s in segments]) for key in model.obs_keys}
        preview_rows = {i * t_max + row: previews for i, segment in enumerate(segments)
                        for row, previews in segment.previews.items()}
        b_masks = upload("masks", [s.masks for s in segments])
        b_actions = flatten([s.actions for s in segments])
        b_logps = flatten([s.logps for s in segments])

        def table(name):
            return torch.as_tensor(np.stack([getattr(s, name) for s in segments]), device=device)

        values, rewards, dones = table("values"), table("rewards"), table("dones")
        next_value = torch.tensor([s.next_value for s in segments], device=device)
        shop_mask = b_obs["shop_state"][:, 0].bool() if model.build_choice else None
        if model.shop_anytime:
            shop_mask = (b_actions >= SHOP_OFFSET) & (b_actions < SHOP_DONE)
        if model.craft_choice:
            shop_mask = _with_craft_actions(shop_mask, b_actions)
        with torch.no_grad():
            advantages = _advantages(rewards, values, dones, next_value, config.gamma, config.gae_lambda)
            b_adv, b_returns = advantages.flatten(), (advantages + values).flatten()
            curriculum_errors = {}
            if config.curriculum:
                # Mean |advantage| of the transitions of practice episodes, by the realm they started at.
                practice_realms = table("practice_realms").flatten()
                magnitudes = advantages.abs().flatten()
                for realm in practice_realms.unique().tolist():
                    if realm > 0:
                        chosen = practice_realms == realm
                        curriculum_errors[realm] = (magnitudes[chosen].sum().item(), int(chosen.sum().item()))
            if model.long_value:
                long_values = table("long_values")
                next_long = torch.tensor([s.next_long_value for s in segments], device=device)
                long_adv = _advantages(table("base_rewards"), long_values, dones, next_long,
                                       config.shop_gamma, config.shop_lambda)
                long_returns = (long_adv + long_values).flatten()
                long_mask = shop_mask if shop_mask is not None else torch.zeros_like(b_actions, dtype=torch.bool)
                b_adv = torch.where(long_mask, long_adv.flatten(), b_adv)
        total = batch
        size = total // config.minibatches
        kls, clips, entropies, value_losses = [], [], [], []
        shop_entropies, long_losses = [], []
        for _ in range(config.epochs):
            permutation = torch.randperm(total, device="cpu" if preview_rows else device)
            for index in permutation.split(size):
                previews = [(row, preview) for row, old_row in enumerate(index.tolist())
                            for preview in preview_rows.get(old_row, ())] if preview_rows else ()
                index = index.to(device)
                dist, value, *long = model.distribution({key: part[index] for key, part in b_obs.items()},
                                                       b_masks[index], include_long=model.long_value,
                                                       previews=previews)
                ratio = (dist.log_prob(b_actions[index]) - b_logps[index]).exp()
                adv = b_adv[index]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - config.clip, 1 + config.clip) * adv).mean()
                value_loss = 0.5 * (value - b_returns[index]).pow(2).mean()
                sample_entropy = dist.entropy()
                shop_rows = shop_mask[index] if shop_mask is not None else None
                bonus = _entropy_bonus(sample_entropy, config.entropy, config.shop_entropy, shop_rows)
                loss = policy_loss + config.value * value_loss - bonus
                if model.long_value:
                    long_loss = 0.5 * (long[0] - long_returns[index]).pow(2).mean()
                    loss = loss + config.value * long_loss
                    long_losses.append(long_loss.detach())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                with torch.no_grad():
                    kls.append(((ratio - 1) - ratio.log()).mean())
                    clips.append(((ratio - 1).abs() > config.clip).float().mean())
                entropies.append(sample_entropy.detach().mean())
                if shop_rows is not None:
                    shop_entropies.append(sample_entropy.detach().masked_fill(~shop_rows, 0).sum())
                value_losses.append(value_loss.detach())
        with weights_lock:
            acting.load_state_dict(model.state_dict())
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            version += 1
        mean = lambda xs, digits: round(torch.stack(xs).mean().item(), digits)
        shop_metrics = {}
        if shop_mask is not None:
            shop_count = shop_mask.sum().item() * config.epochs
            shop_metrics["shop_entropy"] = (
                round(torch.stack(shop_entropies).sum().item() / shop_count, 3) if shop_count else None
            )
        if model.long_value:
            selected = long_adv.flatten()[long_mask]
            shop_metrics.update(value_long_loss=mean(long_losses, 4),
                                mean_abs_long_advantage=round(selected.abs().mean().item(), 4)
                                if selected.numel() else None)
        return {"entropy": mean(entropies, 3), **shop_metrics, "approx_kl": mean(kls, 5), "clip_fraction": mean(clips, 3),
                "value_loss": mean(value_losses, 4),
                "policy_lag": (update - 1) - float(np.mean([s.version for s in segments])),
                "seconds": time.perf_counter() - began,
                **({"curriculum_errors": curriculum_errors} if config.curriculum else {})}

    context = mp.get_context("spawn")
    env_kwargs = dict(max_steps=config.max_steps, shaping=True, gamma=config.gamma,
                      until_realm=config.until_realm, auto_spend=config.until_realm is None,
                      distance_maps=config.distance_maps, monster_info=config.monster_info,
                      portal_info=config.portal_info, auto_preview=config.auto_preview, full_info=config.full_info,
                      rift_choice=config.rift_choice, build_choice=config.build_choice, rift_reroll=config.rift_reroll,
                      build=PRIOR_BUILDS[config.prior_build], prior_rule=config.prior_rule,
                      prior_mix=config.prior_mix, prior_weight=config.prior_weight,
                      start_spell=config.start_spell, forced_prob=config.forced_prob, forced_max=config.forced_max,
                      shop_anytime=config.shop_anytime, shrines=config.shrines, bonus_practice=config.bonus_practice,
                      craft_choice=config.craft_choice, desc_tags=config.desc_tags, id_dropout=config.id_dropout,
                      seed_mode=config.seed_mode)
    start_pool = weights_memory = start_weight_view = None
    recent_by_start: dict[str, list] = {}
    if config.start_alpha:
        from collections import deque

        from .adapter import HeadlessSession, starting_spell_pool
        from .install import discover

        def collect(game):
            nonlocal start_pool
            start_pool = starting_spell_pool(game)
            return None

        with HeadlessSession(discover(game_dir)) as session:
            session.reset(0, start_spell=collect)
        env_kwargs["start_pool"] = start_pool
        weights_memory = SharedMemory(create=True, size=8 * len(start_pool))
        start_weight_view = np.ndarray(len(start_pool), np.float64, buffer=weights_memory.buf)
        start_weight_view[:] = 1.0 / len(start_pool)
        recent_by_start = {name: deque(maxlen=START_WINDOW) for name in start_pool}
    # Step 14/15 options: trainer-side state plus shared arrays the actors read at each reset.
    controls, control_memories = {}, []
    curriculum_stats = ban_controller = curriculum_view = ban_view = id_dropout_view = None

    def shared_array(size):
        memory = SharedMemory(create=True, size=8 * size)
        control_memories.append(memory)
        view = np.ndarray(size, np.float64, buffer=memory.buf)
        view[:] = 0.0
        return memory, view

    if config.curriculum:
        from .curriculum import LAST_REALM as CURRICULUM_REALMS, CurriculumStats, clamp_probability

        probability = clamp_probability(config.curriculum)
        if probability != config.curriculum:
            log(f"curriculum probability {config.curriculum} clamped to {probability}: at least 40% of episodes stay full games")
        env_kwargs.update(curriculum=probability, curriculum_span=config.curriculum_span)
        curriculum_stats = CurriculumStats(config.curriculum_temperature, config.curriculum_staleness)
        memory, curriculum_view = shared_array(CURRICULUM_REALMS + 1)
        controls["curriculum_weights"] = (memory.name, CURRICULUM_REALMS + 1)
    if config.spell_bans:
        from .adapter import HeadlessSession
        from .install import discover
        from .spell_bans import BanController

        catalog_names = []

        def collect_catalog(game):
            catalog_names[:] = [spell.name for spell in game.all_player_spells]
            return None

        with HeadlessSession(discover(game_dir)) as session:
            session.reset(0, start_spell=collect_catalog)
        ban_controller = BanController(catalog_names, target_top10=config.ban_target_top10, k=config.ban_k)
        env_kwargs.update(spell_bans=True, ban_episode_frac=config.ban_episode_frac)
        memory, ban_view = shared_array(len(catalog_names))
        controls["ban_probs"] = (memory.name, len(catalog_names))
    if config.exam_practice is not None:
        from .exam_practice import ExamPractice

        ExamPractice.load(config.exam_practice, config.exam_practice_frac)  # fail here, not in every actor
        env_kwargs.update(exam_practice=str(config.exam_practice), exam_practice_frac=config.exam_practice_frac)
    if config.pickup_reward:
        env_kwargs.update(pickup_reward=config.pickup_reward)
    if config.desc_tags and config.id_dropout > 0:
        memory, id_dropout_view = shared_array(1)
        id_dropout_view[0] = id_dropout_probability(config.id_dropout, config.id_dropout_ramp, steps_done)
        controls["id_dropout_p"] = (memory.name, 1)
    # Training seeds sit far from the evaluation panel (100000+).
    base_seed = 10_000_000 + 1000 * config.seed + 100_000 * resumes
    space = observation_space(distance_maps=config.distance_maps, monster_info=config.monster_info,
                              portal_info=config.portal_info, rift_choice=config.rift_choice, rift_reroll=config.rift_reroll,
                              build_choice=model.build_choice, shrines=config.shrines, craft_choice=config.craft_choice,
                              observe_prior_weight=model.observe_prior_weight, full_info=config.full_info,
                              desc_tags=config.desc_tags)
    n_actions = action_count(portal_info=config.portal_info, rift_choice=config.rift_choice, rift_reroll=config.rift_reroll,
                             build_choice=model.build_choice, shop_anytime=config.shop_anytime, shrines=config.shrines,
                             craft_choice=config.craft_choice)
    conns, processes, slots = [], [], []
    executor = ThreadPoolExecutor(1) if config.overlap else None
    future = None
    pool: list[_Segment] = []
    in_flight: list[_Segment] = []

    def segment_for(acting_version):
        segment = pool.pop() if pool else _Segment(t_max, slots[0].observation, n_actions, model.long_value,
                                                   curriculum=bool(config.curriculum))
        segment.reset(acting_version)
        return segment

    try:
        for i in range(n):
            slot = _ObservationSlot(space, n_actions)
            slots.append(slot)
            parent, child = context.Pipe()
            conns.append(parent)
            process = context.Process(target=_actor, args=(child, game_dir, env_kwargs, base_seed + i,
                                                            slot.memory.name, model.long_value,
                                                            weights_memory.name if weights_memory else None,
                                                            controls or None),
                                      daemon=True)
            try:
                process.start()
                processes.append(process)
            finally:
                child.close()
        owner = {conn: i for i, conn in enumerate(conns)}
        segments = [segment_for(0) for _ in range(n)]
        finished: list[_Segment] = []
        tally, step_count, dispatched, completed = _Tally(curriculum=bool(config.curriculum)), 0, 0, 0
        waited = inferring = learning = 0.0
        lags = []
        started = time.perf_counter()
        window_start, window_steps = 0.0, 0
        last = {}

        def record(result: dict) -> None:
            nonlocal completed, learning, tally, waited, inferring, window_start, window_steps, last
            completed += 1
            learning += result.pop("seconds")
            lags.append(result.pop("policy_lag"))
            if curriculum_stats is not None:
                curriculum_stats.add_errors(result.pop("curriculum_errors"))
                curriculum_view[:] = curriculum_stats.weights()
            if id_dropout_view is not None:
                id_dropout_view[0] = id_dropout_probability(
                    config.id_dropout, config.id_dropout_ramp, steps_done + step_count
                )
            if completed % config.log_every and completed != updates:
                return
            elapsed = time.perf_counter() - started
            window = elapsed - window_start
            last = {"update": updates_done + completed, "steps": steps_done + step_count, "seconds": round(elapsed, 1),
                    "steps_per_second": round(step_count / elapsed, 1),
                    "recent_steps_per_second": round((step_count - window_steps) / window, 1),
                    "wait_fraction": round(waited / window, 3), "inference_fraction": round(inferring / window, 3),
                    "update_fraction": round(learning / window, 3),
                    "policy_lag": round(float(np.mean(lags)), 2), **tally.summary(), **result}
            if start_weight_view is not None:
                # Weighted draws over-represent weak starts; this mean counts every start equally.
                per_start = [float(np.mean(realms)) for realms in recent_by_start.values() if realms]
                last["mean_realm_uniform_starts"] = round(float(np.mean(per_start)), 2) if per_start else None
                last["episodes_by_start_spell"] = {name: len(realms) for name, realms in tally.realms_by_start.items()}
                last["start_draw_probability"] = dict(zip(start_pool, (round(float(p), 4)
                                                                         for p in start_weight_view)))
                np.copyto(start_weight_view, start_weights(start_pool, recent_by_start, config.start_alpha))
            if curriculum_stats is not None:
                last.update(curriculum_stats.summary())
                curriculum_stats.reset_window()
            if ban_controller is not None:
                recent = ban_controller.diversity()
                last.update(ban_k=round(ban_controller.k, 4), ban_episodes_seen=ban_controller.episodes,
                            ban_recent_top10_share=round(recent["top10_share"], 4) if recent["top10_share"] is not None else None,
                            ban_recent_distinct=recent["distinct"],
                            ban_top_probabilities=ban_controller.top_banned())
            if id_dropout_view is not None:
                last["id_dropout_p"] = round(float(id_dropout_view[0]), 4)
            log(json.dumps(last))
            with metrics_path.open("a", encoding="utf-8") as stream_:
                stream_.write(json.dumps(last) + "\n")
            # Safe: the learner is idle until the next segment batch is dispatched below.
            atomic_torch_save({"model": model.state_dict(), "config": model_config,
                               "steps": steps_done + step_count, "updates": updates_done + completed,
                               "trained_steps": steps_done + completed * batch},
                              out_dir / "model.pt")
            tally, lags[:] = _Tally(curriculum=bool(config.curriculum)), []
            waited = inferring = learning = 0.0
            window_start, window_steps = elapsed, step_count

        while completed < updates:
            if future is not None and (future.done() or dispatched >= updates or len(finished) >= 2 * n):
                # Wait for the learner rather than let the acting policy fall more than one update behind.
                result, future = future.result(), None
                pool.extend(in_flight)
                in_flight = []
                record(result)
                continue
            if future is None and len(finished) >= n and dispatched < updates:
                dispatched += 1
                chunk, finished = finished[:n], finished[n:]
                if executor is None:
                    record(learn(chunk, dispatched))
                    pool.extend(chunk)
                else:
                    in_flight = chunk
                    future = executor.submit(learn, chunk, dispatched)
                continue

            wait_start = time.perf_counter()
            ready = wait(conns)
            infer_start = time.perf_counter()
            waited += infer_start - wait_start
            items = []
            actor_previews = {}
            for conn in ready:
                i = owner[conn]
                try:
                    result = conn.recv()
                except EOFError as exc:
                    raise RuntimeError(f"actor {i} closed its pipe") from exc
                if isinstance(result, tuple) and result[0] == "error":
                    raise RuntimeError(f"actor {i} failed:\n{result[1]}")
                if isinstance(result, tuple) and result[0] == "previews":
                    _, result, actor_previews[i] = result
                items.append((i, result, slots[i]))
            if sampler is None:
                sampler = _Sampler(acting, n, device, slots[0].observation, n_actions)
            tails = {k: slot.final_obs for k, (_, result, slot) in enumerate(items)
                     if result is not None and result["truncated"] and not result["terminated"]}
            with weights_lock:
                samples = sampler(
                    [slot.observation for _, _, slot in items], [slot.mask for _, _, slot in items],
                    list(tails.values()),
                    previews=[(row, preview) for row, (i, _, _) in enumerate(items)
                              for preview in actor_previews.get(i, ())])
                acting_version = version

            if model.long_value:
                chosen, logp, value_now, long_now, tail_value, tail_long = samples
                long_tail_of = dict(zip(tails, tail_long))
            else:
                chosen, logp, value_now, tail_value = samples
            tail_of = dict(zip(tails, tail_value))
            for k, (i, result, slot) in enumerate(items):
                segment = segments[i]
                row = segment.length
                if result is not None:
                    segment.rewards[row] = result["reward"] + config.gamma * float(tail_of.get(k, 0.0))
                    if model.long_value:
                        segment.base_rewards[row] = (result["base_reward"]
                                                     + config.shop_gamma * float(long_tail_of.get(k, 0.0)))
                    segment.dones[row] = result["done"]
                    if config.curriculum:
                        segment.practice_realms[row] = result.get("curriculum_realm", 0)
                    row += 1
                    segment.length = row
                    if row == t_max:
                        segment.next_value = float(value_now[k])
                        if model.long_value:
                            segment.next_long_value = float(long_now[k])
                        finished.append(segment)
                        segments[i] = segment = segment_for(acting_version)
                        row = 0
                if i in actor_previews:
                    segment.previews[row] = actor_previews[i]
                for key, target in segment.obs.items():
                    np.copyto(target[row], slot.observation[key], casting="no")
                np.copyto(segment.masks[row], slot.mask)
                conns[i].send(int(chosen[k]))
                segment.actions[row] = chosen[k]
                segment.logps[row] = logp[k]
                segment.values[row] = value_now[k]
                if model.long_value:
                    segment.long_values[row] = long_now[k]
            inferring += time.perf_counter() - infer_start

            for _, result, _ in items:
                if result is not None:
                    step_count += 1
                    tally.add(result)
                    if curriculum_stats is not None:
                        if "curriculum_capture" in result:
                            curriculum_stats.capture(*result["curriculum_capture"])
                        if result["done"]:
                            curriculum_stats.episode(result)
                    if ban_controller is not None and result["done"]:
                        ban_controller.observe(result["bought_spells"], result["banned_spells"])
                        ban_view[:] = ban_controller.probabilities()
                    if recent_by_start and result["done"] and not result.get("curriculum_practice"):
                        recent_by_start[result["start_spell"]].append(result["realm"])
    finally:
        try:
            if future is not None:
                future.cancel()
            if executor is not None:
                executor.shutdown(wait=True)
            for conn in conns:
                try:
                    conn.send(None)
                except (OSError, EOFError):
                    pass
                finally:
                    conn.close()
            for process in processes:
                process.join(10)
                if process.is_alive():
                    process.terminate()
                    process.join()
                process.close()
        finally:
            for slot in slots:
                slot.close(unlink=True)
            curriculum_view = ban_view = id_dropout_view = None
            for memory in control_memories:
                memory.close()
                memory.unlink()
            if weights_memory is not None:
                start_weight_view = None
                weights_memory.close()
                weights_memory.unlink()
    return {"device": str(device), "out_dir": str(out_dir), **last}
