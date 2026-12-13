"""Training configuration: the fields a PPO run is described by (also stored in every checkpoint)."""

from dataclasses import dataclass


PRIOR_SCALE = 12.0  # shop prior logit multiplier


@dataclass
class Config:
    total_steps: int = 500_000
    envs: int = 8
    rollout: int = 256
    epochs: int = 4
    minibatches: int = 4
    lr: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    shop_entropy: float | None = None
    value: float = 0.5
    max_grad_norm: float = 0.5
    max_steps: int = 120
    until_realm: int | None = 2
    width: int = 64
    seed: int = 0
    log_every: int = 5
    overlap: bool = True  # learn in a background thread while the games keep playing
    init: str | None = None  # model.pt to start from
    distance_maps: bool = True  # walking-distance channels to enemies, rifts and pickups (won the comparison)
    monster_info: bool = False
    full_info: bool = False
    portal_info: bool = False
    rift_choice: bool = False
    rift_reroll: bool = False
    build_choice: bool = False
    shop_anytime: bool = False
    shrines: bool = False
    craft_choice: bool = False
    bonus_practice: float = 0.0
    auto_preview: bool = False  # with portal_info: preview every open rift without spending actions
    prior_build: str = "fixed"  # with build_choice: the spell list the untrained shop head follows
    prior_scale: float = PRIOR_SCALE
    prior_rule: str = "list"
    prior_mix: float = 0.0
    prior_weight: float | None = None  # fixed training shop prior weight (0 disables the prior)
    shop_gamma: float | None = None
    shop_lambda: float = 0.95
    start_spell: str | None = None
    start_alpha: float = 0.0  # with start_spell "random": weight starts by (recent mean realm)^-alpha
    forced_prob: float = 0.0
    forced_max: int = 3
    # Step 14 (all off by default). See curriculum.py, spell_bans.py, exam_practice.py and RiftEnv.
    curriculum: float = 0.0  # probability of resuming from a saved realm entry (clamped to 0.6)
    curriculum_span: int = 2  # realms played in a practice episode
    curriculum_temperature: float = 1.0  # rank prioritization temperature
    curriculum_staleness: float = 0.3  # weight of the staleness term in realm sampling
    spell_bans: bool = False
    ban_episode_frac: float = 0.5
    ban_target_top10: float = 0.6  # target share of purchases going to the 10 most bought spells
    ban_k: float = 0.5  # initial ban intensity (auto-tuned)
    exam_practice: str | None = None  # exam report JSON
    exam_practice_frac: float = 0.5
    pickup_reward: float = 0.0
    # Step 15 (all off by default). See desc_tags.py and STEP15_DESIGN.md.
    desc_tags: bool = False
    id_dropout: float = 0.0
    id_dropout_ramp: int = 1_000_000
    # Seed Mode (library default is False; CLI and presets enable it by default).
    seed_mode: bool = False
