# 15단계 설계: 설명문 태그 인코더 + ID 드롭아웃

상태: 검토 반영 완료 (2차안). 구현 전 사용자 승인 필요. (2026-12-13)

## 0. 목표와 범위

- **문제:** fi-s14는 소수 주문만 반복 구매합니다(학습 중 구매 상위 10개 비중 약 79%, 평가 1,100판에서 구매한 주문 21종). 모델이 아이템을 "ID"로만 기억하기 때문에, 덜 써 본 아이템은 무엇을 하는지 모릅니다.
- **결정 사항:**
  - 사람이 짠 규칙 태그 + 런타임 구조화 메타를 주력으로 씁니다. 텍스트 벡터는 v1에서 붙이지 않습니다.
  - v1 범위는 **주문·업그레이드·장비 셋 다** 한 번에 포함합니다.
  - 6M 대조군 학습은 처음부터 돌리지 않습니다(§8 참고).
- **15a (이 문서):** 설명문 태그 인코더 + ID 드롭아웃. fi-s14에 붙여서 이어 학습합니다.
- **15b (별도 문서):** 더 큰 모델로 키우고 증류(kickstart)합니다. 15a 결과를 보고 진행합니다.

### v1 대상

| 종류 | 개수 | 지금 모델이 보는 것 |
|---|---|---|
| 주문 | 186 (카탈로그 256칸) | 주문 ID 임베딩 + 사거리/반경/피해 등 수치 8개, 상점에서는 학파 태그 20개 |
| 업그레이드 | 747 (주문당 최대 6개, 중복 없음) | 상점: **보유/구매 가능/비용만**. 칸 위치 파라미터(`shop_identity`)만 있고 무슨 업그레이드인지 모름. 보유 업그레이드: 2048칸 해시 ID |
| 장비 | 365 | 상점: 부위 + 재료 수 + 장비별 `shop_identity`. 보유 장비: 2048칸 해시 ID |

몬스터 능력, 버프 설명문, 성소(`shrine_items`), 제작 재료 선택 세부 화면은 v2로 미룹니다.

**v1에서 가장 큰 구멍은 상점의 업그레이드입니다.** 지금 모델은 어떤 업그레이드를 사는지 모르고 비용만 봅니다. 태그가 이 구멍을 바로 메웁니다.

## 1. 설명문 수집 (`src/riftnet/desc_tags.py`, 새 파일)

- **어디서 읽나:** 게임을 import한 상태(env와 같은 방식)에서 런타임 게임 객체로부터 GUI 툴팁과 같은 설명문과 구조화 속성을 얻습니다. 소스 파일을 정규식으로 긁지 않습니다.
  - 주문: `spell.get_description()`
  - 업그레이드: `upgrade.get_description()`
  - 장비: `item.get_description()`
  - **반환 형식 정규화 필수:** 실제 게임 객체는 `str`뿐 아니라 `list`, `tuple`, `None`을 반환합니다(주문: `str` 182/`tuple` 3/`list` 1, 업그레이드: `list` 705/`str` 41/`tuple` 1·빈 값 35, 장비: `str` 196/`tuple` 91/`list` 18·`None` 60). 문자열 시퀀스는 줄바꿈으로 평탄화하고 `None`은 빈 문자열로 처리합니다.
  - 설명문이 비어 있는 업그레이드 35개와 장비 60개는 전부 런타임 구조화 속성(§2.C)을 갖고 있으므로 그 속성으로 커버합니다.
  - 마크업(`[Fire]`, `[{duration}:duration]`)은 키워드 추출용으로 그대로 둡니다.
- **카탈로그 키와 행 번호:**
  - 주문: `spell.name`
  - 업그레이드: `(spell.name, upgrade.name)`
  - 장비: `item.name`
  - 결정적 순서(종류별 키 오름차순)로 행 번호를 매깁니다. **0번 행은 "없음(padding)"으로 예약**합니다.
- **숫자 처리:** 설명문 안의 수치 치환값(`{damage}` 등)은 텍스트 태그에 쓰지 않습니다. 수치는 기존 구조화 수치와 §2.C의 symlog 보너스로 들어갑니다.
- **라이선스:**
  - 설명문 원문은 저장소에 커밋하지 않고, 외부로도 보내지 않습니다.
  - 로컬 캐시만 `artifacts/desc/`에 둡니다(태그 표와 커버리지 보고서).
  - 체크포인트에는 숫자로 된 태그 표만 저장합니다.

## 2. 태그 어휘 (전부 0/1 다중 태그 + C의 symlog 수치, 총 약 130~180열)

### A. 강조 키워드 (자동 추출)

- **추출:** 마크업 `[보이는 글자:키]` 또는 `[키]`에서 키를 뽑아 소문자로 만듭니다.
- **동의어 합치기:** `stun/stunned`, `poison/poisoned`, `freeze/frozen`, `berserk/berserked`, `petrify/petrified`, `blind/blinded` 등.
- **어휘 기준:** 전체 카탈로그에서 3회 이상 나온 키만 열로 만들고, 나머지는 `kw_other` 한 열로 모읍니다. 예상 60~90열.
- **분류:** 피해 속성, 상태이상, 수치 종류(damage, radius, duration, num_targets, num_summons, range, cooldown, shields, heal, minion_*), 유닛 종류(demon, undead, living, …), 학파.
- **정보 동등성:** 화면에서 색깔로 강조되는 단어 그대로입니다.

### B. 구조 태그 (규칙 + 런타임 트리거, 약 25~35열)

마크업을 벗긴 평문에 정규식을 씁니다. 업그레이드·장비의 발동 조건은 런타임 객체의 `owner_triggers` / `global_triggers` 이벤트 클래스(`EventOnSpellCast`, `EventOnDeath`, `EventOnDamaged`, `EventOnUnitAdded`, `EventOnLevelComplete`, `EventOnMoved`, `EventOnBuffApply`, `EventOnSpendHP` 등)를 함께 활용하되, 툴팁에 드러나는 효과만 반영되도록 검수합니다. 규칙 목록은 구현 단계에서 실제 설명문을 보며 확정합니다. 초안:

- **발동 조건:** `trig_on_cast`, `trig_on_kill`, `trig_on_damage`, `trig_each_turn`, `trig_on_level`, `trig_on_move`, `trig_on_hit`, `trig_on_buff`, `trig_on_spend_hp`, `trig_on_summon`.
- **효과 종류:** `eff_summon`, `eff_casts_spell`, `eff_minion_learns`, `eff_replace`, `eff_recast`, `eff_consume_charges`, `eff_terrain`, `eff_displace`, `eff_heal`, `eff_shield`, `eff_resist_up`, `eff_resist_down`, `eff_convert`, `eff_sacrifice`, `eff_permanent`, `eff_temporary`.
- **대상 범위:** `tgt_self`, `tgt_allies`, `tgt_enemies`, `tgt_random`, `tgt_los`.
- **제한/대가:** `lim_once_per_level`, `lim_hp_cost`, `lim_drawback` ("cannot", "no longer", "lose").

### C. 구조화 메타 (런타임 게임 객체 속성, 텍스트 아님)

- 종류 원-핫: 주문 / 업그레이드 / 장비.
- **업그레이드·장비 공통 런타임 속성** (`spell.spell_upgrades`의 `Upgrade` 객체와 `game.all_player_items`의 `Equipment` 객체 모두 동일 필드 보유):
  - `spell_bonuses`, `global_bonuses`, `tag_bonuses` 및 `*_pct`가 건드리는 속성 이름 다중 태그(`damage`, `radius`, `num_summons`, `minion_health`, `duration`, `range`, `num_targets`, `max_charges` 등) + 보너스 크기 `symlog`.
  - 대상 학파·속성 태그(`tag_bonuses`의 키, 추가 태그).
  - `resists` 보너스 및 `spells`(부여 주문) 유무.
  - 비용은 기존 `shop_items`에 이미 들어가 있습니다.

참고: 설명문이 비어 있는 순수 수치형 업그레이드 35개와 장비 60개는 모두 C로 표현됩니다.

### 커버리지 기준

- **측정:** 종류별로 "B 또는 C의 태그가 하나 이상"인 항목 비율을 잽니다. A만 있는 경우(예: 속성 단어만)는 미커버로 셉니다.
- **목표:** 업그레이드와 장비 90% 이상, 주문 95% 이상.
- **미커버 처리:** 미커버 목록을 보고서로 뽑아 규칙을 보강합니다.
- **표본 검수:** 종류별 무작위 30개씩 태그를 눈으로 검수합니다. 오탐이 10%를 넘으면 규칙을 고칩니다.

## 3. 관측 추가 (`env.py` / `full_info.py` / `advisor.py`)

모두 작은 정수·불리언 배열입니다. 상점 특성처럼 시그니처가 바뀔 때만 다시 계산합니다.

| 키 | 모양 | dtype | 내용 |
|---|---|---|---|
| `upgrade_desc_ids` | `(MAX_SPELLS * UPGRADES_PER_SPELL,)` | `int16` | 상점 업그레이드 칸(60) → 설명표 행 |
| `spell_upgrade_desc` | `(MAX_SPELLS, UPGRADE_SLOTS)` | `int16` | 보유 업그레이드 → 설명표 행 (기존 해시 ID와 별도) |
| `equipment_desc_ids` | `(MAX_EQUIPMENT,)` | `int16` | 보유 장비 → 설명표 행 (`MAX_EQUIPMENT = 32`; `player.equipment`는 리스트라 상한이 없으므로 앞 32칸 기록) |
| `spell_id_hidden` | `(MAX_SPELLS,)` | `bool` | 이번 판에 ID가 가려진 보유 주문 (§5) |
| `shop_id_hidden` | `(SHOP_DONE - SHOP_OFFSET + 1,)` | `bool` | 이번 판에 ID가 가려진 상점 행 (§5) |

- **고정 매핑 (모델 버퍼):**
  - `spell_id_to_desc` `(SPELL_CATALOG_SIZE,)` `long`: `spell_ids` → 설명표 행. **ID 드롭아웃 시에도 `spell_ids`는 0으로 지우지 않고 유지**하므로, 보유 주문의 설명표 조회가 깨지지 않습니다(§5).
  - `shop_fixed_desc` `(SHOP_DONE - SHOP_OFFSET + 1,)` `long`: 주문 상점 행과 장비 상점 행 → 설명표 행(업그레이드 행과 `SHOP_DONE`은 0으로 두고, forward에서 업그레이드 구간만 `upgrade_desc_ids`로 채움).
- **연동 대상 명시:**
  - `RiftEnv` (`env.py`), `LiveAdvisorState` (`advisor.py` — `RiftEnv._observation`/`_refresh_shop`를 빌려 쓰므로 속성 초기화 필수), `baseline._init_worker` (`baseline.py`), `exam.py`.
  - `SpatialPolicy.preview_scores()` (`ppo.py`)의 복사 목록에 `spell_id_hidden`, `spell_upgrade_desc`, `equipment_desc_ids`를 반드시 포함합니다(누락 시 균열 미리보기에서 `KeyError`).

## 4. 모델 연결 (`ppo.py`)

### 설명표 버퍼와 인코더

- `desc_table` `(N, D)` `float32` 및 고정 매핑 버퍼(`spell_id_to_desc`, `shop_fixed_desc`)를 **persistent buffer**로 체크포인트에 저장합니다.
- 어휘·키 목록의 해시(`desc_hash`)도 config에 기록합니다. 로드할 때 다시 만든 표와 해시가 다르면(게임 업데이트) 오류를 내고, 명시 옵션을 주면 새 표로 교체합니다.
- `desc_mlp = Linear(D, 64) → GELU → Linear(64, 64)` (일반 초기화, 모든 종류 공유).
- **0번 행 영벡터 보장:** `desc_table[0]`을 `desc_mlp`에 통과시키면 bias 때문에 영벡터가 아니게 되어 빈 슬롯·미사용 상점 행·빌드 요약이 오염됩니다. **`desc_table[1:]`만 인코딩하고 0번 행에 영벡터를 붙여 `E` `(N, 64)`를 구성**합니다(`E[0] == 0`).
- **추론 캐시:** 학습(`training=True`) 때는 매 forward마다 `E`를 계산하고, 평가·액팅(`eval()`, 특히 `_Sampler`의 CUDA 그래프)에서는 `load_state_dict` 직후 `E`를 버퍼에 한 번 계산해 캐시합니다. 이러면 액팅 시 추가 비용이 거의 0이 됩니다.

### 붙이는 곳

모든 출력 투영층은 **`bias=False`, 가중치 0 초기화**로 기존 출력에 더하기만 합니다. 기존 층의 크기와 누산 순서는 바꾸지 않아 `details_*`와 마찬가지로 비트 단위 등가성이 보장됩니다.

1. **보유 주문 (`_spell_context` 및 `forward`의 `query`):**
   - `e_spell = E[spell_id_to_desc[obs["spell_ids"]]]`
   - `e_upgs = E[obs["spell_upgrade_desc"]].sum(dim=2)` (`E[0] == 0`이므로 빈 슬롯은 자동 제외)
   - `spell_desc_in = cat([e_spell, e_upgs], dim=-1)` (128차원; 합치지 않고 concat해 업그레이드가 많아도 기본 주문 태그가 묻히지 않게 함)
   - `spell_context = spell_context + desc_spell_context(spell_desc_in)` (`Linear(128, context, bias=False)`)
   - `query = query + desc_spell_query(spell_desc_in)` (`Linear(128, width + 1, bias=False)`)
2. **상점 행:**
   - `shop_id = torch.where(obs["shop_id_hidden"][..., None], 0.0, self.shop_identity)`
   - `shop = relu(shop_features(items[..., :-1]) + shop_id + global_shop[:, None] + desc_shop(e_item))` (`desc_shop: Linear(64, shop_width, bias=False)`)
3. **빌드 요약과 시너지:**
   - 각 그룹별로 `desc_id != 0` 마스크를 써서 `masked_mean`을 계산(분모 `count.clamp(min=1)`):
     `b = masked_mean(e_owned_spells) + masked_mean(e_owned_upgrades) + masked_mean(e_owned_equipment)`
   - `global_shop = global_shop + desc_build(b)` (`Linear(64, shop_width, bias=False)`)
   - 상점 로짓 `scores`에 스케일링된 쌍선형 항 `⟨U·e_item, V·b⟩ / sqrt(32)`를 더합니다(`U: Linear(64, 32, bias=False)` 0 초기화, `V: Linear(64, 32, bias=False)` 일반 초기화).
4. **전역 보드 (`_encode_board`):**
   - `details_global` 직후(`self.mix` 이전)에 `h = h + desc_global(b)[:, :, None, None]` (`Linear(64, width, bias=False)`).

### 검증

- `desc_tags=False` 상태에서 env 관측·마스크·보상이 기존 메인과 동일한지 `tools/equivalence_check.py`로 확인합니다.
- `desc_tags=True, id_dropout=0` 상태에서 fi-s14 가중치를 불러온 직후 모델 출력(logits, values)이 fi-s14와 비트 단위로 같은지 `tests/test_step15.py`로 확인합니다.

## 5. ID 드롭아웃 (판 단위 "처음 보는 아이템")

- **목적:** 일부 아이템의 ID 정보를 가려서, 모델이 태그와 수치만 보고 판단하는 법을 배우게 합니다. 이렇게 배운 것이 덜 쓴 아이템에도 적용됩니다.
- **판 단위로 고정해야 하는 이유:**
  - PPO는 데이터를 모을 때와 학습할 때 같은 입력을 봐야 비율 계산이 맞습니다.
  - 그래서 학습 단계에서 무작위로 가리지 않습니다. env가 **판 시작 시** 가릴 아이템을 뽑아 관측에 반영합니다.
- **가리는 방식 (항목별 일관성 유지, 누수 차단):**
  - **가려진 주문 `S`:**
    - 보유 주문: `spell_id_hidden[slot] = True` → 모델 내부에서 `torch.where(spell_id_hidden[..., None], 0.0, self.spell_embed(spell_ids))`로 ID 임베딩만 영벡터로 가립니다(`spell_ids` 자체는 유지하므로 `spell_id_to_desc`가 그대로 동작하고, 미학습 `spell_embed[0]`도 건드리지 않음).
    - 상점 주문 행: `shop_id_hidden[row] = True` → `shop_identity`만 `0.0`으로 마스킹.
  - **가려진 업그레이드 `U`:**
    - 보유 업그레이드: `spell_upgrades`의 해시 ID = 0 **및** `inventory_ids`에 들어가는 `Level.Upgrade` 버프 해시 ID(`full_info.py:283`)도 0.
    - 상점 업그레이드 행의 위치 `shop_identity`는 아이템 ID가 아니므로 그대로 둡니다.
  - **가려진 장비 `E`:**
    - 상점 장비 행: `shop_id_hidden[row] = True`.
    - 보유 장비: `inventory_ids`의 해시 ID = 0.
    - 제작 화면: `craft_ids[0]` = 0.
- **비율과 램프:**
  - 주문, 업그레이드, 장비 각각 `p = 15%`.
  - 태그 가중치가 0에서 시작하므로 처음 `1M` 스텝 동안 `0 → 15%`로 선형 상승시킵니다.
  - **전달 방식:** trainer가 **누적 스텝(`steps_done + step_count`)** 기준으로 현재 `p`를 계산해 `controls["id_dropout_p"]` 공유메모리(`float64` 1칸)에 기록하고, 각 액터가 리셋 시 읽습니다(`ban_probs`와 동일 패턴). 이래야 `--resume` 후 램프가 0%로 되돌아가지 않습니다.
- **평가와 어드바이저:** 기본은 항상 끕니다. 필요 시 별도 진단 평가에서 강제 ID 가림(zero-shot) 모드를 켜 태그 단독 성능을 잴 수 있게 합니다.
- **주문 금지(14단계)와는 독립:** 금지는 "못 사게" 하고, ID 가림은 "이름을 모르게" 합니다.

## 6. 설정과 CLI

- `configs/full.toml`에 `desc_tags = true`, `id_dropout = 0.15`를 추가합니다.
- 고급 옵션: `--id-dropout-ramp` (기본 `1_000_000`).
- `settings.py`의 `INHERITED`에 `desc_tags`를 추가합니다(`id_dropout`은 학습 전용이라 미상속).
- `ppo.py`의 `load_into` 허용 접두사에 `"desc_"`를 추가하고, `--init`으로 fi-s14를 불러올 때 태그 분기와 설명표 버퍼를 0 초기화로 새로 만듭니다.

## 7. 테스트 (`tests/test_step15.py`)

1. **태그 추출:** 결정성 확인(두 번 만들면 같은 표·같은 해시), `str`/`list`/`tuple`/`None` 반환 처리, 빈 설명문 업그레이드 35개·장비 60개의 구조화 메타 커버 확인.
2. **커버리지 보고서:** 종류별 기준(주문 95%, 업그레이드·장비 90%) 통과 확인(게임 경로 있을 때).
3. **동의어 합치기와 마크업 파싱:** 손으로 만든 문자열로 단위 테스트(게임 텍스트 불필요).
4. **0번 행 보호 & 0 초기화 비트 등가성:** `E[0] == 0` 확인; `desc_tags=True, id_dropout=0`에서 fi-s14와 logits·values가 비트 단위로 동일한지 확인(`preview_scores` 포함).
5. **ID 드롭아웃:** 시드 재현성, 가려진 보유 주문이 `spell_embed`는 0이 되면서 설명 태그는 유지하는지, `inventory_ids`/`craft_ids[0]` 누수 없는지, 평가 모드에서 꺼져 있는지, `--resume` 시 누적 스텝 기준 램프가 이어지는지 확인.
6. **상점 매핑과 어드바이저:** 업그레이드 칸 → 설명표 행 일치 확인; `LiveAdvisorState`에서 `desc_tags=True` 모델 관측·추론 정상 동작 확인.
7. **체크포인트:** 저장/로드 왕복, `eval()` 캐시 갱신 일치, 해시 불일치 시 오류 확인.
8. **기존 테스트:** 기존 192개 전부 통과 + `tools/equivalence_check.py` (`desc_tags=False`) 일치.

## 8. 학습과 판정

- **15a 본 학습:** `--preset full --init artifacts/fi-s14/model-final.pt --steps 6000000` (+ 시험 연습은 14단계와 같게).
- **대조군 생략 (기본):** fi-s14는 40만~600만 스텝 내내 `top10_purchase_share`가 0.76~0.83에서 평평했고 상점 업그레이드를 식별하지 못했습니다. 3시간짜리 6M 대조군은 먼저 돌리지 않고, 15a 본 학습 후 **fi-s14 평가 비교 + 가림/비가림 격차 + 강제 ID 가림(zero-shot) 진단 평가**로 효과를 확인합니다. 결과가 애매할 때만 사후 대조군을 검토합니다.
- **평가:** 고정 해시, 시작 주문 11종 × 100판, 기존 스크립트 사용.
- **현실화한 판정 기준** (fi-s14 평가에서 1~3 SP 구매가 99.9%이고 전체 주문의 47.3%인 4~9 SP는 SP 저축 부재로 살 기회 자체가 0.72%뿐임을 반영):
  - **필수:**
    - 평균 렐름 유지 (`fi-s14` 5.45 대비 하락 0.1 이내)
    - 가려진 아이템(zero-shot) 구매·사용 성능 격차 축소
    - 1~3 SP 주문, 업그레이드, 장비 구매 다양성 상승
  - **보조 관측:**
    - 전체 구매 상위 10개 비중(목표 < 70%, 최종 60%)과 서로 다른 구매 주문 수
    - `SP ≥ 4` 주문 구매율 (SP 저축 문제는 별도 과제로 분리)

## 9. 위험과 대응

| 위험 | 대응 |
|---|---|
| 태그 오탐 (예: "cannot be stunned"이 기절 태그로 잡힘) | 부정 표현 규칙 + 종류별 30개 표본 검수 |
| 고유 메커니즘 세부(어떤 주문을 시전하는지) 누락 | v2 후보: `eff_casts_spell`에 참조 주문 ID 연결, 필요 시 텍스트 벡터 재검토 |
| 게임 업데이트로 설명문 변경 | 어휘 해시 불일치 시 오류 → 명시 교체 |
| ID 가림으로 초반 성능 하락 | 누적 스텝 기준 1M 램프. 하락이 크면 p를 10%로 낮춤 |
| 속도 저하 | 관측은 캐시된 작은 정수/불리언 배열, 액팅 시 `desc_table` 인코딩 캐시. 기준은 sps 하락 3% 이내 |

## 10. 작업 분담

- **구현:** `desc_tags.py`, 관측·어드바이저·평가 연동, 모델 연결(`preview_scores`·캐시 포함), ID 드롭아웃, 설정, 테스트, 커버리지 보고서와 규칙 보강.
- **검증:** 규칙 표본 검수, 비트 등가성 및 `equivalence_check.py` 확인, 테스트 실행, 머지 전 백업.
- **작업 위치:** `D:\RiftNet-work\step15` 사본에서 작업합니다. 게임 폴더와 정션에는 쓰지 않습니다.
- **학습·평가:** 머지 후 사용자 승인 아래 진행합니다.
