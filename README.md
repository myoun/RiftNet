# RiftNet

RiftNet은 로컬 Steam 설치본의 Rift Wizard 3 엔진을 사용하는 Python 강화학습(Masked PPO) 및 인게임 어드바이저 프로젝트입니다. 1–21층 전체 런의 학습·평가, Gymnasium 환경 인터페이스, 게임 내 실시간 추천 및 자동 플레이(Rift Advisor)를 제공합니다.

## 시작하기

Windows와 Python 3.10(Steam 빌드 `24995190` 기준)을 대상으로 합니다.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[gui]'
.\.venv\Scripts\python.exe -m riftnet probe
```

GPU 학습을 실행하려면 CUDA 지원 PyTorch를 함께 설치합니다.

```powershell
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

`probe`는 로컬 Steam 설치 경로, 빌드 번호, 엔진 소스 지문을 확인합니다. 설치 경로를 직접 지정하려면 `RIFTNET_GAME_DIR` 환경 변수를 설정하거나 `--game-dir` 옵션을 사용합니다.

```powershell
.\.venv\Scripts\python.exe -m riftnet --game-dir '<설치 폴더>' probe
```

## Rift Advisor

체크포인트를 불러와 Rift Wizard 3 게임 화면 위에서 실시간 행동 추천과 자동 플레이를 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m riftnet advise --checkpoint artifacts/fi-s10/model.pt
.\.venv\Scripts\python.exe -m riftnet advise --checkpoint artifacts/fi-s10.pt --start-stats artifacts/eval-fi-s10-allstarts.json
.\.venv\Scripts\python.exe -m riftnet advise --checkpoint artifacts/ml-cont/model-final.pt --workspace .\advisor-save --top-k 3 --greedy --speed 1.0
```

타이틀에서 일반 게임을 시작하면 1층 지도 기준으로 구매 가능한 시작 주문 순위를 HUD에 표시합니다. `--start-stats`로 `baseline` 평가 보고서 JSON을 넘기면 주문별 실측 평균 도달 층도 함께 보여 줍니다.

첫 주문을 구매한 뒤에는 상위 합법 행동, 정책 확률, 가치 추정치를 표시하고 보드에 추천 대상과 이동 방향을 강조합니다. 체크포인트가 학습한 범위에 따라 상점(`--shop-anytime`), 신전(`--shrines`), 장비 제작 재료 선택(`--craft-choice`), 균열 선택·다시 굴리기도 함께 지원합니다.

자동 플레이는 기본적으로 정책 확률에서 샘플링하며, `--greedy`를 지정하면 항상 1위 행동을 선택합니다. `--speed`는 행동 간격(초, 기본 `0.3`)입니다.

| 키 | 기능 |
| --- | --- |
| `F6` | 가장 확률이 높은 추천 행동을 한 번 실행 |
| `F7` / `Esc` | `F7`로 자동 플레이 전환, `Esc`로 중지 |
| `F8` | 자동 플레이 간격 변경 (`0.1초` → `0.3초` → `1.0초`) |
| `F9` | HUD 및 보드·메뉴 추천 표시 켜기/끄기 |
| `F10` | 체크포인트 다시 읽기 (학습 중 갱신되는 파일도 임시 복사 후 로드) |

- 일반 런만 지원합니다(시험·변형 런에서는 경고 표시 후 비활성화).
- 기본 작업 폴더는 `play/`이며(`--workspace`로 변경 가능), 저장 파일·설정·로그는 작업 폴더에 분리 저장됩니다.
- 작업 폴더에 활성화된 로컬 모드를 기본으로 불러오며 `--no-mods`로 끌 수 있습니다.
- Steam 연동은 오프라인 스텁으로 동작합니다(도전과제·통계·창작마당 미지원).

## 학습 및 평가

### 학습 (`train`)

프리셋(`configs/<이름>.toml`)과 실행별 인자를 조합해 학습하고, 중단된 학습은 `--resume`으로 이어서 진행합니다.

```powershell
$env:PYTHONHASHSEED = '0'

# 프리셋 기반 학습
.\.venv\Scripts\python.exe -m riftnet train --preset full --init artifacts/fi-s11b/model-final.pt `
    --steps 3000000 --lr 2.5e-4 --out-dir artifacts/fi-s12

# 중단된 학습 이어가기
.\.venv\Scripts\python.exe -m riftnet train --resume artifacts/fi-s12
```

설정은 `명령줄 옵션 > --preset 파일 > --init 체크포인트(범위·관측·모델 구조) > 기본값` 순으로 적용됩니다. 모든 학습은 `OUT_DIR/config.json`에 확정 설정과 출처를 기록합니다. 기본 옵션은 `riftnet train --help`, 세부 튜닝 옵션은 `riftnet train --help-advanced`로 확인할 수 있습니다.

- `--full-run`, `--full-info`, `--monster-info`, `--portal-info`, `--auto-preview`로 1–21층 전장·유닛·포털 정보를 관측합니다.
- `--build-choice`, `--shop-anytime`, `--shrines`, `--craft-choice`, `--rift-choice`, `--rift-reroll`로 상점·신전·제작·균열 선택을 정책에 통합합니다.
- `--curriculum`, `--spell-bans`, `--exam-practice`, `--pickup-reward`, `--start-spell random --start-alpha`로 특정 층이나 주문에 치우치지 않게 학습합니다.
- 다중 프로세스 수집, 백그라운드 PPO 업데이트, CUDA Graph 추론으로 비동기 학습합니다.

### 평가 (`baseline`, `exam`)

```powershell
# 모델 성능 평가 (체크포인트의 층 제한·전체 런 설정을 자동으로 따름)
.\.venv\Scripts\python.exe -m riftnet baseline --policy ppo --checkpoint artifacts/fi-s11b/model-final.pt --count 200 --jobs 6

# 모든 시작 주문별 평가
.\.venv\Scripts\python.exe -m riftnet baseline --policy ppo --checkpoint artifacts/fi-s11b/model-final.pt --start-spell all --count 100 --jobs 6

# 아이템(주문·강화·장비)별 효과 시험: 상태 뱅크 생성 후 평가
.\.venv\Scripts\python.exe -m riftnet exam --checkpoint artifacts/fi-s10.pt --bank artifacts/exam-bank --build-bank --jobs 4
.\.venv\Scripts\python.exe -m riftnet exam --checkpoint artifacts/fi-s10.pt --bank artifacts/exam-bank --items spells --jobs 4 --out artifacts/exam-spells.json
```

## Gymnasium 환경

```python
import numpy as np
from riftnet.env import RiftEnv

env = RiftEnv(max_steps=120)
rng = np.random.default_rng(42)
try:
    observation, info = env.reset(seed=42)
    while True:
        action = rng.choice(np.flatnonzero(env.action_masks()))
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(info["outcome"])
            break
finally:
    env.close()
```

- `action_masks()`는 현재 상태에서 합법적인 행동만 `True`로 반환합니다.
- 기본 환경은 1층→2층 배치까지 진행하며, `RiftEnv(until_realm=None, ...)`로 1–21층 전체 런을 실행할 수 있습니다.
- 기본 보상은 새 층 진입·승리 `+1`, 사망 `-1`, 진행 중 `0`이며(`info["base_reward"]`), `shaping=True`로 잠재력 기반 중간 보상을 켤 수 있습니다.
- 엔진 난수 상태와 작업 폴더를 세션별로 격리합니다.

## 검증 및 리플레이

헤드리스 엔진과 실제 GUI 게임 루프 간의 상태 일치 여부 및 행동 마스크 무결성을 검증합니다.

```powershell
$env:PYTHONHASHSEED = '0'
$riftPython = '.\.venv\Scripts\python.exe'

# 단위·통합 테스트, 합법 행동 감사, 헤드리스-GUI 일괄 검증
& $riftPython -m unittest discover -s tests -v
& $riftPython -m riftnet audit --seed 1000 --steps 10000
& $riftPython -m riftnet validate --count 100 --out artifacts/validation-100.json

# 단일 시드 리플레이 기록·GUI 재생·상태 비교
& $riftPython -m riftnet record --seed 42 --out artifacts/headless-seed-42.json
& $riftPython -m riftnet gui-replay artifacts/headless-seed-42.json --isolate-ui-rng --out artifacts/gui-seed-42.json
& $riftPython -m riftnet compare artifacts/headless-seed-42.json artifacts/gui-seed-42.json
```

- `validate`는 기본적으로 시드 0–99에 대해 헤드리스 기록과 GUI 재생(`--isolate-ui-rng` 기본 적용)의 상태 일치를 확인합니다.
- GUI 자동 실행 시에는 `SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy` 환경 변수를 사용할 수 있습니다.

## 안내 및 라이선스

원본 엔진과 리소스는 로컬 설치본에서 읽기 전용으로 참조합니다. 테스트 실행의 작업 폴더와 저장 파일은 임시 디렉터리에 생성되며 Steam 통계 호출은 오프라인으로 처리됩니다. [MIT 라이선스](LICENSE)는 RiftNet 코드에 적용됩니다.
