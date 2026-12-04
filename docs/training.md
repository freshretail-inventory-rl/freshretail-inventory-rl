# 재고 RL 학습과 평가

이 문서는 **이 저장소에서 제공하는 전체 학습·평가 파이프라인(휴리스틱 · Fair Tuned GBDT · MILP Oracle · 6종 RL 알고리즘)**을 설명한다. 원격 초기 `v0` 스윕 기록과 최신 회귀 결과는 [실험 결과](experiments.md)에, 리플레이 준비·해시는 [데이터 안내](data.md)에 정리했다.

## PPO-GAE 실행

프로젝트 루트에서 `requirements-rl.txt`를 설치하고 49일 리플레이로 실행한다.

```sh
uv pip install --python .venv/bin/python -r requirements-rl.txt
.venv/bin/python -m scripts.train_inventory_ppo \
  data/processed/inventory_replay_49.parquet \
  --updates 30 --episodes-per-update 32 --validation-limit 512 \
  --seed 42 --validation-seed 43 --output runs/ppo-validation.pt
```

학습 진행은 stderr, 평가 보고서는 JSON으로 stdout에 출력한다. 체크포인트에 모델 가중치, 상품 대분류 인코딩, 모델 크기와 학습·평가 설정을 기록한다. 동일한 출력 경로에는 새 실행을 저장하지 않는다. `--validation-limit 0`은 전체 검증 시나리오를 평가한다. 여러 학습 시드나 알고리즘을 비교할 때는 같은 검증 시드와 시나리오 수를 사용하고 보고서의 검증 사례 해시를 확인한다.

CPU가 기본이며, GPU 하나를 쓰려면 `CUDA_VISIBLE_DEVICES=0`과 `--device cuda`를 지정한다.
환경 전이는 CPU에서 실행하고 정책 추론·GAE·PPO 업데이트는 지정한 장치에서 실행한다.
행동 샘플링과 미니배치 순열의 난수 생성기도 정책과 같은 장치를 사용한다.

```sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.train_inventory_ppo \
  data/processed/inventory_replay_49.parquet --device cuda \
  --updates 1000 --seed 42 --output runs/ppo-gpu-seed42.pt

.venv/bin/python -m scripts.sweep_inventory_ppo \
  --output runs/ppo-gpu-sweep \
  --gpus 0 1 2 3 4 5 6 7 --seeds 42 43 44 45 46 \
  --updates 100 200 300 400 500 600 700 800 900 1000
```

스위프는 업데이트 횟수와 시드 조합마다 처음부터 독립 학습하며, GPU당 동시에
실험 하나만 배정한다. 완료되면 같은 GPU에서 다음 실험을 시작한다. 각 실험의 로그·체크포인트·
보고서·실행 시간과 전체 `manifest.json`·`summary.json`·`trials.csv`를 저장한다.
검증은 같은 512개 사례(선택 시드 43)로 고정하고, 리플레이·검증 사례 해시와 CBS 기준값의
일치를 확인한다. 집계의 표준편차는 학습 시드 간 표본 표준편차이며 신뢰구간이 아니다.
최종 평가 기간은 이 스위프에 사용하지 않는다.

예산을 확장할 때 `--reuse-from <이전 스위프>`로 동일한 업데이트·시드 조합을 재사용할 수 있다.
이전 캠페인이 정상 완료됐고 학습 코드 해시·리플레이 내용 해시·검증 설정이 같은 경우에만
체크포인트·보고서·로그를 복사한다. 각 실험의 `timing.json`에 `reused`와 `reused_from`을 기록하고,
캠페인 시간에는 신규 실행 시간만 포함한다. 전체 비교 표에는 재사용 실험도 포함한다.

W&B 사후 지표 동기화는 학습과 별도 환경에서 `scripts.sync_ppo_wandb`로 실행한다.
완료된 실험의 숫자 지표와 하이퍼파라미터만 전송하고 `posthoc_import=true`로 표시한다.
원래 저장된 로그 간격을 유지하며, 기록하지 않은 중간 업데이트의 값을 만들어 넣지 않는다.
추적 프로세스의 시스템 통계는 비활성화해 실제 학습의 GPU 사용률로 오인되지 않게 한다.
원문 로그·소스 매니페스트·체크포인트는 로컬에 보관한다.

선택 의존성과 로그인은 사용자가 직접 준비한다. 아래 도구는 W&B에 기록하는 명령이므로 CPU 테스트나 로컬 평가에 필수는 아니다.

```bash
python -m pip install wandb
wandb login
```

완료된 캠페인 루트에 아래 `wandb-target.json`을 준비한다. API key를 이 파일이나 Git에 넣지 않는다.

```json
{
  "entity": "shtmdgur-sogang-university",
  "project": "freshretail-inventory-rl",
  "base_url": "https://api.wandb.ai"
}
```

```bash
python -m scripts.sync_ppo_wandb runs/ppo-gpu-sweep
```

`--watch`는 새로 완료된 실험을 계속 동기화한다. `scripts.upload_ppo_artifacts`는 지표 동기화와 달리 체크포인트·로그·보고서를 업로드하므로 필요한 파일과 대상 프로젝트를 확인한 경우에만 별도로 실행한다.

검증은 57~70일의 같은 시작 상태와 수요 경로에서 학습 전 MLP, 학습 후 MLP, capped base-stock을 비교한다. MLP 평가는 최대 확률 발주를 선택한다. 학습 중에는 확률 분포에서 발주를 샘플링한다. 보고 비용은 시뮬레이터의 원래 단위다.

## 공식 베이스라인과 KPI

공식 베이스라인은 `CappedBaseStock(multiplier=3.0, order_cap=40)`으로 고정한다.
최근 비품절 판매량으로 목표 3일치 재고를 계산하고, 기존 잔여 기간 제한과 마지막 이틀의
0 발주를 그대로 적용한다. 검증으로 CBS의 배수나 상한을 튜닝하지 않는다.
주 KPI는 같은 시나리오에서 `100 × (기본 CBS 평균 비용 − PPO 평균 비용) / 기본 CBS 평균 비용`이다.
결과에는 반드시 "기본 CBS 대비"라고 표기한다.

CBS 배수 탐색은 별도 탐색 진단으로 보관하며, 공식 비교표·모델 선택·발표용 기준선에는
포함하지 않는다. 기존 실험 결과나 탐색 기록을 삭제하거나 덮어쓰지는 않는다.

## 알고리즘을 바꾸는 위치

| 모듈 | 책임 |
|---|---|
| [rollout.py](../inventory_sim/rl/rollout.py) | 시나리오 ID별로 전체 에피소드를 수집한다. ID를 반복해 같은 수요 경로에서 여러 발주 궤적을 수집할 수 있다. |
| [policy.py](../inventory_sim/rl/policy.py) | 공개 관측을 텐서로 바꾸고, 41개 발주의 확률 분포와 상태 가치 추정치를 반환한다. |
| [advantages.py](../inventory_sim/rl/advantages.py) | 롤아웃을 받아 결정별 advantage와 critic 학습 타깃을 만든다. critic 없이 학습할 때는 타깃을 `None`으로 전달한다. |
| [ppo.py](../inventory_sim/rl/ppo.py) | 수집한 행동 로그 확률과 새 로그 확률을 사용해 PPO 업데이트를 수행한다. advantage 표준화 여부는 업데이트에서 지정한다. |

롤아웃 텐서의 첫 두 축은 에피소드와 발주 순서다. PPO-MC를 추가할 때는 타깃 계산을 바꾼다. Trajectory-GRPO를 붙일 때는 같은 시나리오 ID를 그룹마다 반복해 수집한 뒤, 각 그룹의 궤적 점수로 advantage를 계산한다. 같은 ID를 두 그룹에서 다시 뽑을 수 있으므로 그룹 경계는 수집 계획에서 보존한다. 별도 참조 정책에 대한 KL 항을 쓰는 변형은 업데이트 모듈에서 구현한다.

`DecisionEnv`는 12일째의 발주를 실행한 뒤 13~14일을 발주 없이 진행하고 세 날의 보상을 합쳐 반환한다. 할인율 1에서 원래 14일의 총보상이 보존된다. 일별 비용을 진단할 때는 원래 환경을 쓴다. GAE는 12개의 발주 시점을 기준으로 계산하고, 종료 뒤 가치는 0으로 둔다. 학습에 사용하는 보상은 모든 시나리오에서 동일하게 100으로 나눈다. [PPO 논문](https://arxiv.org/abs/1707.06347) · [CleanRL PPO 구현](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py)


## 플러그앤플레이 레지스트리와 `v0–v2` 전체 파이프라인

- **베이스라인 / Supervised ML / Oracle** (`inventory_sim/ml_baselines.py`, `inventory_sim/oracle.py`): `BASELINE_REGISTRY` (`@register_baseline`), `GBDTNewsvendorPolicy` (나이브 `tau=0.90`), `GBDTTunedNewsvendorPolicy` (학습 구간 튜닝), `GBDTShelfAwarePolicy.fit_tuned` (내부 전이식 미사용 블랙박스 튜닝), `evaluate_hindsight_oracle` (`scipy.optimize.milp` 기반 사후 하한)
- **RL 구성요소** (`inventory_sim/rl/registry.py`): `POLICY_REGISTRY` (`mlp`, `res_mlp`, `factored_mlp`, `joint_mlp`, `hurdle_mlp`, `q_net`, `hurdle_q_net`), `ESTIMATOR_REGISTRY` (`gae`, `mc`, `grpo`, `rloo`), `UPDATER_REGISTRY` (`ppo`, `reinforce`, `dqn`), `build_experiment(...)`
- **지원 알고리즘** (`--algo`): `rloo_ppo`, `grpo`, `ppo_mc`, `ppo_gae`, `dqn` (Double DQN), `a2c` (Huber Critic 미니배치), `rloo`, `reinforce`
- **최적화 아키텍처 (`--arch hurdle_mlp`)**: `(s, S)` 발주 여부 게이트 + 스케일 앵커 이산화 가우시안·잔차 정책(`HurdleGaussianActorCritic`), 오목 이차 Q-네트워크(`HurdleQNetwork`), `apply_cosine_schedule` 감쇠 지원
- **단계별 텔레메트리**: `PPO.update`, `VanillaPG.update`, `DoubleDQNTrainer.train`은 매 업데이트마다 `entropy`, `approx_kl`, `clip_fraction`, `grad_norm`, `actor_grad_norm`, `critic_grad_norm`, `critic_loss`, `explained_variance`, `rollout_promo_rate`, `epsilon`, `mean_q_value`를 반환한다.

```sh
# 1) 최적화 RL 조합 학습 (hurdle_mlp + RLOO-PPO + group_size 8)
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m scripts.train_inventory_ppo \
  data/processed/inventory_replay_49.parquet \
  --preset v2 --algo rloo_ppo --arch hurdle_mlp --hidden-size 128 --group-size 8 \
  --calibrate-promo-lifts --updates 250 --episodes-per-update 64 \
  --learning-rate 1.5e-3 --output runs/v2-rloo-hurdle.pt

# 2) 휴리스틱 + Fair Tuned GBDT + MILP Oracle 평가
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m scripts.eval_inventory_sim \
  data/processed/inventory_replay_49.parquet --stage validation --preset v2 --calibrate-promo-lifts --include-ml --limit 512

# 3) 멀티코어 전체 최적화 캠페인 (.job_cache 재시작 복원 + 요인 분해 S0..S4 + 텔레메트리 그래프)
PYTHONPATH=. .venv/bin/python scripts/run_local_campaign.py \
  --replay-49 data/processed/inventory_replay_49.parquet \
  --replay-70 data/processed/inventory_replay_70.parquet \
  --include-ablation --output-dir runs/optimized_rl_campaign_20261204
PYTHONPATH=. .venv/bin/python scripts/plot_campaign_diagnostics.py \
  --campaign-dir runs/optimized_rl_campaign_20261204 --docs-assets-dir docs/assets
```
