# 재고 RL 학습과 평가

이 문서는 이 저장소에서 제공하는 전체 학습·평가 파이프라인(휴리스틱 · GBDT 3종(Naive, Tuned, Shelf-Aware) · Hindsight Oracle(MILP) · 6종 RL 알고리즘)을 설명한다. 주 캠페인(2026-12-08) 결과는 [실험 결과](experiments.md)에, 리플레이 준비·해시는 [데이터 안내](data.md)에 정리했다.

49일 리플레이로 1차 학습과 검증 기간(설정 선택, 57~70일) 평가를 한다. 설정을 고정한 뒤 70일 리플레이로 처음부터 다시 학습하고 미래 기간(학습 매장)·새 매장(`eval`)·보류 매장(`val`)의 78~91일을 최종 평가한다. 공개 모델을 실행할 때는 70일 리플레이를 준비한다. [구간별 설정](environment.md) · [배포 모델 평가](../README.md#model-evaluation)

## 초기 `v0` 확인: PPO-GAE 실행

이 절의 명령은 스크립트 기본값(`v0` 프리셋, `mlp` 구조, PPO-GAE)으로 파이프라인을 처음 확인할 때 쓴 것이며, 결과표의 설정과 다르다. 결과표를 재현하는 명령은 아래 [전체 파이프라인](#플러그앤플레이-레지스트리와-v0v2-전체-파이프라인) 절의 캠페인 명령이다.

프로젝트 루트에서 `requirements-rl.txt`를 설치하고 49일 리플레이로 실행한다.

```sh
uv pip install --python .venv/bin/python -r requirements-rl.txt
.venv/bin/python -m scripts.train_inventory_ppo \
  data/processed/inventory_replay_49.parquet \
  --updates 30 --episodes-per-update 32 --validation-limit 512 \
  --seed 42 --validation-seed 43 --output runs/ppo-validation.pt
```

학습 진행은 stderr, 평가 보고서는 JSON으로 stdout에 출력한다. 체크포인트에 모델 가중치, 상품 대분류 인코딩, 모델 크기와 학습·평가 설정을 기록한다. 동일한 출력 경로에는 새 실행을 저장하지 않는다. `--validation-limit 0`은 전체 검증 시나리오를 평가한다. 여러 학습 시드나 알고리즘을 비교할 때는 같은 검증 시드와 시나리오 수를 사용하고 보고서의 검증 사례 해시를 확인한다.

검증은 57~70일의 같은 시작 상태와 수요 경로에서 학습 전 MLP, 학습 후 MLP, capped base-stock을 비교한다. MLP 평가는 최대 확률 발주를 선택한다. 학습 중에는 확률 분포에서 발주를 샘플링한다. 보고 비용은 시뮬레이터의 원래 단위다.

<details>
<summary>선택 사항 · 초기 PPO의 GPU 스위프와 W&amp;B 기록</summary>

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
평가 시나리오 512개(선택 시드 43)로 검증을 고정하고, 리플레이·검증 시나리오 해시와 CBS 기준값의
일치를 확인한다. 집계의 표준편차는 학습 시드 간 표본 표준편차이며 신뢰구간이 아니다.
미래 기간(학습 매장)·새 매장(`eval`)·보류 매장(`val`)은 이 스위프에서 제외한다.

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

</details>

## 비교 기준과 평가 지표

기본 CBS는 `CappedBaseStock(multiplier=3.0, order_cap=40)`이다. 최근 비품절 판매량으로 목표 3일치 재고를 계산하고, 에피소드 잔여 기간과 마지막 이틀의 발주 제약을 적용한다. 튜닝 휴리스틱 열을 만들 때는 학습 구간 시나리오에서 CBS·Perishable CBS의 배수를 각각 고정하고, 평가 구간별로 두 정책의 평균 비용 중 작은 값을 기록한다. [튜닝 결과](results/main-20261208/cbs_tuned.json)

주 지표는 평균 14일 총비용이다. 비용 차이는 RL 비용에서 비교 정책 비용을 뺀 값이고, 절감률은 `100 × (비교 정책 비용 − RL 비용) / 비교 정책 비용`으로 계산한다. 기본 CBS·튜닝 휴리스틱·GBDT Shelf-Aware를 기준으로 각 절감률을 보고한다. RL과 GBDT Shelf-Aware의 비용 차이에 대한 Welch 95% 구간은 평가 구간별 시나리오 512개를 고정한 채 정책당 학습 시드 5개의 변동만 반영한다. [결과표](../README.md#results)

## 알고리즘을 바꾸는 위치

| 모듈 | 책임 |
|---|---|
| [rollout.py](../inventory_sim/rl/rollout.py) | 시나리오 ID별로 전체 에피소드를 수집한다. ID를 반복해 같은 수요 경로에서 여러 발주 궤적을 수집할 수 있다. |
| [policy.py](../inventory_sim/rl/policy.py) | 공개 관측을 텐서로 바꾸고, action의 확률 분포(`v0`·`v1`은 발주량 0~40의 41개, `v2`는 판촉 여부까지 곱한 82개)와 상태 가치 추정치를 반환한다. |
| [advantages.py](../inventory_sim/rl/advantages.py) | 롤아웃을 받아 결정별 advantage와 critic 학습 타깃을 만든다. critic 없이 학습할 때는 타깃을 `None`으로 전달한다. |
| [ppo.py](../inventory_sim/rl/ppo.py) | 수집한 행동 로그 확률과 새 로그 확률을 사용해 PPO 업데이트를 수행한다. advantage 표준화 여부는 업데이트에서 지정한다. |

롤아웃 텐서의 첫 두 축은 에피소드와 발주 순서다. PPO-MC를 추가할 때는 타깃 계산을 바꾼다. Trajectory-GRPO를 붙일 때는 같은 시나리오 ID를 그룹마다 반복해 수집한 뒤, 각 그룹의 궤적 점수로 advantage를 계산한다. 같은 ID를 두 그룹에서 다시 뽑을 수 있으므로 그룹 경계는 수집 계획에서 보존한다. 별도 참조 정책에 대한 KL 항을 쓰는 변형은 업데이트 모듈에서 구현한다.

`DecisionEnv`는 허용 action이 하나뿐인 날(`v0`·`v1`의 13~14일처럼 발주량 0만 허용되고 다른 선택이 없는 날)을 정책 호출 없이 진행하고 그 보상을 직전 결정의 보상에 더한다. `v0`·`v1`에서는 12일째의 발주를 실행한 뒤 13~14일을 발주 없이 진행하고 세 날의 보상을 합쳐 반환하므로 결정 시점이 12개다. `v2`에서는 13~14일에도 `promo_flag`를 고르므로 결정 시점이 14개다. 할인율 1에서 원래 14일의 총보상이 보존된다. 일별 비용을 진단할 때는 원래 환경을 쓴다. GAE는 이 결정 시점을 기준으로 계산하고, 종료 뒤 가치는 0으로 둔다. 환경의 reward는 `−c_t`(원래 비용 단위)이고, 학습에 사용하는 보상은 모든 시나리오에서 동일하게 100으로 나눈다. [PPO 논문](https://arxiv.org/abs/1707.06347) · [CleanRL PPO 구현](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py)


## 플러그앤플레이 레지스트리와 `v0–v2` 전체 파이프라인

- **베이스라인 / Supervised ML / Oracle** (`inventory_sim/ml_baselines.py`, `inventory_sim/oracle.py`): `BASELINE_REGISTRY` (`@register_baseline`), `GBDTNewsvendorPolicy` (나이브 `tau=0.90`), `GBDTTunedNewsvendorPolicy` (학습 구간 튜닝), `GBDTShelfAwarePolicy.fit_tuned` (내부 전이식 미사용 블랙박스 튜닝. 캠페인에서는 학습 구간 시나리오 256개, 최소 발주량 후보 {1, 3, 5, 8, 12}), `evaluate_hindsight_oracle` (미래 수요를 아는 MILP 계획을 재생해 비용을 계산)
- **RL 구성요소** (`inventory_sim/rl/registry.py`): `POLICY_REGISTRY` (`mlp`, `res_mlp`, `factored_mlp`, `joint_mlp`, `hurdle_mlp`, `q_net`, `hurdle_q_net`), `ESTIMATOR_REGISTRY` (`gae`, `mc`, `grpo`, `rloo`), `UPDATER_REGISTRY` (`ppo`, `reinforce`, `dqn`), `build_experiment(...)`
- **지원 알고리즘** (`--algo`): `rloo_ppo`, `grpo`, `ppo_mc`, `ppo_gae`, `dqn` (Double DQN), `a2c` (Huber Critic 미니배치), `rloo`, `reinforce`
- **최적화 아키텍처 (`--arch hurdle_mlp`)**: `(s, S)` 발주 여부 게이트 + 스케일 앵커 이산화 가우시안·잔차 정책(`HurdleGaussianActorCritic`), 오목 이차 Q-네트워크(`HurdleQNetwork`), `apply_cosine_schedule` 감쇠 지원
- **단계별 텔레메트리**: `PPO.update`, `VanillaPG.update`, `DoubleDQNTrainer.train`은 매 업데이트마다 `entropy`, `approx_kl`, `clip_fraction`, `grad_norm`, `actor_grad_norm`, `critic_grad_norm`, `critic_loss`, `explained_variance`, `rollout_promo_rate`, `epsilon`, `mean_q_value`를 반환한다.

```sh
# 1) RL 조합 학습 (hurdle_mlp + RLOO-PPO, 캠페인에서 고른 learning rate 3e-3 · group size 4)
# 이 예제는 학습률·엔트로피 계수를 고정한다. 대표 결과는 수집 750회 동안 학습률을 코사인 곡선으로, 엔트로피 계수를 선형으로 줄였다.
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m scripts.train_inventory_ppo \
  data/processed/inventory_replay_49.parquet \
  --preset v2 --algo rloo_ppo --arch hurdle_mlp --hidden-size 128 --group-size 4 \
  --calibrate-promo-lifts --updates 250 --episodes-per-update 64 \
  --learning-rate 3e-3 --output runs/v2-rloo-hurdle.pt

# 2) 휴리스틱 + GBDT 3종(Naive, Tuned, Shelf-Aware) + Hindsight Oracle(MILP) 평가
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m scripts.eval_inventory_sim \
  data/processed/inventory_replay_49.parquet --stage validation --preset v2 --calibrate-promo-lifts --include-ml --limit 512 --seed 43

# 3) 멀티코어 전체 캠페인 (.job_cache 재시작 복원 + 요인 분해 + 텔레메트리 그래프)
#    요인 분해: v0에서 v2까지 환경 요소를 더한 7단계 (고정 발주비만 / 용량만 단계 포함)
#    --updates의 기본값은 수집 회차 1000회이므로 결과표를 재현하려면 750을 지정한다
#    --algo-settings: 알고리즘별 learning rate · group size · A2C epoch (아래 선택 절차로 고른 값)
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m scripts.run_local_campaign \
  --replay-49 data/processed/inventory_replay_49.parquet \
  --replay-70 data/processed/inventory_replay_70.parquet \
  --updates 750 --include-ablation \
  --algo-settings docs/results/main-20261208/algo_settings.json \
  --workers 64 --output-dir runs/v3/campaign_750
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m scripts.plot_campaign_diagnostics \
  --campaign-dir runs/v3/campaign_750 --docs-assets-dir docs/assets
```

## 6종 RL 알고리즘 비교

주 캠페인(`scripts/run_local_campaign.py`, `--arch hurdle_mlp`)에서 `build_experiment`가 조립하는 구성이다. 할인율은 모두 1이고, reward는 모두 100으로 나눠 쓴다. 수집 회차(collection)마다 현재 정책으로 에피소드 64개를 모은 뒤 정책을 갱신한다. 회차당 경사 갱신 횟수는 알고리즘별 설정에 따라 달라진다.

| 알고리즘 (`--algo`) | advantage·타깃 추정 | critic | 업데이트 규칙 | 수집 회차당 epoch | 코드 위치 |
|---|---|---|---|---:|---|
| GRPO (`grpo`) | 에피소드 총 reward에서 같은 그룹 나머지 에피소드의 평균을 뺀 값, 그룹 표준편차로 나눔 | 없음 | PPO clip | 4 | [`GroupRelativeAdvantage`](../inventory_sim/rl/advantages.py)(`step_level=False`) + [`PPO`](../inventory_sim/rl/ppo.py) |
| RLOO-PPO (`rloo_ppo`) | 결정 시점별 reward-to-go에서 같은 그룹 나머지 에피소드의 같은 시점 평균을 뺀 값, 그룹 표준편차로 나눔 | 없음 | PPO clip | 4 | [`GroupRelativeAdvantage`](../inventory_sim/rl/advantages.py)(`step_level=True`) + [`PPO`](../inventory_sim/rl/ppo.py) |
| PPO-GAE (`ppo_gae`) | GAE(λ = 0.95) | 있음 | PPO clip | 4 | [`GAE`](../inventory_sim/rl/advantages.py) + [`PPO`](../inventory_sim/rl/ppo.py) |
| PPO-MC (`ppo_mc`) | Monte Carlo reward-to-go − critic 가치 | 있음 | PPO clip | 4 | [`MonteCarloReturn`](../inventory_sim/rl/advantages.py) + [`PPO`](../inventory_sim/rl/ppo.py) |
| A2C (`a2c`) | GAE(λ = 0.95) | 있음 | clip 없는 policy gradient | 2 | [`GAE`](../inventory_sim/rl/advantages.py) + [`VanillaPG`](../inventory_sim/rl/ppo.py) |
| Double DQN (`dqn`) | online 네트워크가 고른 다음 action을 target 네트워크로 평가한 TD 타깃 | 없음(Q-network) | Double DQN, Huber TD loss | - (gradient step 8회) | [`DoubleDQNTrainer`](../inventory_sim/rl/dqn.py), `hurdle_q_net` |

주 캠페인의 GRPO와 RLOO-PPO는 같은 시나리오 ID와 수요 노이즈 시드를 공유하는 에피소드 4개를 한 그룹으로 수집한다(common random numbers, CRN). 두 알고리즘은 그룹 안의 비교로 critic을 대신한다. 나머지 알고리즘은 에피소드별로 시나리오와 수요 노이즈를 독립으로 추출한다. GRPO는 에피소드의 총 reward를 쓰므로 모든 결정 시점(`v0`·`v1` 12개, `v2` 14개)에 같은 advantage를 적용한다. RLOO-PPO는 결정 시점 이후의 reward-to-go를 그룹 내 다른 에피소드와 비교하므로 시점별 advantage가 달라진다. [PPO 묶음 수집 대조 실험](results/v1-controls-20261208/README.md)

## 주 캠페인 하이퍼파라미터

learning rate, group size, A2C epoch는 [`algo_settings.json`](results/main-20261208/algo_settings.json)의 알고리즘별 값이고(아래 선택 절차), 나머지는 `scripts/run_local_campaign.py`의 인자 기본값과 [`ppo.py`](../inventory_sim/rl/ppo.py)·[`dqn.py`](../inventory_sim/rl/dqn.py)·[`advantages.py`](../inventory_sim/rl/advantages.py)의 기본값이다. 결과표의 캠페인은 `--updates 750`으로 실행했다. 해당 알고리즘에서 쓰지 않는 값은 "-"로 표시한다.

| 항목 | GRPO | RLOO-PPO | PPO-GAE | PPO-MC | A2C | Double DQN |
|---|---|---|---|---|---|---|
| 네트워크 | `hurdle_mlp` | `hurdle_mlp` | `hurdle_mlp` | `hurdle_mlp` | `hurdle_mlp` | `hurdle_q_net` |
| hidden size | 128 | 128 | 128 | 128 | 128 | 128 |
| 학습량(수집 회차 × 에피소드) | 750 × 64 | 750 × 64 | 750 × 64 | 750 × 64 | 750 × 64 | 750 × 64 |
| group size | 4 | 4 | - | - | - | - |
| learning rate (Adam, eps 1e-5) | 3e-3 | 3e-3 | 6e-3 | 1.5e-3 | 5e-4 | 6e-3 |
| learning rate 스케줄 | cosine, 초기값의 8%까지 | 같음 | 같음 | 같음 | 같음 | cosine, 초기값의 10%까지 |
| entropy weight | 0.004 → 0.0006 선형 감소 | 같음 | 같음 | 같음 | 같음 | - |
| minibatch | 256 | 256 | 256 | 256 | 256 | 256 |
| PPO clip | 0.2 | 0.2 | 0.2 | 0.2 | - | - |
| 수집 회차당 epoch | 4 | 4 | 4 | 4 | 2 | - |
| GAE λ | - | - | 0.95 | - | 0.95 | - |
| value weight (Huber β = 5) | - | - | 0.5 | 0.5 | 0.5 | - |
| advantage 표준화 | 그룹 안 표준편차 + 배치 표준화 | 같음 | 배치 표준화 | 배치 표준화 | 배치 표준화 | - |
| 할인율 | 1 | 1 | 1 | 1 | 1 | 1 |
| reward scale | 100 | 100 | 100 | 100 | 100 | 100 |
| gradient clipping (최대 norm) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| replay buffer | - | - | - | - | - | transition 100,000개 |
| ε-greedy | - | - | - | - | - | 0.5 → 0.02, 처음 60% 수집 회차 동안 선형 감소 |
| target network | - | - | - | - | - | gradient step마다 soft update (τ = 0.02) |
| 수집 회차당 gradient step | - | - | - | - | - | 8 |
| TD loss | - | - | - | - | - | Huber (β = 5) |

## 알고리즘별 하이퍼파라미터 선택

주 캠페인은 알고리즘마다 learning rate, GRPO·RLOO-PPO의 group size, A2C의 수집 회차당 epoch 수를 따로 골랐다. 아래 표에는 참고용으로 이전 공통 설정(learning rate 1.5e-3, group size 8)의 비용도 싣는다.

- 최종 캠페인에서는 학습 매장의 `v2` 검증 기간(57~70일)을 쓴다. 학습 시드 42~44에서 수집 회차 750회씩 학습한 뒤 평균 14일 총비용이 가장 낮은 설정을 고른다. 앞선 12월 4일 실험에서는 학습 매장의 미래 기간과 새 매장(`eval`) 결과를 확인한 후 정책 구조와 학습 설정을 바꿨다. 보류 매장(`val`) 결과는 최종 설계와 튜닝에 쓰지 않았다. [12월 4일 캠페인 기록](results/campaigns/README.md)
- 후보는 learning rate {5e-4, 1.5e-3, 3e-3, 6e-3}, GRPO·RLOO-PPO의 group size {2, 4, 8, 16}, A2C의 수집 회차당 epoch {1, 2}다.
- 경계 확인: 최저값이 후보의 끝에 있으면 바깥 값을 하나 더 시험했다. PPO-GAE와 Double DQN의 learning rate 1.2e-2(677.10, 712.08), A2C의 learning rate 2.5e-4(epoch 1: 715.30, epoch 2: 698.77)는 모두 선택값보다 비용이 높아, 선택값은 탐색 범위 안에 있다.
- 고른 설정은 `v0`·`v1`에도 그대로 쓴다.

| 알고리즘 | 선택 설정 | `v2` 검증 비용(학습 시드 3개 평균) | 이전 공통 설정의 비용 |
|---|---|---:|---:|
| RLOO-PPO | learning rate 3e-3, group size 4 | 625.87 | 633.70 (1.5e-3, group size 8) |
| GRPO | learning rate 3e-3, group size 4 | 633.78 | 643.55 |
| PPO-GAE | learning rate 6e-3 | 651.10 | 652.29 |
| PPO-MC | learning rate 1.5e-3 | 656.99 | 같음 |
| Double DQN | learning rate 6e-3 | 687.21 | 695.19 |
| A2C | learning rate 5e-4, epoch 2 | 691.04 | 1109.91 (1.5e-3, epoch 2) |

전체 비교표는 [결과 요약](results/main-20261208/summary.md)의 "Hyperparameter sweep" 절에 있다. 아래 그림은 RLOO-PPO의 learning rate × group size 비교이며, 원으로 표시한 점이 캠페인 설정(3e-3, group size 4)이고 점선은 GBDT Shelf-Aware(669.88)다.

![Hyperparameter 비교: learning rate 5e-4와 group size 16에서 비용 증가](assets/hparam_sweep_v2_rloo_ppo.png)

```sh
# 본 탐색 (v2 검증 기간, 학습 시드 42~44, 수집 회차 750회)
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m scripts.sweep_rl_hparams \
  --replay-49 data/processed/inventory_replay_49.parquet \
  --algos grpo rloo_ppo ppo_gae ppo_mc dqn a2c \
  --learning-rates 5e-4 1.5e-3 3e-3 6e-3 --group-sizes 2 4 8 16 --a2c-epochs 1 2 \
  --seeds 42 43 44 --updates 750 --workers 80 --output runs/v3/hparam_sweep_v2.json
# 경계 확인
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m scripts.sweep_rl_hparams \
  --replay-49 data/processed/inventory_replay_49.parquet --algos ppo_gae dqn \
  --learning-rates 1.2e-2 --workers 6 --output runs/v3/hparam_sweep_edge_high.json
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m scripts.sweep_rl_hparams \
  --replay-49 data/processed/inventory_replay_49.parquet --algos a2c \
  --learning-rates 2.5e-4 --workers 6 --output runs/v3/hparam_sweep_edge_low.json
```

## 구현과 참고 문헌

`inventory_sim/rl`의 코드는 이 프로젝트를 위해 작성했고, `tests/`의 단위·회귀 테스트 61개(CUDA 전용 1개는 CPU에서 건너뜀, `OMP_NUM_THREADS=1 PYTHONPATH=. python -m unittest discover -s tests -v`)로 RL 구성요소와 환경의 동작을 확인한다. 앞 절에 링크한 CleanRL PPO 구현은 구조를 참고한 자료다.

- PPO: Schulman et al., 2017. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- GAE: Schulman et al., 2016. [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438).
- Double DQN: van Hasselt et al., 2016. [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461).
- RLOO: Kool et al., 2019. Buy 4 REINFORCE Samples, Get a Baseline for Free!; Ahmadian et al., 2024. [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740).
- GRPO: Shao et al., 2024. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300).
