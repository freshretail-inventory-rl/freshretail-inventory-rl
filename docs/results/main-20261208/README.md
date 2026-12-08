# 최종 캠페인: 판촉 lift 수정과 알고리즘별 hyperparameter (2026-12-08)

판촉 수요 배수의 하한 오류를 고치고 RL 알고리즘마다 learning rate를 따로 고른 뒤, 전체 캠페인(`v0`·`v1`·`v2`, RL 6종, 요인 분해)을 처음부터 다시 실행했다. 대표 결과표와 배포 모델은 이 실행에서 나왔다. 이전 결과 폴더(`reproduction-20261206`, `budget-1500-20261207`, `hparam-sweep-20261206`, `cbs-tuning-20261206`, `ordering-behavior-20261207`, `campaigns`)는 수정 전 기록이다.

## 바뀐 점

| 항목 | 이전 | 이번 |
|---|---|---|
| 판촉 수요 배수 (`v2`) | 실현 배수를 [0.90, 2.50]으로 자른다. 배수가 1 미만인 날에는 판촉이 없앤 기본 수요가 품절 없이 품절 비용으로 계산되었다. | 하한을 1.0으로 올렸다(`inventory_sim/config.py`의 `promo_lift_clip = (1.0, 2.50)`). 판촉은 기본 수요보다 수요를 낮추지 않는다. 회귀 테스트 `test_promo_never_creates_lost_sales_without_stockout`. `v0`·`v1`은 바뀌지 않는다. |
| RL hyperparameter | 6종 모두 learning rate 1.5e-3, group size 8 | 알고리즘마다 `v2` 검증 기간으로 선택([알고리즘별 hyperparameter](#알고리즘별-hyperparameter)). 같은 설정을 `v0`·`v1`에도 쓴다. |
| GBDT Shelf-Aware 튜닝 | 학습 구간 시나리오 48개, 최소 발주량 {1, 3, 5} | 학습 구간 시나리오 256개, 최소 발주량 {1, 3, 5, 8, 12}. 여전히 학습 구간 시나리오로만 고른다. |
| 요인 분해 | 고정 발주비와 용량을 한 단계로 추가, 중간 단계 seed 3개 | 고정 발주비만, 용량만, 둘 다 추가한 단계를 따로 실행. 모든 단계 seed 5개, RL 6종 |
| 평가 구간 | 검증 기간, 미래 기간, 새 매장 | + val 매장(`val` 분할 136개 매장, 78~91일, 1~70일로 재학습). 학습과 선택에 한 번도 쓰지 않은 매장이다. 튜닝 휴리스틱은 val 매장 값이 없다. |
| 추가 확인 | - | `v2` 검증 기간에서 판촉 가정 민감도, anchor가 없는 `factored_mlp`와의 비교, 학습 CRN 제거(각 seed 5개) |

`v2`의 과거 판촉 감쇠 0.35(`historical_promo_attenuation`)는 그대로다. 과거 기록에 이미 판촉(행사 또는 할인)이 있던 날에 판촉을 켜면, 추가 수요(판촉 수요 − 기본 수요)에 0.35를 곱한다.

Hindsight Oracle 값은 MILP 계획을 시뮬레이터로 재생한 비용이다. 평가 구간별 평균(재생 비용 − MILP 목적값)은 최대 0.24(`v1` val 매장 0.236, 단일 시나리오 최대 38)이고, `v0`와 요인 분해 중간 단계에서는 0이다.

## 실행 조건

| 항목 | 값 |
|---|---|
| 데이터 | [데이터 준비](../../data.md)와 같은 원본·매장 분할·49일·70일 리플레이 |
| 실행 환경 | AMD EPYC 74F3 2소켓(48코어, 96스레드), CPU 전용 |
| 패키지 | Python 3.12.3, PyTorch 2.15.0 (CPU) |
| 캠페인 설정 | `hurdle_mlp`/`hurdle_q_net`, hidden 128, 750 collections × 64 episodes, minibatch 256, 알고리즘별 learning rate·group size([`algo_settings.json`](algo_settings.json)), 학습 seed 42~46, 평가 512개 시나리오(선택 seed 43), 요인 분해 포함 |
| 작업 수 · 소요 시간 | 본 캠페인 370개 · 2,070.5초(64 workers). 1500 collections 캠페인 222개 · 3,644.6초(44 workers). 추가 seed 47~56(`v2` RLOO-PPO와 seed별 GBDT 기준선) 44개 |
| 테스트 | 단위·회귀 테스트 59개(CUDA 전용 1개는 CPU에서 건너뜀) |

학습 CRN: GRPO와 RLOO-PPO는 group 안의 episode를 같은 시나리오 ID와 같은 수요 노이즈 seed로 뽑는다(common random numbers). 나머지 알고리즘은 episode를 독립으로 뽑는다. 평가는 모든 정책이 같은 512개 시나리오와 같은 수요 노이즈를 쓴다.

## 알고리즘별 hyperparameter

`v2` 검증 기간(학습 매장, 57~70일)에서 학습 seed 42~44, 750 collections로 격자를 비교하고 평균 비용이 가장 낮은 값을 골랐다. 격자는 learning rate {5e-4, 1.5e-3, 3e-3, 6e-3}, GRPO·RLOO-PPO의 group size {2, 4, 8, 16}, A2C의 epoch {1, 2}이다. 최적값이 격자 끝에 있으면 바깥 값을 하나 더 시험했다. PPO-GAE·Double DQN의 learning rate 1.2e-2(677.10, 712.08), A2C의 learning rate 2.5e-4(epoch 1: 715.30, epoch 2: 698.77)는 모두 선택값보다 비용이 높아, 선택값은 탐색 범위 안에 있다.

| 알고리즘 | 선택 설정 | 검증 비용 (seed 3개) | 이전 공통 설정의 검증 비용 |
|---|---|---:|---:|
| RLOO-PPO | learning rate 3e-3, group size 4 | 625.87 | 633.70 (1.5e-3, group size 8) |
| GRPO | learning rate 3e-3, group size 4 | 633.78 | 643.55 |
| PPO-GAE | learning rate 6e-3 | 651.10 | 652.29 |
| PPO-MC | learning rate 1.5e-3 | 656.99 | 656.99 (같음) |
| Double DQN | learning rate 6e-3 | 687.21 | 695.19 |
| A2C | learning rate 5e-4, epoch 2 | 691.04 | 1109.91 (1.5e-3, epoch 2) |

그 밖의 값(hidden 128, minibatch 256, clip 0.2, PPO epoch 4, entropy 계수 0.004 → 0.0006, cosine decay로 초기 learning rate의 8%까지, GAE λ 0.95, value 가중치 0.5, γ = 1, 보상 배율 1/100, gradient norm 상한 1.0, Double DQN 전용 설정)은 바꾸지 않았다([학습과 평가](../../training.md)).

RLOO-PPO 격자(검증 비용, seed 3개 평균):

| learning rate | group size 2 | group size 4 | group size 8 | group size 16 |
|---|---:|---:|---:|---:|
| 5e-4 | 678.64 | 663.47 | 654.28 | 670.45 |
| 1.5e-3 | 640.89 | 628.61 | 633.70 | 650.24 |
| 3e-3 | 636.01 | 625.87 (선택) | 631.62 | 662.80 |
| 6e-3 | 633.28 | 627.91 | 630.95 | 650.08 |

A2C의 이전 붕괴는 learning rate 1.5e-3과 epoch 2의 조합에서 나타났다(1109.91 (SD 339.18); 같은 learning rate의 epoch 1은 727.12). learning rate 5e-4에서는 epoch 1이 704.07, epoch 2가 691.04로 둘 다 안정적이다.

## 실행 명령

저장소 루트에서 `PYTHONPATH=. OMP_NUM_THREADS=1`로 실행한다. 명령의 `R49`, `R70`은 `data/processed/inventory_replay_49.parquet`, `data/processed/inventory_replay_70.parquet`이고, `S`는 `docs/results/main-20261208/algo_settings.json`이다.

```bash
# 1) hyperparameter 격자 (v2 검증 기간만)
python -m scripts.sweep_rl_hparams --replay-49 R49 --preset v2 \
  --algos grpo rloo_ppo ppo_gae ppo_mc dqn a2c \
  --learning-rates 5e-4 1.5e-3 3e-3 6e-3 --group-sizes 2 4 8 16 --a2c-epochs 1 2 \
  --seeds 42 43 44 --updates 750 --workers 80 --output runs/v3/hparam_sweep_v2.json
python -m scripts.sweep_rl_hparams --replay-49 R49 --algos ppo_gae dqn --learning-rates 1.2e-2 \
  --updates 750 --workers 6 --output runs/v3/hparam_sweep_edge_high.json
python -m scripts.sweep_rl_hparams --replay-49 R49 --algos a2c --learning-rates 2.5e-4 --a2c-epochs 1 2 \
  --updates 750 --workers 6 --output runs/v3/hparam_sweep_edge_low.json

# 2) 본 캠페인 (+ 요인 분해)
python -m scripts.run_local_campaign --replay-49 R49 --replay-70 R70 \
  --updates 750 --include-ablation --algo-settings S --workers 64 --output-dir runs/v3/campaign_750
python scripts/seed_confidence_intervals.py runs/v3/campaign_750 \
  --models rl_rloo_ppo rl_grpo rl_ppo_gae rl_ppo_mc rl_dqn rl_a2c \
  --output runs/v3/campaign_750/seed_ci_vs_gbdt_sa.json

# 3) 추가 확인: 판촉 가정, 정책 구조, CRN
python -m scripts.run_supplementary --replay-49 R49 --algo-settings S --workers 24 \
  --output-dir runs/v3/supplementary

# 4) 추가 seed 47~56 (v2 RLOO-PPO)
python -m scripts.run_local_campaign --replay-49 R49 --replay-70 R70 --presets v2 --algos rloo_ppo \
  --seeds 47 48 49 50 51 52 53 54 55 56 --updates 750 --algo-settings S --workers 12 \
  --output-dir runs/v3/extra_seeds_v2

# 5) 학습량 1500 collections
python -m scripts.run_local_campaign --replay-49 R49 --replay-70 R70 \
  --updates 1500 --checkpoints 50 100 200 350 500 750 1000 1500 --algo-settings S \
  --workers 44 --output-dir runs/v3/budget_1500

# 6) 튜닝 휴리스틱(학습 구간 튜닝 CBS)
python -m scripts.tune_cbs --replay-49 R49 --replay-70 R70 --campaign-dir runs/v3/campaign_750 \
  --output runs/v3/cbs_tuning/cbs_tuned.json
python -m scripts.tune_cbs --replay-49 R49 --replay-70 R70 --campaign-dir runs/v3/campaign_750 \
  --tune-seed 8 --output runs/v3/cbs_tuning/cbs_tuned_tuneseed8.json

# 7) 발주 방식 분석, 표, 그림
python docs/results/ordering-behavior-20261207/analyze_ordering.py \
  --models runs/v3/campaign_750/models --replay-dir data/processed > docs/results/main-20261208/ordering_analysis.md
python docs/results/main-20261208/summarize.py > docs/results/main-20261208/summary.md
python -m scripts.plot_campaign_diagnostics --campaign-dir runs/v3/campaign_750 --docs-assets-dir docs/assets
python scripts/plot_hparam_sweep.py runs/v3/hparam_sweep_v2.json --algo rloo_ppo --selected 3e-3 4 \
  --reference-cost 669.88 --output docs/assets/hparam_sweep_v2_rloo_ppo.png
python docs/report/plot_learning_curves.py
python docs/report/plot_seed_ci.py
```

이 폴더의 CSV·JSON은 실행 명령의 출력에서 복사했다. `all_trials.csv`는 `runs/v3/campaign_750`, `budget_1500_trials.csv`는 `runs/v3/budget_1500`, `extra_seeds_v2_trials.csv`는 `runs/v3/extra_seeds_v2`, `supplementary_trials.csv`는 `runs/v3/supplementary`의 `all_trials.csv`이고, `telemetry_curves.json`과 `daily_profiles_v2.json`은 `runs/v3/campaign_750`에서 복사했으며, `hparam_sweep_summary.json`은 세 격자 출력의 `summary`를 합친 것이다. 이 문서의 결과표는 모두 `summarize.py`의 출력([`summary.md`](summary.md))과 `analyze_ordering.py`의 출력([`ordering_analysis.md`](ordering_analysis.md))에서 가져왔다.

## 결과

### 주요 결과표

512개 시나리오의 평균 비용이고, 괄호는 학습 seed 5개(42~46)의 표준편차다. 최고 RL은 프리셋마다 검증 기간 평균이 가장 낮은 알고리즘이다(`v0` GRPO, `v1`·`v2` RLOO-PPO). 절감률은 (비교 정책 비용 − 최고 RL 비용) / 비교 정책 비용이다.

| 프리셋 · 평가 구간 | Hindsight Oracle | 최고 RL (SD) | GBDT Shelf-Aware (SD) | 튜닝 휴리스틱 | 기본 CBS | GBDT Shelf-Aware 대비 절감 | 튜닝 휴리스틱 대비 절감 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v0` 검증 기간 | 174.55 | 368.29 (3.37) | 366.77 (4.30) | 420.64 | 616.44 | −0.4% | 12.4% |
| `v0` 미래 기간 | 226.08 | 431.76 (3.15) | 437.98 (7.89) | 474.18 | 750.01 | 1.4% | 8.9% |
| `v0` 새 매장 | 218.97 | 428.64 (5.31) | 428.85 (6.80) | 475.93 | 731.49 | 0.0% | 9.9% |
| `v0` val 매장 | 210.95 | 414.51 (3.74) | 418.01 (6.69) | - | 705.28 | 0.8% | - |
| `v1` 검증 기간 | 333.57 | 663.44 (11.12) | 694.78 (6.62) | 753.89 | 861.69 | 4.5% | 12.0% |
| `v1` 미래 기간 | 374.56 | 735.30 (5.93) | 757.53 (9.52) | 849.81 | 1006.48 | 2.9% | 13.5% |
| `v1` 새 매장 | 377.95 | 740.57 (3.55) | 766.77 (9.17) | 851.60 | 991.12 | 3.4% | 13.0% |
| `v1` val 매장 | 357.60 | 709.01 (2.41) | 733.20 (3.96) | - | 936.61 | 3.3% | - |
| `v2` 검증 기간 | 326.45 | 627.24 (6.45) | 669.88 (4.89) | 718.50 | 861.69 | 6.4% | 12.7% |
| `v2` 미래 기간 | 369.41 | 699.04 (3.72) | 732.77 (6.12) | 802.98 | 1006.48 | 4.6% | 12.9% |
| `v2` 새 매장 | 371.05 | 701.03 (4.40) | 744.74 (6.60) | 811.63 | 991.12 | 5.9% | 13.6% |
| `v2` val 매장 | 350.73 | 671.97 (5.46) | 712.12 (3.73) | - | 936.61 | 5.6% | - |

튜닝 휴리스틱은 CBS·Perishable CBS의 배수를 학습 구간 사례로만 골랐을 때 둘 중 비용이 낮은 정책이다([`cbs_tuned.json`](cbs_tuned.json), 튜닝 seed 8의 재확인은 [`cbs_tuned_tuneseed8.json`](cbs_tuned_tuneseed8.json)).

### RL − GBDT Shelf-Aware (Welch 95% 구간)

각 학습 seed의 512개 시나리오 평균을 표본 하나로 보고(정책당 n = 5), 차이의 구간을 Welch t-구간으로 계산했다. 음수는 RL의 비용이 낮다는 뜻이다. 비교마다 따로 계산한 구간이며 다중 비교 보정은 하지 않았다. 모든 프리셋·알고리즘의 값은 [`seed_ci_vs_gbdt_sa.json`](seed_ci_vs_gbdt_sa.json)과 [`summary.md`](summary.md)에 있다.

| 프리셋 · 평가 구간 | RLOO-PPO − GBDT Shelf-Aware | GRPO − GBDT Shelf-Aware |
|---|---|---|
| `v0` 검증 기간 | +4.6 [−1.7, +10.8] | +1.5 [−4.2, +7.2] |
| `v0` 미래 기간 | −2.1 [−13.2, +9.0] | −6.2 [−15.8, +3.4] |
| `v0` 새 매장 | +4.3 [−4.8, +13.4] | −0.2 [−9.2, +8.8] |
| `v0` val 매장 | −1.1 [−9.5, +7.3] | −3.5 [−11.8, +4.8] |
| `v1` 검증 기간 | −31.3 [−45.2, −17.5] | −21.2 [−30.0, −12.3] |
| `v1` 미래 기간 | −22.2 [−34.2, −10.3] | −11.4 [−23.4, +0.6] |
| `v1` 새 매장 | −26.2 [−37.4, −15.0] | −18.1 [−30.9, −5.4] |
| `v1` val 매장 | −24.2 [−29.2, −19.2] | −17.6 [−23.6, −11.6] |
| `v2` 검증 기간 | −42.6 [−51.1, −34.2] | −38.6 [−45.3, −31.8] |
| `v2` 미래 기간 | −33.7 [−41.4, −26.1] | −23.7 [−34.2, −13.3] |
| `v2` 새 매장 | −43.7 [−52.1, −35.3] | −36.1 [−45.4, −26.9] |
| `v2` val 매장 | −40.1 [−47.1, −33.2] | −36.4 [−43.4, −29.3] |

- `v1`·`v2`에서 RLOO-PPO − GBDT Shelf-Aware의 8개 구간은 모두 상한이 0 미만이다.
- GRPO는 `v1` 미래 기간만 구간이 0을 포함한다.
- `v0`에서는 RLOO-PPO와 GRPO의 8개 구간이 모두 0을 포함한다.

### 알고리즘 비교

검증 기간 평균 비용(SD)이다.

| 정책 | `v0` | `v1` | `v2` |
|---|---:|---:|---:|
| RLOO-PPO | 371.32 (4.22) | 663.44 (11.12) | 627.24 (6.45) |
| GRPO | 368.29 (3.37) | 673.63 (5.34) | 631.32 (4.34) |
| PPO-GAE | 377.49 (1.19) | 687.47 (6.31) | 654.35 (8.95) |
| PPO-MC | 382.98 (5.03) | 692.68 (10.83) | 654.46 (6.95) |
| Double DQN | 398.77 (9.42) | 705.72 (9.87) | 694.22 (11.52) |
| A2C | 388.27 (4.94) | 717.29 (7.19) | 684.76 (11.32) |
| GBDT Shelf-Aware | 366.77 (4.30) | 694.78 (6.62) | 669.88 (4.89) |

`v2` RL 알고리즘별 RL − GBDT Shelf-Aware:

| 알고리즘 | 검증 기간 | 미래 기간 | 새 매장 | val 매장 |
|---|---|---|---|---|
| RLOO-PPO | −42.6 [−51.1, −34.2] | −33.7 [−41.4, −26.1] | −43.7 [−52.1, −35.3] | −40.1 [−47.1, −33.2] |
| GRPO | −38.6 [−45.3, −31.8] | −23.7 [−34.2, −13.3] | −36.1 [−45.4, −26.9] | −36.4 [−43.4, −29.3] |
| PPO-GAE | −15.5 [−26.6, −4.5] | +16.8 [−11.1, +44.7] | +3.1 [−19.4, +25.7] | +0.7 [−19.4, +20.7] |
| PPO-MC | −15.4 [−24.4, −6.5] | −4.5 [−16.4, +7.4] | −15.1 [−27.9, −2.3] | −13.7 [−24.0, −3.4] |
| Double DQN | +24.3 [+10.3, +38.4] | +43.1 [+16.6, +69.7] | +40.0 [+16.5, +63.6] | +31.2 [+9.8, +52.6] |
| A2C | +14.9 [+1.0, +28.7] | +59.8 [+18.9, +100.7] | +55.2 [+15.4, +95.0] | +45.4 [+6.5, +84.4] |

### 요인 분해

검증 기간에서 환경 요소를 하나씩 더했다. 모든 단계는 RL 6종 × seed 5개이고, 최고 RL은 단계마다 평균으로 고른다. "고정 발주비만"과 "용량만"은 둘 다 "+ 수요 노이즈" 단계에서 출발한 형제 단계다.

| 단계 | 최고 RL | 최고 RL 비용 | GBDT Shelf-Aware | 최고 RL − GBDT Shelf-Aware |
|---|---|---:|---:|---|
| `v0` | GRPO | 368.29 | 366.77 | +1.5 [−4.2, +7.2] |
| + 수요 노이즈 | RLOO-PPO | 379.45 | 383.26 | −3.8 [−8.4, +0.7] |
| + 고정 발주비만 | GRPO | 490.95 | 490.26 | +0.7 [−8.4, +9.8] |
| + 용량만 | GRPO | 421.40 | 444.18 | −22.8 [−26.2, −19.4] |
| + 고정 발주비·용량 | RLOO-PPO | 534.38 | 560.37 | −26.0 [−30.2, −21.8] |
| + 유통기한·LIFO (`v1`) | RLOO-PPO | 663.44 | 694.78 | −31.3 [−45.2, −17.5] |
| + `promo_flag` (`v2`) | RLOO-PPO | 627.24 | 669.88 | −42.6 [−51.1, −34.2] |

RL의 우위는 용량 제약을 넣은 단계에서 나타난다. 고정 발주비만 더한 단계에서는 차이가 없다. GBDT Shelf-Aware도 튜닝한 최소 발주량으로 발주를 묶기 때문이다.

### Oracle과의 차이와 비용 항목 (`v2`)

에피소드당 비용 항목(seed 평균)이다.

| 구간 · 정책 | 합계 | 품절 | 보유 | 폐기 | 고정 발주 | 용량 초과 | 판촉 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 검증 기간 · Hindsight Oracle | 326.45 | 199.51 | 32.47 | 4.31 | 87.42 | 0.00 | 2.73 |
| 검증 기간 · RLOO-PPO | 627.24 | 384.77 | 69.15 | 44.94 | 94.31 | 9.66 | 24.40 |
| 검증 기간 · GBDT Shelf-Aware | 669.88 | 385.96 | 68.25 | 59.42 | 103.22 | 26.17 | 26.86 |
| 미래 기간 · Hindsight Oracle | 369.41 | 241.19 | 31.73 | 2.37 | 91.85 | 0.00 | 2.28 |
| 미래 기간 · RLOO-PPO | 699.04 | 465.19 | 63.81 | 36.94 | 100.35 | 10.57 | 22.17 |
| 미래 기간 · GBDT Shelf-Aware | 732.77 | 462.35 | 63.26 | 45.89 | 110.48 | 27.35 | 23.43 |

RLOO-PPO − Hindsight Oracle은 검증 기간 300.8(627.24 vs 326.45), 미래 기간 329.6(699.04 vs 369.41)이다. 검증 기간 차이 중 185.3(61.6%)이 품절 비용(384.77 vs 199.51)이다. Oracle은 14일 수요를 미리 알기 때문에, 남은 차이의 대부분은 수요 불확실성에서 생기는 품절이다.

### 발주 방식 (`v2` RLOO-PPO vs GBDT Shelf-Aware)

[`ordering_analysis.md`](ordering_analysis.md)의 요약이다. 차이는 `RLOO-PPO − GBDT Shelf-Aware`, 검증 기간 기준이다.

| 항목 | RLOO-PPO | GBDT Shelf-Aware | 차이 |
|---|---:|---:|---|
| 총비용 | 627.2 | 669.9 | −42.6 [−51.1, −34.2] |
| 용량 초과 비용 | 9.7 | 26.2 | −16.5 [−26.1, −6.9] |
| 폐기 비용 | 44.9 | 59.4 | −14.5 [−24.1, −4.8] |
| 고정 발주 비용 | 94.3 | 103.2 | −8.9 [−11.7, −6.2] |
| 품절 비용 | 384.8 | 386.0 | −1.2 [−17.2, +14.9] |
| 에피소드당 발주 횟수 | 7.9 | 8.6 | −0.7 [−1.0, −0.5] |

- 수요가 낮은 시나리오에서 RLOO-PPO는 더 드물게, 한 번에 더 많이 발주한다(일평균 기본 수요 ≤6: 발주 5.55 vs 6.71회, 1회 11.0 vs 8.2단위).
- 일평균 기본 수요가 30을 넘는 시나리오(검증 기간 37개, 미래 기간 41개)에서는 RLOO-PPO가 1회 발주량이 작고(검증 기간 33.1 vs 35.7) 품절이 많다(306.1 vs 284.3단위). 비용 차이는 검증 기간 +53.7 [−47.9, +155.4], 미래 기간 +106.5 [+40.1, +172.9]다.
- 미래 기간 전체 차이 −33.7 중 이 시나리오의 기여는 +8.5 [+3.2, +13.8]이고, 나머지 시나리오의 기여는 −42.3 [−53.0, −31.5]다. 미래 기간에서도 고정 발주 비용(100.4 vs 110.5)과 용량 초과 비용(10.6 vs 27.3)이 낮다.

### 학습량 1500 collections

검증 기간 평균(SD)이다. 차이는 `1500 − 750`이고 대괄호는 Welch 95% 구간이다.

| `v2` 알고리즘 | 750 | 1500 | 1500 − 750 |
|---|---:|---:|---|
| RLOO-PPO | 627.24 (6.45) | 617.60 (2.59) | −9.6 [−17.5, −1.8] |
| GRPO | 631.32 (4.34) | 622.56 (5.63) | −8.8 [−16.2, −1.3] |
| PPO-GAE | 654.35 (8.95) | 649.15 (10.37) | −5.2 [−19.4, +9.0] |
| PPO-MC | 654.46 (6.95) | 644.87 (5.90) | −9.6 [−19.0, −0.1] |
| Double DQN | 694.22 (11.52) | 690.32 (10.28) | −3.9 [−19.9, +12.1] |
| A2C | 684.76 (11.32) | 693.16 (40.21) | +8.4 [−40.8, +57.6] |

- PPO 계열 4종(GRPO · RLOO-PPO · PPO-GAE · PPO-MC) × 프리셋 3개의 12개 비교에서 1500 collections의 검증 비용이 모두 750 collections보다 낮고, 평균 변화는 −1.7%다. A2C의 `v2` 검증 비용은 750 vs 1500 collections 684.76 vs 693.16(차이 +8.4 [−40.8, +57.6])으로 낮아지지 않는다.
- 프리셋별 최고 RL과 RL 6종 중 상위 2개(RLOO-PPO, GRPO)는 바뀌지 않는다.
- 1500 collections에서 RLOO-PPO − GBDT Shelf-Aware 차이는 커진다(`v2` 미래 기간 RLOO-PPO vs GBDT Shelf-Aware 695.25 vs 732.77, 차이 −37.5 [−51.7, −23.3]; 750 collections에서는 699.04 vs 732.77, −33.7 [−41.4, −26.1]).

### 학습 seed 5개 vs 15개 (`v2` RLOO-PPO − GBDT Shelf-Aware)

seed 47~56은 처음 5개 seed의 결과를 본 뒤에 추가했다. 주요 결과표는 계획대로 seed 42~46을 유지한다.

| 평가 구간 | seed 5개 (42~46) | seed 15개 (42~56) |
|---|---|---|
| 검증 기간 | −42.6 [−51.1, −34.2] | −41.6 [−44.9, −38.3] |
| 미래 기간 | −33.7 [−41.4, −26.1] | −38.9 [−44.3, −33.5] |
| 새 매장 | −43.7 [−52.1, −35.3] | −42.1 [−46.5, −37.6] |
| val 매장 | −40.1 [−47.1, −33.2] | −43.0 [−46.8, −39.2] |

### 판촉 가정 민감도 (`v2` 검증 기간)

판촉 효과 배율 s는 lift' = 1 + s(lift − 1)로 바꾼다. 과거 판촉 감쇠의 기본값은 0.35다.

| 설정 | Hindsight Oracle | GBDT Shelf-Aware | RLOO-PPO | RLOO-PPO − GBDT Shelf-Aware |
|---|---:|---:|---:|---|
| 캠페인 기본값 | 326.45 | 669.88 (4.89) | 627.24 (6.45) | −42.6 [−51.1, −34.2] |
| 판촉 효과 ×0.5 | 326.78 | 667.82 (5.15) | 629.21 (4.41) | −38.6 [−45.6, −31.6] |
| 판촉 효과 ×1.5 | 326.09 | 671.68 (4.59) | 625.37 (4.45) | −46.3 [−52.9, −39.7] |
| 과거 판촉 감쇠 0 | 326.56 | 669.35 (5.53) | 632.13 (1.55) | −37.2 [−44.0, −30.5] |
| 과거 판촉 감쇠 1 | 326.21 | 672.22 (4.04) | 628.68 (5.37) | −43.5 [−50.6, −36.5] |

다섯 설정 모두 RLOO-PPO − GBDT Shelf-Aware의 상한이 0 미만이다.

### 기준 재고 anchor와 CRN (`v2` 검증 기간)

| 변형 | 변형 비용 (SD) | 캠페인 설정 비용 (SD) | 변형 − 캠페인 설정 | 변형 − GBDT Shelf-Aware |
|---|---:|---:|---|---|
| RLOO-PPO, `factored_mlp` | 630.98 (7.08) | 627.24 (6.45) | +3.7 [−6.2, +13.6] | −38.9 [−48.0, −29.8] |
| RLOO-PPO, 학습 CRN 제거 | 640.06 (2.11) | 627.24 (6.45) | +12.8 [+4.9, +20.7] | −29.8 [−35.8, −23.8] |
| GRPO, 학습 CRN 제거 | 655.91 (7.67) | 631.32 (4.34) | +24.6 [+15.1, +34.1] | −14.0 [−23.6, −4.3] |

- 발주 기준점이 없는 `factored_mlp`에서도 RLOO-PPO의 비용이 GBDT Shelf-Aware보다 낮았다. 기본 `hurdle_mlp`과의 비용 차이 구간은 0을 포함한다. 두 설정은 발주 기준점과 정책 구조가 함께 다르다.
- group 안에서 수요 노이즈를 독립으로 뽑으면 RLOO-PPO와 GRPO의 비용이 높아진다. group 방식의 이득 일부는 CRN 표본 추출에서 온다. CRN이 없어도 RLOO-PPO(640.06)는 PPO-GAE(654.35)·PPO-MC(654.46)보다 낮고, 두 변형 모두 GBDT Shelf-Aware보다 낮다.

## 해석

- `v1`·`v2`에서 RLOO-PPO는 4개 평가 구간 모두 GBDT Shelf-Aware보다 비용이 낮고, 튜닝 휴리스틱이 있는 3개 구간에서도 튜닝 휴리스틱보다 낮다. 결정론적 수요의 `v0`에서는 차이가 없다.
- RL의 우위는 용량 제약에서 시작하고, 유통기한과 판촉을 더할수록 커진다. RLOO-PPO는 용량 초과·폐기·고정 발주 비용을 줄이고, 품절 비용은 GBDT Shelf-Aware와 같은 수준이다.
- RL 6종 중 RLOO-PPO와 GRPO가 모든 프리셋의 검증 기간에서 1·2위다. 두 알고리즘은 같은 시나리오의 episode끼리 비교해 advantage를 구한다.

## 한계

- 수요는 복원한 수요의 재생이고, 판촉 효과는 관측 판매에서 추정했다. 판촉 가정은 [판촉 가정 민감도](#판촉-가정-민감도-v2-검증-기간)로 확인했다.
- 구간은 고정된 512개 시나리오에서 학습 seed 변동만 반영하며, 다중 비교 보정은 하지 않았다.
- hyperparameter는 `v2`에서만 골라 `v0`·`v1`에 그대로 썼다.

## 파일

| 파일 | 내용 |
|---|---|
| [`summarize.py`](summarize.py) | 발주 방식 표를 제외한 이 문서의 표를 출력한다(`PYTHONPATH=. python docs/results/main-20261208/summarize.py > docs/results/main-20261208/summary.md`) |
| [`summary.md`](summary.md) | `summarize.py` 출력. 모든 프리셋·평가 구간·정책의 평균(SD)과 Welch 구간, 학습 곡선 |
| [`ordering_analysis.md`](ordering_analysis.md) | `analyze_ordering.py` 출력. 수요 구간별 발주 방식과 비용 항목 |
| [`all_trials.csv`](all_trials.csv) | 본 캠페인의 모든 작업·seed·checkpoint 지표 |
| [`validation_49_results.json`](validation_49_results.json) | 1~49일 학습·57~70일 검증 집계와 학습 곡선 |
| [`final_unseen_70_results.json`](final_unseen_70_results.json) | 1~70일 재학습·미래 기간·새 매장·val 매장 집계 |
| [`ablation_ladder.json`](ablation_ladder.json) | 요인 분해 단계별 집계 |
| [`telemetry_curves.json`](telemetry_curves.json) | 본 캠페인의 프리셋·알고리즘별 학습 텔레메트리 곡선(rollout 비용, entropy, approx KL, clip fraction, gradient norm 등, seed 평균). `plot_campaign_diagnostics`의 그림 입력 |
| [`daily_profiles_v2.json`](daily_profiles_v2.json) | `v2` 검증 기간 정책별 일별 발주량·판촉 비율·폐기·품절·비용 프로필. `plot_campaign_diagnostics`의 그림 입력 |
| [`seed_ci_vs_gbdt_sa.json`](seed_ci_vs_gbdt_sa.json) | RL 6종 − GBDT Shelf-Aware의 Welch 95% 구간(모든 프리셋·평가 구간·요인 분해 단계) |
| [`algo_settings.json`](algo_settings.json) | 알고리즘별 learning rate·group size·epoch (`--algo-settings`) |
| [`hparam_sweep_summary.json`](hparam_sweep_summary.json) | hyperparameter 격자와 바깥 값 확인의 checkpoint별 검증 비용 |
| [`budget_1500_trials.csv`](budget_1500_trials.csv) | 1500 collections 캠페인의 모든 작업 지표 |
| [`extra_seeds_v2_trials.csv`](extra_seeds_v2_trials.csv) | 추가 seed 47~56의 `v2` 지표 |
| [`supplementary_trials.csv`](supplementary_trials.csv) | 판촉 가정 민감도, 정책 구조, CRN 추가 확인 지표 |
| [`cbs_tuned.json`](cbs_tuned.json), [`cbs_tuned_tuneseed8.json`](cbs_tuned_tuneseed8.json) | 튜닝 휴리스틱(튜닝 seed 7, 8) |

학습된 모델 90개(6개 알고리즘 × 3개 프리셋 × 학습 seed 42~46, 1~70일 학습)는 [GitHub Release `final-models-20261208`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/releases/tag/final-models-20261208)에 있다.
