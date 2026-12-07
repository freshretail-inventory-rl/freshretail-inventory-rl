# 실험 결과와 해석 (`v0` / `v1` / `v2` RL 최적화 최종 캠페인)

이 문서는 로컬 컴퓨터(M5, 8코어)에서 `inventory_sim`과 `scripts/run_local_campaign.py`로 수행한 최종 RL 최적화 캠페인(`runs/optimized_rl_campaign_20261204`)의 결과를 정리한다. 평가 구간은 검증 기간(57~70일), 미래 기간(78~91일, 학습 매장), 새 매장(78~91일, 학습에 쓰지 않은 매장)이며, RL 최적화 전후(`factored_mlp` vs `hurdle_mlp`) 비교, 요인 분해(`S0`→`S4`), 단계별 학습 텔레메트리와 일별 행동 분석을 함께 다룬다.

---

## 1. 비교 조건과 RL 최적화 설계

| 항목 | 설정 |
|---|---|
| 실행 일시 / 출력 | `2026-12-04` · `runs/optimized_rl_campaign_20261204` (`256 jobs`, `4702.6s`, 6,840 telemetry points) |
| 실행 환경 · 시간 | 원 실험: 로컬 컴퓨터(M5, 8코어), 8 workers, 작업 256개, 4,702.6초. [독립 재현](results/reproduction-20261206/README.md): AMD Ryzen Threadripper PRO 3975WX(64 threads, CPU 전용), 48 workers, 작업 256개, 1,268.8초 |
| 평가 대상 프리셋 | `v0` (원형), `v1` (유통기한·LIFO·고정비·용량·노이즈), `v2` (`+ promo_flag` 내생 판촉 제어) |
| 평가 지표 | 시나리오 하나의 14일 총비용(보유비·품절비·폐기비·고정 발주비·판촉비·용량 초과비의 합). 정책마다 평가 시나리오 512개의 평균을 보고하며 낮을수록 좋다. 시나리오는 선택 seed `43`으로 한 번 뽑아 모든 정책이 공유하고, 같은 시나리오에는 같은 난수열(common random numbers, CRN)을 써서 정책 간 차이를 시나리오별로 짝지어 비교한다. |
| 요인 분해 사다리 | `S0_v0` → `S1_noise` → `S2_batch_cap` → `S3_v1_perish` → `S4_v2_promo` (`validation_49`, 3~5 seeds). 각 단계의 정의는 4절에 있다. |
| RL 아키텍처 & 인코더 | `hurdle_mlp` (`HurdleGaussianActorCritic`) / `hurdle_q_net` (`HurdleQNetwork`) + `ObservationEncoder` (`TAIL_DIM=14` 스케일·잔여판매일·여유용량 앵커) |
| 학습 예산 / 스케줄 | `750 collections × 64 episodes` (collection 1회는 episode 64개를 모으고 그 데이터로 policy를 update하는 한 주기다. `hidden_size=128`, `minibatch=256`, `group_size=8`, Cosine LR `1.5e-3 → 1.2e-4` + Entropy `0.004 → 0.0006`) |
| 학습 seed | `42, 43, 44, 45, 46` (5개) |
| 하한 및 비교 기준선 | Hindsight Oracle(MILP) (`scipy.optimize.milp`), 기본 CBS (`CappedBaseStock`), `PerishableCBS`, `GBDT Naive (tau=0.90)`, `GBDT Tuned (No Promo)`, GBDT Shelf-Aware |
| GBDT Shelf-Aware 튜닝 | 수요 모델은 `HistGradientBoostingRegressor`(quantile loss, `max_iter=150`, `max_depth=6`) 두 개로, 향후 3일 수요 합의 τ-quantile 모델과 1일 수요의 median 모델이다(학습 표본 최대 15,000개). 후보는 τ ∈ {0.35, 0.50, 0.65, 0.80, 0.90} × 최소 발주량 {1, 3, 5}(고정 발주비가 있는 프리셋만) × 판촉 기준 임박 재고 {3, 5, 8}개(`promo_flag`가 있는 `v2`만)이다. 학습 구간에서 뽑은 시나리오 48개의 평균 비용이 가장 낮은 조합을 고르며, 검증·평가 시나리오는 튜닝에 쓰지 않는다. |

---

## 2. `v2` · `v1` · `v0` 전체 비교 및 RL 최적화 전후 향상폭

### 2-1. `v2` (유통기한 + 혼합 LIFO + 고정비/용량 + 내생 `promo_flag`) 전체 성적표

| 순위 (검증 기간) | 정책 | 검증 기간 비용 (57~70일) | Seed SD | Paired SE vs GBDT Shelf-Aware | 1%-Trimmed Mean | 기본 CBS 대비 절감률 | GBDT Shelf-Aware 대비 절감률 | Fill Rate | `promo_flag` Rate | 미래 기간 | 새 매장 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *(하한)* | Hindsight Oracle(MILP) | 326.76 | 0.00 | 9.33 | 213.58 | +62.1% | +51.4% | 87.2% | 2.4% | 369.43 | 371.22 |
| 1 | RLOO-PPO (`hurdle_mlp`) | 630.54 | 5.03 | 5.28 | 517.38 | +26.8% | +6.2% | 75.1% | 14.7% | 714.34 *(±6.33)* | 715.90 *(±3.77)* |
| 2 | GRPO (`hurdle_mlp`) | 641.34 | 4.45 | 5.84 | 526.77 | +25.6% | +4.6% | 74.7% | 15.2% | 719.30 *(±5.84)* | 721.45 *(±2.73)* |
| 3 | PPO-MC (`hurdle_mlp`) | 658.26 | 8.02 | 6.60 | 542.51 | +23.6% | +2.1% | 73.2% | 15.3% | 732.66 *(±7.95)* | 734.58 *(±8.37)* |
| 4 | PPO-GAE (`hurdle_mlp`) | 659.46 | 6.31 | 6.95 | 542.92 | +23.5% | +1.9% | 73.5% | 18.4% | 741.68 *(±19.67)* | 741.05 *(±11.19)* |
| 5 | GBDT Shelf-Aware | 672.55 | 7.12 | — | 561.30 | +22.0% | 0.0% | 75.1% | 13.3% | 733.38 *(±5.93)* | 744.23 *(±7.30)* |
| 6 | Double DQN (`hurdle_q_net`) | 700.07 | 11.77 | 9.01 | 579.50 | +18.8% | −4.1% | 71.6% | 20.1% | 789.66 *(±17.60)* | 794.12 *(±15.47)* |
| 7 | GBDT Tuned (No Promo) | 706.47 | 5.97 | 2.84 | 596.22 | +18.0% | −5.0% | 73.9% | 0.0% | 769.85 *(±6.65)* | 781.69 *(±7.47)* |
| 8 | 기본 CBS (`×3, cap=40`) | 861.69 | 0.00 | 13.86 | 736.88 | 0.0% | −28.1% | 56.0% | 0.0% | 1006.48 | 991.12 |
| 9 | GBDT Naive (`tau=0.90`) | 939.35 | 20.65 | 7.96 | 831.84 | −9.0% | −39.7% | 82.0% | 0.0% | 972.04 | 974.25 |
| 10 | Perishable CBS | 963.29 | 0.00 | 18.74 | 835.84 | −11.8% | −43.2% | 46.9% | 5.6% | 1117.40 | 1104.00 |
| 11 | A2C (수정 전 업데이트) | 1380.11 | 136.45 | 36.72 | 1244.64 | −60.2% | −105.2% | 19.7% | 57.7% | 1395.51 | 1369.78 |

- 시나리오별 승률(`pct_cases_beating_ml_sa`, 평가 시나리오 512개 중 정책의 비용이 GBDT Shelf-Aware보다 낮은 시나리오의 비율): RLOO-PPO는 `v2` 검증 기간 75.6%, 미래 기간 64.8%, 새 매장 68.2%이고, GRPO는 72.7%, 64.8%, 68.8%이다.

### 2-2. 순수 RL 최적화 전후 비교 (`factored_mlp` 32×1000 → `hurdle_mlp` 64×750)

최적화 전후 캠페인은 아키텍처(`factored_mlp` → `hurdle_mlp`), update당 episode 수(32 → 64), collections(1000 → 750), group size(4 → 8), learning rate(1e-3 → 1.5e-3)와 schedule을 함께 바꿨다.

최적화 전 캠페인도 미래 기간·새 매장까지 평가했으며, 추가 최적화는 그 결과가 나온 뒤에 진행했다. 새 설계는 검증 기간(학습 seed 42)에서 먼저 확인한 뒤 본 실험을 실행했다. 본 실험에서는 A2C를 제외한 5개 알고리즘의 비용이 모든 평가 구간에서 낮아졌다.

| 알고리즘 | `v2` 검증 기간 | `v2` 미래 기간 | `v2` 새 매장 | `v1` 검증 기간 | `v0` 새 매장 | 함께 바꾼 설정 |
|---|---:|---:|---:|---:|---:|---|
| RLOO-PPO | `665.47 → 630.54` (−5.2%) | `747.24 → 714.34` (−4.4%) | `744.32 → 715.90` (−3.8%) | `696.92 → 665.51` (−4.5%) | `482.97 → 440.81` (−8.7%) | `(s,S)` Hurdle 분포 + `group_size=8` + Cosine |
| GRPO | `675.31 → 641.34` (−5.0%) | `739.94 → 719.30` (−2.8%) | `742.88 → 721.45` (−2.9%) | `706.29 → 673.51` (−4.6%) | `458.88 → 432.51` (−5.7%) | 순서형 Gaussian 탐색 |
| PPO-MC | `726.76 → 658.26` (−9.4%) | `795.80 → 732.66` (−7.9%) | `794.01 → 734.58` (−7.5%) | `733.27 → 685.94` (−6.5%) | `470.22 → 439.18` (−6.6%) | 수요 스케일 비례 critic (`v_scale`) |
| PPO-GAE | `728.12 → 659.46` (−9.4%) | `816.02 → 741.68` (−9.1%) | `808.66 → 741.05` (−8.4%) | `723.05 → 695.13` (−3.9%) | `492.36 → 438.67` (−10.9%) | 스케일 분해 critic |
| Double DQN | `849.92 → 700.07` (−17.6%) | `856.18 → 789.66` (−7.8%) | `868.31 → 794.12` (−8.5%) | `785.52 → 713.78` (−9.1%) | `641.27 → 471.52` (−26.5%) | 오목 이차 Q-헤드 + 편향 없는 80/20 탐험 |
| A2C | `938.83 → 1380.11` (+47.0%) | `1098.16 → 1395.51` | `1073.79 → 1369.78` | `875.57 → 1338.40` | `639.29 → 599.78` (−6.2%) | `hurdle_mlp` + clip 없는 2-epoch 업데이트 |

### 2-3. `v0` 및 `v1` 최종 요약 (검증 기간 / 미래 기간 / 새 매장)

| 프리셋 | 정책 | 검증 기간 비용 | 미래 기간 비용 | 새 매장 비용 | 검증 기간 1%-Trimmed Mean | 검증 기간 폐기비 |
|---|---|---:|---:|---:|---:|---:|
| `v0` | Hindsight Oracle(MILP) | 174.55 | 226.08 | 218.97 | 69.39 | 0.0 |
| `v0` | GBDT Tuned / GBDT Shelf-Aware | 366.36 | 441.53 | 433.75 | 264.11 | 0.0 |
| `v0` | GRPO / RLOO-PPO | 371.84 / 372.94 | 437.33 / 447.17 | 432.51 / 440.81 | 269.40 / 270.19 | 0.0 |
| `v0` | PPO-GAE / PPO-MC | 386.53 / 378.40 | 437.77 / 440.15 | 438.67 / 439.18 | 281.76 / 275.44 | 0.0 |
| `v0` | 기본 CBS | 616.44 | 750.01 | 731.49 | 515.20 | 0.0 |
| `v1` | Hindsight Oracle(MILP) | 333.57 | 374.56 | 377.95 | 220.52 | 13.9 |
| `v1` | RLOO-PPO | 665.51 | 745.40 | 746.41 | 553.37 | 93.3 |
| `v1` | GRPO | 673.51 | 754.70 | 757.21 | 560.67 | 88.7 |
| `v1` | GBDT Shelf-Aware | 694.37 | 759.94 | 769.41 | 583.67 | 102.0 |
| `v1` | PPO-GAE / PPO-MC | 695.13 / 685.94 | 761.14 / 762.93 | 767.40 / 768.66 | 576.75 / 571.40 | 85.3 / 94.3 |
| `v1` | 기본 CBS | 861.69 | 1006.48 | 991.12 | 736.88 | 32.4 |

![비용 구조 분해 및 시간·매장 일반화](assets/fig5_cost_decomposition_and_holdout.png)

### 2-4. 알고리즘 비교

`v2` 검증 기간 비용은 RLOO-PPO 630.54, GRPO 641.34, PPO-MC 658.26, PPO-GAE 659.46, Double DQN 700.07, A2C 1380.11 순이다. `v1`에서도 RLOO-PPO 665.51, GRPO 673.51, PPO-MC 685.94, PPO-GAE 695.13 순이고, `v0`에서는 GRPO 371.84와 RLOO-PPO 372.94가 PPO-MC 378.40, PPO-GAE 386.53보다 낮다. 학습량을 1500 collections로 늘린 [학습량 비교](results/budget-1500-20261207/README.md)에서도 모든 프리셋에서 GRPO와 RLOO-PPO의 비용이 가장 낮고 Double DQN과 A2C의 비용이 가장 높다. PPO-GAE와 PPO-MC는 비용 차이가 작아(1500 collections `v1` 676.6 vs 676.4) 프리셋에 따라 순서가 바뀐다.

상위 두 알고리즘은 critic 없이 advantage를 계산한다. 같은 시나리오를 group size(8)만큼 반복해 episode를 모으고, 각 episode의 return을 같은 그룹 나머지 episode의 평균과 비교한다(RLOO-PPO는 시점별 reward-to-go, GRPO는 episode 전체 return). 이 두 알고리즘만 같은 시나리오와 같은 수요 노이즈로 episode를 묶어 수집하고(collection마다 서로 다른 시나리오 8개), 나머지 알고리즘은 서로 다른 시나리오 64개를 수집한다. 따라서 두 알고리즘의 우위가 critic 없는 advantage 계산 때문인지, 같은 노이즈로 묶어 수집한 데이터 때문인지는 이 실험으로 분리되지 않는다. PPO-GAE와 PPO-MC는 critic의 value 추정으로 advantage를 계산하며, `v2` 학습 마지막의 explained variance는 PPO-GAE 0.75, PPO-MC 0.68이다. Double DQN은 `hurdle_q_net`의 Q값으로 행동을 고르는 value 기반 방법이다. A2C는 PPO-GAE와 같은 GAE advantage를 쓰지만 clip 없이 업데이트하며, 학습 중 entropy가 2.19에서 0.04로 떨어졌다(3절). 이 A2C 결과는 수정 전 업데이트(같은 데이터로 gradient step 6~8번)에서 나왔다. collection당 전체 배치 1회 업데이트로 고친 A2C는 다른 환경(Intel Mac)에서 다시 실행한 `v2` 검증 비용이 699.66 ± 10.95다([A2C 재실험](results/a2c-anchor-checks-20261207/README.md#1-a2c-collection당-1회-전체-배치-업데이트)).

---

## 3. 단계별 학습 곡선 및 RL 최적화 텔레메트리

![단계별 검증 학습 곡선](assets/fig1_step_learning_curves.png)

![RL 정책 최적화 텔레메트리 (Entropy, Approx KL, Clipped Fraction, Promo Rate)](assets/fig2_ppo_policy_diagnostics.png)

![그래디언트 안정성 및 크리틱/Q-네트워크 동역학](assets/fig3_gradient_and_critic_dynamics.png)

- KL과 clip fraction (`fig2`): RLOO-PPO·GRPO·PPO-GAE·PPO-MC 모두 `v2` 학습 중 `approx_kl`이 최대 `0.031~0.038`에서 마지막 `0.0011~0.0023`으로, `clip_fraction`이 최대 `21~23%`에서 마지막 `1.2~2.2%`로 줄었다.
- PPO-GAE critic (`fig3`): critic 출력에 수요 스케일 계수를 곱하는 구조(`values = critic(h) * (8 * mu/40 + 0.5)`)를 적용한 뒤, PPO-GAE의 마지막 `explained_variance`는 최적화 전 `0.60` vs 후 `0.75`이고 `v2` 검증 기간 비용은 `728.12` vs `659.46`(−9.4%)이다.
- A2C (`fig2`·`fig3`): A2C는 같은 `hurdle_mlp`와 스케일 분해 critic을 쓰고 clip 없이 2-epoch 업데이트를 한다. critic의 `explained_variance`는 `0.86`으로 PPO-GAE(`0.75`)보다 높았지만, entropy는 `2.19 → 0.04`로 떨어졌고 학습 rollout의 `promo_rate`는 `58.1%`까지 올랐다. `v2` 검증 기간 비용은 `1380.11`이다. 원인은 이 업데이트 방식이다. collection마다 같은 데이터로 확률비 보정 없이 gradient step을 6~8번 밟으므로, 첫 step 뒤에는 이미 바뀐 policy에 대해 편향된 방향으로 계속 움직여 policy가 결정론적으로 굳는다. 업데이트만 collection당 전체 배치 1회로 바꾸자, 같은 환경과 seed에서 `v2` 검증 비용이 `1086.81 ± 360.34`에서 `699.66 ± 10.95`로 낮아졌고 seed 평균 entropy는 `1.94` 이상으로 유지됐다. 수정 전에는 seed 2개가 "발주 0, 판촉 100%" 정책으로 굳었다([A2C 재실험](results/a2c-anchor-checks-20261207/README.md#1-a2c-collection당-1회-전체-배치-업데이트)).
- Double DQN (`fig3`·`fig6`): `HurdleQNetwork`와 80/20 비대칭 탐색을 적용한 뒤 `v2` 판촉 비율은 최적화 전 `60.9%` vs 후 `20.1%`, `promo_cost`는 `69.1` vs `26.2`, 검증 기간 비용은 `849.92` vs `700.07`이다.

---

## 4. 요인 분해 사다리 (`S0` → `S4`)와 일별 행동 프로파일

요인 분해는 `v0`에서 시작해 환경 요소를 하나씩 더한다. `S0`는 `v0`(결정론적 수요), `S1`은 수요 노이즈(`σ=0.15`) 추가, `S2`는 고정 발주비(`K=12`)와 보관 상한(`cap=50`) 추가, `S3`는 유통기한·LIFO 추가(`v1`), `S4`는 `promo_flag` 추가(`v2`)다.

![MDP 복잡도 요인 분해 사다리](assets/fig4_factor_ablation_ladder.png)

| 단계 (검증 기간 512개) | Hindsight Oracle(MILP) | 기본 CBS | GBDT Naive (`0.90`) | GBDT Tuned | GBDT Shelf-Aware | PPO-GAE | RLOO-PPO | GRPO | 최고 RL의 GBDT Shelf-Aware 대비 절감률 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_v0` (결정론) | 174.55 | 616.44 | 388.97 | 366.36 | 366.36 | 386.53 | 372.94 | 371.84 | −1.5% *(새 매장 +0.3%)* |
| `S1_noise` (`+σ=0.15`) | 180.58 | 638.62 | 409.38 | 384.83 | 384.83 | 387.07 | 382.23 | 382.43 | +0.7% |
| `S2_batch_cap` (`+K=12, cap=50`) | 318.91 | 815.21 | 642.39 | 573.66 | 560.60 | 544.46 | 540.34 | 535.32 | +4.5% |
| `S3_v1_perish` (`+폐기·LIFO`) | 333.57 | 861.69 | 939.35 | 706.47 | 694.37 | 695.13 | 665.51 | 673.51 | +4.2% |
| `S4_v2_promo` (`+promo_flag`) | 326.76 | 861.69 | 939.35 | 706.47 | 672.55 | 659.46 | 630.54 | 641.34 | +6.2% |

![일별 운영 행동 및 상태 조건부 promo_flag 타겟팅](assets/fig6_episode_day_behavior_v2.png)

- 단계별 최고 RL vs GBDT Shelf-Aware (`fig4`): `S0` GRPO 371.84 vs 366.36, `S1` RLOO-PPO 382.23 vs 384.83, `S2` GRPO 535.32 vs 560.60, `S3` RLOO-PPO 665.51 vs 694.37, `S4` RLOO-PPO 630.54 vs 672.55다. 수요 노이즈만 더한 `S1`에서는 차이가 seed 편차 안에 있다(독립 재현 RLOO-PPO − GBDT Shelf-Aware = +0.3 [−7.9, +8.4], Welch 95% 구간). 고정 발주비와 보관 상한을 더한 `S2`부터 RL의 비용이 분명히 낮다(같은 비교 −24.2 [−32.7, −15.7]). 두 구간은 [`seed_ci_vs_gbdt_sa.json`](results/reproduction-20261206/seed_ci_vs_gbdt_sa.json)에 있다.
- `v2` 판촉과 비용 항목 (`fig6`): 2~14일 평균 판촉 실행 비율은 임박 재고가 있는 날 RLOO-PPO 51.9% vs GBDT Shelf-Aware 45.7%, 임박 재고가 없는 날 0.4% vs 0.0%이다. 검증 기간 비용 항목은 폐기비 GBDT Shelf-Aware 58.9 vs RLOO-PPO 44.4, 고정 발주비 106.3 vs 92.5, 용량 초과비 24.4 vs 7.6, 품절비 394.8 vs 394.6이고, fill rate는 두 정책 모두 75.1%다.

---

## 5. 토의

### 결과 해석

- RL의 비용이 GBDT Shelf-Aware보다 seed 편차 이상으로 낮아지는 것은 고정 발주비와 보관 상한이 들어간 `S2`부터다. `S2`에서 RLOO-PPO − GBDT Shelf-Aware = −24.2 [−32.7, −15.7]이고, `v2` 비용 항목에서도 고정 발주비(GBDT Shelf-Aware 106.3 vs RLOO-PPO 92.5)와 용량 초과비(24.4 vs 7.6)의 차이가 크다.
- 유통기한과 판촉이 더해진 `v1`·`v2`에서도 차이가 유지된다. 독립 재현의 검증 기간 RLOO-PPO − GBDT Shelf-Aware는 `v1` −26.4 [−39.0, −13.8], `v2` −37.9 [−47.4, −28.4]이며, `v2` 폐기비는 GBDT Shelf-Aware 58.9 vs RLOO-PPO 44.4다.
- 결정론적 수요의 `v0`에서는 두 방법이 가깝다. 검증 기간 비용은 GBDT Shelf-Aware 366.36 vs GRPO 371.84이고, 독립 재현에서 GRPO − GBDT Shelf-Aware는 검증 기간 +4.8 [−0.9, +10.6], 새 매장 −1.9 [−12.9, +9.0]이다.
- `hurdle_mlp`는 발주량 분포의 중심을 휴리스틱 발주량(기준점)에서 시작한다. 기준점을 빼고 학습해도 `v2` RLOO-PPO의 검증 비용은 같았다(같은 환경에서 기준점 없음 628.18 vs 있음 632.45, 차이 −4.3 [−12.4, +3.9]). 기준점은 학습 초반을 빠르게 할 뿐이고, 최종 성능은 학습에서 나온다([기준점 제거 비교](results/a2c-anchor-checks-20261207/README.md#2-휴리스틱-기준점anchor-제거)).
- [발주 방식 비교](results/ordering-behavior-20261207/README.md)에서 RLOO-PPO는 GBDT Shelf-Aware보다 발주 횟수가 적고 1회 발주량이 크며(`v2` 검증 기간 에피소드당 8.0회 vs 8.9회), 발주 후 재고를 용량보다 낮게 유지해 용량 초과비가 낮다.
- RL 알고리즘 중에서는 critic 없이 그룹 내 비교로 advantage를 만드는 RLOO-PPO와 GRPO가 모든 프리셋에서 가장 낮은 비용을 냈다(2-4절). 두 알고리즘은 같은 시나리오·노이즈로 묶어 수집한다는 점도 다르므로, 우위의 원인이 advantage 계산인지 수집 방식인지는 분리하지 않았다.

### 한계

- 시뮬레이션은 품절로 관측되지 않은 수요를 복원해 재생한다([데이터 안내](data.md)). 실제 매장 운영에 적용하려면 실제 수요에서의 검증이 필요하다.
- 학습 seed는 5개이고 평가 시나리오 512개를 모든 seed가 공유한다. 신뢰구간은 학습 seed의 변동만 반영한다.
- Double DQN과 A2C는 공통 설정을 그대로 썼고 따로 튜닝하지 않았다.

### 개선 방향

- 학습량 확대: 1500 collections로 학습하면 정책 경사 4종(GRPO, RLOO-PPO, PPO-GAE, PPO-MC)의 검증 기간 비용이 750 collections보다 평균 2.1% 낮았다([학습량 비교](results/budget-1500-20261207/README.md)).
- 알고리즘별 튜닝: 학습률·group size 비교는 `v2` RLOO-PPO에만 했다([하이퍼파라미터 비교](results/hparam-sweep-20261206/README.md)). Double DQN과 A2C, 그리고 다른 정책 경사 알고리즘에도 같은 비교를 적용할 수 있다.
- seed 확대: `v2` RLOO-PPO와 GBDT Shelf-Aware를 학습 seed 15개로 늘리자 미래 기간의 RLOO-PPO − GBDT Shelf-Aware가 −18.4 [−36.4, −0.4]에서 −25.9 [−34.0, −17.8]로 바뀌고 구간 폭이 줄었다([seed 수 민감도](results/reproduction-20261206/README.md#seed-수-민감도)).
