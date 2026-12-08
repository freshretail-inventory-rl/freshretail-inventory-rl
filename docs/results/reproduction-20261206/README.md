# 독립 재현과 seed 신뢰구간 (2026-12-06)

> 이전 실행 기록: 2026-12-08 판촉 lift 수정과 알고리즘별 hyperparameter 튜닝 이전의 결과다. 현재 결과는 [최종 캠페인](../main-20261208/README.md)에 있다. 이 실행의 모델은 Release `final-models-20261206`에 있다.

[실험 결과](../../experiments.md)의 최종 캠페인을 별도 서버에서 공식 원본 데이터부터 다시 생성해 재현했다. 과제 보고서 요건인 학습 seed 기반 95% 신뢰구간을 계산해, RL과 GBDT Shelf-Aware의 비용 차이가 seed 편차보다 큰지 판정했다.

## 실행 조건

| 항목 | 값 |
|---|---|
| 원본 데이터 | FreshRetailNet-50K revision `c374e85975c82816c495acfa904cc55ab14a47d3` |
| `train.parquet` SHA-256 | `6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d` |
| `eval.parquet` SHA-256 | `1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e` |
| 매장 분할 SHA-256 | `e76cc1c2434ef5add67b40d1c59e9d745d63991882c2a5a400b884b44485400c` (train 627 · val 136 · eval 135) |
| 49일 리플레이 SHA-256 | `7a320bd3b6757d4a478addea8562174f5900733a976a4ef43d3070afcb557bbd` |
| 70일 리플레이 SHA-256 | `19652cd12a856aee685236a7840215e75329205067607a130c7ab615f45ebd02` |
| 실행 환경 | AMD Ryzen Threadripper PRO 3975WX (64 threads), CPU 전용, 48 workers |
| 패키지 | Python 3.12.3, torch 2.15.0+cpu, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1, gymnasium 1.4.0, pyarrow 26.0.1 |
| 캠페인 설정 | 문서와 동일: `hurdle_mlp`, hidden 128, 750 collections × 64 episodes, group size 8, lr 1.5e-3, minibatch 256, 학습 seed 42~46, 평가 512개 시나리오(선택 seed 43), 요인 분해 포함 |
| 작업 수 · 소요 시간 | 256개 · 1,268.8초 |

```bash
python -m scripts.build_processed_dataset
python -m scripts.build_inventory_replay --fit-days 49
python -m scripts.build_inventory_replay --fit-days 70
PYTHONPATH=. OMP_NUM_THREADS=1 python scripts/run_local_campaign.py \
  --replay-49 data/processed/inventory_replay_49.parquet \
  --replay-70 data/processed/inventory_replay_70.parquet \
  --updates 750 --include-ablation --workers 48 --output-dir runs/repro_campaign_750
python scripts/seed_confidence_intervals.py runs/repro_campaign_750 \
  --models rl_rloo_ppo rl_grpo rl_ppo_gae rl_ppo_mc \
  --output runs/repro_campaign_750/seed_ci_vs_gbdt_sa.json
```

`run_local_campaign.py`의 `--updates` 기본값은 1000이므로 문서 결과(750 collections)와 비교하려면 750을 명시해야 한다.

## 재현 결과

**학습 없는 정책은 문서 수치와 모두 일치했다.** 사후 최적 하한(MILP), 기본 CBS, Perishable CBS, GBDT 3종의 평균 비용이 `v0`·`v1`·`v2`의 검증·미래 기간·새 매장 전 구간에서 문서와 소수점 둘째 자리까지 같다. 따라서 원본 데이터, 매장 분할, 수요 복원, 평가 시나리오가 원 실험과 같다고 판단한다.

**RL 평균 비용은 seed 표준편차 수준에서 달랐다.**

| 정책 | 구간 | 이번 재현 (seed SD) | 문서 |
|---|---|---:|---:|
| RLOO-PPO | `v2` 검증 | 634.67 (5.73) | 630.54 |
| RLOO-PPO | `v2` 미래 기간 | 714.98 (14.72) | 714.34 |
| RLOO-PPO | `v2` 새 매장 | 711.81 (14.91) | 715.90 |
| GRPO | `v2` 검증 | 644.98 (5.15) | 641.34 |
| GRPO | `v2` 미래 기간 | 723.62 (6.56) | 719.30 |
| GRPO | `v2` 새 매장 | 724.90 (3.60) | 721.45 |
| RLOO-PPO | `v1` 검증 | 667.98 (9.89) | 665.51 |
| GRPO | `v0` 검증 | 371.17 (3.75) | 371.84 |

학습 없는 정책이 모두 일치하므로, RL의 차이는 PyTorch 버전과 실행 장치 차이(원 실험 로컬 M5, 이번 torch 2.15 CPU)에 따른 수치 연산 차이로 보인다. 원인은 확정하지 않았다. 문서의 "비트 단위 재현"은 같은 실행 환경 안에서의 성질로 해석한다. A2C는 seed 간 편차가 커서(`v2` 검증 SD 280.22) 평균이 문서(1,380.11)와 크게 다르다(1,128.10).

## seed 95% 신뢰구간

각 학습 seed의 512개 시나리오 평균 비용을 표본 하나로 본다(정책당 n = 5). 두 정책의 seed는 서로 독립된 학습이므로 차이의 구간은 Welch t-구간으로 계산했다. 값은 `RL − GBDT Shelf-Aware`이며 음수는 RL의 비용이 낮다는 뜻이다. 구간이 0을 포함하지 않으면 seed 편차를 넘는 차이로 판정한다.

| 프리셋 | 구간 | RLOO-PPO − GBDT SA | GRPO − GBDT SA |
|---|---|---|---|
| `v2` | 검증 | −37.9 [−47.4, −28.4] | −27.6 [−36.8, −18.4] |
| `v2` | 미래 기간 | −18.4 [−36.4, −0.4] | −9.8 [−18.9, −0.6] |
| `v2` | 새 매장 | −32.4 [−50.7, −14.1] | −19.3 [−28.3, −10.4] |
| `v1` | 검증 | −26.4 [−39.0, −13.8] | −18.2 [−27.6, −8.8] |
| `v1` | 미래 기간 | −16.4 [−25.3, −7.5] | −13.9 [−23.6, −4.1] |
| `v1` | 새 매장 | −23.0 [−32.0, −13.9] | −21.8 [−30.8, −12.9] |
| `v0` | 검증 | +9.2 [+3.7, +14.7] | +4.8 [−0.9, +10.6] |
| `v0` | 미래 기간 | +2.2 [−3.3, +7.7] | −6.7 [−10.1, −3.2] |
| `v0` | 새 매장 | +5.4 [−5.6, +16.3] | −1.9 [−12.9, +9.0] |

PPO-GAE·PPO-MC의 구간과 요인 분해 단계(`S1_noise`, `S2_batch_cap`)는 [`seed_ci_vs_gbdt_sa.json`](seed_ci_vs_gbdt_sa.json)에 있다.

## 해석

- 유통기한·고정 발주비·보관 상한이 있는 `v1`·`v2`에서는 RLOO-PPO와 GRPO가 GBDT Shelf-Aware보다 비용이 낮았고, 검증·새 매장 구간에서 구간이 0과 충분히 떨어져 있다.
- `v2` 미래 기간의 차이는 0을 겨우 벗어난다(RLOO-PPO 상한 −0.4, GRPO 상한 −0.6). 이 구간에서는 "근소하게 낮다"가 결과에 맞는 표현이다.
- 결정론적 수요의 `v0` 검증에서는 GBDT가 RLOO-PPO보다 비용이 낮았고, 미래 기간·새 매장에서는 일관된 차이가 없다. 환경이 복잡해질수록 RL의 상대 이득이 커진다는 요인 분해의 결론과 같은 방향이다.
- PPO-GAE·PPO-MC는 `v2` 검증에서는 GBDT보다 낮았으나, `v2` 미래 기간·새 매장에서는 구간이 0을 포함한다(예: PPO-GAE 미래 기간 +3.2 [−17.2, +23.7]).

## seed 수 민감도

`v2` 미래 기간의 구간이 0에 가까워, 같은 조건(750 collections)으로 `v2` RLOO-PPO와 GBDT 3종·휴리스틱을 학습 seed 47~56에서 추가로 실행했다. **seed 추가는 위 5개 seed 결과를 본 뒤에 정했다.** 따라서 공식 결과표는 계획대로 seed 5개를 유지하고, 이 결과는 민감도 분석으로만 보고한다.

비교 대상은 `v2`의 `RLOO-PPO 비용 − GBDT Shelf-Aware 비용`이다. 두 정책 모두 750 collections로 학습했고 같은 평가 시나리오 512개로 평가했다. 음수는 RLOO-PPO의 비용이 낮다는 뜻이며, 대괄호는 학습 seed 간 Welch 95% 구간이다.

| 구간 | 학습 seed 42~46 (정책당 5개) | 학습 seed 42~56 (정책당 15개) |
|---|---|---|
| 검증 | −37.9 [−47.4, −28.4] | −37.6 [−42.8, −32.3] |
| 미래 기간 | −18.4 [−36.4, −0.4] | −25.9 [−34.0, −17.8] |
| 새 매장 | −32.4 [−50.7, −14.1] | −33.5 [−41.1, −26.0] |

- seed를 늘려도 부호와 크기는 거의 같고, 구간이 좁아져 세 구간 모두 0과 분명히 떨어진다.
- 미래 기간 차이가 커진 이유는 대부분 GBDT 쪽이다. GBDT Shelf-Aware의 미래 기간 평균은 seed 42~46에서 733.4, seed 47~56에서 742.8로, 처음 5개 seed가 GBDT에 유리했다. RLOO-PPO는 715.0과 713.1로 거의 같다.
- 750 collections 대신 1500 collections로 학습한 결과는 [학습량 비교](../budget-1500-20261207/README.md)에 있다.

## 한계

- 평가 시나리오 512개는 모든 seed가 공유한다. 구간은 학습 seed의 변동만 반영하며, 다른 시나리오 표본으로 바꿀 때의 변동은 포함하지 않는다.
- seed가 5개라 t 분포의 자유도가 작고 구간이 넓다.
- 같은 구간 안에서 여러 비교를 했으며 다중 비교 보정은 하지 않았다. 주요 결론은 RLOO-PPO 대 GBDT Shelf-Aware 비교 하나로 본다.

## 파일

| 파일 | 내용 |
|---|---|
| `validation_49_results.json` | 49일 학습·57~70일 검증 집계, 학습 곡선, seed별 최종 지표 |
| `final_unseen_70_results.json` | 70일 재학습·78~91일 미래 기간·새 매장 집계 |
| `ablation_ladder.json` | 요인 분해 `S0`~`S4` 집계 |
| `all_trials.csv` | 모든 작업의 seed별·checkpoint별 지표 |
| `seed_ci_vs_gbdt_sa.json` | 위 신뢰구간 계산 결과 |
| `extra_seeds_v2_rloo_ppo.csv` | seed 수 민감도용 추가 seed 47~56의 `v2` 지표. 표는 [`compare_budgets.py`](../budget-1500-20261207/compare_budgets.py)로 다시 계산한다. |
