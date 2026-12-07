# A2C 업데이트 수정과 휴리스틱 기준점 제거 비교 (2026-12-07)

과제 검토에서 지적된 두 가지를 실험으로 확인했다.

1. **A2C**: 최종 캠페인의 A2C는 collection마다 같은 on-policy 데이터로 확률비 보정 없이 gradient step을 6번(`v2`는 8번) 밟았다. 이것이 A2C 실패(`v2` 검증 비용 1380.11, 기본 CBS 861.69보다 높음)의 원인인지 확인한다.
2. **휴리스틱 기준점(anchor)**: `hurdle_mlp` 정책은 발주량 분포의 중심을 휴리스틱 발주량에서 시작한다. 이 기준점을 빼고 학습해, 성능 중 RL 학습의 몫을 확인한다.

**판단은 검증 기간(57~70일) 결과로만 한다.** 미래 기간과 새 매장은 평가하지 않았고, 공식 결과표는 바꾸지 않는다.

## 실행 조건

| 항목 | 값 |
|---|---|
| 설정 | 최종 캠페인과 같다: hidden 128, 750 collections × 64 episodes, learning rate 1.5e-3과 cosine 스케줄, group size 8, minibatch 256, 학습 seed 42~46, train 매장 1~49일 학습, 검증 512개 시나리오(선택 seed 43), checkpoint 50·150·300·500·750 |
| 실행 환경 | MacBook Pro (Intel Core i5-1038NG7, 4코어 8스레드, 16GB), CPU |
| 패키지 | Python 3.12.2, torch 2.2.2, numpy 1.26.4, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.17.1, gymnasium 1.4.0, pyarrow 20.0.0 |
| 데이터 | [데이터 안내](../../data.md)와 같은 원본 revision. 리플레이는 numpy 2.5.5·pandas 3.1.2로 만들었고, 매장 분할과 49일·70일 리플레이의 SHA-256이 문서 값과 같다 |
| 코드 | A2C 수정 `9d09b86`, 기준점 옵션 `8385393`, 실행 옵션 `d4f425a`. 수정 전 A2C는 `d4db74d`로 다시 실행했다 |
| 작업 · 시간 | RL 30개, 기준선 21개(Oracle, CBS 2종, GBDT 3종). 네 실행을 동시에 돌려 약 61분 |

```bash
# 수정한 A2C와 같은 환경의 기준선
PYTHONPATH=. OMP_NUM_THREADS=1 python scripts/run_local_campaign.py \
  --replay-49 data/processed/inventory_replay_49.parquet --replay-70 data/processed/inventory_replay_70.parquet \
  --presets v0 v1 v2 --algos a2c --updates 750 --checkpoints 50 150 300 500 750 \
  --phases validation_49 --workers 4 --output-dir runs/a2c_fullbatch_750
# v2 RLOO-PPO 기준점 없음. 기준점 있음은 --arch hurdle_mlp --output-dir runs/anchor_on_750
PYTHONPATH=. OMP_NUM_THREADS=1 python scripts/run_local_campaign.py \
  --replay-49 data/processed/inventory_replay_49.parquet --replay-70 data/processed/inventory_replay_70.parquet \
  --presets v2 --algos rloo_ppo --arch hurdle_mlp_noanchor --updates 750 --checkpoints 50 150 300 500 750 \
  --phases validation_49 --rl-only --workers 2 --output-dir runs/anchor_off_750
# 수정 전 A2C (v2): d4db74d 체크아웃을 PYTHONPATH로 지정
PYTHONPATH=<d4db74d 체크아웃> OMP_NUM_THREADS=1 python docs/results/a2c-anchor-checks-20261207/run_old_a2c.py \
  runs/a2c_old_750 "$PWD/data/processed/inventory_replay_49.parquet"
PYTHONPATH=. python docs/results/a2c-anchor-checks-20261207/summarize.py
```

### 원 실험과의 환경 차이

Intel Mac용 PyTorch는 2.2.2가 마지막이라 numpy 2·pandas 3.1과 함께 쓸 수 없다. pandas 3.0.6은 float32 판매량의 그룹 평균을 float32 정밀도로 계산하므로, 시나리오의 과거 평균 판매량(`daily_sales`)이 검증 시나리오 512개 중 418개에서 1e-6 수준으로 달라진다. 수요와 달력은 같다. 초기 재고와 첫 입고 예정량을 이 값의 반올림으로 정하므로([`env.py`](../../../inventory_sim/env.py)), 반올림 경계에 걸린 시나리오에서 1개씩 달라진다.

| 정책 (검증 기간) | `v0` 이 환경 / 원 실험 | `v1` 이 환경 / 원 실험 | `v2` 이 환경 / 원 실험 |
|---|---:|---:|---:|
| Hindsight Oracle (MILP) | 174.60 / 174.55 | 333.60 / 333.57 | 326.79 / 326.76 |
| 기본 CBS | 616.46 / 616.44 | 861.84 / 861.69 | 861.84 / 861.69 |
| GBDT Shelf-Aware (seed 5개 평균) | 366.72 / 366.36 | 690.76 / 694.37 | 672.50 / 672.55 |

학습 없는 정책의 차이는 0.02% 이내다. 학습 구간 튜닝이 들어가는 GBDT Shelf-Aware는 `v1`에서 0.5% 다르다. **그래서 아래 비교는 모두 이 환경에서 다시 실행한 대조군·기준선과 한다.** 원 실험 값은 참고로만 적는다.

## 1. A2C: collection당 1회 전체 배치 업데이트

수정 전 A2C는 `VanillaPG(epochs=2, minibatch_size=256)`이었다. collection의 결정 768개(`v2`는 896개)를 256개씩 나눠 2 epoch 돌았으므로, 같은 데이터로 gradient step을 6번(`v2`는 8번) 밟았다. 확률비 보정이 없는 policy gradient는 데이터를 모은 policy에서만 편향이 없다. 첫 step 뒤에는 policy가 이미 바뀌었는데도 이전 policy의 데이터로 같은 방향의 step을 계속 밟는다. PPO는 확률비와 clip으로 이를 제한하지만 이 A2C에는 그런 장치가 없다. 수정 후에는 collection마다 전체 배치로 한 번만 업데이트한다([`registry.py`](../../../inventory_sim/rl/registry.py)). learning rate, entropy weight, GAE, critic은 그대로다.

### 결과

750 collections 시점의 검증 비용이다. seed 5개의 평균 ± 표준편차다.

| 프리셋 | 수정 전 (원 실험, 참고) | 수정 전 (이 환경) | **수정 후 (이 환경)** | 기본 CBS (이 환경) | GBDT Shelf-Aware (이 환경) |
|---|---:|---:|---:|---:|---:|
| `v0` | 482.42 ± 201.85 | - | **386.67 ± 2.01** | 616.46 | 366.72 ± 4.17 |
| `v1` | 1338.40 ± 208.57 | - | **726.50 ± 14.00** | 861.84 | 690.76 ± 4.13 |
| `v2` | 1380.11 ± 136.45 | 1086.81 ± 360.34 | **699.66 ± 10.95** | 861.84 | 672.50 ± 4.78 |

`v2`의 seed별 값은 수정 전(이 환경) 753.0, 783.5, 952.2, 1472.7, 1472.7, 수정 후 689.6, 689.7, 696.6, 709.7, 712.7이다. 수정 후 5개 seed가 모두 수정 전의 가장 좋은 seed보다 낮다(Mann-Whitney U = 0, p = 0.008). 수정 전 A2C의 seed 간 편차가 커서 Welch 95% 구간은 0을 포함한다(수정 후 − 수정 전 = −387.1 [−834.4, +60.2]).

학습 곡선(검증 비용, seed 평균)

| 실행 | 50 | 150 | 300 | 500 | 750 |
|---|---:|---:|---:|---:|---:|
| 수정 후 `v0` | 433.5 | 414.2 | 406.7 | 394.2 | 386.7 |
| 수정 후 `v1` | 1011.5 | 778.4 | 762.0 | 737.6 | 726.5 |
| 수정 후 `v2` | 1053.7 | 760.5 | 718.5 | 707.4 | 699.7 |
| 수정 전 `v2` (이 환경) | 1313.1 | 1114.4 | 1181.5 | 1090.5 | 1086.8 |

`v2` 학습 텔레메트리(seed 평균, 첫 collection / 최솟값 / 마지막 collection)와 검증 기간 행동

| 실행 | entropy | 학습 rollout 판촉 비율 | 검증 판촉 비율 | 검증 발주 비율 | 검증 fill rate |
|---|---|---|---:|---:|---:|
| 수정 전 (이 환경) | 2.17 / 0.32 / 0.62 | 0.19 / 0.19 / 0.39 | 0.406 | 0.447 | 0.418 |
| 수정 후 | 2.17 / 1.94 / 1.96 | 0.19 / 0.14 / 0.24 | 0.224 | 0.760 | 0.716 |

### 해석

- **A2C 실패의 원인은 같은 데이터로 여러 번 업데이트한 방식이다.** 같은 환경과 seed에서 업데이트 방식만 바꾸자, `v2` 검증 비용이 1086.81 ± 360.34에서 699.66 ± 10.95로 낮아졌고 seed 간 표준편차는 약 1/33이 됐다. `v0`·`v1`에서도 수정 후 A2C는 seed 편차가 2~14로 안정적이다.
- 수정 전에는 seed 평균 entropy가 2.17에서 최저 0.32까지 떨어졌다. seed 45·46은 "발주 0, 판촉 100%"인 결정론적 정책으로 굳어(fill rate 9.7%) 비용이 1472.7이다. 수정 후에는 seed 평균 entropy가 1.94 아래로 내려가지 않았고, 5개 seed 모두 학습이 진행됐다.
- 수정 후 A2C는 세 프리셋 모두 기본 CBS보다 비용이 낮지만, GBDT Shelf-Aware보다는 높다(`v2` 699.66 vs 672.50). collection당 gradient step이 1번으로, PPO 계열의 12~16번(4 epoch × minibatch 3~4개)보다 훨씬 적어 같은 collection 수에서 학습이 덜 진행된다. 750 collections에서도 검증 비용이 계속 내려가고 있다(`v2` 500 → 750: 707.4 → 699.7).

## 2. 휴리스틱 기준점(anchor) 제거

`HurdleGaussianActorCritic`은 발주량(1~40) 분포를 이산화한 가우시안으로 만들고, 중심을 `softplus(anchor + 10 × 네트워크 출력)`으로 둔다. anchor는 휴리스틱 발주량 `min(1.15 × 판매 가능 일수 × 수요 추정 − 이틀 뒤 예상 재고, 남은 용량 + 4)`다([`policy.py`](../../../inventory_sim/rl/policy.py)). `hurdle_mlp_noanchor`는 anchor를 상수 8로 바꾼다. 그러면 학습 시작 때 중심은 모든 상태에서 8 근처이고, 네트워크가 상태별 발주량 수준을 스스로 배워야 한다. 관측 입력(수요 추정, 예상 재고, 남은 용량 등 14차원 보조 feature)과 나머지 구조는 같다.

### 결과

`v2` RLOO-PPO, 750 collections 시점의 검증 비용이다. 차이는 Welch 95% 구간이다.

| 정책 | 평균 ± seed 표준편차 | − 기준점 있음 | − GBDT Shelf-Aware |
|---|---:|---:|---:|
| RLOO-PPO, 기준점 있음 (원 실험, 참고) | 630.54 ± 5.03 | - | - |
| RLOO-PPO, 기준점 있음 (이 환경) | 632.45 ± 6.66 | - | −40.1 [−48.7, −31.4] |
| **RLOO-PPO, 기준점 없음 (이 환경)** | **628.18 ± 3.19** | −4.3 [−12.4, +3.9] | −44.3 [−50.4, −38.2] |
| GBDT Shelf-Aware (이 환경) | 672.50 ± 4.78 | - | - |
| 기본 CBS (이 환경) | 861.84 | - | - |

학습 곡선(검증 비용, 평균 ± seed 표준편차)

| 실행 | 50 | 150 | 300 | 500 | 750 |
|---|---:|---:|---:|---:|---:|
| 기준점 있음 | 745.7 ± 5.7 | 679.9 ± 11.5 | 659.2 ± 5.0 | 648.9 ± 8.8 | 632.5 ± 6.7 |
| 기준점 없음 | 761.8 ± 8.9 | 695.0 ± 27.1 | 673.0 ± 28.4 | 650.2 ± 22.7 | 628.2 ± 3.2 |

750 collections 시점의 비용 항목과 행동(검증 기간, seed 평균)

| 정책 | 보관 | 품절 | 폐기 | 발주 고정비 | 판촉 | 용량 초과 | 발주 비율 | 판촉 비율 | fill rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RLOO-PPO, 기준점 있음 | 68.8 | 395.6 | 46.5 | 92.7 | 22.9 | 6.1 | 0.552 | 0.148 | 0.750 |
| RLOO-PPO, 기준점 없음 | 71.1 | 392.2 | 47.1 | 89.4 | 22.5 | 5.9 | 0.532 | 0.148 | 0.752 |
| GBDT Shelf-Aware | 61.9 | 406.3 | 50.8 | 107.5 | 23.9 | 22.1 | 0.640 | 0.141 | 0.743 |

### 해석

- **최종 성능은 기준점이 아니라 학습에서 나온다.** 기준점을 빼도 750 collections의 검증 비용은 같다(없음 − 있음 = −4.3 [−12.4, +3.9]). 비용 항목과 발주·판촉 비율도 거의 같고, 두 정책 모두 GBDT Shelf-Aware보다 발주 고정비와 용량 초과비가 낮다.
- 기준점은 학습 초반을 빠르게 한다. 50~300 collections에서 기준점이 있는 쪽의 비용이 14~16 낮고, 기준점이 없으면 150~500 collections에서 seed 간 편차가 23~28로 크다. 500 collections부터 두 곡선이 만난다.
- 이 비교는 결정 분포의 기준점만 뺐다. 관측 feature에 들어 있는 휴리스틱 계산(품절을 보정한 수요 추정, 이틀 뒤 예상 재고 등)은 그대로 두었다. GBDT Shelf-Aware도 같은 종류의 정보를 쓴다.

## 한계

- 검증 기간만 평가했다. 수정한 A2C로 미래 기간·새 매장 결과를 다시 내려면 70일 재학습을 해야 한다.
- A2C는 업데이트 횟수를 6~8번에서 1번으로 바꿨으므로, "편향된 반복 step"과 "collection당 총 step 크기"의 효과를 따로 나누지는 않았다. learning rate 등 다른 값도 A2C에 맞춰 튜닝하지 않았다.
- 기준점 제거는 `v2` RLOO-PPO 하나만 확인했다. Double DQN의 `hurdle_q_net`에도 같은 기준점이 있다([`dqn.py`](../../../inventory_sim/rl/dqn.py)).
- 실행 환경이 원 실험과 달라 학습 없는 정책의 비용이 0.02% 이내로 다르다(위 표). 비교는 같은 환경의 대조군과 했다.

## 파일

| 파일 | 내용 |
|---|---|
| `a2c_fullbatch/` | 수정한 A2C와 같은 환경의 기준선: `all_trials.csv`(seed·checkpoint별 지표), `telemetry_curves.json`(학습 텔레메트리) |
| `a2c_old_rerun/` | 수정 전 A2C(`d4db74d`)를 같은 환경에서 다시 실행한 `v2` 결과와 텔레메트리 |
| `anchor_on/`, `anchor_off/` | `v2` RLOO-PPO 기준점 있음·없음의 `all_trials.csv` |
| [`run_old_a2c.py`](run_old_a2c.py) | 수정 전 A2C 재실행 스크립트 |
| [`summarize.py`](summarize.py) | 이 문서의 표를 다시 계산한다. 원 실험 값은 [`campaign_results_20261204.zip`](../campaigns/campaign_results_20261204.zip)에서 읽는다 |
