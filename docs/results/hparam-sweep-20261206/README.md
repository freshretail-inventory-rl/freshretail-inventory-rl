# 하이퍼파라미터 비교: `v2` RLOO-PPO (2026-12-06)

> 이전 실행 기록: 2026-12-08 판촉 lift 수정과 알고리즘별 hyperparameter 튜닝 이전의 결과다. 현재 결과는 [최종 캠페인](../main-20261208/README.md)에 있다.

최종 캠페인의 RLOO-PPO 설정(learning rate 1.5e-3, group size 8)을 기준으로 두 값을 바꾸면 비용이 어떻게 달라지는지 비교했다. 평가는 검증 기간(57~70일)으로만 했고, 미래 기간과 새 매장은 사용하지 않았다.

## 실행 조건

| 항목 | 값 |
|---|---|
| 알고리즘 · 프리셋 | RLOO-PPO (`hurdle_mlp`) · `v2` |
| 비교한 값 | 학습률 `5e-4, 1.5e-3, 3e-3, 6e-3` × group size `2, 4, 8, 16` (16개 조합) |
| 학습 seed | 42, 43, 44 (조합당 3개, 총 48개 작업) |
| 고정한 값 | 최종 캠페인과 동일: hidden 128, 750 collections × 64 episodes(collection 1회는 episode 64개를 수집하고 그 데이터로 policy를 update하는 한 주기), minibatch 256, cosine 학습률·entropy 스케줄 |
| 학습 · 평가 | train 매장 1~49일 학습, 검증 512개 시나리오(선택 seed 43) |
| 데이터 · 환경 | [독립 재현](../reproduction-20261206/README.md)과 같은 리플레이·패키지·서버 |

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 python -m scripts.sweep_rl_hparams \
  --replay-49 data/processed/inventory_replay_49.parquet --workers 48 \
  --output runs/hparam_sweep_v2/v2_rloo_ppo_lr_group.json
PYTHONPATH=. python -m scripts.plot_hparam_sweep \
  runs/hparam_sweep_v2/v2_rloo_ppo_lr_group.json --reference-cost 672.55 \
  --output docs/assets/hparam_sweep_v2_rloo_ppo.png
```

각 작업은 캠페인의 RL 학습 함수(`run_local_campaign._run_rl_job`)를 그대로 실행한다. 캠페인 설정(1.5e-3, 8)의 seed 42~44 결과(632.48, 634.11, 644.65)는 [독립 재현](../reproduction-20261206/README.md)의 같은 seed 결과와 비트 단위로 같았다.

## 결과

750 collections 시점의 검증 비용이다. seed 3개의 평균이며 괄호는 95% t-구간이다. 낮을수록 좋다. 참고로 같은 검증 사례에서 GBDT Shelf-Aware는 672.55다.

| 학습률 \ group size | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| 5e-4 | 679.4 [664.6, 694.2] | 670.9 [657.5, 684.3] | 658.9 [644.5, 673.3] | 671.1 [659.2, 683.0] |
| 1.5e-3 | 642.4 [598.8, 685.9] | 634.9 [629.4, 640.5] | **637.1 [620.7, 653.5]** (캠페인 설정) | 655.3 [622.3, 688.2] |
| 3e-3 | 635.0 [629.3, 640.7] | **627.4 [625.1, 629.8]** (최저) | 633.8 [629.0, 638.7] | 648.8 [623.8, 673.8] |
| 6e-3 | 639.5 [616.8, 662.2] | 633.6 [610.2, 656.9] | 631.9 [615.4, 648.4] | 649.7 [633.5, 665.9] |

![학습률·group size별 검증 비용](../../assets/hparam_sweep_v2_rloo_ppo.png)

## 해석

- **학습률이 가장 큰 영향을 준다.** 5e-4에서는 모든 group size가 658.9~679.4로, 1.5e-3 이상의 627.4~655.3보다 비용이 높다. 원인은 5e-4가 750 collections 안에 학습을 끝내지 못한 데 있다. 학습량을 3배인 2,250 collections로 늘린 추가 실행(cosine 스케줄도 2,250 collections 기준, seed 42~44)에서 5e-4·group size 8의 비용은 750, 1,500, 2,250 collections에서 648.6, 628.5, 617.9로 계속 낮아졌고, 같은 조건의 3e-3·group size 4(612.8)에 가까워졌다.
- group size 16은 1.5e-3 이상의 학습률에서 같은 학습률의 group size 4·8 평균보다 비용이 17.0~19.3 높다(예: 3e-3에서 648.8 vs 627.4·633.8). 한 번에 수집하는 64개 episode를 같은 시나리오 16개씩 묶으므로, update마다 서로 다른 시나리오가 64/16 = 4개뿐이다(group size 8은 8개, 4는 16개). 그래서 update 방향이 그 4개 시나리오에 따라 크게 바뀐다. 초기화한 policy에서 64개 episode 배치마다 actor gradient를 구하면 배치 간 평균 cosine 유사도가 group size 16에서 0.281·0.287(초기화 seed 42·43)로 group size 8의 0.361·0.407보다 낮다. 학습량을 2,250 collections로 늘려도 3e-3·group size 16은 637.9로 3e-3·group size 4의 612.8보다 높으므로, 학습이 느린 것만으로는 이 차이를 설명할 수 없다.
- group size 2에서는 advantage가 비용 차이의 크기를 담지 못한다. RLOO-PPO의 advantage는 각 episode의 reward-to-go에서 같은 group 나머지 episode의 평균을 빼고 group 표준편차로 나눈 값이다([`inventory_sim/rl/advantages.py`](../../../inventory_sim/rl/advantages.py)). group size 2에서 두 episode의 reward-to-go를 x₁, x₂라 하면 이 값은 (x₁ − x₂) / (|x₁ − x₂| / 2) = ±2가 되고, 배치 정규화 후에도 0이 아닌 값의 절댓값이 모두 같다. 따라서 advantage에는 두 episode 중 어느 쪽 비용이 낮았는지를 나타내는 부호만 남는다. 초기화한 policy에서 actor gradient의 배치 간 평균 cosine 유사도는 group size 2에서 0.155로 group size 4의 0.340보다 낮고, 표준편차로 나누지 않으면 0.183으로 올라간다. 3e-3에서 group size 2 − group size 4 = +7.6, Welch 95% 구간 [+2.7, +12.5]다.
- 최저 조합은 내부에 있다. 3e-3·group size 4(627.4)가 가장 낮고, 학습률을 6e-3으로 올리거나 group size를 2로 줄이면 다시 높아진다. 비교 범위의 가장자리에 최적값이 걸리지 않았다.
- 캠페인 설정은 최저 조합과 구분되지 않는다. 최저 조합 − 캠페인 설정 = −9.6, Welch 95% 구간 [−25.6, +6.3]으로 0을 포함한다. 캠페인 설정은 비용이 낮은 영역(학습률 1.5e-3~6e-3, group size 2~8)에 있으며, seed 3개로는 최저 조합보다 나쁘다고 말할 수 없다.

## 한계

- 조합마다 seed가 3개라 구간이 넓다. 특히 group size 2와 16에서 seed 간 차이가 크다.
- 학습률과 group size 외의 값(clip, entropy, 학습량)은 고정했다.
- 이 결과로 설정을 바꾸면 70일 재학습과 78~91일 평가를 새 설정으로 다시 해야 한다.

## 파일

| 파일 | 내용 |
|---|---|
| `v2_rloo_ppo_lr_group.json` | 실행 설정, 조합·checkpoint별 요약(평균, 표준편차, 95% 구간), 작업별 지표 |
| 분석 서버 `runs/analysis/sweep-why/` (저장소에 포함하지 않음) | 해석에 쓴 2,250 collections 추가 실행(`long_*.json`)과 actor gradient 비교(`grad_*.json`) |
