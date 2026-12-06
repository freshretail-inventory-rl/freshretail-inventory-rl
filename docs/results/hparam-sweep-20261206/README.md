# 하이퍼파라미터 비교: `v2` RLOO-PPO (2026-12-06)

최종 캠페인의 RLOO-PPO 설정(학습률 1.5e-3, group size 8)이 어떤 근거에서 적절한지, 두 값을 바꾸면 성능이 어떻게 달라지는지 확인했다. **검증 기간(57~70일)만 사용했다.** 최종 평가 기간(78~91일)은 평가하지 않았으므로, 이 결과로 설정을 골라도 최종 평가와 분리된다.

## 실행 조건

| 항목 | 값 |
|---|---|
| 알고리즘 · 프리셋 | RLOO-PPO (`hurdle_mlp`) · `v2` |
| 비교한 값 | 학습률 `5e-4, 1.5e-3, 3e-3, 6e-3` × group size `2, 4, 8, 16` (16개 조합) |
| 학습 seed | 42, 43, 44 (조합당 3개, 총 48개 작업) |
| 고정한 값 | 최종 캠페인과 동일: hidden 128, 750 collections × 64 episodes, minibatch 256, cosine 학습률·entropy 스케줄 |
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

- **학습률이 가장 큰 영향을 준다.** 5e-4에서는 모든 group size가 658.9~679.4로, 1.5e-3 이상보다 비용이 높다. 750 collections 안에 충분히 학습하지 못한 것으로 보인다.
- **group size 16은 일관되게 나쁘고 불안정하다.** 1.5e-3 이상의 학습률에서 16은 같은 학습률의 다른 group size보다 비용이 높고, seed 간 구간도 넓다. 한 번 수집한 64개 에피소드를 4개 그룹으로만 나누므로 그룹 수가 적은 영향으로 보인다.
- **최저 조합은 내부에 있다.** 3e-3·group size 4(627.4)가 가장 낮고, 학습률을 6e-3으로 올리거나 group size를 2로 줄이면 다시 높아진다. 비교 범위의 가장자리에 최적값이 걸리지 않았다.
- **캠페인 설정은 최저 조합과 구분되지 않는다.** 최저 조합 − 캠페인 설정 = −9.6, 95% Welch 구간 [−25.6, +6.3]으로 0을 포함한다. 캠페인 설정은 비용이 낮은 영역(학습률 1.5e-3~6e-3, group size 2~8)에 있으며, seed 3개로는 최저 조합보다 나쁘다고 말할 수 없다.

## 한계

- 조합마다 seed가 3개라 구간이 넓다. 특히 group size 2와 16에서 seed 간 차이가 크다.
- 학습률과 group size 외의 값(clip, entropy, 학습량)은 고정했다.
- 이 결과로 설정을 바꾸면 70일 재학습과 78~91일 평가를 새 설정으로 다시 해야 한다.

## 파일

| 파일 | 내용 |
|---|---|
| `v2_rloo_ppo_lr_group.json` | 실행 설정, 조합·checkpoint별 요약(평균, 표준편차, 95% 구간), 작업별 지표 |
