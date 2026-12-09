# `v1` 추가 대조 실험

두 실험은 초기 학습률 `1.5e-3`, `hurdle_mlp`(은닉층 크기 128), 수집 750회(회당 에피소드 64개), 학습 시드 42~46을 사용했다. 각 실험에서는 정책마다 같은 평가 시나리오 512개(선택 시드 43)의 평균 14일 총비용을 비교했다. 아래 표의 대조군은 해당 실험과 함께 실행한 정책이다. 알고리즘별로 튜닝한 대표 결과와 배포 모델은 [최종 캠페인](../main-20261208/README.md)에 있다.

## PPO-GAE·PPO-MC에 묶음 수집 적용

1~49일로 학습하고 57~70일 검증 기간에 평가했다. PPO-GAE와 PPO-MC의 어드밴티지 계산과 PPO 업데이트를 유지한 채, RLOO-PPO와 같이 한 시나리오와 수요 노이즈를 공유하는 에피소드 8개를 묶어서 수집했다. 대조군 PPO는 에피소드별로 시나리오와 수요 노이즈를 독립으로 뽑았다. 같은 실험의 RLOO-PPO 평균 비용은 **668.0**이다.

| 정책 | 기본 수집 비용 | 묶음 수집 비용 | 묶음 − 기본 (Welch 95% 구간) | 묶음 − RLOO-PPO (Welch 95% 구간) |
|---|---:|---:|---:|---:|
| PPO-GAE | 682.2 | 692.4 | +10.2 [+3.9, +16.4] | +24.4 [+12.3, +36.5] |
| PPO-MC | 692.7 | 705.0 | +12.3 [−2.3, +26.8] | +37.0 [+23.3, +50.7] |

묶음 수집을 적용한 PPO-GAE와 PPO-MC의 평균 비용은 같은 방식으로 수집한 RLOO-PPO보다 각각 24.4, 37.0 높았다. 이 설정에서 수집 방식을 맞춰도 비용 차이가 남았다. 정책 간 어드밴티지 계산과 가치 추정 방식이 함께 달라 각 요소의 효과는 별도로 추정하기 어렵다. [PPO 시행별 결과](grouped_trials.csv)

## 43~56일 추가 평가

1~35일 자료로 학습한 RLOO-PPO, GRPO, GBDT Shelf-Aware를 43~56일에 평가했다. 시나리오 512개는 학습 매장 중 311개에 속한다. GBDT의 정책 설정은 해당 학습 구간에서 고른 시나리오 48개로 조정했다. 같은 실험의 GBDT Shelf-Aware 평균 비용은 **686.5**다.

| 정책 | 평균 비용 | RL − GBDT Shelf-Aware | 95% 구간 |
|---|---:|---:|---:|
| RLOO-PPO | 675.2 | −11.3 | [−25.7, +3.1] |
| GRPO | 684.5 | −2.1 | [−15.4, +11.3] |

두 RL 정책의 평균 비용은 낮았지만 두 신뢰구간 모두 0을 포함해 이 조건에서는 비용 우위를 확정하기 어렵다. 구간은 학습 시드별 평균 비용 차이의 Welch 분산과 같은 평가 시나리오에서 구한 비용 차이의 매장 군집 분산을 합쳐 계산했다. 주 캠페인은 1~70일로 재학습해 78~91일을 평가했다. 주표의 Welch 구간은 시나리오 512개를 고정하고 학습 시드 변동만 반영하며, 매장과 시드를 함께 재표집한 구간도 별도로 보고했다. 두 방법 모두 평가 날짜는 78~91일로 고정했다. [주 캠페인의 매장·시드 재표집 결과](../main-20261208/README.md#매장과-학습-시드를-다시-뽑은-결과) · [시행별 비용](early_trials.csv) · [시나리오별 비용](early_case_costs.csv.gz)

## 다시 실행

평가 목록, 평가 시드, 리플레이 SHA-256, GBDT 튜닝 시나리오는 [평가 매니페스트](eval_manifest.json)에 기록했다. 저장소 루트에서 아래 명령으로 실험 전체를 다시 실행하면 두 CSV의 실행 시간(`wall_seconds`)을 제외한 모든 값, 시나리오별 비용, 매니페스트가 같게 나온다(AMD EPYC 74F3, 35 workers, 약 4분).

```bash
PYTHONPATH=. python -m scripts.build_inventory_replay --fit-days 35
OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.run_v1_controls \
  --replay-49 data/processed/inventory_replay_49.parquet --replay-35 data/processed/inventory_replay_35.parquet \
  --workers 35 --output-dir runs/v1_controls
```

출력 폴더의 `grouped_trials.csv`, `early_trials.csv`, `early_case_costs.csv.gz`, `eval_manifest.json`이 이 폴더의 파일과 같은 형식이다. 아래 명령은 이 폴더의 기록에서 두 표의 평균과 신뢰구간을 다시 계산한다.

```bash
PYTHONPATH=. python docs/results/v1-controls-20261208/summarize.py
```
