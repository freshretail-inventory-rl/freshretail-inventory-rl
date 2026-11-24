# 재고 RL 학습과 평가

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

검증은 57~70일의 같은 시작 상태와 수요 경로에서 학습 전 MLP, 학습 후 MLP, capped base-stock을 비교한다. MLP 평가는 최대 확률 발주를 선택한다. 학습 중에는 확률 분포에서 발주를 샘플링한다. 보고 비용은 시뮬레이터의 원래 단위다.

## 알고리즘을 바꾸는 위치

| 모듈 | 책임 |
|---|---|
| [rollout.py](../inventory_sim/rl/rollout.py) | 시나리오 ID별로 전체 에피소드를 수집한다. ID를 반복해 같은 수요 경로에서 여러 발주 궤적을 수집할 수 있다. |
| [policy.py](../inventory_sim/rl/policy.py) | 공개 관측을 텐서로 바꾸고, 41개 발주의 확률 분포와 상태 가치 추정치를 반환한다. |
| [advantages.py](../inventory_sim/rl/advantages.py) | 롤아웃을 받아 결정별 advantage와 critic 학습 타깃을 만든다. critic 없이 학습할 때는 타깃을 `None`으로 전달한다. |
| [ppo.py](../inventory_sim/rl/ppo.py) | 수집한 행동 로그 확률과 새 로그 확률을 사용해 PPO 업데이트를 수행한다. advantage 표준화 여부는 업데이트에서 지정한다. |

롤아웃 텐서의 첫 두 축은 에피소드와 발주 순서다. PPO-MC를 추가할 때는 타깃 계산을 바꾼다. Trajectory-GRPO를 붙일 때는 같은 시나리오 ID를 그룹마다 반복해 수집한 뒤, 각 그룹의 궤적 점수로 advantage를 계산한다. 같은 ID를 두 그룹에서 다시 뽑을 수 있으므로 그룹 경계는 수집 계획에서 보존한다. 별도 참조 정책에 대한 KL 항을 쓰는 변형은 업데이트 모듈에서 구현한다.

`DecisionEnv`는 12일째의 발주를 실행한 뒤 13~14일을 발주 없이 진행하고 세 날의 보상을 합쳐 반환한다. 할인율 1에서 원래 14일의 총보상이 보존된다. 일별 비용을 진단할 때는 원래 환경을 쓴다. GAE는 12개의 발주 시점을 기준으로 계산하고, 종료 뒤 가치는 0으로 둔다. 학습에 사용하는 보상은 모든 시나리오에서 동일하게 100으로 나눈다. [PPO 논문](https://arxiv.org/abs/1707.06347) · [CleanRL PPO 구현](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py)
