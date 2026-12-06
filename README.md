<div align="center">

# FreshRetail Inventory RL

**실제 판매·품절 데이터로 배우는 재고 발주 · `promo_flag` 판촉 제어 정책**

FreshRetailNet-50K · Gymnasium · PyTorch · 강화학습개론 팀 프로젝트

[빠른 시작](#quickstart) · [실험 결과](#results) · [진행 현황·향후 과제](docs/progress.md) · [환경 사양](docs/environment.md) · [W&B](https://forge.coreweave.com/wandb/shtmdgur-sogang-university/freshretail-inventory-rl)

</div>

---

## 무엇을 해결하나요?

**“유통기한·LIFO 소비·고정 발주비·보관 상한·수요 불확실성이 동시에 존재하는 신선식품 매장에서, 매일 얼마나 발주하고 언제 임박 상품 판촉(`promo_flag`)을 켜야 14일 총비용을 최소화할 수 있을까?”**

딩동(Dingdong)이 공개한 [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)의 판매·품절 기록에서 경험적 베이즈 수요를 복원하고, 동일한 시나리오와 공통 난수(CRN) 아래 휴리스틱, 공정 튜닝 지도학습 GBDT 베이스라인, 6종의 강화학습(RL) 알고리즘, 그리고 정확한 MILP 사후 하한(Hindsight Oracle)을 비교한다.

```mermaid
flowchart LR
    A[실제 판매 · 품절 기록] --> B[학습 기간 내 수요 복원 & lift 보정]
    B --> C[v0 / v1 / v2 재고 MDP 시뮬레이터]
    C --> D[Oracle · CBS · GBDT ML · 6종 RL]
    D --> E[Validation · Final Future · Unseen Stores]
```

---

## 진행 현황

| 단계 | 수행한 내용 | 관련 자료 |
|---|---|---|
| 데이터 | 매장 분할, 경험적 베이즈 수요 복원, 49/70일 경계 리플레이 생성 | [데이터 준비](docs/data.md) |
| 환경 (`v0`→`v2`) | 결정론적 `v0` + 유통기한 코호트·LIFO 혼합출고·고정비·가우시안 노이즈(`v1`) + `promo_flag` 판촉 제어(`v2`) | [환경과 평가 계약](docs/environment.md) |
| 기준선 & Oracle | 고정 발주, CBS, Perishable CBS, Fair Tuned GBDT ML, MILP Hindsight Oracle | [`baselines.py`](inventory_sim/baselines.py) · [`ml_baselines.py`](inventory_sim/ml_baselines.py) · [`oracle.py`](inventory_sim/oracle.py) |
| 플러그앤플레이 RL | `RLOO-PPO`, `GRPO`, `PPO-MC`, `PPO-GAE`, `Double DQN`, `A2C` + 구조화된 `(s,S)` `hurdle_mlp`/`hurdle_q_net` & Cosine 스케줄 | [`inventory_sim/rl/`](inventory_sim/rl/registry.py) · [실행 안내](docs/training.md) |
| 모델 연결 | Kev-4B의 공개 관측 입력·41개 선택지·실패 처리 스모크 | [Kev 안내](docs/kev.md) |
| 최종 최적화 & 분석 | 5개 seed(`42..46`) 512개 시나리오 캠페인, 요인 분해(`S0`→`S4`), RL 최적화 전후 비교, 텔레메트리·일별 행동 그래프 | [실험과 해석](docs/experiments.md) · [진행 이력](docs/progress.md) |

**코드와 결과의 범위:** `RLOO-PPO`, `Trajectory GRPO`, `PPO-MC`, `PPO-GAE`, `Double DQN`, `A2C` 모두 이 저장소에 학습·추론 코드와 단위 테스트가 포함되어 있으며, 동일 코드로 검증(`validation`), 미래 기간(`final`), 신규 매장(`unseen`) 평가를 전부 실행했다.

<a id="results"></a>

## 최종 실험 결과 요약 (`v0` / `v1` / `v2` · 5 Seeds × 512 Scenarios)

**공통 조건:** `hurdle_mlp` / `hurdle_q_net` (`hidden_size=128`, 스케일·여유용량·잔여일 인코더, Cosine LR/Entropy 스케줄링), `750 collections × 64 episodes` (`group_size=8`), 평가 **512개 시나리오** (선택 seed `43`, CRN 짝지어 평가), 5개 학습 seed(`42..46`) 평균.

| 프리셋 · 평가 구간 | Hindsight Oracle (MILP) | Best RL (`RLOO-PPO` / `GRPO`) | Best Fair ML (`GBDT Shelf-Aware`) | 기본 CBS | 튜닝 휴리스틱 | Best RL vs CBS ↓ | Best RL vs 튜닝 휴리스틱 ↓ | Best RL vs Fair ML ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v0` Validation (57–70)** | 174.55 | 371.84 (`GRPO`) | **366.36** | 616.44 | 420.64 | +39.7% | +11.6% | −1.5% *(승률 60.7%)* |
| **`v0` Unseen Stores (78–91)** | 218.97 | **432.51** (`GRPO`) | 433.75 | 731.49 | 475.93 | **+40.9%** | +9.1% | **+0.3%** |
| **`v1` Validation (57–70)** | 333.57 | **665.51** (`RLOO-PPO`) | 694.37 | 861.69 | 753.89 | **+22.8%** | +11.7% | **+4.2%** |
| **`v1` Unseen Stores (78–91)** | 377.95 | **746.41** (`RLOO-PPO`) | 769.41 | 991.12 | 851.60 | **+24.7%** | +12.4% | **+3.0%** |
| **`v2` Validation (57–70)** | 326.76 | **630.54** (`RLOO-PPO`) | 672.55 | 861.69 | 723.13 | **+26.8%** | +12.8% | **+6.2%** *(승률 75.6%)* |
| **`v2` Final Future (78–91)** | 369.43 | **714.34** (`RLOO-PPO`) | 733.38 | 1006.48 | 805.84 | **+29.0%** | +11.4% | **+2.6%** |
| **`v2` Unseen Stores (78–91)** | 371.22 | **715.90** (`RLOO-PPO`) | 744.23 | 991.12 | 815.57 | **+27.8%** | +12.2% | **+3.8%** *(승률 68.2%)* |

**튜닝 휴리스틱**은 CBS·Perishable CBS의 배수를 학습 구간 사례로만 골랐을 때 두 정책 중 비용이 낮은 쪽이다(`v0`은 CBS ×4.75, `v1`·`v2`는 Perishable CBS ×3.75~×4). 학습이 없는 정책이라 원 실험과 독립 재현에서 값이 같다. 공식 기준선은 기본 CBS(×3)로 유지한다([튜닝 상세](docs/results/cbs-tuning-20261206/README.md)).

> **핵심 결론:** 환경·보상은 그대로 두고 RL 정책 분포(`(s, S)` Hurdle-Gaussian + 잔차), 상태 스케일·여유 용량 앵커링, `group_size=8`, learning rate·Cosine 스케줄, 학습 예산을 함께 조정한 결과, **`RLOO-PPO`는 `v1`·`v2`의 검증·미래·신규 매장 6개 구간 모두에서 휴리스틱과 공정 튜닝 GBDT Shelf-Aware보다 평균 비용이 낮았다** (`v2` 기준 검증 `630.54` vs `672.55`, 미래 `714.34` vs `733.38`, 신규 매장 `715.90` vs `744.23`). 학습 seed 5개의 Welch 95% 구간도 6개 구간 모두 0 미만이다. 다만 미래 기간의 우위는 작다. `v2` 미래 기간 차이는 −19.0 [−28.0, −10.1]이고, [독립 재현](docs/results/reproduction-20261206/README.md)에서는 −18.4 [−36.4, −0.4]로 상한이 0에 가깝다. `v2` 검증에서는 `PPO-MC`(`658.26`)·`PPO-GAE`(`659.46`)까지 4개 PPO 계열 알고리즘이 모두 GBDT(`672.55`)보다 낮았다.

![알고리즘별 단계별 검증 학습 곡선](docs/assets/fig1_step_learning_curves.png)

[전체 수치·RL 최적화 전후 비교·요인 분해·텔레메트리·일별 행동 분석 →](docs/experiments.md)

[학습 구간으로 배수를 튜닝한 CBS·Perishable CBS 기준선 →](docs/results/cbs-tuning-20261206/README.md): 튜닝 후에도 `RLOO-PPO`의 비용이 3개 프리셋 × 3개 평가 구간 모두에서 더 낮다 (`v2` 기준 튜닝 Perishable CBS 대비 11.3~12.7% 절감, 학습 seed 5개의 95% 구간이 모두 0 미만).

[seed 수 민감도 →](docs/results/reproduction-20261206/README.md#seed-수-민감도): `v2` RLOO-PPO와 GBDT를 학습 seed 15개로 늘리면 미래 기간 차이가 −25.9 [−34.0, −17.8]이다. seed 추가는 5개 seed 결과를 본 뒤 정했으므로 공식 표는 5개를 유지한다.

[학습량 2배(1500 collections) 비교 →](docs/results/budget-1500-20261207/README.md): 6개 RL 알고리즘을 모두 다시 학습했다. 정책 경사 4종의 검증 비용이 평균 2.1% 낮아지고, 최고 알고리즘과 순위, GBDT 대비 결론은 같다. 공식 표는 사전에 정한 750을 유지한다.

<a id="quickstart"></a>

## 빠른 시작

Python **3.12** 환경(`torch`, `scikit-learn`, `scipy`, `matplotlib`)에서 CPU 전체 회귀 테스트 및 로컬 멀티코어 학습·평가를 확인했다.

```bash
git clone https://github.com/shtmdgur/freshretail-inventory-rl.git
cd freshretail-inventory-rl

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rl.txt

# 55개 단위·회귀 테스트 실행 (CUDA 전용 1개 제외 CPU 54개 통과)
OMP_NUM_THREADS=1 PYTHONPATH=. python -m unittest discover -s tests -v
```

```bash
# 1) 휴리스틱 + Tuned GBDT ML + MILP Oracle 평가
OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.eval_inventory_sim \
  data/processed/inventory_replay_49.parquet \
  --stage validation --preset v2 --calibrate-promo-lifts --include-ml --limit 512 --seed 43

# 2) 최적화 RL 아키텍처(hurdle_mlp) 단일 학습
OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.train_inventory_ppo \
  data/processed/inventory_replay_49.parquet \
  --preset v2 --algo rloo_ppo --arch hurdle_mlp --hidden-size 128 --group-size 8 \
  --calibrate-promo-lifts --updates 250 --episodes-per-update 64 --learning-rate 1.5e-3 \
  --output runs/v2-rloo-hurdle-seed42.pt

# 3) 멀티코어 전체 최적화 캠페인 + 요인 분해 + 텔레메트리 그래프 생성
PYTHONPATH=. python scripts/run_local_campaign.py \
  --replay-49 data/processed/inventory_replay_49.parquet \
  --replay-70 data/processed/inventory_replay_70.parquet \
  --include-ablation --output-dir runs/optimized_rl_campaign
PYTHONPATH=. python scripts/plot_campaign_diagnostics.py \
  --campaign-dir runs/optimized_rl_campaign --docs-assets-dir docs/assets
```

### 학습된 모델

최종 모델 90개(6개 알고리즘 × 3개 프리셋 × 학습 seed 5개, 1~70일 학습)를 [GitHub Release `final-models-20261206`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/releases/tag/final-models-20261206)에 올렸다. 모델을 저장하며 캠페인을 다시 실행했고, 결과 882행(요인 분해 제외)이 [독립 재현](docs/results/reproduction-20261206/README.md)과 실행 시간을 뺀 모든 지표까지 같다. 따라서 이 모델들은 독립 재현의 Final Future·Unseen Stores 값을 낸다. 90개 모두 불러올 수 있고, 표본 모델 2개는 다시 평가한 비용도 캠페인 결과와 같았다. 위 결과표는 원 실험(로컬 M5)의 값이라 이 모델로 정확히 재현되지 않는다. 원 실험과 독립 재현에서 학습이 없는 정책의 값은 같지만 RL은 seed별 값이 다르다(`v2` `RLOO-PPO` 평균: Final Future 714.34 vs 714.98, Unseen Stores 715.90 vs 711.81). 캠페인을 실행하면 `<output-dir>/models/<단계>/<프리셋>/<알고리즘>_seed<seed>.pt`로 같은 형식의 모델이 저장된다.

```bash
curl -LO https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/releases/download/final-models-20261206/final-models-refit70.tar.gz
tar xzf final-models-refit70.tar.gz
```

```python
from inventory_sim.rl.checkpoint import load_policy

policy, encoder = load_policy("refit_70/v2/rloo_ppo_seed42.pt")  # 평가 모드 정책 + 학습 때의 관측 인코더
```

## 환경을 한눈에 보기 (`v0` / `v1` / `v2`)

| 항목 | `v0` (원형) | `v1` (신선식품 현실화) | `v2` (판촉 제어 확장) |
|---|---|---|---|
| 의사결정 | `order ∈ [0, 40]` | `order ∈ [0, 40]` | `(order ∈ [0, 40], promo_flag ∈ {0, 1})` (`Discrete(82)`) |
| 유통기한 / 출고 | 없음 / FIFO | 3일 코호트 / LIFO 혼합(`0.75`) | 정가 `0.75` LIFO → `promo_flag=1` 시 `0.10` (FIFO 전환) |
| 비용 구조 | 보유 `1`, 품절 `9` | + 폐기 `12`, 고정발주 `12`, 용량초과 `12` (`cap=50`) | + 행사 고정 `2`, 단위 `1.2 × (구재고 + 0.25×신규재고)` |
| 수요 확률성 | 결정론적 리플레이 | 일별 가우시안 승수(`std=0.15`) | + 카테고리 `promo_lift` 가우시안(`1.40 ± 0.25`, 기존 행사일 35% 감쇠) |
| 종료 2일 | 발주 `0` 고정 | 발주 `0` 고정 | 발주 `0` 고정, `promo_flag ∈ {0, 1}` 선택 가능 |

[전체 환경·평가 계약 →](docs/environment.md)

## 문서 구성

| 주제 | 문서 |
|---|---|
| 수행한 작업·이력·요약 | [작업 이력과 성과](docs/progress.md) |
| 데이터 출처·수요 복원·파일과 해시 | [데이터 준비와 provenance](docs/data.md) |
| 상태·행동·보상·`v0/v1/v2` 계약 | [환경과 평가 계약](docs/environment.md) |
| 6종 RL·ML·Oracle 실행 안내 | [학습과 평가](docs/training.md) |
| 최적화 결과·요인 분해·텔레메트리·행동 분석 | [실험 결과와 해석](docs/experiments.md) |
| Kev 입력·응답 검증·스모크 절차 | [Kev 연결과 스모크](docs/kev.md) |
