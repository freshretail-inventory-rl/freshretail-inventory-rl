<div align="center">

# FreshRetail Inventory RL

**실제 판매·품절 데이터로 배우는 재고 발주 · `promo_flag` 판촉 제어 정책**

FreshRetailNet-50K · Gymnasium · PyTorch · 강화학습개론 팀 프로젝트

[빠른 시작](#quickstart) · [실험 결과](#results) · [환경 설정](docs/environment.md) · [실험 결과와 해석](docs/experiments.md) · [W&B](https://forge.coreweave.com/wandb/shtmdgur-sogang-university/freshretail-inventory-rl)

</div>

---

## 프로젝트 주제와 목표

신선식품 매장에서 매일 얼마나 발주하고, 유통기한이 임박한 재고가 있을 때 판촉(`promo_flag`)을 실행할지를 정해 14일 총비용을 최소화하는 정책을 강화학습으로 학습한다. 비용은 보유, 품절, 폐기, 고정 발주, 보관 용량 초과, 판촉 비용의 합이다.

데이터는 딩동(Dingdong)이 공개한 [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)의 실제 판매·품절 기록이다. 품절로 관측되지 않은 수요를 경험적 베이즈 방법으로 복원하고, 이를 재생하는 재고 시뮬레이터를 만들었다([데이터 준비](docs/data.md)).

이 문제는 순차 의사결정 문제다. 오늘 발주한 상품은 2일 뒤 입고되고, 유통기한이 있는 `v1`·`v2`에서는 입고 후 3일 안에 팔지 못하면 폐기된다. 발주마다 고정 비용이 들고 보관 용량을 넘으면 비용이 추가된다. 따라서 오늘의 발주량과 판촉 여부가 며칠 뒤의 재고와 비용을 바꾼다. 강화학습 정책은 14일 누적 비용을 직접 최적화한다. 주 비교 대상인 GBDT Shelf-Aware는 수요를 예측한 뒤 발주 규칙을 정하는 predict-then-optimize 방식이다.

```mermaid
flowchart LR
    A[실제 판매 · 품절 기록] --> B[학습 기간 내 수요 복원 · 판촉 lift 추정]
    B --> C[v0 / v1 / v2 재고 시뮬레이터]
    C --> D[Hindsight Oracle · CBS · GBDT · RL 6종]
    D --> E[검증 기간 · 미래 기간 · 새 매장 평가]
```

## 문제 설정 (`v0` / `v1` / `v2`)

시나리오는 매장 하나와 SKU 하나의 연속 14일이다. 여러 매장과 SKU에서 정책 하나를 공유해 학습한다. `v0`에서 시작해 신선식품의 특성을 단계적으로 더했다.

| 항목 | `v0` (결정론적 수요) | `v1` (신선식품 조건) | `v2` (판촉 추가) |
|---|---|---|---|
| state | 현재 재고, 입고 예정량, 최근 7일 판매·기말 재고·품절 여부, 상품 대분류, 남은 일수, 오늘~모레 요일·휴일·할인·행사 | + 재고 연령별 수량, 최근 7일 폐기량·판촉 여부 | `v1`과 같음 |
| action | 발주량 0~40 (`Discrete(41)`) | 발주량 0~40 (`Discrete(41)`) | 발주량 × `promo_flag` (`Discrete(82)`) |
| reward | −(일별 비용). 보유 1, 품절 9 | + 폐기 12, 고정 발주 12, 용량(50) 초과 12 | + 판촉 고정 2, 판촉 판매 단위당 1.2(당일 입고분은 0.25배) |
| 유통기한 / 출고 순서 | 없음 / FIFO | 3일 / LIFO 비율 0.75 | 3일 / 판촉 시 LIFO 비율 0.10 |
| 수요 | 복원 수요 재생 | + 가우시안 노이즈(std 0.15) | + 판촉 시 카테고리별 수요 증가 |

- 입고 지연(lead time)은 2일이며, 마지막 2일은 발주가 0으로 고정된다(`v2`에서 판촉은 선택 가능).
- 평가 지표는 14일 총비용이다. 평가 시나리오 512개를 seed 43으로 한 번 추출하고, 모든 정책이 같은 시나리오와 같은 수요 노이즈(common random numbers)로 평가받는다. 값이 낮을수록 좋다.
- 상세 정의는 [환경과 평가 설정](docs/environment.md)에 있다.

## 방법

| 구성 | 내용 | 코드 |
|---|---|---|
| RL 알고리즘 6종 | RLOO-PPO, GRPO, PPO-MC, PPO-GAE, Double DQN, A2C. 발주 여부와 발주량을 나누어 고르는 hurdle 정책(`hurdle_mlp`, `hurdle_q_net`) | [`inventory_sim/rl/`](inventory_sim/rl/registry.py) · [학습과 평가](docs/training.md) |
| 비교 정책 | 기본 CBS(capped base-stock), Perishable CBS, GBDT 3종(Naive, Tuned, Shelf-Aware), 미래 수요를 아는 Hindsight Oracle(MILP) | [`baselines.py`](inventory_sim/baselines.py) · [`ml_baselines.py`](inventory_sim/ml_baselines.py) · [`oracle.py`](inventory_sim/oracle.py) |
| 평가 구간 | 검증 기간(57~70일, 1~49일로 학습), 미래 기간(78~91일, 1~70일로 재학습), 새 매장(78~91일, 학습에 쓰지 않은 매장 135개) | [환경과 평가 설정](docs/environment.md) |
| 통계 | 학습 seed 5개(42~46)의 평균과 Welch 95% 구간 | [`seed_confidence_intervals.py`](scripts/seed_confidence_intervals.py) |

<a id="results"></a>

## 실험 결과

**공통 조건:** `hurdle_mlp` / `hurdle_q_net` (hidden 128), 750 collections × 64 episodes(collection은 episode 64개를 모아 한 번 업데이트하는 단위), group size 8, learning rate 1.5e-3과 cosine 스케줄, 평가 시나리오 512개, 학습 seed 5개 평균.

| 프리셋 · 평가 구간 | Hindsight Oracle (MILP) | 최고 RL | GBDT Shelf-Aware | 기본 CBS | 튜닝 휴리스틱 | 기본 CBS 대비 절감 | 튜닝 휴리스틱 대비 절감 | GBDT Shelf-Aware 대비 절감 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0` 검증 기간 | 174.55 | 371.84 ± 3.19 (GRPO) | **366.36** ± 4.11 | 616.44 | 420.64 | 39.7% | 11.6% | −1.5% |
| `v0` 미래 기간 | 226.08 | **437.33** ± 6.93 (GRPO) | 441.53 ± 2.34 | 750.01 | 474.18 | 41.7% | 7.8% | 1.0% |
| `v0` 새 매장 | 218.97 | **432.51** ± 5.29 (GRPO) | 433.75 ± 8.95 | 731.49 | 475.93 | 40.9% | 9.1% | 0.3% |
| `v1` 검증 기간 | 333.57 | **665.51** ± 5.13 (RLOO-PPO) | 694.37 ± 6.69 | 861.69 | 753.89 | 22.8% | 11.7% | 4.2% |
| `v1` 미래 기간 | 374.56 | **745.40** ± 7.05 (RLOO-PPO) | 759.94 ± 5.32 | 1006.48 | 849.81 | 25.9% | 12.3% | 1.9% |
| `v1` 새 매장 | 377.95 | **746.41** ± 7.17 (RLOO-PPO) | 769.41 ± 7.11 | 991.12 | 851.60 | 24.7% | 12.4% | 3.0% |
| `v2` 검증 기간 | 326.76 | **630.54** ± 5.03 (RLOO-PPO) | 672.55 ± 7.12 | 861.69 | 723.13 | 26.8% | 12.8% | 6.2% |
| `v2` 미래 기간 | 369.43 | **714.34** ± 6.33 (RLOO-PPO) | 733.38 ± 5.93 | 1006.48 | 805.84 | 29.0% | 11.4% | 2.6% |
| `v2` 새 매장 | 371.22 | **715.90** ± 3.77 (RLOO-PPO) | 744.23 ± 7.30 | 991.12 | 815.57 | 27.8% | 12.2% | 3.8% |

표의 값은 원 실험(로컬 M5)의 학습 seed 5개 평균이고, ± 뒤 값은 seed 간 표준편차다. Hindsight Oracle, 기본 CBS, 튜닝 휴리스틱은 학습 seed와 무관해 표준편차가 없다. 최고 RL은 프리셋마다 검증 기간 비용이 가장 낮은 알고리즘이다. 튜닝 휴리스틱은 CBS·Perishable CBS의 배수를 학습 구간 사례로만 골랐을 때 둘 중 비용이 낮은 정책이다(`v0` CBS ×4.75, `v1`·`v2` Perishable CBS ×3.75~×4, [튜닝 상세](docs/results/cbs-tuning-20261206/README.md)). 절감률은 (비교 정책 비용 − 최고 RL 비용) / 비교 정책 비용이다.

> **핵심 결론:** 유통기한·고정 발주비·보관 용량이 있는 `v1`·`v2`에서는 RLOO-PPO의 평균 비용이 검증 기간·미래 기간·새 매장 모두에서 GBDT Shelf-Aware와 튜닝 휴리스틱보다 낮다. 원 실험에서 RLOO-PPO − GBDT Shelf-Aware의 Welch 95% 구간은 6개 구간 모두 0 미만이다(`v2` 검증 기간 630.54 vs 672.55, 미래 기간 714.34 vs 733.38, 새 매장 715.90 vs 744.23. 미래 기간 차이 −19.0 [−28.0, −10.1], [구간 계산](docs/results/campaigns/seed_ci_vs_gbdt_sa_20261204.json)). 다른 서버에서 전체를 다시 실행한 [독립 재현](docs/results/reproduction-20261206/README.md)에서도 6개 구간 모두 0 미만이지만, `v2` 미래 기간은 −18.4 [−36.4, −0.4]로 0에 가깝다. 결정론적 수요의 `v0`에서는 최고 RL과 GBDT Shelf-Aware의 비용 차이가 2% 이내다.

![알고리즘별 단계별 검증 학습 곡선](docs/assets/fig1_step_learning_curves.png)

| 추가 분석 | 요약 |
|---|---|
| [실험 결과와 해석](docs/experiments.md) | 알고리즘 비교, 요인 분해(환경 요소를 하나씩 더한 비교), 학습 텔레메트리, 일별 행동 분석, 토의 |
| [하이퍼파라미터 비교](docs/results/hparam-sweep-20261206/README.md) | `v2` RLOO-PPO에서 learning rate 4개 × group size 4개를 검증 기간으로 비교 |
| [발주 방식 비교](docs/results/ordering-behavior-20261207/README.md) | `v2` RLOO-PPO와 GBDT Shelf-Aware의 발주 횟수·1회 발주량·비용 항목 비교. RLOO-PPO는 발주를 묶어 고정 발주비를 줄이고 용량 초과를 줄인다 |
| [튜닝 휴리스틱](docs/results/cbs-tuning-20261206/README.md) | 배수를 튜닝한 CBS·Perishable CBS와의 비교. 튜닝 후에도 RLOO-PPO의 비용이 모든 프리셋과 평가 구간에서 낮다 |
| [독립 재현과 seed 구간](docs/results/reproduction-20261206/README.md) | 다른 서버에서 전체 캠페인을 다시 실행한 결과와 학습 seed 5개의 Welch 95% 구간. `v2` 미래 기간 RLOO-PPO − GBDT Shelf-Aware = −18.4 [−36.4, −0.4]. 학습 seed 15개 민감도 분석 포함 |
| [학습량 비교](docs/results/budget-1500-20261207/README.md) | 6개 알고리즘을 1500 collections로 다시 학습. 정책 경사 4종의 검증 비용이 평균 2.1% 낮아지고 알고리즘 순위는 같다 |
| [A2C 수정과 기준점 제거](docs/results/a2c-anchor-checks-20261207/README.md) | A2C를 collection당 1회 전체 배치 업데이트로 고치자 같은 환경에서 `v2` 검증 비용이 1086.8 ± 360.3에서 699.7 ± 11.0으로 안정됐다. `v2` RLOO-PPO에서 휴리스틱 발주량 기준점을 빼도 검증 비용은 같았다(628.2 vs 632.5, 차이 −4.3 [−12.4, +3.9]) |

## 토의 및 결론

- RL의 이점은 고정 발주비, 보관 용량, 유통기한, 판촉처럼 오늘의 결정이 며칠 뒤 비용에 영향을 주는 요소가 있을 때 커진다. 결정론적 수요의 `v0`에서는 GBDT Shelf-Aware와 비슷하고, 고정 발주비와 용량을 더한 단계부터 RL의 비용이 분명히 낮아진다([요인 분해](docs/experiments.md)).
- RLOO-PPO와 GRPO처럼 같은 시나리오에서 모은 episode끼리 비교해 advantage를 구하는 알고리즘이 가장 낮은 비용을 냈다. 다만 이 두 알고리즘만 같은 시나리오·같은 수요 노이즈로 episode를 8개씩 묶어 수집하므로, 이 차이가 critic 없는 advantage 계산 때문인지 묶음 수집 때문인지는 분리하지 않았다.
- 정책의 발주량 분포는 휴리스틱 발주량을 기준점으로 시작하지만, 기준점을 빼고 학습해도 `v2` 검증 비용은 같았다([기준점 제거 비교](docs/results/a2c-anchor-checks-20261207/README.md#2-휴리스틱-기준점anchor-제거)). 기준점은 학습 초반을 빠르게 할 뿐이고, 최종 성능은 학습에서 나온다.
- 개선 방향은 더 긴 학습(1500 collections에서 검증 비용 평균 2.1% 감소)과 알고리즘별 hyperparameter 튜닝이다. 상세 토의는 [실험 결과와 해석](docs/experiments.md)에 있다.

<a id="quickstart"></a>

## 빠른 시작

Python **3.12** 환경(`torch`, `scikit-learn`, `scipy`, `matplotlib`)에서 CPU 전체 회귀 테스트 및 로컬 멀티코어 학습·평가를 확인했다.

```bash
git clone https://github.com/freshretail-inventory-rl/freshretail-inventory-rl.git
cd freshretail-inventory-rl

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rl.txt

# 단위·회귀 테스트 60개 실행 (CUDA 전용 1개는 CPU 환경에서 건너뜀)
OMP_NUM_THREADS=1 PYTHONPATH=. python -m unittest discover -s tests -v
```

데이터 준비: 원본을 내려받아 처리본, 매장 분할, 49일·70일 경계 리플레이를 만든다([데이터 준비](docs/data.md)).

```bash
mkdir -p data/raw/freshretailnet-50k/data
for f in train eval; do
  curl --fail --location \
    https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/$f.parquet \
    --output data/raw/freshretailnet-50k/data/$f.parquet
done
PYTHONPATH=. python -m scripts.build_processed_dataset
PYTHONPATH=. python -m scripts.build_inventory_replay --fit-days 49
PYTHONPATH=. python -m scripts.build_inventory_replay --fit-days 70
```

```bash
# 1) 휴리스틱 + GBDT + Hindsight Oracle 평가
OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.eval_inventory_sim \
  data/processed/inventory_replay_49.parquet \
  --stage validation --preset v2 --calibrate-promo-lifts --include-ml --limit 512 --seed 43

# 2) RLOO-PPO 단일 학습 (짧은 확인용, 250 collections)
OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.train_inventory_ppo \
  data/processed/inventory_replay_49.parquet \
  --preset v2 --algo rloo_ppo --arch hurdle_mlp --hidden-size 128 --group-size 8 \
  --calibrate-promo-lifts --updates 250 --episodes-per-update 64 --learning-rate 1.5e-3 \
  --output runs/v2-rloo-hurdle-seed42.pt

# 3) 결과표와 같은 설정(750 collections)의 전체 캠페인 + 요인 분해 + 그래프 생성
PYTHONPATH=. python scripts/run_local_campaign.py \
  --replay-49 data/processed/inventory_replay_49.parquet \
  --replay-70 data/processed/inventory_replay_70.parquet \
  --updates 750 --include-ablation --output-dir runs/optimized_rl_campaign
PYTHONPATH=. python scripts/plot_campaign_diagnostics.py \
  --campaign-dir runs/optimized_rl_campaign --docs-assets-dir docs/assets
```

### 학습된 모델

최종 모델 90개(6개 알고리즘 × 3개 프리셋 × 학습 seed 5개, 1~70일 학습)를 [GitHub Release `final-models-20261206`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/releases/tag/final-models-20261206)에 올렸다. 이 모델은 [독립 재현](docs/results/reproduction-20261206/README.md)의 미래 기간·새 매장 결과를 그대로 낸다. 위 결과표는 원 실험(로컬 8코어 M5)의 값이며, 학습이 없는 정책은 두 실행에서 같고 RL은 seed별 값이 조금 다르다(`v2` RLOO-PPO 미래 기간 714.34 vs 714.98). 캠페인을 실행하면 `<output-dir>/models/<단계>/<프리셋>/<알고리즘>_seed<seed>.pt` 형식으로 모델이 저장된다.

```bash
curl -LO https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/releases/download/final-models-20261206/final-models-refit70.tar.gz
tar xzf final-models-refit70.tar.gz
```

```python
from inventory_sim.rl.checkpoint import load_policy

policy, encoder = load_policy("refit_70/v2/rloo_ppo_seed42.pt")  # 평가 모드 정책 + 학습 때의 관측 인코더
```

## 문서 구성

| 주제 | 문서 |
|---|---|
| 데이터 출처, 전처리, 파일 해시 | [데이터 준비](docs/data.md) |
| state·action·reward, 프리셋, 학습·평가 구간 | [환경과 평가 설정](docs/environment.md) |
| RL 알고리즘, hyperparameter, 실행 명령 | [학습과 평가](docs/training.md) |
| 결과, 알고리즘 비교, 요인 분해, 행동 분석, 토의 | [실험 결과와 해석](docs/experiments.md) |
| 언어 모델 Kev-4B를 발주 정책으로 호출하는 연결 점검(성능 비교 제외) | [Kev 연결](docs/kev.md) |
| 보고서 발표 자료(HTML·PPTX·PDF)와 생성·편집 방법 | [보고서 발표 자료](docs/report/README.md) |
