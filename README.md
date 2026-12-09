<div align="center">

# FreshRetail Inventory RL

실제 판매·품절 데이터로 배우는 재고 발주 · `promo_flag` 판촉 제어 정책

FreshRetailNet-50K · Gymnasium · PyTorch · 강화학습개론 팀 프로젝트

[빠른 시작](#quickstart) · [학습 모델 다운로드](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/releases/tag/final-models-20261208) · [실험 결과](#results) · [보고서 PDF](docs/report/freshretail_inventory_rl.pdf) · [보고서 PowerPoint 편집본](docs/report/freshretail_inventory_rl.pptx) · [환경 설정](docs/environment.md) · [실험 결과와 해석](docs/experiments.md) · [W&B](https://forge.coreweave.com/wandb/shtmdgur-sogang-university/freshretail-inventory-rl)

**최종 정책 설계와 튜닝에 쓰지 않은 보류 매장(`val`)에서 `v2` RLOO-PPO의 평균 14일 총비용은 GBDT Shelf-Aware보다 5.6% 낮았다(671.97 대 712.12, 78~91일).**

같은 기간 학습 매장에서는 4.6%, 새 매장(`eval`)에서는 5.9% 낮았다. 개발 중에는 이 두 집합에서 이전 정책의 성능을 확인했다. 보류 매장에서 두 정책의 비용 차이는 −40.1이었다. 시나리오 512개를 고정한 학습 시드 기준 Welch 95% 구간은 [−47.1, −33.2], 표본에 포함된 125개 매장과 학습 시드를 함께 다시 뽑은 95% 구간은 [−52.9, −27.9]였다. [매장별 변동 분석](docs/results/main-20261208/README.md#매장과-학습-시드를-다시-뽑은-결과)

</div>

---

## 프로젝트 주제와 목표

신선식품 매장에서 매일 얼마나 발주하고, 유통기한이 임박한 재고가 있을 때 판촉(`promo_flag`)을 실행할지 정하는 정책을 강화학습으로 학습한다. 목표는 14일 총비용을 최소화하는 것이다. 총비용은 재고 보유비·품절비·폐기비·고정 발주비·용량 초과비·판촉비의 합이다.

팀은 딩동(Dingdong)의 FreshRetailNet-50K 판매·품절 기록에서 수요를 복원하고, 이를 재생하는 **Gymnasium 재고 시뮬레이터를 직접 구현했다.** 매일 정책이 선택한 발주량과 판촉 여부에 따라 환경이 입고·판매·폐기·비용을 계산한다. [시뮬레이터 구현](inventory_sim/env.py) · [수요 복원 방법](docs/data.md)

공개 원본의 학습·평가 파일을 결합한 뒤, 프로젝트의 학습·검증·최종 평가에 사용할 매장과 날짜를 나눴다. [데이터셋 페이지](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) · [학습 데이터](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/train.parquet) · [평가 데이터](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/eval.parquet)

이 문제는 순차 의사결정 문제다. 오늘 발주한 상품은 2일 뒤 입고되고, 유통기한이 있는 `v1`·`v2`에서는 입고 후 3일 안에 팔지 못하면 폐기된다. 발주마다 고정 비용이 들고 보관 용량을 넘으면 비용이 추가된다. 따라서 오늘의 발주량과 판촉 여부가 며칠 뒤의 재고와 비용을 바꾼다. 강화학습 정책은 14일 누적 비용을 직접 최적화한다. 주 비교 대상인 GBDT Shelf-Aware는 수요를 예측한 뒤 발주 규칙을 정하는 predict-then-optimize 방식이다.

```mermaid
flowchart LR
    A[실제 판매 · 품절 기록] --> B[학습 기간 내 수요 복원 · 판촉 lift 추정]
    B --> C[v0 / v1 / v2 재고 시뮬레이터]
    C --> D[Hindsight Oracle · CBS · GBDT · RL 6종]
    D --> E[검증 기간에서 설정 선택 후 미래 기간 · 새 매장 · 보류 매장 평가]
```

## 문제 설정 (`v0` / `v1` / `v2`)

시나리오는 매장 하나와 SKU 하나의 연속 14일이다. 한 에피소드는 이 시나리오에서 정책을 한 번 실행한 기록이다. 여러 매장과 SKU에서 정책 하나를 공유해 학습한다. 기본 발주 환경 `v0`에 유통기한·용량·고정 발주비를 더해 `v1`을 만들고, 발주와 판촉을 함께 결정하는 `v2`를 최종 환경으로 삼았다.

| 항목 | `v0` (결정론적 수요) | `v1` (신선식품 조건) | `v2` (판촉 추가) |
|---|---|---|---|
| state | 현재 재고, 입고 예정량, 최근 7일 판매·기말 재고·품절 여부, 상품 대분류, 남은 일수, 오늘~모레 요일·휴일·할인·행사 | + 재고 연령별 수량, 최근 7일 폐기량·판촉 여부 | `v1`과 같음 |
| action | 발주량 0~40 (`Discrete(41)`) | 발주량 0~40 (`Discrete(41)`) | 발주량 × `promo_flag` (`Discrete(82)`) |
| reward | −(일별 비용). 재고 보유비 1, 품절비 9 | + 폐기비 12, 고정 발주비 12, 용량 초과비 12(보관 한도 50) | + 판촉비(고정 2, 판촉 판매 단위당 1.2, 당일 입고분은 단위당 비용의 0.25배) |
| 유통기한 / 출고 순서 | 없음 / FIFO | 3일 / LIFO 비율 0.75 | 3일 / 판촉 시 LIFO 비율 0.10 |
| 수요 | 복원 수요 재생 | + 가우시안 노이즈(std 0.15) | + 판촉 시 카테고리별 수요 증가 |

- 입고 지연(lead time)은 2일이며, 마지막 2일은 발주가 0으로 고정된다(`v2`에서 판촉은 선택 가능).
- 주 지표는 평균 14일 총비용이다. 평가 구간마다 시드 43으로 시나리오 512개를 추출하고, 모든 정책을 같은 시나리오와 수요 노이즈(common random numbers)로 평가한다. 비용은 낮을수록 좋다.
- `v2`의 `fill_rate`는 판촉 판매를 포함한 판매량과 기본 수요의 미충족량으로 계산한다. 품절을 비교할 때는 기본 수요의 미충족 수량과 품절비를 함께 본다. [환경과 평가 설정](docs/environment.md)

## 방법

| 구성 | 내용 | 코드 |
|---|---|---|
| RL 알고리즘 6종 | RLOO-PPO, GRPO, PPO-MC, PPO-GAE, Double DQN, A2C 변형. 발주 여부와 발주량을 나누어 고르는 hurdle 정책을 쓴다. A2C는 한 수집 배치를 2에포크 동안 재사용하며 정책 간 행동확률 비율로 보정하지 않는다 | [`inventory_sim/rl/`](inventory_sim/rl/registry.py) · [학습과 평가](docs/training.md) |
| 비교 정책 | 기본 CBS(capped base-stock), Perishable CBS, GBDT 3종(Naive, Tuned, Shelf-Aware), 미래 수요를 아는 Hindsight Oracle(MILP) | [`baselines.py`](inventory_sim/baselines.py) · [`ml_baselines.py`](inventory_sim/ml_baselines.py) · [`oracle.py`](inventory_sim/oracle.py) |
| 평가 구간 | 1~49일로 학습해 검증 기간(설정 선택, 57~70일)을 평가한다. 1~70일로 재학습한 뒤 미래 기간(학습 매장), 새 매장(`eval`), 보류 매장(`val`)의 78~91일을 최종 평가한다 | [환경과 평가 설정](docs/environment.md) |
| 통계 | 학습 시드 5개(42~46)의 평균과 Welch 95% 구간(비교마다 개별 구간, 다중 비교 보정 없음) | [`seed_confidence_intervals.py`](scripts/seed_confidence_intervals.py) |

<a id="results"></a>

## 실험 결과

공통 조건은 `hurdle_mlp` / `hurdle_q_net`(hidden 128), 수집 회차(collection) 750회 × 에피소드 64개, 알고리즘별 learning rate와 cosine 스케줄이다. GRPO·RLOO-PPO의 group size는 4다. 표는 평가 구간마다 시나리오 512개에서 구한 평균 14일 총비용이며, RL 값은 학습 시드 5개(42~46)의 평균이다. 괄호는 학습 시드 간 표준편차다. [최종 캠페인](docs/results/main-20261208/README.md) · [알고리즘별 설정](docs/results/main-20261208/README.md#알고리즘별-hyperparameter)

| 프리셋 · 평가 구간 | Hindsight Oracle (MILP) | 최고 RL | GBDT Shelf-Aware | 기본 CBS | 튜닝 휴리스틱 | 기본 CBS 대비 절감 | 튜닝 휴리스틱 대비 절감 | GBDT Shelf-Aware 대비 절감 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0` 검증 기간 | 174.55 | GRPO 368.29 (3.37) | 366.77 (4.30) | 616.44 | 420.64 | 40.3% | 12.4% | −0.4% |
| `v0` 미래 기간 | 226.08 | GRPO 431.76 (3.15) | 437.98 (7.89) | 750.01 | 474.18 | 42.4% | 8.9% | 1.4% |
| `v0` 새 매장 | 218.97 | GRPO 428.64 (5.31) | 428.85 (6.80) | 731.49 | 475.93 | 41.4% | 9.9% | 0.0% |
| `v0` 보류 매장 | 210.95 | GRPO 414.51 (3.74) | 418.01 (6.69) | 705.28 | 456.83 | 41.2% | 9.3% | 0.8% |
| `v1` 검증 기간 | 333.57 | RLOO-PPO 663.44 (11.12) | 694.78 (6.62) | 861.69 | 753.89 | 23.0% | 12.0% | 4.5% |
| `v1` 미래 기간 | 374.56 | RLOO-PPO 735.30 (5.93) | 757.53 (9.52) | 1006.48 | 849.81 | 26.9% | 13.5% | 2.9% |
| `v1` 새 매장 | 377.95 | RLOO-PPO 740.57 (3.55) | 766.77 (9.17) | 991.12 | 851.60 | 25.3% | 13.0% | 3.4% |
| `v1` 보류 매장 | 357.60 | RLOO-PPO 709.01 (2.41) | 733.20 (3.96) | 936.61 | 808.03 | 24.3% | 12.3% | 3.3% |
| `v2` 검증 기간 | 326.45 | RLOO-PPO 627.24 (6.45) | 669.88 (4.89) | 861.69 | 718.50 | 27.2% | 12.7% | 6.4% |
| `v2` 미래 기간 | 369.41 | RLOO-PPO 699.04 (3.72) | 732.77 (6.12) | 1006.48 | 802.98 | 30.5% | 12.9% | 4.6% |
| `v2` 새 매장 | 371.05 | RLOO-PPO 701.03 (4.40) | 744.74 (6.60) | 991.12 | 811.63 | 29.3% | 13.6% | 5.9% |
| `v2` 보류 매장 | 350.73 | RLOO-PPO 671.97 (5.46) | 712.12 (3.73) | 936.61 | 767.88 | 28.3% | 12.5% | 5.6% |

개발 중 학습 매장의 미래 기간과 새 매장(`eval`) 결과를 본 뒤 정책 구조와 학습 설정을 조정했다. 최종 실험에서는 학습 매장의 검증 기간(57~70일)에서 RL 설정과 프리셋별 대표 알고리즘을 골랐다. 보류 매장(`val`)은 최종 설계와 설정 선택에 쓰지 않았다. [개발 단계의 평가 기록](docs/results/campaigns/README.md)

튜닝 휴리스틱 열은 학습 구간에서 CBS와 Perishable CBS의 배수를 각각 고정한 뒤, 평가 구간별로 두 정책의 평균 비용 중 작은 값을 실었다. Hindsight Oracle 열은 미래 수요를 아는 MILP 계획을 재고 시뮬레이터에서 재생한 비용이다. 일부 사례에서 MILP 목적값보다 커서 사후 비교 기준으로 사용한다. 절감률은 (비교 정책 비용 − 최고 RL 비용) / 비교 정책 비용이다. [튜닝 배수와 정책별 비용](docs/results/main-20261208/cbs_tuned.json)

> `v1`·`v2`의 최종 평가 6개 비교에서 RLOO-PPO의 평균 14일 총비용은 GBDT Shelf-Aware보다 낮았으며, 비용 차이의 Welch 95% 구간은 모두 0 미만이다. 최종 평가의 구간은 고정 평가 시나리오에서 학습 시드별 변동을 반영하며, 다중 비교 보정을 적용하지 않았다. `v0` 최종 평가에서 GRPO의 절감률은 최대 1.4%였고 비용 차이의 구간은 모두 0을 포함했다.
>
> 1~35일로 학습한 `v1` 추가 기간 평가(43~56일)에서 RLOO-PPO의 평균 비용은 GBDT Shelf-Aware보다 11.3 낮았다. 학습 시드와 매장별 변동을 반영한 95% 구간 [−25.7, +3.1]은 0을 포함했다. [`v1` 추가 기간 평가](docs/results/v1-controls-20261208/README.md)

![알고리즘별 단계별 검증 학습 곡선](docs/assets/fig1_step_learning_curves.png)

| 추가 분석 | 요약 |
|---|---|
| [최종 캠페인 결과](docs/results/main-20261208/README.md) | 비교표와 신뢰구간, 학습 설정, 민감도 분석, 실행 명령 |
| [발주 방식 분석](docs/results/main-20261208/ordering_analysis.md) | 수요 구간별 발주 빈도·1회 발주량·미충족 수량과 비용 비교 |
| [`v1` 추가 대조 실험](docs/results/v1-controls-20261208/README.md) | 같은 묶음 수집을 적용한 PPO 비교와 `v1` 추가 기간 평가(43~56일) |
| [실험 결과와 해석](docs/experiments.md) | 알고리즘 비교, 환경 요인별 비교, 일별 행동 분석 |

## 토의 및 결론

- `v2` 미래 기간에서 GBDT Shelf-Aware 대비 RLOO-PPO의 비용 차이는 용량 초과비 −16.8, 고정 발주비 −10.1, 폐기비 −8.9였다. 품절비 차이 +2.8의 95% 구간 [−13.9, +19.6]은 0을 포함한다. [비용 항목별 비교](docs/results/main-20261208/ordering_analysis.md#future-1)
- `v2` 미래 기간에서 일평균 기본 수요가 30을 넘는 41개 시나리오(8.0%)에서는 RLOO-PPO의 평균 14일 총비용이 GBDT Shelf-Aware보다 106.5 높았다(95% 구간 [+40.1, +172.9]). 발주 가능일 중 상한 40개를 선택한 비율은 RLOO-PPO 44.6%, GBDT 65.7%였다. [수요 구간별 발주 분석](docs/results/main-20261208/ordering_analysis.md#future)
- 평가는 과거 판매·품절 기록에서 복원한 수요와 추정한 판촉 효과를 시뮬레이터에서 재생했다. 최종 평가의 절감률은 78~91일의 수요와 비용 설정에서 얻은 값이다. `v2`의 다른 시기 성능과 실제 매장의 비용 절감 폭은 각각 추가 기간 자료와 현장 데이터로 확인해야 한다. [환경과 평가 설정](docs/environment.md)

<a id="quickstart"></a>

## 빠른 시작

Python 3.12 환경(`torch`, `scikit-learn`, `scipy`, `matplotlib`)에서 CPU 전체 회귀 테스트 및 로컬 멀티코어 학습·평가를 확인했다.

```bash
git clone https://github.com/freshretail-inventory-rl/freshretail-inventory-rl.git
cd freshretail-inventory-rl

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rl.txt

# 단위·회귀 테스트 61개 실행 (CUDA 전용 1개는 CPU 환경에서 건너뜀)
OMP_NUM_THREADS=1 PYTHONPATH=. python -m unittest discover -s tests -v
```

원본을 내려받아 처리본과 매장 분할을 만든다. **배포 모델을 평가할 때는 70일 리플레이만 준비하면 된다.** 검증 기간(설정 선택)과 짧은 학습 예제에는 49일 리플레이를 쓴다. [데이터 준비](docs/data.md)

```bash
mkdir -p data/raw/freshretailnet-50k/data
for f in train eval; do
  curl --fail --location \
    https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/$f.parquet \
    --output data/raw/freshretailnet-50k/data/$f.parquet
done
PYTHONPATH=. python -m scripts.build_processed_dataset
PYTHONPATH=. python -m scripts.build_inventory_replay --fit-days 70
```

70일 리플레이 준비가 끝나면 바로 [배포 모델 평가](#model-evaluation)로 이동한다. 1차 학습이나 전체 캠페인을 재현하는 경우에는 아래 49일 리플레이도 만든다.

```bash
PYTHONPATH=. python -m scripts.build_inventory_replay --fit-days 49

# 1) 휴리스틱 + GBDT + Hindsight Oracle 평가
OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.eval_inventory_sim \
  data/processed/inventory_replay_49.parquet \
  --stage validation --preset v2 --calibrate-promo-lifts --include-ml --limit 512 --seed 43

# 2) RLOO-PPO 단일 학습 (짧은 확인용, 수집 회차 250회)
# 이 예제는 학습률·엔트로피 계수를 고정한다. 대표 결과는 수집 750회 동안 학습률을 코사인 곡선으로, 엔트로피 계수를 선형으로 줄였다.
OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.train_inventory_ppo \
  data/processed/inventory_replay_49.parquet \
  --preset v2 --algo rloo_ppo --arch hurdle_mlp --hidden-size 128 --group-size 4 \
  --calibrate-promo-lifts --updates 250 --episodes-per-update 64 --learning-rate 3e-3 \
  --output runs/v2-rloo-hurdle-seed42.pt

# 3) 결과표와 같은 설정(수집 회차 750회)의 전체 캠페인과 그래프 생성
OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.run_local_campaign \
  --replay-49 data/processed/inventory_replay_49.parquet \
  --replay-70 data/processed/inventory_replay_70.parquet \
  --updates 750 --include-ablation --algo-settings docs/results/main-20261208/algo_settings.json \
  --output-dir runs/v3/campaign_750
PYTHONPATH=. python -m scripts.plot_campaign_diagnostics \
  --campaign-dir runs/v3/campaign_750 --docs-assets-dir docs/assets

# 4) 새 실행의 휴리스틱 튜닝과 보조 진단
OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.tune_cbs \
  --replay-49 data/processed/inventory_replay_49.parquet \
  --replay-70 data/processed/inventory_replay_70.parquet \
  --campaign-dir runs/v3/campaign_750 --output runs/v3/cbs_tuning/cbs_tuned.json
OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.run_supplementary \
  --replay-49 data/processed/inventory_replay_49.parquet \
  --algo-settings docs/results/main-20261208/algo_settings.json --output-dir runs/v3/supplementary
```

배포한 결과표만 다시 만들려면 아래 명령을 쓴다. `summarize.py`는 [최종 캠페인 폴더](docs/results/main-20261208/)에 보관한 CSV·JSON을 읽는다. 위 명령으로 생성한 새 실행의 결과는 지정한 `runs/v3/` 하위 폴더에 저장된다.

```bash
PYTHONPATH=. python docs/results/main-20261208/summarize.py > docs/results/main-20261208/summary.md
```

<a id="model-evaluation"></a>

### 배포 모델 평가

1~70일 자료로 학습한 최종 모델 90개(알고리즘 6종 × 프리셋 3개 × 학습 시드 5개)를 공개했다. 이 모델로 미래 기간(학습 매장)·새 매장(`eval`)·보류 매장(`val`)을 평가했다. [모델 릴리즈 `final-models-20261208`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/releases/tag/final-models-20261208)

70일 리플레이를 준비한 뒤 저장소 루트에서 릴리즈 아카이브를 내려받는다. 아래 명령은 `v2` RLOO-PPO의 학습 시드 42 체크포인트에 저장된 환경 설정과 인코더로 미래 기간(78~91일)의 시나리오 512개를 평가한다.

```bash
curl -fLO https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/releases/download/final-models-20261208/final-models-refit70.tar.gz
tar xzf final-models-refit70.tar.gz

OMP_NUM_THREADS=1 PYTHONPATH=. python -m scripts.eval_inventory_sim \
  data/processed/inventory_replay_70.parquet --stage final \
  --checkpoint refit_70/v2/rloo_ppo_seed42.pt --limit 512 --seed 43
```

`results.checkpoint.mean_cost`의 기준값은 **698.92**이고, 대표 결과표의 **699.04**는 학습 시드 5개의 평균이다. 출력의 `case_ids_sha256`으로 캠페인과 같은 평가 시나리오를 썼는지 확인한다. [시행별 결과 CSV](docs/results/main-20261208/all_trials.csv#L525)

## 문서 구성

| 주제 | 문서 |
|---|---|
| 데이터 출처, 전처리, 파일 해시 | [데이터 준비](docs/data.md) |
| state·action·reward, 프리셋, 학습·평가 구간 | [환경과 평가 설정](docs/environment.md) |
| RL 알고리즘, hyperparameter, 실행 명령 | [학습과 평가](docs/training.md) |
| 결과, 알고리즘 비교, 요인 분해, 행동 분석, 토의 | [실험 결과와 해석](docs/experiments.md) |
| 최종 캠페인의 정책별 결과표, 신뢰구간, 실행 명령 | [최종 캠페인 결과](docs/results/main-20261208/README.md) |
| 제출용 PPTX·PDF와 생성·편집 방법 | [보고서 발표 자료](docs/report/README.md) |

## 팀원

너굴맨 · 3명

| 이름 (학번) | 주요 기여 |
|---|---|
| 노승혁 (20211021) | 재고 시뮬레이터 `v0`~`v2` 자체 구축(수요 복원, 판촉 효과 보정, 유통기한·발주·용량 규칙)과 데이터 전처리 파이프라인 구현<br>RL 알고리즘 6종 구현(알고리즘 등록 구조, hurdle 정책 설계), GBDT 3종과 Hindsight Oracle 구현<br>전체 실험 일괄 실행 스크립트 작성, 주 캠페인 실행과 결과 그래프 생성 |
| 박광웅 (20230741) | 독립 재현, 학습 시드 신뢰구간 산출, 하이퍼파라미터 비교 실험, 튜닝 휴리스틱 기준선 구현<br>학습량·시드 수 민감도와 발주 방식 분석, 학습된 모델 공개<br>GitHub Actions 기반 지속적 통합(CI) 구축, 문서 정리, PPT 디자인 |
| 신대니 (120260607) | `v1` PPO 묶음 수집 방식 비교, 43~56일 추가 평가와 매장별 신뢰구간 분석<br>배포 모델 평가 명령 작성, 보고서 정리, PPT 초안 작성 |
