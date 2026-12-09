<div align="center">

# FreshRetail Inventory RL

실제 판매·품절 데이터로 학습하는 신선식품 재고 발주 · 판촉 제어 정책

예측 후 최적화(GBDT)와 정책 직접 학습(강화학습)의 비교 연구 · 강화학습개론 팀 프로젝트(너굴맨)

![Python](https://img.shields.io/badge/python-3.12-3FA06A)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-3FA06A)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.x-3FA06A)
[![models](https://img.shields.io/badge/models-90%20checkpoints-3FA06A)](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/releases/tag/final-models-20261208)

[발표 자료 PDF](docs/report/freshretail-inventory-rl_발표자료.pdf) · [빠른 시작](#quickstart)

</div>

---

## 개요

이 프로젝트는 FreshRetailNet-50K의 판매·품절 기록으로 신선식품 재고 환경을 직접 구축하고, 그 환경에서 일별 발주량과 판촉 여부를 정하는 강화학습(RL) 정책 6종을 학습한 팀 프로젝트다. 이 정책을 gradient boosting 트리(GBDT)로 수요를 먼저 예측한 뒤 발주 규칙을 적용하는 예측 후 최적화 방식과 14일 총비용으로 비교했다. 최종 정책 설계와 튜닝에 쓰지 않은 보류 매장(`val`)의 `v2` 78~91일에서 RL 정책 중 검증 기간 비용이 가장 낮았던 RLOO-PPO의 평균 비용은 주 비교 대상인 GBDT Shelf-Aware보다 5.6% 낮았다(671.97 대 712.12, 차이 −40.1 [−47.1, −33.2], Welch 95% 구간). 같은 기간 학습 매장에서는 4.6%, 새 매장(`eval`)에서는 5.9% 낮았다. 미래 기간에서 일평균 기본 수요가 30을 넘는 고수요 사례(8.0%)에서는 이 관계가 역전됐지만, 보류 매장의 같은 사례에서는 차이의 95% 구간이 0을 포함했다([토의](#토의-및-결론)).

## 목차

<details open>
<summary>목차</summary>

1. [➤ 개요](#개요)
2. [➤ 프로젝트 주제와 목표](#프로젝트-주제와-목표)
3. [➤ 자체 구축 시뮬레이터](#자체-구축-시뮬레이터)
4. [➤ 환경 고도화 단계](#환경-고도화-단계)
   - [최종 설정 `v2`](#최종-설정-v2)
5. [➤ 방법](#방법)
6. [➤ 실험 설정](#실험-설정)
7. [➤ 실험 결과](#results)
8. [➤ 토의 및 결론](#토의-및-결론)
9. [➤ 검증 방법과 한계](#검증-방법과-한계)
10. [➤ 빠른 시작](#quickstart)
    - [배포 모델 평가](#model-evaluation)
    - [폴더 구조](#폴더-구조)
11. [➤ 문서 구성](#문서-구성)
12. [➤ 참고 문헌](#참고-문헌)
13. [➤ 팀원과 역할](#팀원과-역할)

</details>

---

## 프로젝트 주제와 목표

신선식품 매장의 일별 발주량과 판촉(`promo_flag`) 실행 여부를 정해 14일 총비용(보유, 품절, 폐기, 고정 발주, 보관 용량 초과, 판촉 비용의 합)을 줄이는 것이 목표다. 발주한 상품은 며칠 뒤에 입고되고 유통기한이 지나면 폐기되므로, 오늘의 결정이 이후의 재고와 비용에 영향을 준다. 이 순차 의사결정 문제에서 수요를 먼저 예측한 뒤 발주 규칙을 적용하는 예측 후 최적화(predict-then-optimize) 방식인 GBDT Shelf-Aware보다, 정책을 직접 학습하는 강화학습이 비용을 줄일 수 있는지 검증한다. 이를 위해 재고와 발주를 다룰 수 있는 환경이 필요한데, 공개 데이터에는 그런 환경이 없어 시뮬레이터를 직접 만들었다.

## 자체 구축 시뮬레이터

데이터는 딩동(Dingdong)이 공개한 [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)의 판매·품절 기록이다([데이터 준비](docs/data.md)). 이 자료에는 매장의 재고 상태와 발주 기록이 없고, 품절된 시간대의 수요는 관측되지 않는다. 그래서 학습 매장의 학습 기간 자료만으로 품절에 가려진 수요를 경험적 베이즈 방법으로 복원하고, 판촉 시 카테고리별 수요 증가율(lift)을 추정한 뒤, 복원한 수요를 재생하는 Gymnasium 환경을 구현했다. 입고 지연 2일을 기본으로 두고, 이후 단계에서 유통기한, 혼합 출고, 보관 용량 같은 신선식품 운영 규칙을 더했다. 시뮬레이터를 중심으로 한 프로젝트의 전체 흐름은 아래와 같다.

```mermaid
flowchart LR
    A["판매·품절<br/>기록"] --> B["수요 복원<br/>lift 추정"]
    B --> C["시뮬레이터<br/>v0 · v1 · v2"]
    C --> D["정책 비교<br/>Oracle · CBS<br/>GBDT · RL"]
    D --> E["평가<br/>4개 구간"]
    E ~~~ G["&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"]
    classDef ghost fill:none,stroke:none,color:none
    class G ghost
```

그림의 정책 비교에 쓰인 용어는 다음과 같다.

- **GBDT**: 수요를 gradient boosting 트리로 예측하고, 그 예측으로 발주량을 정하는 예측 후 최적화 방식이다. Naive, Tuned, Shelf-Aware 3종을 비교했고, 이 가운데 Shelf-Aware가 주 비교 대상이다. Shelf-Aware는 향후 3일 수요의 분위수 예측으로 발주량을, 임박 재고 기준으로 판촉 여부(`v2`)를 정하며 학습 구간에서 설정을 튜닝한다.
- **CBS**(capped base-stock): 목표 재고 수준까지 채우되 발주량에 상한을 두는 규칙 기반 기준선이다.
- **Oracle**(Hindsight Oracle): 수요 경로 전체를 미리 안다고 가정하고 정수계획(MILP)으로 구한 사후 하한이다. 실제로는 쓸 수 없는 이상적인 기준이다.

<a id="split"></a>
매장과 기간은 다음과 같이 나누었다(날짜는 1일부터 세며, 각 평가 구간 직전 7일인 50\~56일과 71\~77일은 워밍업이다).

- **학습**: 학습 매장(train) 627개의 1~49일 자료로 학습한다.
- **검증 기간**(validation): 같은 학습 매장의 57\~70일로 설정과 학습량을 고른다. 설정을 고정한 뒤에는 1\~70일로 처음부터 다시 학습한다.
- **평가**(evaluation): 78~91일에서 두 가지로 평가한다.
  - 미래 기간: 학습 매장 627개
  - 새 매장: 학습에 쓰지 않은 eval 매장 135개
- **보류 매장**(`val`, 추가 최종 확인): 최종 설계와 설정 선택에 전혀 쓰지 않은 매장 136개의 78~91일이다. 발표 자료에서는 이 구간을 테스트 매장, 미래 기간을 학습 매장 이후 2주, 새 매장을 신규 매장으로 부른다.

구성 요소별 구현 위치는 다음과 같다.

| 구성 요소 | 구현 내용 | 코드 |
|---|---|---|
| 수요 복원 | 품절로 관측되지 않은 수요를 경험적 베이즈로 복원<br>학습 매장·학습 기간 자료로만 적합<br>단계별 날짜 경계 안에서 다시 적합 | [`build_inventory_replay.py`](scripts/build_inventory_replay.py) |
| 판촉 효과 | 판촉 시 카테고리별 수요 증가율(lift)을 학습 매장·기간의 관측 판매에서 추정 | [`calibration.py`](inventory_sim/calibration.py) |
| 재고 동역학 | 수요 노이즈와 판촉 시 수요 증가 적용<br>유통기한 3일<br>신선도 우선(LIFO)·선입선출(FIFO) 혼합 출고<br>보관 용량 초과분 정리 | [`dynamics.py`](inventory_sim/dynamics.py) |
| Gymnasium 환경 | 입고 지연 2일<br>state·action·reward 정의<br>프리셋 `v0`·`v1`·`v2` | [`env.py`](inventory_sim/env.py) · [`config.py`](inventory_sim/config.py) |
| 시나리오 | 매장·상품(SKU) 단위 연속 14일 사례 추출과 구간 분할 | [`scenarios.py`](inventory_sim/scenarios.py) |

## 환경 고도화 단계

환경은 판매 예측처럼 한 번 예측하면 끝나는 정적인 표 형태(tabular) 머신러닝 문제를 넘어, 오늘의 발주가 이후의 재고와 비용을 바꾸는 순차 의사결정 환경(MDP)에서 강화학습을 적용하기 위해 구성했다. `v0`은 복원 수요를 그대로 재생하는 결정론적 MDP이고, `v1`은 여기에 유통기한, 고정 발주 비용, 보관 용량, 수요 노이즈를 더해 더 동적이고 불확실한 신선식품 환경으로 확장한 단계다. 정책이 이러한 재고 변동과 불확실성을 보고 판단할 수 있도록 state는 현재 재고, 입고 예정량, 최근 판매·재고·품절 이력, 재고 연령, 달력 정보로 설계했다. `v2`는 여기에 판촉 행동과 판촉 시 수요 증가를 추가한 최종 환경이다. 최종 평가와 결론은 `v2`를 기준으로 하므로, 아래에서 `v2`의 설정을 먼저 정리한다. `v0`·`v1`과의 차이는 접은 표에 있다.

### 최종 설정 `v2`

| 항목 | 내용 |
|---|---|
| state | 현재 재고, 입고 예정량, 최근 7일 판매량·기말 재고·품절 여부·폐기량·판촉 여부, 재고 연령별 수량, 상품 대분류, 남은 일수, 오늘~모레 요일·휴일·할인·행사 |
| action | 발주량 0~40 × `promo_flag` (`Discrete(82)`) |
| reward | −(일별 비용). 보유 1, 품절 9, 폐기 12, 고정 발주 12, 용량(50) 초과 12, 판촉 고정 2, 판촉 판매 단위당 1.2(당일 입고분은 0.25배) |
| 환경 규칙 | 입고 지연 2일, 유통기한 3일, 정가에서는 신선도 우선 LIFO 혼합(LIFO 비율 0.75), 판촉 시에는 임박 재고 우선 소진(LIFO 비율 0.10), 마지막 2일은 입고 전에 14일이 끝나므로 발주 0으로 고정(판촉은 선택 가능) |
| 수요 | 복원 수요 재생에 가우시안 승수 노이즈(표준편차 0.15)와 판촉 시 카테고리별 수요 증가 적용 |

<details>
<summary><code>v0</code> · <code>v1</code> · <code>v2</code> 전체 비교표</summary>

| 항목 | `v0` (결정론적 수요) | `v1` (신선식품 조건) | `v2` (판촉 추가) |
|---|---|---|---|
| state | 현재 재고, 입고 예정량, 최근 7일 판매량·기말 재고·품절 여부, 상품 대분류, 남은 일수, 오늘~모레 요일·휴일·할인·행사 | + 재고 연령별 수량, 최근 7일 폐기량·판촉 여부 | `v1`과 같음 |
| action | 발주량 0\~40 (`Discrete(41)`) | 발주량 0\~40 (`Discrete(41)`) | 발주량 × `promo_flag` (`Discrete(82)`) |
| reward | −(일별 비용). 보유 1, 품절 9 | + 폐기 12, 고정 발주 12, 용량(50) 초과 12 | + 판촉 고정 2, 판촉 판매 단위당 1.2(당일 입고분은 0.25배) |
| 유통기한 / 출고 순서 | 없음 / FIFO | 3일 / LIFO 비율 0.75 | 3일 / 정가 LIFO 비율 0.75 · 판촉 시 0.10(임박 재고 우선) |
| 수요 | 복원 수요 재생 | + 가우시안 승수 노이즈(표준편차 0.15) | + 판촉 시 카테고리별 수요 증가 |

</details>

상세 정의는 [환경과 평가 설정](docs/environment.md)에 있다.

## 방법

**RL 알고리즘 6종** ([`inventory_sim/rl/`](inventory_sim/rl/registry.py), [학습과 평가](docs/training.md))
- 알고리즘: RLOO-PPO, GRPO, PPO-MC, PPO-GAE, Double DQN, A2C
- A2C 변형: 한 수집 배치를 2에포크 동안 재사용하며 정책 간 행동확률 비율로 보정하지 않는다
- 정책 구조: 발주 여부와 발주량을 나누어 고르는 hurdle 구조를 공통으로 쓰며(hidden 128), 정책 경사 5종은 actor-critic 신경망(`hurdle_mlp`), Double DQN은 Q-네트워크(`hurdle_q_net`)를 사용한다

**비교 정책**
- 규칙 기반: 기본 CBS, Perishable CBS, 학습 구간에서 배수를 고른 튜닝 휴리스틱 ([`baselines.py`](inventory_sim/baselines.py))
- 예측 후 최적화: GBDT 3종(Naive, Tuned, Shelf-Aware) ([`ml_baselines.py`](inventory_sim/ml_baselines.py))
- 사후 하한: Hindsight Oracle(MILP) ([`oracle.py`](inventory_sim/oracle.py))

---

## 실험 설정

| 항목 | 내용 |
|---|---|
| 평가 지표 | 14일 총비용 (낮을수록 좋음) |
| 평가 시나리오 | 512개를 시드 43으로 한 번 추출. 모든 정책이 같은 시나리오와 같은 수요 노이즈(common random numbers, CRN)로 평가 |
| 평가 구간 | 검증 기간, 미래 기간, 새 매장, 보류 매장 ([분할 기준](#split)) |
| 학습 조건 | `hurdle_mlp` / `hurdle_q_net` (hidden 128), 750 collections × 64 episodes(collection은 episode 64개를 모아 한 번 업데이트하는 단위), 알고리즘별 learning rate와 cosine 스케줄, GRPO·RLOO-PPO group size 4 ([알고리즘별 설정](docs/results/main-20261208/README.md#알고리즘별-hyperparameter)) |
| 통계 | 학습 시드 5개(42~46)의 평균과 Welch 95% 구간(비교마다 개별 구간, 다중 비교 보정 없음) |
| 추가 실험 | 요인 분해<br>학습량 수집 1500회<br>학습 시드 15개<br>판촉 가정 민감도<br>정책 구조 비교<br>([최종 캠페인 결과](docs/results/main-20261208/README.md)) |

`v2`의 `fill_rate`는 판촉 판매를 포함한 판매량과 기본 수요의 미충족량으로 계산하므로, 품절은 기본 수요의 미충족 수량과 품절비를 함께 본다. 환경 정의는 [환경과 평가 설정](docs/environment.md), 알고리즘별 설정은 [학습과 평가](docs/training.md)에 있다.

<a id="results"></a>

## 실험 결과

값은 [최종 캠페인(2026-12-08)](docs/results/main-20261208/README.md)의 결과이고, 괄호는 학습 시드 표준편차다.

**최고 RL 정책은 유통기한·고정 발주비·보관 용량이 있는 환경(`v1`·`v2`)에서 GBDT Shelf-Aware보다 비용이 낮았고, 수요가 결정론적인 환경(`v0`)에서는 차이가 없었다.** 근거는 다음과 같다.
- `v1`·`v2`의 최종 평가 6개 비교(미래 기간, 새 매장, 보류 매장)에서 RLOO-PPO의 평균 비용은 GBDT Shelf-Aware보다 낮았고, 비용 차이의 Welch 95% 구간 상한이 모두 0 미만이다. 구간은 고정 평가 시나리오에서 학습 시드별 변동을 반영하며 다중 비교 보정을 적용하지 않았다.
- `v2` RLOO-PPO vs GBDT Shelf-Aware는 미래 기간 699.04 vs 732.77(차이 −33.7 [−41.4, −26.1]), 새 매장 701.03 vs 744.74(−43.7 [−52.1, −35.3]), 보류 매장 671.97 vs 712.12(−40.1 [−47.1, −33.2])다. 설정 선택에 쓴 검증 기간은 627.24 vs 669.88이다.
- 결정론적 수요의 `v0` 최종 평가에서 GRPO의 절감률은 최대 1.4%였고 비용 차이의 구간은 모두 0을 포함했다.
- 1\~35일로 학습한 `v1` 추가 기간 평가(43\~56일)에서 RLOO-PPO의 평균 비용은 GBDT Shelf-Aware보다 11.3 낮았지만, 학습 시드와 매장별 변동을 반영한 95% 구간 [−25.7, +3.1]은 0을 포함했다. [`v1` 추가 기간 평가](docs/results/v1-controls-20261208/README.md)

| 프리셋 · 평가 구간 | Hindsight Oracle (MILP) | 최고 RL | GBDT Shelf-Aware | 기본 CBS | 튜닝 휴리스틱 | 기본 CBS 대비 절감 | 튜닝 휴리스틱 대비 절감 | GBDT Shelf-Aware 대비 절감 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2` 검증 기간 | 326.45 | RLOO-PPO 627.24 (6.45) | 669.88 (4.89) | 861.69 | 718.50 | 27.2% | 12.7% | 6.4% |
| `v2` 미래 기간 | 369.41 | RLOO-PPO 699.04 (3.72) | 732.77 (6.12) | 1006.48 | 802.98 | 30.5% | 12.9% | 4.6% |
| `v2` 새 매장 | 371.05 | RLOO-PPO 701.03 (4.40) | 744.74 (6.60) | 991.12 | 811.63 | 29.3% | 13.6% | 5.9% |
| `v2` 보류 매장 | 350.73 | RLOO-PPO 671.97 (5.46) | 712.12 (3.73) | 936.61 | 767.88 | 28.3% | 12.5% | 5.6% |

<details>
<summary><code>v0</code> · <code>v1</code> 결과표</summary>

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

</details>

최고 RL은 프리셋마다 검증 기간 비용이 가장 낮은 알고리즘이다.

개발 중 학습 매장의 미래 기간과 새 매장(`eval`) 결과를 본 뒤 정책 구조와 학습 설정을 조정했다. 최종 실험에서는 학습 매장의 검증 기간(57~70일)에서 RL 설정과 프리셋별 대표 알고리즘을 골랐다. 보류 매장(`val`)은 최종 설계와 설정 선택에 쓰지 않았다. [개발 단계의 평가 기록](docs/results/campaigns/README.md)

튜닝 휴리스틱 열은 학습 구간에서 CBS와 Perishable CBS의 배수를 각각 고정한 뒤, 평가 구간별로 두 정책의 평균 비용 중 작은 값을 실었다. Hindsight Oracle 열은 미래 수요를 아는 MILP 계획을 재고 시뮬레이터에서 재생한 비용이다. 일부 사례에서 MILP 목적값보다 커서 사후 비교 기준으로 사용한다. 절감률은 (비교 정책 비용 − 최고 RL 비용) / 비교 정책 비용이다. [튜닝 배수와 정책별 비용](docs/results/main-20261208/cbs_tuned.json)

**정책 경사 5종(RLOO-PPO, GRPO, PPO-GAE, PPO-MC, A2C)은 모든 프리셋에서 마지막 750 collections 시점의 검증 기간 비용이 가장 낮았다.** 학습이 진행되며 비용이 내려가(`v2` RLOO-PPO 50 collections 733.9, 750 collections 627.2), Double DQN만 `v0`(500: 396.0, 750: 398.8)과 `v1`(500: 699.4, 750: 705.7)에서 500 collections가 더 낮았다.

![알고리즘별 단계별 검증 학습 곡선](docs/assets/fig1_step_learning_curves.png)

**학습 후반에는 PPO 계열의 업데이트 폭과 탐색이 줄어 정책이 수렴했고, A2C는 탐색이 상대적으로 높게 남았다.** `v2`에서 PPO 계열 4종(GRPO, RLOO-PPO, PPO-GAE, PPO-MC)의 `approx_kl`은 최대 0.0375\~0.1563에서 마지막 0.0016\~0.0030으로, `clip_fraction`은 최대 24.9\~41.0%에서 마지막 1.5\~3.2%로 줄었다. `entropy`는 RLOO-PPO가 2.14에서 0.47로, GRPO가 2.14에서 0.46으로 낮아졌고(PPO-GAE 0.88, PPO-MC 1.07), A2C는 2.18에서 1.75로 비교적 높게 남았다([해석](docs/experiments.md#3-단계별-학습-곡선-및-rl-최적화-텔레메트리)).

![v2 학습 진단 (entropy, KL, clip fraction, 판촉 비율)](docs/assets/fig2_ppo_policy_diagnostics.png)

**RLOO-PPO는 GBDT Shelf-Aware와 비슷한 시점에 판촉했고, 임박 재고가 없는 날에는 규칙 없이도 거의 판촉하지 않았다.** `v2` 검증 기간의 2\~14일 평균 판촉 실행 비율은 임박 재고가 있는 날 RLOO-PPO 53.1%, GBDT Shelf-Aware 52.4%였다. 임박 재고가 없는 날에는 판촉 기준에 따라 판촉하지 않는 GBDT Shelf-Aware가 0.0%였고, 학습된 RLOO-PPO도 0.2%였다([해석](docs/experiments.md#4-요인-분해-사다리와-일별-행동-프로파일)).

![v2 일별 발주량, 판촉률, 임박 재고 조건부 판촉, 폐기 수량](docs/assets/fig6_episode_day_behavior_v2.png)

추가 분석 문서는 다음과 같다.
- [최종 캠페인 결과 (2026-12-08)](docs/results/main-20261208/README.md): 전체 결과표와 Welch 95% 구간, 요인 분해, 학습량 1500 collections, 학습 시드 15개, 판촉 가정 민감도, 정책 구조 비교, 알고리즘별 hyperparameter 선택, 판촉 lift 수정, 실행 명령을 담았다.
- [발주 방식 분석](docs/results/main-20261208/ordering_analysis.md): `v2` RLOO-PPO와 GBDT Shelf-Aware의 비용 항목별 차이, 수요 구간별 발주 횟수와 1회 발주량을 분석했다.
- [`v1` 추가 대조 실험](docs/results/v1-controls-20261208/README.md): 같은 묶음 수집을 적용한 PPO 비교와 43\~56일 추가 평가이며, 시행별 원자료와 실행·신뢰구간 재계산 명령을 포함한다.
- [실험 결과와 해석](docs/experiments.md): 알고리즘 비교, 요인 분해(환경 요소를 하나씩 더한 비교), 학습 텔레메트리, 일별 행동 분석, 토의를 담았다.

이전 실행 기록(판촉 lift 수정과 알고리즘별 튜닝 이전): [재현 캠페인과 시드 구간](docs/results/reproduction-20261206/README.md) · [학습량 비교](docs/results/budget-1500-20261207/README.md) · [하이퍼파라미터 비교](docs/results/hparam-sweep-20261206/README.md) · [튜닝 휴리스틱](docs/results/cbs-tuning-20261206/README.md) · [발주 방식 비교](docs/results/ordering-behavior-20261207/README.md) · [캠페인 원자료](docs/results/campaigns/README.md)

## 토의 및 결론

- **최종 평가(78\~91일)에서 `v1`·`v2`의 RLOO-PPO는 미래 기간·새 매장·보류 매장 모두 GBDT Shelf-Aware보다 비용이 낮았다.** 절감률은 `v1`이 2.9%·3.4%·3.3%, `v2`가 4.6%·5.9%·5.6%이고, 6개 비교의 Welch 95% 구간 상한이 모두 0 미만이다. 반면 `v0`의 최종 평가와 1\~35일로 학습한 `v1`의 43\~56일 평가에서는 구간이 0을 포함해 우위를 확정하기 어렵다.
- **RL의 이득은 보관 용량 제약을 더한 단계부터 분명해진다.** 검증 기간의 요인 분해에서 보관 상한만 더한 단계의 GRPO − GBDT Shelf-Aware 비용 차이는 −22.8 [−26.2, −19.4]였고, 고정 발주비만 더한 단계는 +0.7 [−8.4, +9.8]로 구간에 0이 포함됐다. 이후 `v1`과 `v2`에서 RLOO-PPO의 GBDT Shelf-Aware 대비 검증 비용 차이는 각각 −31.3, −42.6이었다. [요인 분해](docs/results/main-20261208/README.md#요인-분해)
- **RLOO-PPO는 용량 초과·고정 발주·폐기 비용을 줄였고, 품절 비용은 차이의 구간이 0을 포함했다.** `v2` 미래 기간에서 GBDT Shelf-Aware 대비 비용 차이는 용량 초과비 −16.8, 고정 발주비 −10.1, 폐기비 −8.9였고, 품절비 차이 +2.8의 95% 구간 [−13.9, +19.6]은 0을 포함한다. [비용 항목별 비교](docs/results/main-20261208/ordering_analysis.md#future-1)
- **RL 6종 중 RLOO-PPO와 GRPO가 검증 기간에서 가장 낮은 비용을 보였고, 묶음 수집만으로는 PPO-GAE·PPO-MC와의 차이가 사라지지 않았다.** 두 알고리즘은 모든 프리셋의 검증 기간에서 1·2위다. `v1` 검증 기간에서 PPO-GAE와 PPO-MC에 묶음 수집을 적용해도 비용이 RLOO-PPO보다 각각 24.4 [+12.3, +36.5], 37.0 [+23.3, +50.7] 높았다. 어드밴티지 계산과 가치 추정이 함께 달라 각 요소의 효과는 분리할 수 없다. [`v1` 추가 대조 실험](docs/results/v1-controls-20261208/README.md)
- **수요가 매우 큰 사례에서는 GBDT Shelf-Aware가 더 낮은 비용을 보였다.** `v2` 미래 기간에서 일평균 기본 수요가 30을 넘는 사례 41개(8.0%)의 RLOO-PPO − GBDT Shelf-Aware 비용 차이는 +106.5 [+40.1, +172.9]이고, 미래 기간 전체 차이 −33.7에 +8.5를 더했다. 발주 가능일 중 상한 40개를 선택한 비율은 RLOO-PPO 44.6%, GBDT 65.7%였다. 보류 매장의 같은 사례 35개에서는 차이가 +53.1 [−40.8, +147.0]으로 구간이 0을 포함해, 역전을 확정하기 어렵다. [수요 구간별 발주 분석](docs/results/main-20261208/ordering_analysis.md#future) · [발표 자료 21쪽](<docs/report/freshretail-inventory-rl_발표자료.pdf#page=21>)
- **학습량을 늘리면 PPO 계열의 검증 비용이 소폭 더 낮아진다.** 1500 collections에서는 PPO 계열 4종(GRPO · RLOO-PPO · PPO-GAE · PPO-MC)의 검증 비용이 3개 프리셋 모두에서 750 collections보다 낮았다(12개 비교 평균 −1.7%). [학습량 수집 1500회](docs/results/main-20261208/README.md#학습량-수집-1500회)
- **평가는 복원 수요를 재생한 시뮬레이터 결과이므로 실제 매장의 절감 폭은 현장 데이터로 확인해야 한다.** 최종 평가의 절감률은 78~91일의 수요와 비용 설정에서 얻은 값이며, `v2`의 다른 시기 성능은 추가 기간 자료로 확인해야 한다. [환경과 평가 설정](docs/environment.md)

## 검증 방법과 한계

- 데이터 누수 방지: 수요 복원과 판촉 효과 보정은 학습 구간 자료로만 추정한다. 평가는 날짜와 매장을 분리한 구간에서 수행한다.
- 구현 검증: 단위·회귀 테스트 61개(CUDA 전용 1개는 CPU 환경에서 건너뜀), Hindsight Oracle의 MILP 계획을 시뮬레이터로 재생해 비용을 대조한다.
- 한계: 시뮬레이터는 복원 수요를 재생하므로 실제 매장 운영에서의 검증은 별도로 필요하다. 주 결과표의 Welch 95% 구간은 고정된 시나리오 512개에서 학습 시드 변동만 반영하고, 다중 비교 보정을 하지 않았다. hyperparameter는 `v2`에서 선택해 `v0` · `v1`에 그대로 사용했다.
- 비교 기준선의 학습 조건: GBDT 수요 예측기는 시나리오의 복원 수요(수요 노이즈 적용 전, `inventory_sim/ml_baselines.py`)를 목표값으로 학습하므로 평가 환경의 수요 노이즈를 학습 중에 보지 못한다. RL 정책은 노이즈가 들어간 환경에서 학습하므로 두 방법의 학습 조건이 같지 않다.
- 그룹 기반 advantage 정규화: RLOO-PPO · GRPO는 그룹 표준편차로 나눈 advantage에 배치 단위 정규화(`inventory_sim/rl/ppo.py`)를 한 번 더 적용한다. 두 정규화를 따로 껐을 때의 효과는 측정하지 않았다.
- 매장 단위 신뢰구간: 매장·시드 재표집 구간(`scripts/evaluate_store_clusters.py`)은 학습 시드 5개를 다시 뽑는 percentile bootstrap이라 시드 수가 적어 구간 폭이 불안정할 수 있다. 같은 이유로 시드 15개 결과를 따로 보고했다.
- 판촉 효과 가정: `v2`의 판촉 수요 증가(lift)는 과거 행사일 판매량 비율로 추정한 값이고, 판촉 수요 노이즈와 과거 행사일 감쇠(0.35)는 가정이다. 가정을 바꾼 민감도 분석(분석 8)에서도 부호는 유지됐지만 실제 판촉 반응은 현장에서 확인해야 한다.
- A2C 변형: 이 실험의 A2C는 한 번 수집한 배치를 2 epoch 학습하며 두 번째 epoch에는 importance ratio 보정과 clip이 없다. A2C · Double DQN의 낮은 성능은 알고리즘 자체의 한계가 아니라 이 구현 · 튜닝 범위의 결과일 수 있다.

---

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

### 폴더 구조

```text
.
├── inventory_sim/          시뮬레이터, 기준선, Oracle
│   ├── env.py · config.py · dynamics.py · scenarios.py · calibration.py
│   ├── baselines.py · ml_baselines.py · oracle.py
│   └── rl/                 RL 알고리즘 (registry, ppo, dqn, policy, advantages, rollout)
├── scripts/                데이터 준비, 학습, 평가, 전체 캠페인 실행
├── tests/                  단위·회귀 테스트
├── docs/                   환경, 학습, 실험 문서와 결과
│   ├── results/            캠페인별 결과표와 원자료
│   ├── assets/             README 그림
│   └── report/             발표 자료(HTML·PDF)와 생성 스크립트
└── data/                   원본·처리본 데이터 (저장소에 포함되지 않음)
```

## 문서 구성

| 주제 | 문서 |
|---|---|
| 데이터 출처, 전처리, 파일 해시 | [데이터 준비](docs/data.md) |
| state·action·reward, 프리셋, 학습·평가 구간 | [환경과 평가 설정](docs/environment.md) |
| RL 알고리즘, hyperparameter, 실행 명령 | [학습과 평가](docs/training.md) |
| 결과, 알고리즘 비교, 요인 분해, 행동 분석, 토의 | [실험 결과와 해석](docs/experiments.md) |
| 최종 캠페인의 정책별 결과표, 신뢰구간, 실행 명령 | [최종 캠페인 결과](docs/results/main-20261208/README.md) |
| 발표 자료 HTML·PDF와 생성·편집 방법 | [보고서 발표 자료](docs/report/README.md) |

## 참고 문헌

시뮬레이터의 구조와 비용·보상 식, 기준선 정책, 강화학습 알고리즘을 설계하고 검토하는 과정에서 아래 문헌을 참고했다. 알고리즘별 구현과 원문헌은 [학습과 평가](docs/training.md)에, 환경의 비용·보상 식은 [환경과 평가 설정](docs/environment.md)에, 수요 복원과 판촉 lift 추정 식은 [데이터 준비](docs/data.md)에 있다.

**데이터와 수요 복원**
- Wang et al., 2025. [FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail](https://arxiv.org/abs/2505.16319).
- Huh et al., 2011. [Adaptive Data-Driven Inventory Control with Censored Demand Based on Kaplan-Meier Estimator](https://econpapers.repec.org/RePEc:inm:oropre:v:59:y:2011:i:4:p:929-941). Operations Research 59(4).
- Jain et al., 2015. [Demand Estimation and Ordering Under Censoring: Stock-Out Timing Is (Almost) All You Need](https://econpapers.repec.org/RePEc:inm:oropre:v:63:y:2015:i:1:p:134-150). Operations Research 63(1).

**재고 환경과 기준선 정책(판매 손실, 입고 지연, capped base-stock)**
- Zipkin, 2008. [Old and New Methods for Lost-Sales Inventory Systems](https://econpapers.repec.org/RePEc:inm:oropre:v:56:y:2008:i:5:p:1256-1263). Operations Research 56(5).
- Huh et al., 2009. [Asymptotic Optimality of Order-Up-To Policies in Lost Sales Inventory Systems](https://econpapers.repec.org/RePEc:inm:ormnsc:v:55:y:2009:i:3:p:404-420). Management Science 55(3).
- Goldberg et al., 2016. [Asymptotic Optimality of Constant-Order Policies for Lost Sales Inventory Models with Large Lead Times](https://arxiv.org/abs/1211.4063). Mathematics of Operations Research 41(3).
- Xin, 2021. [Understanding the Performance of Capped Base-Stock Policies in Lost-Sales Inventory Models](https://econpapers.repec.org/RePEc:inm:oropre:v:69:y:2021:i:1:p:61-70). Operations Research 69(1).

**재고 관리에 대한 강화학습 적용**
- Gijsbrechts et al., 2022. [Can Deep Reinforcement Learning Improve Inventory Management? Performance on Lost Sales, Dual-Sourcing, and Multi-Echelon Problems](https://ideas.repec.org/a/inm/ormsom/v24y2022i3p1349-1368.html) Manufacturing & Service Operations Management 24(3).
- De Moor et al., 2022. [Reward Shaping to Improve the Performance of Deep Reinforcement Learning in Perishable Inventory Management](https://econpapers.repec.org/RePEc:eee:ejores:v:301:y:2022:i:2:p:535-545). European Journal of Operational Research 301(2).
- Temizöz et al., 2020. [Deep Controlled Learning for Inventory Control](https://arxiv.org/abs/2011.15122).

**강화학습 알고리즘과 학습 설계**
- Schulman et al., 2017. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (PPO).
- Schulman et al., 2016. [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438). ICLR 2016 (GAE).
- van Hasselt et al., 2016. [Deep Reinforcement Learning with Double Q-Learning](https://arxiv.org/abs/1509.06461). AAAI 2016 (Double DQN).
- Kool et al., 2019. Buy 4 REINFORCE Samples, Get a Baseline for Free! ICLR 2019 Workshop; Ahmadian et al., 2024. [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740) (RLOO).
- Shao et al., 2024. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (GRPO).
- Mao et al., 2019. [Variance Reduction for Reinforcement Learning in Input-Driven Environments](https://arxiv.org/abs/1807.02264). ICLR 2019 (외생 입력 경로에 따른 분산을 줄이는 기준선, 같은 수요 경로 그룹의 leave-one-out 평균 기준선에 참고).
- Pardo et al., 2018. [Time Limits in Reinforcement Learning](https://arxiv.org/abs/1712.00378). ICML 2018 (고정 길이 에피소드의 남은 일수 입력과 종료 가치).

---

## 팀원과 역할

| 팀원 | 기여 내용 |
|---|---|
| 신대니 (120260607) | `v1` PPO 묶음 수집 방식 비교<br>43~56일 추가 평가와 매장별 신뢰구간 분석 수행<br>배포 모델 평가 명령 작성<br>보고서 정리, PPT 초안 작성 |
| 노승혁 (20211021) | 재고 시뮬레이터 `v0`~`v2` 자체 구축 (수요 복원, 판촉 효과 보정, 유통기한·발주·용량 규칙 구현)<br>데이터 전처리 파이프라인 구현<br>RL 알고리즘 6종 구현 (알고리즘 등록 구조, hurdle 정책 설계)<br>기준선 구현: GBDT 3종, Hindsight Oracle<br>전체 실험 일괄 실행 스크립트 작성, 주 캠페인 실행과 결과 그래프 생성 |
| 박광웅 (20230741) | 독립 재현 수행, 시드 신뢰구간 산출<br>hyperparameter 비교 실험<br>튜닝 휴리스틱 기준선 구현<br>학습량·seed 수 민감도와 발주 방식 분석<br>학습된 모델 공개<br>GitHub Actions 기반 continuous integration(CI) 구축, 문서 정리<br>PPT 디자인 |
