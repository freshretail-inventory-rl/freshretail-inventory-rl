# 데이터 준비와 재현 범위

## 실제 데이터와 시뮬레이션의 경계

[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)는 딩동의 실제 판매·품절 운영 기록을 공개한 데이터셋이다. 매장·상품 ID, 일별/시간별 판매, 시간별 품절 상태, 할인·행사·날씨 등이 포함된다. 원자료의 관측 판매량은 품절 시 잠재 수요를 모두 담지 못한다. [원 논문](https://arxiv.org/abs/2505.16319)

이 프로젝트는 정규화된 원자료의 판매량을 ×10 스케일로 바꾸고 미관측 수요를 복원한 뒤 정수화한다. 이 단위를 실제 상품 개수·원화 비용으로 곧바로 환산하지 않는다. 보유비 1·품절비 9·입고 지연 2일·최대 발주 40은 실험 조건이며 기업 내부 원가나 운영 정책을 추정한 값이 아니다.

## 데이터셋 개요

| 항목 | 내용 |
|---|---|
| 출처 | [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (Dingdong), CC BY 4.0 |
| 규모 | 18개 도시, 898개 매장, 865개 상품, 매장·상품 series 50,000개 |
| `train.parquet` | 2024-03-28~2024-06-25, 90일, 4,500,000행 |
| `eval.parquet` | 2024-06-26~2024-07-02, 7일, 350,000행 |
| 사용 패널 | 두 파일을 이어 붙인 97일 패널(1~97일). RL 리플레이는 50,000개 series를 모두 쓴다 |
| 매장 분할 | 도시별 층화: train 627개 매장(series 34,654개), val 136개(7,824개), eval 135개(7,522개) |
| 단계별 매장 | 최종 캠페인의 모델 적합과 설정 선택(57~70일 검증)에는 `train` 매장만 쓴다. 최종 평가는 같은 78~91일에 `train`·`eval`·`val` 매장 집합별로 고정한 매장–SKU 시나리오 512개에서 각각 집계한다 |
| 주요 열 | `city_id`, `store_id`, `product_id`, `first_category_id`~`third_category_id`, `dt`, `sale_amount`(일 판매량, 정규화), `hours_sale`(24시간 판매량), `hours_stock_status`(24시간 품절 여부), `stock_hour6_22_cnt`(6~22시 품절 시간 수), `discount`, `holiday_flag`, `activity_flag`, 날씨(`precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level`) |

원본 파일명 `eval.parquet`는 마지막 7일을, 이 프로젝트의 매장 분할 `eval`은 135개 매장 집합을 가리킨다. 12월 4일에 학습 매장의 미래 기간과 `eval` 결과를 확인한 후 정책 구조와 학습 설정을 변경했다. `val`은 최종 설계와 튜닝에 사용하지 않았다. [당시 캠페인](results/campaigns/README.md)

이 문서에서 "품절 없는 날"은 `stock_hour6_22_cnt == 0`인 날이다.

## 전처리

`scripts/build_processed_dataset.py`가 처리본과 매장 분할을 만들고, `scripts/build_inventory_replay.py`가 RL·기준선 평가에 쓰는 단계별 리플레이를 만든다.

1. 원본 결합. `train.parquet`와 `eval.parquet`를 이어 붙여 series마다 97일이 빠짐없이 있는 패널을 만든다.
2. 저판매 series 제외. 처리본에서는 97일 중 품절 없는 날의 평균 판매량(×10 전 원자료 단위)이 0.05 미만인 series 16개를 뺀다(50,000개 → 49,984개). 매장 898개는 모두 남는다. 리플레이 생성기는 원본 패널을 다시 읽으므로 이 제외를 적용하지 않는다.
3. ×10 스케일. 일 판매량과 시간별 판매량에 10을 곱한다(`sale_qty = 10 × sale_amount`). 정수화는 5단계의 복원 뒤에 반올림으로 한다.
4. 도시별 층화 매장 분할. 도시마다 매장 순서를 시드 42로 섞고 70% / 15% / 15% 비율로 `train`·`val`·`eval`에 배정한다. 결과는 학습 매장 627개, 보류 매장 136개, 새 매장 135개다.
5. 품절 수요 복원. 24시간 품절 여부에 품절 시간이 하나라도 있는 행이 대상이며, 97일 패널 행의 59.8%에 해당한다. 주 캠페인은 적합 기간 $T$를 49일 또는 70일로 두고 모든 통계를 학습 매장의 1~$T$일 자료로만 추정한다.
   - $p_h$: 시간대 $h$의 수요 비중. `first_category_id` × 주말 여부마다 품절 없는 날의 `hours_sale`로 추정한다.
   - $c_h$: 시간대 $h$의 재고 가중치. 재고가 있으면 1, 품절로 표시됐지만 판매가 있으면(그 시간에 재고가 소진됨) $\alpha$, 판매 없는 품절 시간은 0이다.
   - $Y = \sum_{h:\,c_h>0} y_h$ (재고 가중치가 있는 시간대의 판매량 합), $W = \sum_h c_h p_h$
   - $\mu$: 해당 series의 품절 없는 날 평균 판매량. 이 기록이 없는 series(보류 매장과 새 매장의 series 포함)는 학습 매장의 같은 상품 평균, 같은 카테고리 평균, 전체 평균 순으로 대신한다.
   - $b$: prior strength(일 단위)

   $$\hat D = Y + (1 - W)\,\lambda, \qquad \lambda = \frac{b\mu + Y}{b + W}$$

   리플레이 수요는 $D = \lfloor \max(\texttt{sale\_qty}, \hat D) + 0.5 \rfloor$로 정수화한다. 49일 리플레이에서 $D$가 반올림한 관측 판매량보다 큰 행은 42.1%이다.
6. $\alpha$와 $b$ 선택. 적합 기간의 마지막 7일(49일 적합은 43~49일, 70일 적합은 64~70일) 중 train 매장에서 24시간 모두 재고가 있던 날을 최대 30,000개 표본으로 뽑는다(seed 42). 각 표본의 재고 수준 $s$는 그 series의 더 이른 기간(1~42일 또는 1~63일) 중 품절 없는 날의 판매량 분포에서 20~100% 사이 분위수를 무작위로 골라 정한다. 하루 누적 판매가 $s$를 넘는 시간부터 판매를 자르고 품절로 표시하며, 실제 판매량 $D_{\text{true}}$가 $s$보다 큰 표본만 평가한다. 이때 $\mu$와 $p_h$는 1~42일(또는 1~63일) 자료로 다시 추정한다. $\alpha \in \{0, 0.5, 1\}$, $b \in \{0.25, 0.5, 1, 2, 4\}$의 15개 조합 중 WAPE $= \sum |\max(s, \hat D) - D_{\text{true}}| / \sum D_{\text{true}}$가 가장 낮은 조합을 고른다. 리플레이 파일 메타데이터에 기록된 선택 결과는 다음과 같다.

   | 적합 기간 | 평가 표본 수 | $\alpha$ | $b$ | WAPE |
   |---|---:|---:|---:|---:|
   | 1~49일 | 12,504 | 0.5 | 1.0 | 0.164 |
   | 1~70일 | 11,993 | 0.5 | 1.0 | 0.158 |

7. Promo lift 추정. `v2`에서만 쓴다. train 매장의 1~$T$일 품절 없는 날 중 series 평균 판매량이 1.0(×10 단위) 이상인 series를 쓴다. 판매량을 series 평균으로 나눈 상대 판매량을 만들고, `activity_flag == 1` 또는 `discount < 0.92`인 날을 행사일로 둔다. 카테고리별 비율 $r_c$(행사일 평균 상대 판매량 / 비행사일 평균 상대 판매량)를 전체 비율 $r_g$ 쪽으로 $(n_c r_c + 50\, r_g) / (n_c + 50)$로 축소하고 [1.10, 2.00]으로 자른다. $n_c$는 카테고리의 행사일 수이다.

## 새 체크아웃에서 준비하기

원본은 Git에 넣지 않는다. 프로젝트 루트에서 공식 데이터 파일을 아래 위치에 내려받는다.

```bash
mkdir -p data/raw/freshretailnet-50k/data
curl --fail --location \
  https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/train.parquet \
  --output data/raw/freshretailnet-50k/data/train.parquet
curl --fail --location \
  https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/eval.parquet \
  --output data/raw/freshretailnet-50k/data/eval.parquet
```

URL은 최신 `main`을 가리킨다. 실험에 쓴 revision과 SHA-256은 [아래 표](#실험에-사용한-파일-확인)에 있다. 이미 보관한 원본을 다시 다운로드해 덮어쓰지 않는다.

```bash
# 처리본과 매장 분할을 생성한다.
python -m scripts.build_processed_dataset

# RL: 49일까지 적합한 별도 리플레이 사용
python -m scripts.build_inventory_replay --fit-days 49
```

`build_processed_dataset`은 처리본을 쓰므로 기존 `data/processed/`를 보존해야 한다면 새 체크아웃에서 수행한다. `build_inventory_replay`는 기존 출력 파일이 있으면 실패한다. 49일 리플레이는 1차 학습과 검증 기간(설정 선택)에 쓴다. 70일 리플레이는 최종 재학습과 78~91일의 미래 기간(학습 매장)·새 매장(`eval`)·보류 매장(`val`) 평가에 쓴다. 공개 체크포인트 평가에는 70일 리플레이가 필요하다. [배포 모델 평가](../README.md#model-evaluation)

`v1` 추가 기간 평가는 1~35일로 적합한 별도 리플레이에서 학습하고 43~56일에 평가한다. [추가 기간 평가](results/v1-controls-20261208/README.md)

```bash
python -m scripts.build_inventory_replay --fit-days 70
```

첫 전처리 스크립트는 기존 전체 패널 처리와 매장 분할 생성용이다. **그 스크립트의 90일 기준 복원 수요를 49일 학습의 입력으로 사용하지 않는다.** RL 리플레이 생성기는 원본 패널과 매장 분할을 읽고 단계별 날짜 경계 내에서 사전평균·시간대 프로파일·복원 파라미터를 다시 적합한다. 시나리오 초기화도 워밍업 이전 날짜만 사용한다.

## 실험에 사용한 파일 확인

| 대상 | 값 |
|---|---|
| FreshRetailNet-50K revision | `c374e85975c82816c495acfa904cc55ab14a47d3` |
| `train.parquet` SHA-256 | `6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d` |
| `eval.parquet` SHA-256 | `1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e` |
| 매장 분할 SHA-256 (train 627 · val 136 · eval 135) | `e76cc1c2434ef5add67b40d1c59e9d745d63991882c2a5a400b884b44485400c` |
| 49일 리플레이 SHA-256 | `7a320bd3b6757d4a478addea8562174f5900733a976a4ef43d3070afcb557bbd` |
| 70일 리플레이 SHA-256 | `19652cd12a856aee685236a7840215e75329205067607a130c7ab615f45ebd02` |

이 파일들을 공식 원본에서 다시 생성해 수행한 [독립 재현](results/reproduction-20261206/README.md)(2026-12-06, 판촉 lift 수정 전)에서 학습 없는 정책(Hindsight Oracle(MILP), 기본 CBS, Perishable CBS, GBDT 3종)의 평균 비용은 같은 시기 캠페인의 수치와 소수점 둘째 자리까지 같았다. 현재 결과는 [실험 결과](experiments.md)에 있다.

## 파일 관리

| 위치 | 보관 내용 | Git 포함 |
|---|---|---|
| `data/raw/` | 공식 원본 데이터 | 아니오 |
| `data/processed/` | 처리본, 매장 분할, 단계별 리플레이 | 아니오 |
| `runs/` | 체크포인트, 원래 로그, 실행 시간, 해시 매니페스트 | 아니오 |
| `docs/results/` | run URL·설정·선별한 지표·그래프 수치 | 예 |
| `docs/assets/` | 공유용 그래프 | 예 |

원본 데이터는 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 조건과 공식 데이터셋의 인용 안내를 따른다.
