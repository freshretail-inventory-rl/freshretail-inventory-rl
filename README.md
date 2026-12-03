<div align="center">

# FreshRetail Inventory RL

**실제 판매·품절 데이터로 배우는 재고 발주 정책**

FreshRetailNet-50K · Gymnasium · PyTorch · 강화학습개론 팀 프로젝트

[빠른 시작](#quickstart) · [실험 결과](#results) · [진행 현황·향후 과제](docs/progress.md) · [환경 사양](docs/environment.md) · [W&B](https://forge.coreweave.com/wandb/shtmdgur-sogang-university/freshretail-inventory-rl)

</div>

---

## 무엇을 해결하나요?

**“품절을 줄이면서 재고도 적게 유지하려면, 매일 얼마나 주문해야 할까?”**

딩동(Dingdong)이 공개한 [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)의 판매·품절 기록에서 수요를 복원하고, 동일한 수요 경로에 여러 발주 정책을 적용해 비교한다. 한 정책을 여러 매장·상품에 공유하며, 기존 매장의 미래 기간 일반화를 먼저 평가한다.

```mermaid
flowchart LR
    A[실제 판매 · 품절 기록] --> B[학습 기간 내 수요 복원]
    B --> C[14일 재고 시뮬레이터]
    C --> D[CBS · 강화학습 정책]
    D --> E[비용 · 충족률 · 재고 비교]
```

> **현재 결과는 시뮬레이션의 검증 성능이다.** 복원 수요는 추정치이며, 입고 지연·비용·발주 상한은 우리가 정한 환경 조건이다. 실제 기업의 운영 이익이나 현장 성능으로 해석하지 않는다. 최종 평가 결과는 아직 보고하지 않았다.

## 진행 현황

| 단계 | 수행한 내용 | 관련 자료 |
|---|---|---|
| 데이터 | 매장 분할, 경험적 베이즈 수요 복원, 49/70일 경계 리플레이 생성 | [데이터 준비](docs/data.md) |
| 환경 | 입고 지연·워밍업·판매 손실·종료 비용을 포함한 Gymnasium 환경 | [환경과 평가 계약](docs/environment.md) |
| 기준선 | 고정 발주, capped base-stock(CBS) | [기준선 코드](inventory_sim/baselines.py) |
| 학습 | PPO-GAE, GPU 실행, 시드·학습량 스위프, W&B 지표·산출물 업로드 도구 | [실행 안내](docs/training.md) |
| 모델 연결 | Kev-4B의 공개 관측 입력·41개 선택지·실패 처리 스모크 | [Kev 안내](docs/kev.md) |
| 결과 분석 | 5개 학습 알고리즘 비교, 학습 곡선, 보상·종료 행동·공급 제약 점검 | [실험과 해석](docs/experiments.md) |
| 환경 고도화 · 확장 | 유통기한·신선도 출고·`promo_flag` 가우시안 MDP(`v1`·`v2`), GBDT ML 기준선, 플러그앤플레이 RL 레지스트리 | [환경 사양](docs/environment.md) · [실행 안내](docs/training.md) |

**코드와 결과의 범위:** 이 저장소에는 PPO-GAE 학습 코드가 있다. PPO-MC·Trajectory GRPO·Double DQN·A2C의 원격 실험 결과는 아래에 기록했지만, 해당 학습 구현과 체크포인트는 아직 이 저장소에 포함되지 않았다. 결과 확인과 학습 재현을 구분한다.

<a id="results"></a>

## 실험 결과

**57~70일 검증 512개 시나리오**, 학습 seed `42~46`, 시나리오 선택 seed `43`. 학습 알고리즘당 2,200 collections, 844,800번의 발주 결정이다. CBS는 학습하지 않는 고정 기준선이다.

| 정책 | 평균 14일 비용 ↓ | seed 표준편차 | 기본 CBS 대비 비용 절감 ↑ | 수요 충족률 ↑ |
|---|---:|---:|---:|---:|
| **Trajectory GRPO** | **365.97** | 5.97 | **40.63%** | **83.90%** |
| PPO-GAE | 446.03 | 17.18 | 27.65% | 80.91% |
| Double DQN | 464.96 | 3.30 | 24.58% | 81.95% |
| PPO-MC | 506.67 | 45.58 | 17.81% | 74.58% |
| 기본 CBS | 616.46 | — | — | 62.33% |
| A2C | 766.22 | 99.18 | −24.29% | 55.90% |

![알고리즘별 검증 비용과 학습량](docs/assets/validation-overview.png)

- 선과 음영은 **5개 학습 seed의 평균 ± 표본 표준편차**다. 신뢰구간이 아니다.
- PPO-GAE 점선은 **학습량별 독립 실행**이다. GRPO·DQN·A2C는 한 실행 중 여러 시점에서 검증했다.
- PPO-MC는 **최종 검증값만** 있어 점으로 표시했다. 2,200 이후 값은 PPO-GAE에만 있다.
- 공식 비교는 `CBS(multiplier=3, order_cap=40)` 기준이다. 모든 CBS 변형보다 우월하다는 뜻은 아니다.
- 결과 그룹은 `inventory-algorithms-2200-20261126-a3`. 2026-11-30 W&B API 재확인 시 26개 run 모두 `finished`였으며, 저장한 요약에도 `execution_status=completed`가 기록돼 있다.

[조건·알고리즘 설정·한계](docs/experiments.md) · [run별 지표와 URL](docs/results/validation-20261126.json) · [학습 곡선 수치](docs/results/learning-curves.json)

<a id="quickstart"></a>

## 빠른 시작

Python **3.12** 환경에서 CPU 테스트를 확인했다. 원격 PPO 실험은 PyTorch `2.8.0+cu128` 환경에서 수행했다. 설치 버전·장치가 달라지면 수치가 완전히 같다고 보장하지 않는다.

```bash
git clone https://github.com/shtmdgur/freshretail-inventory-rl.git
cd freshretail-inventory-rl

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rl.txt

# 원본 데이터나 GPU 없이 실행 가능한 합성 사례 테스트
python -m unittest discover -s tests -v
```

실제 데이터 실험은 [데이터 준비](docs/data.md)에 따라 원본 파일·매장 분할·리플레이를 먼저 준비한다. 준비한 뒤 아래 명령으로 검증 기준선과 짧은 PPO 실행을 확인한다.

```bash
# 같은 512개 검증 사례에서 고정 발주와 기본 CBS 비교
python -m scripts.eval_inventory_sim \
  data/processed/inventory_replay_49.parquet \
  --stage validation --limit 512 --seed 43

# CPU의 짧은 학습 예시. 위 결과 표를 재현하는 학습량은 아니다.
python -m scripts.train_inventory_ppo \
  data/processed/inventory_replay_49.parquet \
  --updates 30 --episodes-per-update 32 \
  --seed 42 --validation-seed 43 --validation-limit 512 \
  --output runs/ppo-smoke-seed42.pt
```

출력 체크포인트 경로는 새 경로여야 한다. GPU·5개 seed 스위프·W&B 연동은 [학습과 평가](docs/training.md)를 참고한다. 원본 데이터·학습 가중치·실행 로그는 Git에 포함하지 않는다.

## 환경을 한눈에 보기

| 항목 | 설정 |
|---|---|
| 의사결정 | 매장 하나 × 상품 하나 × 하루 |
| 에피소드 | 공통 워밍업 7일 후 평가 14일 |
| 행동 | 정수 발주 `0~40`, 오늘 주문은 이틀 뒤 입고 |
| 관측 | 재고·입고 예정량·최근 7일 판매/재고/품절·상품 대분류·잔여 일수·달력/행사 |
| 보상 | `−(기말 재고 + 9 × 미충족 수요)` |
| 종료 | 12일째 마지막 발주, 13~14일은 판매·비용만 집계 |
| 제외한 요소 | 유통기한 폐기, 보관 용량 상한, 발주·구매 비용, 상품 간 대체수요 |

복원 수요는 환경 내부에서만 사용한다. 학습 보상은 공통으로 100으로 나누지만 보고 비용은 원래 시뮬레이터 단위다. [전체 사양과 날짜 분할 →](docs/environment.md)

## 향후 과제

필수 과제는 실험 소스·체크포인트·정확한 데이터의 재현성 확보, 최종 설정·학습량 확정, 1~70일 재학습과 78~91일의 기존·새 매장 평가, 최종 보고서·발표 정리다.

행동 궤적 비교, A2C 학습량 연장, PPO-MC 중간 검증 보완, 발주 상한·비용비 민감도, 유통기한·폐기 모델은 선택적 고도화 후보이며 아직 실행하거나 구현하지 않았다. [수행한 작업과 향후 과제 →](docs/progress.md)

## 문서 구성

| 주제 | 문서 |
|---|---|
| 수행한 작업·분석 결과·필수/선택 과제 | [작업 이력과 향후 과제](docs/progress.md) |
| 데이터 출처·수요 복원·파일과 해시 | [데이터 준비와 provenance](docs/data.md) |
| 상태·행동·보상·학습/평가 기간 | [환경과 평가 계약](docs/environment.md) |
| PPO·GPU 스위프·W&B 실행 | [학습과 평가](docs/training.md) |
| 알고리즘 비교·행동 분석·결과의 한계 | [실험 결과와 해석](docs/experiments.md) |
| Kev 입력·응답 검증·스모크 절차 | [Kev 연결과 스모크](docs/kev.md) |

```text
inventory_sim/          # 상태 전이, 시나리오, 기준선, PPO 모듈, Kev 클라이언트
scripts/                # 데이터 준비, 평가, 학습, GPU 스위프, W&B 도구
tests/                  # 환경·분할·보상·학습·연동 테스트
docs/                   # 환경 계약, 실행법, 결과 해석, 작업 이력
  assets/               # GitHub에서 바로 볼 수 있는 그래프
  results/              # 선별한 실험 지표와 재생성 가능한 그래프 자료
data/ · runs/           # 로컬/서버의 원본·리플레이·가중치·로그 (Git 제외)
```

## 레퍼런스

- **데이터:** [FreshRetailNet-50K 논문](https://arxiv.org/abs/2505.16319) · [공식 데이터셋](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) · [공식 수요 복원·예측 코드](https://github.com/Dingdong-Inc/frn-50k-baseline). 데이터 라이선스는 CC BY 4.0이며 이 저장소 코드의 라이선스와는 별개다.
- **알고리즘:** [PPO 논문](https://arxiv.org/abs/1707.06347) · [CleanRL PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py).
- **README 구성 참고:** [CleanRL](https://github.com/vwxyzjn/cleanrl)의 실험 근거·학습 곡선 연결과 [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)의 설치·예제·구현 범위 구성을 참고했다. 문서 구성 참고이며 SB3로 학습했다는 뜻은 아니다.
