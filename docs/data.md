# 데이터 준비와 재현 범위

## 실제 데이터와 시뮬레이션의 경계

[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)는 딩동의 실제 판매·품절 운영 기록을 공개한 데이터셋이다. 매장·상품 ID, 일별/시간별 판매, 시간별 품절 상태, 할인·행사·날씨 등이 포함된다. 원자료의 관측 판매량은 품절 시 잠재 수요를 모두 담지 못한다. [원 논문](https://arxiv.org/abs/2505.16319)

이 프로젝트는 정규화된 원자료의 판매량을 ×10 스케일로 바꾸고 미관측 수요를 복원한 뒤 정수화한다. 이 단위를 실제 상품 개수·원화 비용으로 곧바로 환산하지 않는다. 보유비 1·품절비 9·입고 지연 2일·최대 발주 40은 실험 조건이며 기업 내부 원가나 운영 정책을 추정한 값이 아니다.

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

URL은 최신 `main`을 가리킨다. 엄밀한 재현에는 다운로드 revision과 파일 SHA-256을 별도로 기록해야 한다. 이미 보관한 원본을 다시 다운로드해 덮어쓰지 않는다.

```bash
# 최초 준비: 처리본과 도시별 층화 매장 분할 생성
python -m scripts.build_processed_dataset

# RL: 49일까지 적합한 별도 리플레이 사용
python -m scripts.build_inventory_replay --fit-days 49
```

`build_processed_dataset`은 처리본을 쓰므로 기존 `data/processed/`를 보존해야 한다면 새 체크아웃에서 수행한다. `build_inventory_replay`는 기존 출력 파일이 있으면 실패한다. 70일 적합 리플레이는 최종 재학습·평가 준비용이며, 여기서 보고한 검증 결과에 사용하지 않았다.

```bash
python -m scripts.build_inventory_replay --fit-days 70
```

첫 전처리 스크립트는 기존 전체 패널 처리와 매장 분할 생성용이다. **그 스크립트의 90일 기준 복원 수요를 49일 학습의 입력으로 사용하지 않는다.** RL 리플레이 생성기는 원본 패널과 매장 분할을 읽고 단계별 날짜 경계 내에서 사전평균·시간대 프로파일·복원 파라미터를 다시 적합한다. 시나리오 초기화도 워밍업 이전 날짜만 사용한다.

## 실험에 사용한 파일 확인

PPO 스위프 보고서에 기록된 SHA-256:

| 대상 | SHA-256 |
|---|---|
| 학습 서버의 49일 리플레이 | `0037350b8dc1f1fdf52d9e768933f0d9a97bcd1dbfa11afc8aa549f102b1d2fb` |
| seed 43으로 선택한 검증 512개 ID 목록 | `298ca2f057a5365cbb9c1f06d1aa27e29900723e56bcd9c280f8861cca79e6d0` |

동일 파일명만으로 동일 실험 데이터라고 판단하지 않는다. 확인된 로컬 기본 리플레이의 해시는 `cca4198fd4a2a77e759d010cf56f70dfe2f05a65a44f4eadffb5445b4205df70`으로 서버 실험과 달랐다. 서버 버전은 로컬 보존 자료의 `runs/handoff-sogang-h200-20261124/remote-variants/data/processed/inventory_replay_49.parquet`에 별도로 보존돼 있다. 이 경로는 Git에 포함되지 않는다. 동일 실험의 재현에는 해당 파일과 매장 분할이 별도로 필요하다.

**현재 저장소만으로 결과 표의 수치를 완전히 재현할 수 있다고 주장하지 않는다.** 원격 실험 리플레이·체크포인트와 PPO 외 알고리즘 구현의 확보·저장소 반영이 남아 있다. 이번 문서 정리에서는 전체 원본 데이터 재다운로드·복원 파이프라인 재실행을 수행하지 않았다. 합성 테스트와 CLI 확인의 범위를 전체 데이터 재현과 구분한다.

## 파일 관리

| 위치 | 보관 내용 | Git 포함 |
|---|---|---|
| `data/raw/` | 공식 원본 데이터 | 아니오 |
| `data/processed/` | 처리본, 매장 분할, 단계별 리플레이 | 아니오 |
| `runs/` | 체크포인트, 원래 로그, 실행 시간, 해시 매니페스트 | 아니오 |
| `docs/results/` | run URL·설정·선별한 지표·그래프 수치 | 예 |
| `docs/assets/` | 공유용 그래프 | 예 |

원본 데이터는 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 조건과 공식 데이터셋의 인용 안내를 따른다.
