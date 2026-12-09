# 보고서 발표 자료

발표 자료는 HTML 슬라이드 30장과 여기서 변환한 PDF다. 순서는 RL 논문 구성(연구 질문 → 환경 → 모델 → 학습 설정 → Main table → 분석 → 결론 → 부록)을 따르고, 표와 그래프는 결과 원자료에서 SVG로 그린다. 슬라이드별 근거 문서·코드·실험 결과는 [`SLIDE_SOURCES.md`](SLIDE_SOURCES.md)에, 구성 근거는 [`PAPER_FLOW_REVIEW.md`](PAPER_FLOW_REVIEW.md)에 있다. [최종 캠페인](../results/main-20261208/README.md) · [묶음 수집 대조 실험](../results/v1-controls-20261208/README.md)

| 결과물 | 생성 스크립트 |
|---|---|
| [HTML](freshretail_inventory_rl.html), [PDF](<freshretail-inventory-rl_발표자료.pdf>) | `build_html_deck.py` |

결과물은 모두 스크립트로 다시 만든다. 결과물 파일을 직접 고치면 다음 생성 때 덮어써지므로, 내용은 스크립트에서 고친다.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `build_html_deck.py` | 발표 자료 전체. 슬라이드 내용, 표·그래프(inline SVG), CSS, 슬라이드 넘김 스크립트를 한 파일에 담는다 |
| `SLIDE_SOURCES.md` | 슬라이드별 근거(문서·코드·실험 결과 링크)와 재디자인 검토 수정 내역 |
| `PAPER_FLOW_REVIEW.md` | RL 논문 구성 조사, 덱 흐름 · 수치 · 그림의 문제와 재구성 내역 |
| `equations/` | 수식 LaTeX 원본과 렌더링한 SVG. `render.sh`가 Tectonic과 pdftocairo로 다시 만든다 |
| `cover_inventory.svg` | HTML 표지 그림(재고 선반과 낮아지는 비용 막대) |
| `tools/draw_cover.py` | 표지 그림 `cover_inventory.svg`를 그린다 |
| `tools/check_slides.js` | HTML 슬라이드마다 화면을 찍고 넘침·잘림을 보고한다 |
| `tools/html_to_pdf.js` | HTML 판을 1920×1080 PDF로 저장한다 |
| `tools/package.json`, `tools/package-lock.json` | Node 의존성(playwright 1.57.0)과 `npm run check`, `npm run pdf` 정의 |
| `requirements.txt` | 생성에 쓰는 Python 패키지(SciPy) |

## 준비

한 번만 하면 된다. 명령은 모두 저장소 루트에서 실행한다.

- 발표 자료는 Python 3.12로 생성한다. 화면을 점검하거나 PDF로 변환할 때는 Node.js 18 이상도 필요하다.
- HTML은 Pretendard와 JetBrains Mono를 CDN에서 불러오므로 인터넷 연결이 필요하다.
- 수식을 바꿀 때만 Tectonic과 poppler(`pdftocairo`)가 필요하다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r docs/report/requirements.txt
```

이후 `python` 명령은 `.venv`를 활성화한 상태를 가정한다. 표와 그래프는 [최종 캠페인 폴더](../results/main-20261208/)의 CSV·JSON에서 읽는다.

화면 점검·PDF 변환 도구는 아래 명령으로 설치한다.

```bash
(cd docs/report/tools && npm ci && npx playwright install chromium)
```

- `npx playwright install chromium`을 쓸 수 없는 환경에서는 `PW_EXE=/path/to/chrome`으로 설치된 Chrome·Chromium을 지정한다.

## 다시 만들기

```bash
python docs/report/build_html_deck.py
```

```bash
(cd docs/report/tools && npm run check && npm run pdf)
```

`npm run check`는 `docs/report/.preview/`(Git 제외)에 슬라이드별 화면(`s01.png` …)을 저장하고, 넘치거나 잘린 슬라이드가 있으면 번호와 함께 출력한 뒤 실패로 끝난다. 문제가 없으면 `npm run pdf`가 `freshretail-inventory-rl_발표자료.pdf`를 만든다.

표지 그림을 바꿀 때는 `python docs/report/tools/draw_cover.py`를 실행한 뒤 `build_html_deck.py`부터 다시 실행한다. 생성할 때 SVG를 페이지 안에 넣는다. 수식을 바꿀 때는 `equations/*.tex`를 고치고 `(cd docs/report/equations && sh render.sh)`를 실행한 뒤 다시 생성한다.

## 보기

`freshretail_inventory_rl.html`을 브라우저로 연다. 슬라이드는 1920×1080 화면을 창 크기에 맞춰 줄인 것이다.

| 조작 | 동작 |
|---|---|
| →, ↓, Space, PageDown, 휠, 왼쪽으로 스와이프 | 다음 슬라이드 |
| ←, ↑, PageUp, 오른쪽으로 스와이프 | 이전 슬라이드 |
| Home, End | 처음, 끝 |
| 주소 뒤 `#14` | 14번 슬라이드로 이동 |
| E | 화면에서 글자 편집 켜기·끄기. 편집 중에는 글자 밖 여백을 클릭해야 E와 슬라이드 넘김 키가 동작한다 |
| Ctrl+S (macOS는 Cmd+S) | 편집한 HTML을 새 파일(`freshretail_inventory_rl.html`)로 내려받기 |

E 편집은 발표 직전 오타를 고치는 용도다. 다시 생성하면 사라지므로, 같은 수정을 `build_html_deck.py`에도 반영한다.

## 편집

### 슬라이드 구조

`build_html_deck.py`의 `BUILDERS` 목록 순서가 슬라이드 순서다. 슬라이드 함수 하나가 슬라이드 한 장을 만들고, `(장 번호, 제목, 리드 문장, 본문 HTML)`을 돌려준다.

- 장 번호 1~8은 `CHAPTERS` 순서다. 0은 표지·목차, 9는 부록(`APPENDIX_CHAPTER`, 부록·팀원 기여·참고문헌)이다.
- `BUILDERS`의 `None` 자리는 목차다. `main()`이 장 번호로 쪽 범위를 계산한 뒤 목차를 채우므로 지우지 않는다.
- 목차의 쪽 범위와 상단 진행 표시는 장 번호에서, 쪽 번호는 `BUILDERS` 순서에서 자동으로 계산된다. 본문에 슬라이드 번호를 직접 쓰지 않는다.
- 제목이 `None`이면 표지 배치로 그려지므로 일반 슬라이드에는 제목을 넣는다. 리드 문장이 필요 없으면 `None`을 돌려준다.

슬라이드를 추가하려면 함수를 만들고 `BUILDERS`의 원하는 위치에 넣는다.

```python
def new_result():
    rows = [["알고리즘", "검증 기간 비용"], ["RLOO-PPO", "627.24"], ["GRPO", "631.32"]]
    marks = rank({(1, 1): 627.24, (2, 1): 631.32})  # 한 열 안의 순위: 1위 굵게(항목이 셋 이상이면 2위 밑줄)
    return (6, "주제: 핵심 내용", "측정 조건 한 줄",
            f'<div class="cols c55"><div>{table(rows, marks=marks)}</div><div>{ul(["해석 1", ("항목", "설명")])}</div></div>')
```

### 구성 요소

| 함수·클래스 | 용도 |
|---|---|
| `ul(items, cls)` | 글머리 목록. 항목이 `(머리말, 본문)`이면 머리말을 회색 라벨로 쓴다. `cls="list sm"`은 작은 글씨 |
| `kicker(text)` | 단 위의 소제목(굵은 선 아래 라벨) |
| `table(rows, align, cls, marks, fills, widths)` | 표. `rows[0]`은 머리행, `marks`는 순위 표시, `fills`는 칸 배경색 |
| `rank(values)` | `{키: 비용}`에서 1위(`r1`, 굵게)와 2위(`r2`, 밑줄)를 고른다. 키를 `(행, 열)`로 주면 결과를 `table`의 `marks`에 그대로 넘긴다 |
| `grouped_bars`, `hbars`, `curves_panel`, `telemetry_panel`, `interval_plot`, `forest` | 세로 묶음 막대, 가로 막대, 학습 곡선·일별 행동, 학습 진단, 95% 구간 그림, 테스트 매장 구간 그림(inline SVG) |
| `equation(name, height, alt)` | `equations/`의 수식 SVG를 넣는다 |
| `legend(entries)` | 그래프 범례. 항목은 `(이름, 색, 종류)`이고 종류는 `"box"`(사각형), `"outline"`(점선 사각형), `"line"`·`"dash"`·`"dot"`(실선·파선·점선) |
| `.cols c2`·`c55`, `.cols c64`, `.cols c73` | 본문 2단 배치(5:5, 약 6:4, 약 7:3) |

그래프는 SVG로 그려 HTML 안에 숫자가 그대로 남는다. 그래프 너비는 들어갈 단의 너비에 맞춘다(전체 1680px, `c55`의 한 단은 약 800px, `c64`의 넓은 단은 약 970px, `c73`의 넓은 단은 약 1050px).

### 색과 글꼴

색은 Python 상수(`INK`, `MUTED`, `RULE`, `ACC`, `ACC2`, `G1`~`G3`)와 CSS `:root` 변수(`--ink`, `--muted`, `--rule`, `--accent`, `--accent-2`)에 정의되어 있고, 표지 색은 `tools/draw_cover.py`에 따로 있다. 바꿀 때는 세 곳을 함께 바꾸고 `draw_cover.py`와 `build_html_deck.py`를 다시 실행한다. 모든 그래프에서 같은 대상은 같은 색이다: `ACC`(주황)는 RLOO-PPO, `ACC2`(연한 주황)는 GRPO, `INK`로 채운 막대는 GBDT Shelf-Aware, `INK` 점선 윤곽은 Hindsight Oracle, `G1`~`G3`는 그 밖의 비교 정책과 알고리즘이다. 한국어 본문은 Pretendard, 숫자 축은 JetBrains Mono를 쓴다.

## 작성 규칙

수치와 문장을 바꿀 때는 `build_html_deck.py`를 고친 뒤 HTML과 PDF를 다시 생성한다.

- 제목은 `주제: 핵심` 형태의 명사구로 쓴다. 제목에 부연 설명을 붙이지 않는다.
- 비교 수치는 양쪽과 차이를 모두 적는다(`RLOO-PPO vs GBDT Shelf-Aware: 627.24 vs 669.88, 차이 −42.6 [−51.1, −34.2]`).
- 굵은 글씨는 1위, 밑줄은 2위에만 쓰고, 한 열(또는 한 목록) 안에서 순위를 가릴 때만 쓴다. 행마다, 그래프 범주마다 표시하지 않는다. 예외로 한 지표의 2차원 격자인 hyperparameter 히트맵은 격자 전체에서 1·2위를 표시한다. Hindsight Oracle은 미래 수요를 아는 MILP 계획의 재생 비용이므로 정책 순위에서 뺀다. 비교 대상이 둘이면 1위만 굵게 한다. 제목 외의 머리말, 표 머리행, 라벨은 굵게 하지 않는다.
- 평가 구간은 검증 기간(설정 선택), 테스트 매장(`val`, Main table), 개발 중 평가한 두 매장군(학습 매장 이후 2주, 신규 매장 `eval`), `v1` 추가 기간 평가로 구분한다. 시나리오, 에피소드, 수집 회차(collection), 학습 시드, 평균 14일 총비용, 비용 차이, 절감률 표기를 사용한다.
- 비용 항목은 재고 보유비·품절비·폐기비·고정 발주비·용량 초과비·판촉비로 표기한다.
- 대표 표와 결론은 [최종 캠페인](../results/main-20261208/README.md)의 `summary.md`, `ordering_analysis.md`와 CSV·JSON을 사용한다. `v1` 추가 기간 평가는 [별도 대조 실험](../results/v1-controls-20261208/README.md)의 설정과 시행별 원자료를 따른다.

## 확인할 것

- 1쪽 표지에 팀명·팀원 3명의 학번과 이름·GitHub 저장소 링크가 있고, 29쪽에 팀원별 기여와 공개 자료, 30쪽에 참고문헌이 있는지 확인한다.
- PDF를 열어 HTML과 페이지 수(30쪽)와 내용이 일치하는지 확인한다. 표와 그래프의 글자, 줄바꿈, 링크도 확인한다.
