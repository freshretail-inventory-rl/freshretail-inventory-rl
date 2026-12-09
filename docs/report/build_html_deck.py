"""Build the HTML slide report: docs/report/freshretail_inventory_rl.html.

One HTML file on a fixed 1920x1080 stage (scaled to the window), Swiss grid theme, Pretendard.
Emphasis rule: in tables only (never charts), bold (.r1) marks the lowest cost and underline (.r2) the second
lowest, ranking values down one column or list (never per row or per chart category); the hyperparameter heatmap, one
metric on a 2-D grid, is ranked as a whole. Hindsight Oracle is excluded from
ranks; with two items only the lower one is bold. Nothing else is bold except slide titles.
Slides follow paper order (environment, models, training setup, main table, numbered analyses). Tables and
figures are drawn as inline SVG from the result files in docs/results/main-20261208.
Per-slide sources: docs/report/SLIDE_SOURCES.md.
Run from the repository root:
    python docs/report/build_html_deck.py
"""

import base64
import csv
import json
import re
from html import escape
from pathlib import Path
from statistics import mean, stdev

from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "report" / "freshretail_inventory_rl.html"
RESULTS = ROOT / "docs" / "results" / "main-20261208"
TRIALS_CSV = RESULTS / "all_trials.csv"
REPO_URL = "https://github.com/freshretail-inventory-rl/freshretail-inventory-rl"
RELEASE_TAG = "final-models-20261208"
RELEASE_URL = f"{REPO_URL}/releases/tag/{RELEASE_TAG}"
MAIN_RESULTS_URL = f"{REPO_URL}/tree/main/docs/results/main-20261208"
V1_RESULTS_URL = f"{REPO_URL}/tree/main/docs/results/v1-controls-20261208"
DATASET_URL = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K"
TEAM_NAME = "너굴맨"
TEAM_MEMBERS = (
    ("20211021", "노승혁", [
        "재고 시뮬레이터 v0~v2 자체 구축. 수요 복원, 판촉 효과 보정, 유통기한·발주·용량 규칙 구현",
        "데이터 전처리 파이프라인 구현",
        "RL 6종 구현, 알고리즘 등록 구조와 hurdle 정책 설계",
        "GBDT 기준선 3종과 Hindsight Oracle 구현",
        "전체 실험 일괄 실행 스크립트 작성, 주 캠페인 실행과 결과 그래프 생성",
    ]),
    ("20230741", "박광웅", [
        "독립 재현 및 학습 시드 신뢰구간 산출",
        "하이퍼파라미터 비교 실험과 튜닝 휴리스틱 기준선 구현",
        "학습량·시드 수 민감도와 발주 방식 분석",
        "학습된 모델 공개",
        "GitHub Actions 기반 지속적 통합(CI) 구축, 문서 정리",
        "PPT 디자인",
    ]),
    ("120260607", "신대니", [
        "v1 PPO 묶음 수집 방식 비교",
        "43~56일 추가 평가와 매장별 신뢰구간 분석",
        "배포 모델 평가 명령 작성",
        "보고서 정리 및 PPT 초안 작성",
    ]),
)

CHAPTERS = ["주제 및 목표", "환경 및 데이터셋", "State · Action · Reward", "모델: RL 알고리즘 · 비교 정책",
            "학습 설정 · hyperparameter", "주요 결과 (Main table)", "추가 분석", "결론"]
APPENDIX_CHAPTER = len(CHAPTERS) + 1
APPENDIX = "부록 · 팀원 기여 · 참고문헌"

# Palette (also in :root below). ACC = RLOO-PPO, ACC2 = GRPO, INK = GBDT Shelf-Aware.
INK, MUTED, RULE = "#111111", "#5f5f5a", "#d9d9d4"
ACC, ACC2 = "#e2531c", "#f0915f"
G1, G2, G3 = "#5c5c58", "#9a9a94", "#c9c9c3"
SLIDE_BG = "#fbfbf9"


# ------------------------------------------------------------------ small HTML helpers

def ul(items, cls="list"):
    """items: str or (head, body). Heads are a muted label, never bold (bold is reserved for rank 1)."""
    lis = []
    for item in items:
        if isinstance(item, tuple):
            head, body = item
            lis.append(f'<li><span class="h">{head}</span>{body}</li>')
        else:
            lis.append(f"<li>{item}</li>")
    return f'<ul class="{cls}">{"".join(lis)}</ul>'


def kicker(text):
    return f'<h3 class="kicker">{text}</h3>'


def table(rows, align=None, cls="data", marks=None, fills=None, widths=None):
    """rows[0] is the header. marks: {(r, c): "r1" | "r2"}; fills: {(r, c): css color}."""
    marks, fills = marks or {}, fills or {}
    align = align or ["l"] + ["r"] * (len(rows[0]) - 1)
    cols = "".join(f'<col style="width:{w}">' for w in widths) if widths else ""
    head = "".join(f'<th class="{a}">{h}</th>' for h, a in zip(rows[0], align))
    body = []
    for r, row in enumerate(rows[1:], 1):
        if isinstance(row, str):  # group label row
            body.append(f'<tr class="grp"><td colspan="{len(rows[0])}">{row}</td></tr>')
            continue
        cells = []
        for c, (v, a) in enumerate(zip(row, align)):
            klass = " ".join(filter(None, [a, marks.get((r, c))]))
            style = f' style="background:{fills[(r, c)]}"' if (r, c) in fills else ""
            cells.append(f'<td class="{klass}"{style}>{v}</td>')
        body.append(f"<tr>{''.join(cells)}</tr>")
    return f'<table class="{cls}"><colgroup>{cols}</colgroup><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def rank(values):
    """{key: cost} -> {key: "r1"/"r2"}; underline only when there are more than two items."""
    order = sorted(values, key=values.get)
    marks = {order[0]: "r1"}
    if len(order) > 2:
        marks[order[1]] = "r2"
    return marks


def num(v, fmt="{:.2f}"):
    return fmt.format(v).replace("-", "−")


# ------------------------------------------------------------------ SVG charts

def svg_open(w, h):
    return f'<svg class="chart" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">'


def y_axis(x0, x1, y0, h, vmin, vmax, step, fmt="{:.0f}"):
    out, v = [], vmin
    while v <= vmax + 1e-9:
        y = y0 + h - (v - vmin) / (vmax - vmin) * h
        out.append(f'<line class="grid" x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}"/>'
                   f'<text class="ax" x="{x0 - 12}" y="{y + 6:.1f}" text-anchor="end">{num(v, fmt)}</text>')
        v += step
    return "".join(out)


def legend(entries):
    """entries: (label, color, kind) with kind in {"box", "line", "dash", "dot", "outline"}."""
    spans = []
    for label, color, kind in entries:
        if kind == "box":
            mark = f'<i class="sw" style="background:{color}"></i>'
        elif kind == "outline":
            mark = f'<i class="sw" style="border:2px dashed {color}"></i>'
        else:
            style = {"line": "solid", "dash": "dashed", "dot": "dotted"}[kind]
            mark = f'<i class="ln" style="border-top:3px {style} {color}"></i>'
        spans.append(f"<span>{mark}{label}</span>")
    return f'<div class="legend">{"".join(spans)}</div>'


def grouped_bars(categories, series, colors, w, h, vmax, step, label_fmt="{:.0f}", outline=()):
    """Vertical grouped bars; outline: series indices drawn as dashed outlines."""
    x0, y0, pw, ph = 70, 30, w - 80, h - 80
    gw = pw / len(categories)
    bw = (gw * 0.9) / len(series)
    out = [svg_open(w, h), y_axis(x0, x0 + pw, y0, ph, 0, vmax, step)]
    for g, cat in enumerate(categories):
        gx = x0 + g * gw + gw * 0.05
        for k, ((_, vals), color) in enumerate(zip(series, colors)):
            v = vals[g]
            bh = v / vmax * ph
            x, y = gx + k * bw, y0 + ph - bh
            if k in outline:
                out.append(f'<rect x="{x + 1:.1f}" y="{y:.1f}" width="{bw - 6:.1f}" height="{bh:.1f}" fill="none" '
                           f'stroke="{color}" stroke-width="2" stroke-dasharray="6 4"/>')
            else:
                out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw - 4:.1f}" height="{bh:.1f}" fill="{color}"/>')
            out.append(f'<text class="val" x="{x + (bw - 4) / 2:.1f}" y="{y - 9:.1f}" text-anchor="middle">'
                       f'{label_fmt.format(v)}</text>')
        out.append(f'<text class="cat" x="{x0 + g * gw + gw / 2:.1f}" y="{y0 + ph + 38}" text-anchor="middle">{cat}</text>')
    out.append(f'<line class="base" x1="{x0}" x2="{x0 + pw}" y1="{y0 + ph}" y2="{y0 + ph}"/></svg>')
    return "".join(out)



# ------------------------------------------------------------------ slides
# Each builder returns (chapter, title, lead, body_html); chapter 0 = cover/agenda, 8 = appendix.

# Isometric rack + falling cost bars; the orange last bar is the lower cost of the learned policy.
COVER_SVG = (Path(__file__).with_name("cover_inventory.svg").read_text().strip()
             .replace("<svg ", '<svg class="sq" ', 1))


def agenda(ranges):
    items = "".join(f'<li><span class="no">{k:02d}</span><span>{c}</span><span class="pp">{ranges[k]}</span></li>'
                    for k, c in enumerate(CHAPTERS, 1))
    items += f'<li class="extra"><span class="no">+</span><span>{APPENDIX}</span><span class="pp">{ranges[APPENDIX_CHAPTER]}</span></li>'
    return (0, "목차", None,
            f'<ol class="agenda">{items}</ol>')





SEED_CI = json.loads((RESULTS / "seed_ci_vs_gbdt_sa.json").read_text())
STORE_CI = json.loads((RESULTS / "store_cluster_intervals.json").read_text())


def ci(preset, stage, model):
    """RL − GBDT Shelf-Aware difference and Welch 95% interval from seed_ci_vs_gbdt_sa.json."""
    d = next(r["difference"] for r in SEED_CI
             if (r["preset"], r["stage"], r["model"]) == (preset, stage, model) and r["phase"] != "ablation_49")
    return d["diff"], d["ci_low"], d["ci_high"]


# ---- slides, part 1



def equation(name, height, alt):
    """LaTeX equation rendered by docs/report/equations/render.sh, inlined as an SVG image."""
    svg = (ROOT / "docs" / "report" / "equations" / f"{name}.svg").read_bytes()
    return (f'<img class="eq" style="height:{height}px" alt="{escape(alt)}" '
            f'src="data:image/svg+xml;base64,{base64.b64encode(svg).decode()}">')


def step_rows(items):
    """items: (head, [lines]) -> numbered .steps rows, one <p> per line."""
    return "".join(f'<div class="step"><span class="no">{i:02d}</span><div><p class="st">{h}</p>'
                   + "".join(f"<p>{line}</p>" for line in lines) + "</div></div>"
                   for i, (h, lines) in enumerate(items, 1))


def s_cover():
    team = "".join(f"<p>{sid}&nbsp;&nbsp;{name}</p>" for sid, name, _ in TEAM_MEMBERS)
    return (0, None, None, f"""
<div class="cover">
  <div class="k">강화학습개론 팀 프로젝트</div>
  {COVER_SVG}
  <h1>FreshRetail<br>Inventory <em>RL</em></h1>
  <p class="sub">실제 판매·품절 데이터 기반 신선식품 재고 발주·판촉 정책 학습</p>
  <div class="meta">
    <div><span class="lab">{TEAM_NAME} · 팀원 {len(TEAM_MEMBERS)}명</span>{team}</div>
    <div><span class="lab">GitHub</span><p><a href="{REPO_URL}">github.com/freshretail-inventory-rl/freshretail-inventory-rl</a></p>
      <p class="muted">코드 · README 실행 방법 · 학습된 모델 90개(Release)</p></div>
  </div>
</div>""")


def s_topic():
    cards = [("lead time 2일", ["오늘 발주한 상품은 이틀 뒤 아침에 입고. 입고 전 이틀의 수요까지 고려해야 함"]),
             ("유통기한 3일 (프리셋 v1·v2)", ["입고 후 3일 안에 팔지 못한 재고는 1단위당 폐기 비용 12"]),
             ("고정 발주비 12 · 용량 50", ["대량 발주 시 고정 발주비는 줄지만 재고 보유비와 용량 초과비가 증가"])]
    return (1, "프로젝트 목표: 14일 재고 총비용 최소화",
            "신선식품 매장의 일별 발주량과 판촉 실행 여부를 강화학습 정책으로 결정",
            f"""<div class="cols c2">
<div>{kicker("문제 정의")}{ul([
        ("의사결정", "매장·상품별 매일 발주량(0~40), 판촉 포함 환경(프리셋 v2)에서는 판촉 실행 여부"),
        ("목표", "14일 총비용 최소화. 재고 보유비·품절비·폐기비·고정 발주비·용량 초과비·판촉비의 합"),
        ("데이터", "FreshRetailNet-50K의 실제 판매·품절 기록. 품절로 관측되지 않은 수요를 복원해 재생"),
        ("비교 대상", "수요 예측 후 규칙으로 발주하는 GBDT Shelf-Aware, 휴리스틱, 미래 수요를 아는 Hindsight Oracle")],
        "list roomy")}</div>
<div>{kicker("강화학습 적용 이유")}<p class="intro">오늘의 발주·판촉이 며칠 뒤의 재고와 비용을 바꾸는 순차 의사결정</p>
<div class="steps">{step_rows(cards)}</div>
<p class="conclude">→ 14일 누적 reward(−비용)를 직접 최적화하는 정책을 학습</p></div>
</div>""")


def s_questions():
    rows = [["연구 질문", "결과", "근거"],
            ["Reinforcement Learning 정책이 Supervised Learning 정책(GBDT Shelf-Aware)보다 비용을 줄이는가",
             "v2 테스트 매장 RLOO-PPO 671.97 vs 712.12, 5.6% 절감. 학습 시드 · 매장 재표집 95% 구간 모두 0 미만", "Main table (15~16쪽)"],
            ["어떤 환경 요소에서 차이가 생기는가",
             "용량 제약부터 차이 발생, 판촉 결정 추가 시 최대. 최저 RL 절감률 v0 0.8% → v1 3.3% → v2 5.6%", "분석 1"],
            ["어떤 RL 알고리즘이 효과적인가",
             "그룹 기반 advantage(RLOO-PPO, GRPO)만 두 구간 모두 0 미만. critic 기반 정책은 품절비 증가", "분석 2~4"],
            ["정책은 무엇을 다르게 하는가",
             "더 적게, 한 번에 더 많이 발주(14일 8.14회 vs 9.07회). 용량 초과비 · 폐기비 · 고정 발주비 절감", "분석 5~6"],
            ["결과가 평가 조건에 얼마나 민감한가",
             "개발 중 평가한 매장군 4.6% · 5.9% 절감, 판촉 가정 변경 · 학습량 2배 · 시드 15개에서도 0 미만", "분석 7~9"]]
    t = table(rows, align=["l", "l", "l"], cls="data", widths=["32%", "52%", "16%"])
    return (1, "연구 질문과 주요 결과",
            "실제 판매 기록으로 만든 신선식품 재고 환경에서 강화학습 정책의 비용 절감 여부와 그 조건 검증", t)


def s_pipeline():
    stages = [("공개 데이터", "FreshRetailNet-50K의 898개 매장, 5만 개 매장·상품 판매·품절 기록"),
              ("팀이 구현한 재고 환경", "품절 수요 복원 → 입고·발주·판매·폐기 처리 → 일별 비용 계산"),
              ("최종 환경 v2", "v0의 기본 발주에 v1의 유통기한·용량 제약을 더하고, v2에서 판촉까지 결정")]
    flow = '<span class="arrow">→</span>'.join(
        f'<div class="pbox{" dark" if i == 1 else ""}"><p class="st">{h}</p><p>{b}</p></div>'
        for i, (h, b) in enumerate(stages))
    checks = [("수요 복원", "품절이 없던 날의 판매를 가린 뒤 복원. WAPE: 49일 적합 16.4%, 70일 적합 15.8%"),
              ("단위·회귀 테스트", "발주·입고, 보상 계산, 학습·평가 등 테스트 61개. CPU에서 60개 통과, CUDA 전용 1개 건너뜀."),
              ("MILP 계획 재생", "미래 수요로 구한 발주·판촉 계획을 환경에서 재생. 12개 평가 조합에서 재생 비용과 목적값 대조(11쪽)")]
    cells = "".join(f'<div class="g1-check"><p class="st">{h}</p><p>{b}</p></div>' for h, b in checks)
    links = [("데이터셋 페이지", DATASET_URL),
             ("원본 train.parquet", f"{DATASET_URL}/resolve/main/data/train.parquet"),
             ("원본 eval.parquet", f"{DATASET_URL}/resolve/main/data/eval.parquet")]
    raw = '<span class="g1-sep">·</span>'.join(f'<a class="u" href="{u}">{t}</a>' for t, u in links)
    env = f'<a class="u" href="{REPO_URL}/blob/main/inventory_sim/env.py">InventoryEnv 구현</a>'
    return (2, "공개 판매 기록 기반 재고 시뮬레이터 자체 구축",
            "Gymnasium 인터페이스의 InventoryEnv 자체 구현. reset: 매장·상품 선택, step: 하루 운영",
            f"""<div class="flow g1-flow">{flow}</div>
<div>{kicker("구현 검증")}<div class="g1-c3">{cells}</div></div>
<div class="g1-links"><p><span class="muted g1-lab">공개 원자료</span>{raw}<span class="g1-sep">|</span>{env}</p>
<p class="muted">두 원본 파일을 결합한 뒤 학습 기간과 평가 매장군을 새로 분할(12쪽)</p></div>""")


def s_dataset():
    stats = [("898", "매장 (18개 도시)"), ("865", "상품"), ("50,000", "매장·상품 series"), ("97일", "2024-03-28 ~ 07-02")]
    kpis = "".join(f'<div class="kpi"><p class="big">{n}</p><p>{l}</p></div>' for n, l in stats)
    split = table([["분할", "매장 수", "series 수", "사용 단계"],
                   ["train", "627", "34,654", "학습 매장: 학습 · 검증 · 개발 중 평가"],
                   ["val", "136", "7,824", "테스트 매장: 대표 테스트"],
                   ["eval", "135", "7,522", "신규 매장: 개발 중 평가"]], align=["l", "r", "r", "l"],
                  widths=["16%", "17%", "20%", "47%"])
    return (2, "데이터셋: FreshRetailNet-50K 실제 판매·품절 기록",
            "중국 신선식품 유통업체 Dingdong이 공개한 매장·상품별 일별·시간별 판매와 품절 기록 (CC BY 4.0)",
            f"""<div class="kpis">{kpis}</div>
<div class="cols c2">
<div>{kicker("주요 열")}{ul([
        ("판매", "일 판매량(sale_amount, 정규화), 24시간 판매량(hours_sale)"),
        ("품절", "24시간 품절 여부(hours_stock_status), 품절 시간 포함 행 59.8%"),
        ("달력·행사", "할인율(discount), 휴일, 행사 여부(activity_flag)"),
        ("상품", "대분류~소분류 카테고리 ID")])}</div>
<div>{kicker("매장 분할: 도시별 층화, 시드 42, 70% / 15% / 15%")}{split}</div>
</div>""")


def s_preprocessing():
    steps = [("원본 결합과 스케일 변환", ["train·eval 파일을 결합해 97일 패널 구성", "판매량 ×10 스케일 변환, 복원 후 정수화"]),
             ("품절 수요 복원", ["시간대 수요 비중 p_h(상품 대분류 × 주말 여부), 재고 가중치 c_h로 empirical Bayes 추정"]),
             ("α · b 선택", ["적합 기간 마지막 7일에 인위적 품절을 만들어 가중 절대 백분율 오차(WAPE)가 가장 작은 조합 선택"]),
             ("판촉 lift 추정 (v2)", ["카테고리별 행사일 / 비행사일 판매량 비율, [1.10, 2.00]으로 제한",
                                    "판촉일 수요 승수: lift + 표준편차 0.25 Gaussian 노이즈, [1.0, 2.5]로 제한해 판촉이 수요를 줄이지 않음",
                                    "재생 기록상 이미 행사·할인일인 날의 판촉은 추가 수요의 35%만 반영(감쇠 0.35)"])]
    wape = table([["적합 기간", "평가 표본 수", "α", "b", "WAPE"],
                  ["1~49일", "12,504", "0.5", "1.0", "0.164"],
                  ["1~70일", "11,993", "0.5", "1.0", "0.158"]], widths=["24%", "26%", "16%", "16%", "18%"])
    return (2, "전처리: 품절로 가려진 수요 복원",
            "품절 시간에는 관측 판매량이 실제 수요보다 작으므로, 시간대별 판매 비중으로 수요를 복원해 시뮬레이터에서 재생",
            f"""<div class="cols c2">
<div class="steps g1-steps">{step_rows(steps)}</div>
<div><div class="panel">
  <p class="plab">복원 수요</p>
  {equation("demand", 92, "D̂ = Y + (1 − W)λ, λ = (bμ + Y) / (b + W), W = Σ c_h p_h")}
  <p>Y: 재고 가중치가 있는 시간(c_h &gt; 0)의 판매 합, p_h: 시간대 h의 판매 비중</p>
  <p>μ: 품절 없는 날 평균 판매, b: prior strength</p>
  <p>α: 판매가 있던 품절 시간의 재고 가중치 c_h</p>
</div>{wape}{ul([
        "모든 통계는 train 매장의 적합 기간(1~49일 또는 1~70일) 자료로만 추정해 평가 기간 정보가 들어가지 않도록 함",
        "WAPE = 복원 절대오차의 합 / 품절로 가리기 전 판매량의 합"], "list sm")}</div>
</div>""")


# ---- slides, part 2


def s_mdp():
    state = table([["state 키", "shape", "내용", "프리셋"],
                   ["inventory", "(1,)", "아침 입고 후 현재 재고", "전체"],
                   ["next_arrival", "(1,)", "내일 아침 입고 예정량(어제 발주분)", "전체"],
                   ["history", "(7, 3)", "직전 7일 판매량 · 기말 재고 · 품절 여부", "전체"],
                   ["category", "(1,)", "상품 대분류 ID", "전체"],
                   ["days_remaining", "(1,)", "남은 에피소드 일수", "전체"],
                   ["calendar", "(3, 4)", "오늘~모레 요일 · 휴일 · 할인 · 행사", "전체"],
                   ["order_allowed", "스칼라", "오늘 발주 가능 여부", "전체"],
                   ["inventory_by_age", "(3,)", "유통기한 코호트별 재고", "v1 · v2"],
                   ["aux_history", "(7, 2)", "직전 7일 폐기량 · promo_flag", "v1 · v2"],
                   ["action_mask", "(41,) / (82,)", "오늘 선택 가능한 action", "v1 · v2"]],
                  align=["l", "l", "l", "l"], cls="data tight", widths=["24%", "17%", "45%", "14%"])
    return (3, "MDP 설계: state와 action", "프리셋 v0 → v1 → v2로 신선식품 조건과 판촉 결정을 단계적으로 추가",
            f"""<div class="cols c73">
<div>{state}{ul([
        "에피소드당 의사결정 시점: v0 · v1 12회(1~12일), v2 14회(13~14일은 판촉만 결정)",
        "정책 입력: state와 함께 수요 추정 · 재고 투영 · 용량 여유 등 파생 특징(v0 14개, v1 · v2 22개). "
        "hurdle 정책은 이 특징으로 계산한 base-stock 기준 재고(anchor)를 발주량 분포의 중심으로 사용"], "list sm")}</div>
<div>{kicker("action")}
<div class="panel"><p class="plab">v0 · v1</p><p class="formula">Discrete(41)</p><p>발주량 0~40</p></div>
<div class="panel"><p class="plab">v2</p><p class="formula">Discrete(82)</p><p>promo_flag × 41 + 발주량</p></div>
{ul(["hurdle 정책: 발주 여부를 먼저 정하고 발주량 분포를 따로 출력",
     "마지막 2일은 발주 0으로 고정",
     "v1 · v2는 이 제약을 action_mask로 전달하고, v2는 마지막 2일에도 판촉 선택 가능"], "list sm")}</div>
</div>""")


def s_reward():
    coef = table([["계수", "의미", "v0", "v1", "v2"],
                  ["h (holding)", "기말 재고 1단위", "1", "1", "1"],
                  ["p (shortage)", "미충족 일반 수요 1단위", "9", "9", "9"],
                  ["s (spoilage)", "폐기 1단위", "0", "12", "12"],
                  ["K (fixed order)", "발주한 날 1회", "0", "12", "12"],
                  ["o (overflow)", "용량 50 초과 1단위", "0", "12", "12"],
                  ["F (promo fixed)", "판촉한 날 1회", "0", "0", "2"],
                  ["u (promo unit)", "판촉일 판매 1단위", "0", "0", "1.2"],
                  ["φ", "당일 입고분에 대한 u 비율", "–", "–", "0.25"]],
                 align=["l", "l", "c", "c", "c"], cls="data tight", widths=["28%", "36%", "12%", "12%", "12%"])
    return (3, "보상 설계 · 강화학습 정책이 줄이는 비용",
            "환경 reward = −c_t, RL 학습에서는 1/100로 스케일. 할인율 γ = 1이므로 에피소드 return은 14일 총비용의 음수에 비례",
            f"""<div class="panel wide c">{equation("cost", 82, "c_t = h E_t + p L_t + s W_t + K 1[q_t > 0] + o O_t + 1[m_t = 1](F + u(S_old + φ S_fresh))")}
<p class="c muted">E: 기말 재고 · L: 미충족 일반(비판촉) 수요 · W: 폐기량 · q: 발주량 · O: 용량 초과량 · m: promo_flag · S_old · S_fresh: 판촉일 판매량 중 전날 이전 입고분 · 당일 입고분</p></div>
<div class="cols c64">
<div>{coef}</div>
<div>{kicker("프리셋별 환경 차이")}{ul([
        ("비용 단위", "품절 1단위 9, 재고 1단위 보유 하루 1. 품절에 더 큰 비용"),
        ("v0", "결정론적 복원 수요, FIFO"),
        ("v1", "유통기한 3일, 고정 발주비 · 용량, 수요 노이즈 표준편차 0.15, 최신 입고분부터 팔리는 수요 비율(LIFO 비율) 0.75"),
        ("v2", "판촉 결정 추가. 판촉일에는 카테고리별로 수요가 늘고 LIFO 비율이 0.10으로 낮아짐")], "list sm")}</div>
</div>""")


def s_baselines():
    gap_url = f"{REPO_URL}/blob/main/docs/results/main-20261208/final_unseen_70_results.json#L10080-L10081"
    t = table([["정책", "발주 · 판촉 방법", "비교 목적"],
               ["Hindsight Oracle (MILP)", "혼합정수선형계획(MILP)으로 14일 발주 · 판촉을 결정", "미래 정보의 가치"],
               ["기본 CBS", "Capped Base-Stock. 최근 비품절 판매량의 3일치를 목표 재고로 설정", "기본 발주 규칙"],
               ["Perishable CBS", "잔여 유통기한을 반영해 CBS 발주량을 조정", "폐기 위험 반영"],
               ["튜닝 휴리스틱", "CBS 두 종류의 목표 재고 배수를 학습 기간에서 선택", "규칙 튜닝 효과"],
               ["GBDT Naive", "수요의 90% 분위수로 목표 재고를 설정", "수요 예측"],
               ["GBDT Tuned", "학습 기간에서 목표 분위수를 선택", "예측 규칙 튜닝"],
               ["GBDT Shelf-Aware", "3일 수요 분위수와 1일 중앙값으로 발주 · 판촉 결정", "주 비교 정책"]],
              align=["l", "l", "l"], cls="data", widths=["25%", "56%", "19%"])
    return (4, "비교 정책 · Rule-based Heuristic, Supervised Learning, Oracle",
            "주 비교 대상: 수요를 예측한 뒤 발주량과 판촉 여부를 정하는 GBDT Shelf-Aware",
            t + ul(["GBDT Shelf-Aware의 분위수 · 최소 발주량 · 판촉 기준: 학습 기간 시나리오 256개로 선택",
                    "Oracle 비용: 미래 수요를 아는 14일 계획을 환경에서 실행한 값",
                    "재생 비용 − MILP 목적값: 12개 조합별 평균의 최댓값 0.2363, 개별 사례의 최댓값 38.0 "
                    f'<a class="u" href="{gap_url}">재생 비용과 목적값 대조</a>'], "list sm"))


def s_algorithms():
    name = lambda n, c: f'<span style="color:{c}">{n}</span>'
    t = table([["알고리즘", "advantage · 타깃", "critic", "업데이트", "수집 회차당"],
               [name("GRPO", ACC2), "에피소드 총 reward − 같은 그룹 나머지 평균, 그룹 표준편차로 나눔", "없음", "PPO clip", "4 epoch"],
               [name("RLOO-PPO", ACC), "발주 시점별 reward-to-go − 같은 그룹 나머지 에피소드의 같은 시점 평균, 그룹 표준편차로 나눔",
                "없음", "PPO clip", "4 epoch"],
               ["PPO-GAE", "GAE (λ = 0.95)", "있음", "PPO clip", "4 epoch"],
               ["PPO-MC", "Monte Carlo reward-to-go − critic 가치", "있음", "PPO clip", "4 epoch"],
               ["A2C (변형)", "GAE (λ = 0.95)", "있음", "미니배치 정책 경사", "2 epoch"],
               ["Double DQN", "online 네트워크가 고른 action을 target 네트워크로 평가한 TD 타깃", "Q-network", "Huber TD loss",
                "gradient step 8회"]],
              align=["l", "l", "c", "l", "l"], cls="data tight", widths=["14%", "47%", "10%", "16%", "13%"])
    return (4, "RL 알고리즘 6종: advantage 추정 방식 비교",
            "정책 경사법 5종: 발주 여부와 수량을 나눠 고르는 hurdle 정책 공유. Double DQN: 발주량에 대해 오목한 이차 Q 함수 학습",
            f"""{t}<div class="cols c2">
<div>{kicker("그룹 기반 advantage (GRPO · RLOO-PPO)")}{ul([
        "같은 시나리오 ID와 수요 노이즈를 그룹 크기(4)만큼 반복한 에피소드를 한 그룹으로 보고(common random numbers), 그룹 안의 비교로 critic을 대신함",
        "GRPO는 한 에피소드의 모든 의사결정 시점(v0 · v1 12개, v2 14개)이 같은 advantage, RLOO-PPO는 시점마다 다른 advantage"],
       "list sm")}</div>
<div>{kicker("이 실험의 A2C 업데이트")}{ul([
        "한 번 수집한 배치를 미니배치로 나눠 2 epoch 학습. GAE 고정, critic에 Huber loss",
        "두 번째 epoch에도 importance ratio 보정과 PPO clip 없음"], "list sm")}</div>
</div>""")


def s_hparams():
    common = table([["항목", "값"],
                    ["학습량", "수집 750회 × 회차당 에피소드 64개"],
                    ["hidden size · minibatch", "128 · 256"],
                    ["옵티마이저 · 학습률", "Adam · cosine decay<br>정책 경사법은 초기값의 8%까지"],
                    ["entropy weight", "0.004 → 0.0006 선형 감소"],
                    ["그룹 크기 (GRPO · RLOO-PPO)", "4"],
                    ["PPO clip · epoch", "0.2 · 4"],
                    ["GAE λ · value weight", "0.95 · 0.5"],
                    ["할인율 · reward scale", "1 · 1/100"],
                    ["gradient clipping", "최대 norm 1.0"]], align=["l", "l"], cls="data tight xs", widths=["45%", "55%"])
    per_algo = [("RLOO-PPO", "3e-3", "그룹 크기 4", 625.87), ("GRPO", "3e-3", "그룹 크기 4", 633.78),
                ("PPO-GAE", "6e-3", "–", 651.10), ("PPO-MC", "1.5e-3", "–", 656.99),
                ("Double DQN", "6e-3", "–", 687.21), ("A2C", "5e-4", "epoch 2", 691.04)]
    marks = {(r, 3): m for r, m in rank({r: v for r, (*_, v) in enumerate(per_algo, 1)}).items()}
    algo_t = table([["알고리즘", "학습률", "기타", "검증 비용"]] + [[a, lr, o, f"{v:.2f}"] for a, lr, o, v in per_algo],
                   align=["l", "r", "l", "r"], cls="data tight xs", marks=marks, widths=["28%", "20%", "28%", "24%"])
    dqn = table([["Double DQN 전용 설정", "값"],
                 ["replay buffer", "transition 100,000개"],
                 ["ε-greedy", "0.5 → 0.02, 학습 처음 60% 동안 선형 감소"],
                 ["target network", "soft update τ = 0.02, 수집 회차당 gradient step 8회"],
                 ["학습률", "cosine decay로 초기값의 10%까지"]], align=["l", "l"], cls="data tight xs", widths=["30%", "70%"])
    return (5, "공통 학습 설정과 알고리즘별 학습률",
            "학습률 · 그룹 크기(GRPO · RLOO-PPO) · A2C epoch는 v2 검증 기간에서 학습 시드 42~44 · 수집 750회 평균 비용이 가장 낮은 값으로 선택",
            f"""<div class="cols c2">
<div>{kicker("공통 설정")}{common}{ul([
        "최종 보고 시드 42~46에 설정 선택용 42~44 포함, 검증 비용에 선택 효과 잔존",
        "설정 선택 기준: RL은 v2 검증 비용, GBDT는 학습 기간 시나리오 256개"], "list sm")}</div>
<div>{kicker("알고리즘별 설정 (v2 검증 기간, 학습 시드 3개)")}{algo_t}{ul([
        "탐색 범위: 학습률 5e-4 · 1.5e-3 · 3e-3 · 6e-3, 그룹 크기 2 · 4 · 8 · 16, A2C epoch 1 · 2. "
        "선택값이 경계이면 바깥 값 1개 추가(PPO-GAE · Double DQN 1.2e-2, A2C 2.5e-4), 모두 비용 증가"], "list sm g2-sp")}{dqn}</div>
</div>""")


# ---- slides, part 3

# color, dash, marker per policy: the same in every chart
STYLE = {"rl_rloo_ppo": ("RLOO-PPO", ACC, "", "circle"), "rl_grpo": ("GRPO", ACC2, "10 6", "square"),
         "rl_ppo_gae": ("PPO-GAE", G1, "", "triangle"), "rl_ppo_mc": ("PPO-MC", G2, "10 6", "diamond"),
         "rl_a2c": ("A2C", G1, "3 5", "circle"), "rl_dqn": ("Double DQN", G2, "3 5", "square"),
         "ml_gbdt_shelf_aware": ("GBDT Shelf-Aware", INK, "", "square"), "hindsight_oracle": ("Hindsight Oracle", INK, "3 6", "circle")}
FOREST_MODELS = [(k, STYLE[k][0], STYLE[k][1]) for k in ("rl_rloo_ppo", "rl_grpo", "rl_ppo_mc", "rl_ppo_gae", "rl_dqn", "rl_a2c")]


def s_split():
    scale = 1400 / 91

    def seg(start, end, label, kind):
        return (f'<div class="seg {kind}" style="left:{(start - 1) * scale:.1f}px;width:{(end - start + 1) * scale:.1f}px">'
                f'{label}</div>')

    rows = [("학습 매장 627곳", [(1, 49, "학습 1~49일", "train"), (50, 56, "워밍업", "warm"), (57, 70, "검증 57~70일", "eval")]),
            ("학습 매장 627곳", [(1, 70, "재학습 1~70일", "train"), (71, 77, "워밍업", "warm"), (78, 91, "개발 중 평가", "eval")]),
            ("신규 매장 135곳", [(71, 77, "워밍업", "warm"), (78, 91, "개발 중 평가", "eval")]),
            ("테스트 매장 136곳", [(71, 77, "워밍업", "warm"), (78, 91, "테스트 78~91일", "eval")])]
    tl = "".join(f'<div class="tl-row"><span class="tl-lab">{n}</span><div class="tl-track">{"".join(seg(*s) for s in segs)}</div></div>'
                 for n, segs in rows)
    ticks = "".join(f'<span style="left:{(d - 1 if d == 1 else d) * scale:.1f}px">{d}일</span>' for d in (1, 49, 70, 91))
    t = table([["역할", "매장", "기간", "용도"],
               ["학습", "학습 매장 627곳", "1~49일, 재학습 1~70일", "모델 학습"],
               ["검증", "학습 매장 627곳", "57~70일", "알고리즘 · 학습 설정 선택"],
               ["테스트 (대표)", "테스트 매장 136곳", "78~91일", "개발 중 한 번도 평가하지 않은 매장"],
               ["개발 중 평가", "학습 매장 627곳", "78~91일 (이후 2주)", "이전 버전 평가 결과를 보고 정책 수정, 분석 7"],
               ["개발 중 평가", "신규 매장 135곳", "78~91일", "이전 버전 평가 결과를 보고 정책 수정, 분석 7"]],
              align=["l", "l", "l", "l"], cls="data tight", widths=["18%", "24%", "24%", "34%"])
    return (5, "학습 · 검증 · 테스트 분할",
            "학습 매장의 57~70일 검증으로 설정 선택, 1~70일 자료로 재학습 후 테스트 매장의 78~91일 평가",
            f'<div class="timeline"><div class="tl-ticks">{ticks}</div>{tl}</div>' + t)


def s_setup():
    bands = [("평가 지표", ["주 지표: 시나리오 512개의 평균 14일 총비용. 비용 차이(RL − 비교 정책)가 음수이면 RL 비용이 낮음",
                         "v2의 fill rate = 판매량 / (판매량 + 미충족량). 판매량은 판촉 판매 포함, 미충족량은 기본 수요만 집계. "
                         "기본 수요의 서비스 수준은 미충족 수량과 품절비로 해석"]),
             ("비교 조건", ["평가 시나리오 512개를 시드 43으로 한 번 추출해 모든 정책이 공유, 같은 시나리오에는 같은 수요 노이즈"
                           "(common random numbers) 사용",
                           "학습 시드 5개(42~46)의 평균과 Welch 95% 신뢰구간, 비교마다 개별 구간(다중 비교 보정 없음)"]),
             ("실행 환경", ["학습 · 평가 모두 CPU(AMD EPYC 74F3)",
                         "Python 3.12 · PyTorch 2.15 (CPU) · Gymnasium · scikit-learn, 단위 · 회귀 테스트 61개"])]
    rows = "".join(f'<div class="band"><p class="bh">{h}</p>{ul(items)}</div>' for h, items in bands)
    return (5, "평가 지표와 실행 환경", "512개 평가 시나리오 · 학습 시드 5개 · CPU 실행 환경",
            f'<div class="bands">{rows}</div>')


def interval_plot(items, w, h, xmin, xmax, step, title, xlabel):
    """items: (label, diff, lo, hi, color) -> dot + 95% interval per row, dashed zero line."""
    x0, y0, pw = 250, 64, w - 280
    rh = (h - y0 - 100) / len(items)
    sx = lambda v: x0 + (v - xmin) / (xmax - xmin) * pw
    yb = y0 + rh * len(items)
    out = [svg_open(w, h), f'<text class="ptitle" x="{x0}" y="28">{title}</text>']
    for v in range(xmin - xmin % step + (step if xmin % step else 0), xmax + 1, step):
        out.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{y0}" y2="{yb:.1f}"/>'
                   f'<text class="ax" x="{sx(v):.1f}" y="{yb + 32:.1f}" text-anchor="middle">{num(v, "{:d}")}</text>')
    out.append(f'<line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{y0 - 6}" y2="{yb:.1f}" stroke="{INK}" stroke-width="2" '
               f'stroke-dasharray="6 5"/>')
    for i, (label, d, lo, hi, color) in enumerate(items):
        y = y0 + i * rh + rh * 0.62
        out.append(f'<text class="cat" x="{x0 - 16}" y="{y + 8:.1f}" text-anchor="end">{label}</text>'
                   f'<line x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="3.5"/>'
                   + "".join(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{y - 8:.1f}" y2="{y + 8:.1f}" stroke="{color}" '
                             f'stroke-width="3"/>' for v in (lo, hi))
                   + f'<circle cx="{sx(d):.1f}" cy="{y:.1f}" r="8" fill="{color}"/>'
                   f'<text class="val" x="{sx(d):.1f}" y="{y - 18:.1f}" text-anchor="middle" stroke="{SLIDE_BG}" '
                   f'stroke-width="6" paint-order="stroke">{num(d, "{:+.1f}")}</text>')
    out.append(f'<line class="base" x1="{x0}" x2="{x0 + pw}" y1="{yb:.1f}" y2="{yb:.1f}"/>'
               f'<text class="cat sm" x="{x0 + pw / 2:.1f}" y="{yb + 72:.1f}" text-anchor="middle" fill="{MUTED}">'
               f'{xlabel}</text></svg>')
    return "".join(out)


def forest(w, h):
    """v2 test stores (unseen_val): RL − GBDT Shelf-Aware with Welch 95% bars, read from seed_ci_vs_gbdt_sa.json."""
    items = [(label, *ci("v2", "unseen_val", key), color) for key, label, color in FOREST_MODELS]
    return interval_plot(items, w, h, -55, 90, 25, "v2 테스트 매장 · 학습 시드 Welch 95% 구간",
                         "14일 평균 비용 차이 (RL − GBDT Shelf-Aware)")


def s_ci():
    resampled = {r["model"]: r["store_and_seed_ci"] for r in STORE_CI["rows"]
                 if (r["preset"], r["stage"]) == ("v2", "unseen_val")}
    interval = lambda lo, hi: f'[{num(lo, "{:+.1f}")}, {num(hi, "{:+.1f}")}]'
    rows = [["정책", "차이", "학습 시드 Welch 95%", "매장 · 시드 재표집 95%"]]
    for key, label, _ in FOREST_MODELS:
        d, lo, hi = ci("v2", "unseen_val", key)
        rows.append([label, num(d, "{:+.1f}"), interval(lo, hi), interval(*resampled[key])])
    t = table(rows, align=["l", "r", "r", "r"], cls="data tight", widths=["24%", "16%", "30%", "30%"])
    return (6, "v2 테스트 매장의 GBDT Shelf-Aware 대비 비용 차이",
            "RL − GBDT Shelf-Aware 14일 평균 비용 차이. 음수는 RL 비용이 낮음. GBDT Shelf-Aware도 학습 시드별 재학습",
            f"""<div class="cols g3-cols"><div>{forest(760, 690)}</div>
<div>{t}{ul([
        "두 구간 모두 0 미만: 그룹 기반 advantage 2종, RLOO-PPO −40.1과 GRPO −36.4",
        "PPO-MC −13.7: 학습 시드 구간은 0 미만, 매장 · 시드 재표집 구간은 0 포함",
        "PPO-GAE는 0 포함, A2C와 Double DQN은 GBDT Shelf-Aware보다 비용이 높음",
        "매장 · 시드 재표집: 매장 묶음과 학습 시드를 함께 다시 뽑은 bootstrap 구간"], "list sm")}</div></div>""")


MAIN_GROUPS = [("Rule-based Heuristic", [("capped_base_stock", "기본 CBS"), ("perishable_cbs", "Perishable CBS"),
                            ("tuned_heuristic", "튜닝 휴리스틱")]),
               ("Supervised Learning (GBDT)", [("ml_gbdt_newsvendor", "GBDT Naive"), ("ml_gbdt_tuned", "GBDT Tuned"),
                                ("ml_gbdt_shelf_aware", "GBDT Shelf-Aware")]),
               ("Reinforcement Learning", [("rl_rloo_ppo", "RLOO-PPO"), ("rl_grpo", "GRPO"), ("rl_ppo_mc", "PPO-MC"),
                         ("rl_ppo_gae", "PPO-GAE"), ("rl_a2c", "A2C"), ("rl_dqn", "Double DQN")]),
               ("Oracle (참고, 미래 수요 사용)", [("hindsight_oracle", "Hindsight Oracle")])]
PRESETS = ["v0", "v1", "v2"]


def main_costs(preset="v2"):
    """{(model, stage): [cost per training seed]}, 78~91 days; tuned heuristic = lower of the two tuned CBS."""
    costs = {}
    with TRIALS_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row["phase"], row["preset"]) == ("refit_70", preset) and row["collections"] in ("0", "750"):
                costs.setdefault((row["model"], row["stage"]), []).append(float(row["mean_cost"]))
    for row in json.loads((RESULTS / "cbs_tuned.json").read_text())["rows"]:
        if (row["phase"], row["preset"]) == ("refit_70", preset) and row["model"].endswith("_tuned"):
            key = ("tuned_heuristic", row["stage"])
            costs[key] = [min(costs.get(key, [float("inf")])[0], row["mean_cost"])]
    return costs


def s_main_table():
    costs = {p: main_costs(p) for p in PRESETS}
    cost = lambda p, key: costs[p][(key, "unseen_val")]
    rows, ranked = [["정책", "v0 기본 발주", "v1 유통기한 · 발주비 · 용량", "v2 판촉 결정 추가"]], {p: {} for p in PRESETS}
    for group, items in MAIN_GROUPS:
        rows.append(group)
        for key, label in items:
            rows.append([label] + [f"{mean(cost(p, key)):.2f}" + (f" ({stdev(cost(p, key)):.2f})" if len(cost(p, key)) > 1 else "")
                                   for p in PRESETS])
            if key != "hindsight_oracle":  # the oracle is a reference, not ranked
                for p in PRESETS:
                    ranked[p][len(rows) - 1] = mean(cost(p, key))
    marks = {(r, c): m for c, p in enumerate(PRESETS, 1) for r, m in rank(ranked[p]).items()}
    t = table(rows, align=["l", "r", "r", "r"], marks=marks, cls="data main", widths=["28%", "24%", "24%", "24%"])
    saving = lambda p, key: (1 - mean(cost(p, key)) / mean(cost(p, "ml_gbdt_shelf_aware"))) * 100
    return (6, "Main table: 테스트 매장의 정책별 14일 평균 비용",
            "개발 중 한 번도 평가하지 않은 테스트 매장 136곳의 78~91일. 1~70일 자료로 학습, 환경별 시나리오 512개, "
            "학습 시드 5개 평균 (SD)",
            f"""<div class="cols g6-main"><div>{t}</div>
<div>{kicker("결과")}{ul([
        f"v2 최저 비용: RLOO-PPO 671.97 vs GBDT Shelf-Aware 712.12, {saving('v2', 'rl_rloo_ppo'):.1f}% 절감",
        f"최저 RL의 GBDT Shelf-Aware 대비 절감률: v0 {saving('v0', 'rl_grpo'):.1f}% (GRPO), "
        f"v1 {saving('v1', 'rl_rloo_ppo'):.1f}%, v2 {saving('v2', 'rl_rloo_ppo'):.1f}% (RLOO-PPO)",
        "환경 제약이 늘수록 RL과 GBDT Shelf-Aware의 차이 확대(분석 1)",
        "A2C와 Double DQN은 세 환경 모두 GBDT Shelf-Aware보다 비용이 높음"], "list sm")}
{kicker("읽는 법")}{ul([
        "값이 낮을수록 좋음. 열마다 굵게 1위, 밑줄 2위, Hindsight Oracle 제외",
        "괄호 없는 값: 학습 시드가 없는 규칙",
        "v2 비용 차이의 95% 구간: 다음 쪽"], "list sm")}</div></div>""")


def s_dev_sets():
    costs = main_costs()
    stages = [("final", "학습 매장 이후 2주"), ("unseen", "신규 매장")]
    keys = MAIN_GROUPS[2][1] + [("ml_gbdt_shelf_aware", "GBDT Shelf-Aware")]  # RL six + GBDT Shelf-Aware
    rows = [["정책", "학습 매장 이후 2주", "차이 [95%]", "신규 매장", "차이 [95%]"]]
    for key, label in keys:
        row = [label]
        for st, _ in stages:
            v = costs[(key, st)]
            diff = ""
            if key.startswith("rl_"):
                d, lo, hi = ci("v2", st, key)
                diff = f'{num(d, "{:+.1f}")} [{num(lo, "{:+.1f}")}, {num(hi, "{:+.1f}")}]'
            row += [f"{mean(v):.2f} ({stdev(v):.2f})", diff]
        rows.append(row)
    marks = {}
    for c, st in ((1, "final"), (3, "unseen")):
        marks.update({(r, c): m for r, m in rank({r: mean(costs[(key, st)]) for r, (key, _) in enumerate(keys, 1)}).items()})
    t = table(rows, align=["l", "r", "r", "r", "r"], marks=marks, cls="data tight", widths=["20%", "19%", "21%", "19%", "21%"])
    return (7, "분석 7: 개발 중 평가한 두 매장군의 결과",
            "12월 4일 이전 버전 정책을 평가하고 그 결과를 보고 정책을 수정한 매장군이라 테스트 결과에서 제외. 78~91일, 학습 시드 5개",
            f"""{t}<div class="cols c2">{ul([
        "RLOO-PPO의 GBDT Shelf-Aware 대비 절감률: 학습 매장 이후 2주 4.6%, 신규 매장 5.9% (테스트 매장 5.6%)",
        "두 매장군 모두 비용 순위 1 · 2위는 RLOO-PPO, GRPO로 테스트 매장과 같음"], "list sm")}
{ul(["학습 매장 이후 2주: 학습에 쓴 매장 627곳의 이후 기간",
     "신규 매장: 학습에 쓰지 않은 매장 135곳"], "list sm")}</div>""")


def telemetry_panel(keys, field, w, h, vmax, step, fmt, ylabel, end_labels):
    curves_v2 = json.loads((RESULTS / "telemetry_curves.json").read_text())["curves"]["v2"]
    curves = [(STYLE[k][0], STYLE[k][1], [(p["step"], p[f"{field}_mean"], p[f"{field}_std"]) for p in curves_v2[k]],
               STYLE[k][2], STYLE[k][3]) for k in keys]
    return curves_panel(curves, [], w, h, 0, vmax, step, [0, 250, 500, 750], 750, ylabel=ylabel,
                        xlabel="수집 회차", fmt=fmt, vfmt="{:.2f}", end_labels=end_labels)


def s_policy_diagnostics():
    ppo = ["rl_rloo_ppo", "rl_grpo", "rl_ppo_gae", "rl_ppo_mc"]
    ent = telemetry_panel(ppo + ["rl_a2c"], "entropy", 820, 430, 2.4, 0.4, "{:.1f}", "policy entropy", True)
    kl = telemetry_panel(ppo, "approx_kl", 820, 430, 0.16, 0.04, "{:.2f}", "approximate KL", False)
    data = f"{REPO_URL}/blob/main/docs/results/main-20261208/telemetry_curves.json"
    return (7, "분석 3: 정책 최적화 진단 · entropy, KL, clip fraction",
            "학습 후반으로 갈수록 PPO 계열 4종의 policy update 크기 감소, 그룹 기반 advantage 2종의 entropy가 가장 낮게 수렴",
            f"""<div class="cols c2"><div>{kicker("Policy entropy · v2 학습 시드 5개 평균 ± SD")}{ent}</div>
<div>{kicker("Approximate KL (PPO 계열 4종)")}{kl}</div></div>
{style_legend(ppo + ["rl_a2c"])}
<div class="cols c2">{ul([
        "Entropy 처음 → 마지막: RLOO-PPO 2.14 → 0.47, GRPO 2.14 → 0.46, PPO-GAE 2.25 → 0.88, PPO-MC 2.20 → 1.07",
        "A2C 2.18 → 1.75: 학습률 5e-4 · 2 epoch, 붕괴 없음(검증 비용 684.76)"], "list sm")}
{ul(["approximate KL 최대 0.0375~0.1563 → 마지막 0.0016~0.0030, clip fraction 최대 24.9~41.0% → 마지막 1.5~3.2%",
     f'최댓값은 학습률이 가장 큰 PPO-GAE(6e-3). <a class="u" href="{data}">수치 원자료</a>'], "list sm")}</div>""")


def s_daily_behavior():
    profiles = json.loads((RESULTS / "daily_profiles_v2.json").read_text())["profiles"]
    keys = ["rl_rloo_ppo", "rl_grpo", "ml_gbdt_shelf_aware", "hindsight_oracle"]
    panel = lambda field, vmax, step, fmt, ylabel: curves_panel(
        [(STYLE[k][0], STYLE[k][1], [(d["day"], d[field], 0) for d in profiles[k]], STYLE[k][2], STYLE[k][3]) for k in keys],
        [], 820, 345, 0, vmax, step, list(range(1, 15)), 14, xmin=1, ylabel=ylabel, xlabel="에피소드 일차",
        fmt=fmt, end_labels=False)
    orders = panel("mean_order", 15, 3, "{:.0f}", "평균 발주량")
    spoiled = panel("mean_spoiled", 0.8, 0.2, "{:.1f}", "평균 폐기 수량")
    data = f"{REPO_URL}/blob/main/docs/results/main-20261208/daily_profiles_v2.json"
    return (7, "분석 6: 에피소드 일별 발주 · 판촉 · 폐기 행동",
            "RL 정책과 GBDT Shelf-Aware 모두 만료 임박 재고가 있는 날에 판촉 집중, 14일 누적 폐기량은 RLOO-PPO가 GBDT Shelf-Aware보다 적음",
            f"""<div class="cols c2"><div>{kicker("일별 평균 발주량 · 13~14일차 0: 리드타임 2일")}{orders}</div>
<div>{kicker("일별 평균 폐기 수량")}{spoiled}</div></div>
{style_legend(keys)}
<div class="cols c2">{ul([
        "14일 누적 폐기량(상품당): RLOO-PPO 3.75 vs GBDT Shelf-Aware 4.95 vs Hindsight Oracle 0.36",
        "GBDT Shelf-Aware 폐기 집중일: 8일차 0.61 vs RLOO-PPO 0.40, 13일차 0.69 vs 0.49"], "list sm")}
{ul(["만료 임박 재고가 있는 날 판촉 실행률(2~14일차): RLOO-PPO 53.1%, GRPO 53.3%, GBDT Shelf-Aware 52.4%. 없는 날 0.0~0.2%",
     "판촉비 차이(RLOO-PPO − GBDT Shelf-Aware): −2.5 [−8.6, +3.7]",
     f'v2 검증 기간 시나리오 512개 · 학습 시드 5개 평균, 신뢰구간 없음. <a class="u" href="{data}">일별 원자료</a>'], "list sm")}</div>""")


# ---- slides, part 4


def v2_test_trials():
    """Seed rows of v2 test stores (refit_70, unseen_val, 78~91 days)."""
    models = {}
    with TRIALS_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row["phase"], row["preset"], row["stage"]) == ("refit_70", "v2", "unseen_val") and row["collections"] in ("0", "750"):
                models.setdefault(row["model"], []).append(row)
    return models


def welch_diff(trials, reference, field):
    """Mean difference and Welch 95% interval."""
    values = [float(r[field]) for r in trials]
    base = [float(r[field]) for r in reference]
    ci_ = stats.ttest_ind(values, base, equal_var=False).confidence_interval()
    return num(mean(values) - mean(base), "{:+.1f}") + f' [{num(ci_.low, "{:+.1f}")}, {num(ci_.high, "{:+.1f}")}]'


def curves_panel(curves, refs, w, h, vmin, vmax, step, xticks, xmax, xmin=0, ylabel="평균 14일 총비용",
                 xlabel="수집 회차 (회차당 에피소드 64개)", fmt="{:.0f}", vfmt="{:.1f}", end_labels=True):
    """Line chart with mean ± SD bands, per-curve dash and marker, optional end labels.
    curves: (label, color, [(x, mean, sd)], dash, marker); refs: (label, color, value, dash)."""
    x0, y0 = 96, 20
    pw, ph = w - x0 - (190 if end_labels else 30), h - y0 - 90
    sx = lambda x: x0 + (x - xmin) / (xmax - xmin) * pw
    sy = lambda v: y0 + ph - (v - vmin) / (vmax - vmin) * ph
    out = [svg_open(w, h), y_axis(x0, x0 + pw, y0, ph, vmin, vmax, step, fmt)]
    out.append(f'<text class="cat sm" transform="translate(22 {y0 + ph / 2:.1f}) rotate(-90)" text-anchor="middle" '
               f'fill="{MUTED}">{ylabel}</text>')
    for x in xticks:
        out.append(f'<text class="ax" x="{sx(x):.1f}" y="{y0 + ph + 32}" text-anchor="middle">{x}</text>')
    out.append(f'<text class="cat sm" x="{x0 + pw / 2:.1f}" y="{y0 + ph + 74}" text-anchor="middle" fill="{MUTED}">{xlabel}</text>')
    for _, color, value, dash in refs:
        out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{sy(value):.1f}" y2="{sy(value):.1f}" stroke="{color}" '
                   f'stroke-width="2.5" stroke-dasharray="{dash}"/>')
    for _, color, pts, _, _ in curves:
        upper = " ".join(f"{sx(x):.1f},{sy(min(m + sd, vmax)):.1f}" for x, m, sd in pts)
        lower = " ".join(f"{sx(x):.1f},{sy(max(m - sd, vmin)):.1f}" for x, m, sd in reversed(pts))
        out.append(f'<polygon points="{upper} {lower}" fill="{color}" opacity="0.08"/>')
    shapes = {"circle": lambda x, y, c: f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{c}"/>',
              "square": lambda x, y, c: f'<rect x="{x - 5.5:.1f}" y="{y - 5.5:.1f}" width="11" height="11" fill="{c}"/>',
              "triangle": lambda x, y, c: f'<polygon points="{x:.1f},{y - 7:.1f} {x + 7:.1f},{y + 5:.1f} {x - 7:.1f},{y + 5:.1f}" fill="{c}"/>',
              "diamond": lambda x, y, c: f'<polygon points="{x:.1f},{y - 7:.1f} {x + 7:.1f},{y:.1f} {x:.1f},{y + 7:.1f} {x - 7:.1f},{y:.1f}" fill="{c}"/>'}
    for _, color, pts, dash, marker in curves:
        line = " ".join(f"{sx(x):.1f},{sy(m):.1f}" for x, m, _ in pts)
        out.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="3.5" stroke-dasharray="{dash}"/>')
        if len(pts) <= 15:  # dense telemetry series get no markers
            out.extend(shapes[marker](sx(x), sy(m), color) for x, m, _ in pts)
    if end_labels:  # pushed apart by at least 28px from the bottom up
        last = 1e9
        for label, _, pts, _, _ in sorted(curves, key=lambda c: c[2][-1][1]):
            x, m, _ = pts[-1]
            y = min(sy(m), last - 28)
            last = y
            out.append(f'<text class="cat sm" x="{sx(x) + 16:.1f}" y="{y + 7:.1f}" fill="{INK}">{label} {num(m, vfmt)}</text>')
    out.append(f'<line class="base" x1="{x0}" x2="{x0 + pw}" y1="{y0 + ph}" y2="{y0 + ph}"/></svg>')
    return "".join(out)


def style_legend(keys):
    kind = {"": "line", "10 6": "dash", "3 5": "dot", "3 6": "dot"}
    return legend([(STYLE[k][0], STYLE[k][1], kind[STYLE[k][2]]) for k in keys])


def hbars(items, w, h, vmax, step, rule_after, outline=()):
    """Horizontal bars with a rule after the RL rows; outline rows are drawn as dashed bars (Hindsight Oracle)."""
    x0, y0, pw = 230, 10, w - 330
    bh = (h - 60) / len(items)
    out = [svg_open(w, h)]
    v = 0
    while v <= vmax:
        x = x0 + v / vmax * pw
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{y0}" y2="{y0 + bh * len(items)}"/>'
                   f'<text class="ax" x="{x:.1f}" y="{y0 + bh * len(items) + 32}" text-anchor="middle">{v}</text>')
        v += step
    ry = y0 + rule_after * bh
    out.append(f'<line x1="0" x2="{x0 + pw}" y1="{ry:.1f}" y2="{ry:.1f}" stroke="{G2}" stroke-width="1.5"/>')
    for i, (label, value, color) in enumerate(items):
        y = y0 + i * bh
        bw = value / vmax * pw
        bar = (f'<rect x="{x0 + 1}" y="{y + bh * 0.2:.1f}" width="{bw - 2:.1f}" height="{bh * 0.6:.1f}" fill="none" '
               f'stroke="{color}" stroke-width="2" stroke-dasharray="6 4"/>' if i in outline else
               f'<rect x="{x0}" y="{y + bh * 0.2:.1f}" width="{bw:.1f}" height="{bh * 0.6:.1f}" fill="{color}"/>')
        out.append(f'<text class="cat" x="{x0 - 16}" y="{y + bh / 2 + 8:.1f}" text-anchor="end">{label}</text>{bar}'
                   f'<text class="val" x="{x0 + bw + 12:.1f}" y="{y + bh / 2 + 7:.1f}">{value:.2f}</text>')
    out.append(f'<line class="base" x1="{x0}" x2="{x0}" y1="{y0}" y2="{y0 + bh * len(items)}"/></svg>')
    return "".join(out)


def s_algo_cost_components():
    trials = v2_test_trials()
    base = trials["ml_gbdt_shelf_aware"]
    policies = [("RLOO-PPO", "rl_rloo_ppo"), ("GRPO", "rl_grpo"), ("PPO-MC", "rl_ppo_mc"),
                ("PPO-GAE", "rl_ppo_gae"), ("Double DQN", "rl_dqn"), ("A2C", "rl_a2c")]
    fields = ["mean_cost", "mean_overflow_cost", "mean_shortage_cost"]
    rows = [["정책", "총비용 차이", "용량 초과비 차이", "품절비 차이"]]
    rows += [[name, *(welch_diff(trials[key], base, f) for f in fields)] for name, key in policies]
    t = table(rows, cls="data main", widths=["19%", "27%", "27%", "27%"])
    return (7, "분석 4: 알고리즘별 비용 항목",
            "RL 여섯 정책 모두 용량 초과비가 GBDT Shelf-Aware보다 낮음, 품절비 차이는 −3.5~+60.1. "
            "v2 테스트 매장(78~91일), 대괄호는 학습 시드 5개 기준 Welch 95% 구간",
            f"""{t}
<div>{kicker("critic 기반 정책의 품절비 증가 · A2C와 Double DQN의 잦은 발주")}{ul([
        "품절비 차이: RLOO-PPO −3.5, GRPO +1.1(구간 0 포함) vs PPO-MC +30.2, PPO-GAE +42.9, A2C +57.1, Double DQN +60.1",
        "PPO-GAE의 총비용 차이: 검증 기간 −15.5 → 테스트 매장 +0.7, 용량 초과비 절감 −18.3을 품절비 증가가 상쇄",
        "14일 발주 횟수: A2C 11.16회, Double DQN 9.85회 vs GBDT 9.07회. 고정 발주비 차이: 각각 +25.1 [+15.9, +34.2], "
        "+9.3 [+1.5, +17.2]"], "list sm")}</div>""")


def s_curves_v2():
    stage = json.loads((RESULTS / "validation_49_results.json").read_text())["results"]["v2"]["validation"]
    algos = [(k, *STYLE[k]) for k in ("rl_rloo_ppo", "rl_grpo", "rl_ppo_gae", "rl_ppo_mc")]
    curves = []
    for key, label, color, dash, marker in algos:
        pts = sorted(stage["learning_curves"][key], key=lambda p: p["collections"])
        curves.append((label, color, [(p["collections"], p["mean_cost"], p["std_cost"]) for p in pts], dash, marker))
    final = stage["final_comparison"]
    gbdt = final["ml_gbdt_shelf_aware"]["mean_cost"]
    xticks = sorted(p["collections"] for p in stage["learning_curves"]["rl_rloo_ppo"])
    line = curves_panel(curves, [("GBDT Shelf-Aware", INK, gbdt, "3 6")], 1000, 490, 620, 780, 20, xticks, 750)
    leg = legend([(label, color, "dash" if dash else "line") for _, label, color, dash, _ in algos]
                 + [("GBDT Shelf-Aware", INK, "dot")])
    bars = [(label, final[key]["mean_cost"], color) for key, label, color, _, _ in algos]
    bars += [("GBDT Shelf-Aware", final["ml_gbdt_shelf_aware"]["mean_cost"], INK),
             ("기본 CBS", final["capped_base_stock"]["mean_cost"], G3),
             ("Hindsight Oracle", final["hindsight_oracle"]["mean_cost"], INK)]
    hb = hbars(bars, 620, 490, 1000, 250, rule_after=4, outline=(6,))
    return (7, "분석 2: v2 학습 곡선",
            "PPO 계열 4종의 검증 비용은 관측 시점 중 마지막인 수집 750회에서 최저",
            f"""<div class="cols g4-curves">
<div>{kicker("v2 검증 기간(57~70일) · 음영은 시드 간 표준편차")}{line}{leg}</div>
<div>{kicker("수집 750회에서의 정책별 비용과 기준선")}{hb}</div></div>
{ul(["RLOO-PPO의 검증 비용: 수집 50회 733.9 → 750회 627.2, 수집 200회부터 GBDT Shelf-Aware(669.88)보다 낮음"],
    "list sm")}""")


def s_hparam_rloo():
    grid = [["학습률 \\ 그룹 크기", "2", "4", "8", "16"],
            ["5e-4", 678.64, 663.47, 654.28, 670.45],
            ["1.5e-3", 640.89, 628.61, 633.70, 650.24],
            ["3e-3", 636.01, 625.87, 631.62, 662.80],
            ["6e-3", 633.28, 627.91, 630.95, 650.08]]
    cells = {(r, c): grid[r][c] for r in range(1, 5) for c in range(1, 5)}
    lo, hi = min(cells.values()), max(cells.values())
    fills = {cell: f"rgba(226, 83, 28, {0.30 * (1 - (v - lo) / (hi - lo)) + 0.03:.3f})" for cell, v in cells.items()}
    rows = [grid[0]] + [[grid[r][0]] + [f"{grid[r][c]:.2f}" + ('<br><span class="g4-tag">(채택, 최저)</span>' if (r, c) == (3, 2) else "")
                                        for c in range(1, 5)] for r in range(1, 5)]
    t = table(rows, align=["l", "c", "c", "c", "c"], marks=rank(cells), fills=fills, cls="data heat",
              widths=["28%", "18%", "18%", "18%", "18%"])
    return (APPENDIX_CHAPTER, "부록 A: v2 RLOO-PPO의 학습률과 그룹 크기 선택",
            "v2 RLOO-PPO, 수집 750회 시점 검증 기간 비용(학습 시드 3개 평균). 같은 시나리오의 GBDT Shelf-Aware(학습 시드 5개)는 669.88",
            f"""<div class="cols c55"><div>{t}{ul([
        "굵은 글씨는 최저 비용, 밑줄은 두 번째. 진한 칸일수록 비용이 낮음",
        "채택 조합(3e-3, 그룹 크기 4)은 최저 비용이며 탐색 범위의 안쪽에 위치",
        "학습률과 그룹 크기 외의 값(clip, entropy, 학습량)은 고정"], "list sm")}</div>
<div>{kicker("해석")}{ul([
        ("학습률", "그룹 크기 4에서 학습률 5e-4 663.47, 3e-3 625.87"),
        ("그룹 크기", "한 회차 64개 에피소드. 그룹 크기 16이면 시나리오 4개, 4이면 16개 추출"),
        ("최종 평가", "선택한 설정을 고정해 사용")],
        "list roomy")}</div></div>""")


def s_ablation_v0_v2():
    ladder = [("v0 기본 발주", "GRPO", 1.5, -4.2, 7.2), ("+ 수요 노이즈", "RLOO-PPO", -3.8, -8.4, 0.7),
              ("+ 고정 발주비만", "GRPO", 0.7, -8.4, 9.8), ("+ 용량만", "GRPO", -22.8, -26.2, -19.4),
              ("+ 고정 발주비 · 용량", "RLOO-PPO", -26.0, -30.2, -21.8), ("v1 유통기한 · LIFO 추가", "RLOO-PPO", -31.3, -45.2, -17.5),
              ("v2 판촉 추가", "RLOO-PPO", -42.6, -51.1, -34.2)]
    items = [(name, d, lo, hi, ACC if hi < 0 else G2) for name, _, d, lo, hi in ladder]
    svg = interval_plot(items, 940, 660, -55, 15, 10, "환경 요소를 하나씩 추가 · 검증 57~70일 · 학습 시드 Welch 95% 구간",
                        "대표 RL − GBDT Shelf-Aware 14일 평균 비용 차이")
    return (7, "분석 1: 환경 요소별 비용 차이 (v0 → v2)",
            "용량 제약을 더한 단계부터 대표 RL − GBDT Shelf-Aware 차이의 95% 구간이 0 미만, 판촉 결정을 더한 v2에서 최대",
            f"""<div class="cols g4-abl"><div>{svg}</div>
<div>{kicker("해석")}{ul([
        "용량 제약: 고정 발주비만 더하면 +0.7(0 포함), 용량만 더하면 −22.8. 차이를 만든 첫 요소",
        "유통기한 · LIFO, 판촉 결정을 차례로 더할수록 차이 확대: −26.0 → −31.3 → −42.6",
        "테스트 매장에서도 같은 방향: 최저 RL 절감률 v0 0.8%, v1 3.3%, v2 5.6%(Main table)"], "list sm")}
{kicker("설정")}{ul([
        "대표 RL: 단계마다 검증 비용이 가장 낮은 알고리즘. v0 · 고정 발주비만 · 용량만은 GRPO, 나머지는 RLOO-PPO",
        "고정 발주비만, 용량만 더한 두 조건은 수요 노이즈 단계에서 출발",
        "RLOO-PPO로 고정한 비용 차이: 고정 발주비만 +6.5, 용량만 −22.5"], "list sm")}</div></div>""")


def s_behavior_future():
    trials = v2_test_trials()
    rl, gbdt = trials["rl_rloo_ppo"], trials["ml_gbdt_shelf_aware"]
    comps = [("품절비", "mean_shortage_cost"), ("재고 보유비", "mean_holding_cost"), ("폐기비", "mean_spoilage_cost"),
             ("고정 발주비", "mean_order_cost"), ("용량 초과비", "mean_overflow_cost"), ("판촉비", "mean_promo_cost")]
    series = [(name, [mean(float(r[f]) for r in group) for _, f in comps]) for name, group in (("RLOO-PPO", rl), ("GBDT Shelf-Aware", gbdt))]
    svg = grouped_bars([n for n, _ in comps], series, [ACC, INK], 900, 600, 500, 50, label_fmt="{:.1f}")
    leg = legend([("RLOO-PPO", ACC, "box"), ("GBDT Shelf-Aware", INK, "box")])
    t = table([["항목", "14일 평균 비용 차이 [95% 구간]"]]
              + [[n, welch_diff(rl, gbdt, f)] for n, f in [("총비용", "mean_cost"), *comps]],
              cls="data tight", widths=["38%", "62%"])
    return (7, "분석 5: RLOO-PPO의 적은 발주 횟수와 비용 항목별 절감",
            "총비용 차이 −40.1 중 구간이 0 미만인 항목: 용량 초과비 −14.8, 폐기비 −12.1, 고정 발주비 −11.1. "
            "v2 테스트 매장, 학습 시드 5개 Welch 95% 구간",
            f"""<div class="cols g4-beh"><div>{svg}{leg}</div>
<div>{t}{ul([
        "14일 평균 발주 횟수: RLOO-PPO 8.14회 vs GBDT 9.07회. 적게, 한 번에 더 많이 발주해 고정 발주비와 용량 초과비 절감",
        "품절비 차이 −3.5 [−20.7, +13.6]: 품절을 늘리지 않고 절감",
        "일평균 기본 수요 30 초과 35개 시나리오: 비용 차이 +53.1 [−40.8, +147.0], 발주 가능일 2,100일 중 "
        "상한 40개 발주 769일(36.6%) vs 1,278일(60.9%)"], "list sm")}</div></div>""")


# ---- slides, part 5




def s_budget_seeds():
    rows = [["v2 알고리즘", "750", "1500", "1500 − 750"],
            ["RLOO-PPO", 627.24, 617.60, "−9.6 [−17.5, −1.8]"],
            ["GRPO", 631.32, 622.56, "−8.8 [−16.2, −1.3]"],
            ["PPO-GAE", 654.35, 649.15, "−5.2 [−19.4, +9.0]"],
            ["PPO-MC", 654.46, 644.87, "−9.6 [−19.0, −0.1]"],
            ["Double DQN", 694.22, 690.32, "−3.9 [−19.9, +12.1]"],
            ["A2C", 684.76, 693.16, "+8.4 [−40.8, +57.6]"]]
    marks = {}
    for c in (1, 2):  # rank within each training-length column
        marks.update({(r, c): m for r, m in rank({r: rows[r][c] for r in range(1, 7)}).items()})
    left = table([rows[0]] + [[r[0], f"{r[1]:.2f}", f"{r[2]:.2f}", r[3]] for r in rows[1:]], marks=marks,
                 cls="data tight", widths=["26%", "19%", "19%", "36%"])
    right = table([["구간", "시드 42~46", "시드 42~56"],
                   ["검증 기간", "−42.6 [−51.1, −34.2]", "−41.6 [−44.9, −38.3]"],
                   ["학습 매장 이후 2주", "−33.7 [−41.4, −26.1]", "−38.9 [−44.3, −33.5]"],
                   ["신규 매장", "−43.7 [−52.1, −35.3]", "−42.1 [−46.5, −37.6]"],
                   ["테스트 매장", "−40.1 [−47.1, −33.2]", "−43.0 [−46.8, −39.2]"]], cls="data tight", widths=["30%", "35%", "35%"])
    return (7, "분석 9: 학습량과 학습 시드 수",
            "수집 1,500회에서 검증 비용 감소: RLOO-PPO 627.24 → 617.60, GRPO 631.32 → 622.56. "
            "기준은 수집 750회 · 학습 시드 5개",
            f"""<div class="cols c2">
<div>{kicker("수집 750 → 1500회 (v2 검증 기간)")}{left}{ul([
        "PPO 계열 4종 × 프리셋 3개 모두 수집 1500회의 검증 비용이 750회보다 낮음. 12개 조합 평균 절감률 1.7%",
        "두 학습량 모두 프리셋별 상위 두 정책은 RLOO-PPO와 GRPO",
        "수집 1500회에서 RLOO-PPO − GBDT Shelf-Aware 차이 확대: v2 학습 매장 이후 2주 −33.7 → −37.5 [−51.7, −23.3]"],
       "list sm")}</div>
<div>{kicker("학습 시드 5개 → 15개 (v2 비용 차이)")}{right}{ul([
        "값은 RLOO-PPO − GBDT Shelf-Aware와 Welch 95% 구간",
        "부호 유지, 구간 폭 감소",
        "주요 결과 표는 학습 시드 42~46 결과 유지"], "list sm")}</div>
</div>""")


def s_promo_checks():
    promo = table([["수요 증가 효과 · 감쇠 설정", "RLOO-PPO − GBDT [95% 구간]"],
                   ["기본 설정", "−42.6 [−51.1, −34.2]"],
                   ["수요 증가 효과 ×0.5", "−38.6 [−45.6, −31.6]"],
                   ["수요 증가 효과 ×1.5", "−46.3 [−52.9, −39.7]"],
                   ["과거 행사일 감쇠 0", "−37.2 [−44.0, −30.5]"],
                   ["과거 행사일 감쇠 1", "−43.5 [−50.6, −36.5]"]], cls="data", widths=["50%", "50%"])
    return (7, "분석 8: 판촉 효과 가정과 발주 기준점 변경",
            "판촉 효과 크기와 과거 행사일 감쇠를 바꿔도 RLOO-PPO − GBDT Shelf-Aware 차이의 95% 구간은 모두 0 미만. "
            "v2 검증 기간 · 학습 시드 5개",
            f"""<div class="cols c2">
<div>{kicker("판촉 가정을 바꾼 경우")}{promo}</div>
<div>{kicker("발주 기준점을 없앤 경우")}{ul([
        "발주 기준점이 없는 정책의 비용 차이: GBDT 대비 −38.9 [−48.0, −29.8], 기본 RLOO-PPO 대비 +3.7 [−6.2, +13.6]",
        "정책 구조도 함께 바뀌어 기준점만의 효과는 분리 불가"], "list")}</div>
</div>""")


def s_v1_controls():
    grouped = table([["정책", "기본 비용", "묶음 비용", "묶음 − 기본 [Welch 95%]"],
                     ["PPO-GAE", "682.2", "692.4", "+10.2 [+3.9, +16.4]"],
                     ["PPO-MC", "692.7", "705.0", "+12.3 [−2.3, +26.8]"]], widths=["22%", "20%", "20%", "38%"])
    window = table([["정책", "평균 비용", "RL − GBDT", "95% 신뢰구간"],
                    ["RLOO-PPO", "675.2", "−11.3", "[−25.7, +3.1]"],
                    ["GRPO", "684.5", "−2.1", "[−15.4, +11.3]"]], widths=["26%", "22%", "22%", "30%"])
    return (APPENDIX_CHAPTER, "부록 B: v1 묶음 수집과 43~56일 추가 평가",
            "각 실험에서 함께 실행한 정책끼리 비교. 평가마다 시나리오 512개, 학습 시드 5개",
            f"""<div class="cols c2">
<div>{kicker("묶음 수집 · 검증 기간 57~70일")}<p class="intro">각 PPO의 advantage 계산과 업데이트 규칙 유지. 같은 시나리오 · 수요 노이즈로 에피소드 8개씩 묶어 수집한 경우와 기본 수집 비교</p>
{grouped}{ul([
        "묶음 수집 후 PPO-GAE 비용 10.2 증가, PPO-MC 변화 구간은 0 포함. "
        "같은 방식으로 수집한 RLOO-PPO 668.0 vs 묶음 PPO-GAE 692.4, 24.4 낮음",
        "그룹 내 나머지 에피소드로 기준값을 구하는 방식만의 효과는 미측정"],
       "list sm")}</div>
<div>{kicker("추가 기간 평가 · 43~56일")}<p class="intro">1~35일 자료로 학습한 정책을 학습 매장 311곳의 43~56일에 평가. GBDT Shelf-Aware 비용 686.5</p>
{window}{ul([
        "두 RL 정책의 평균 비용은 GBDT보다 낮음, 시드와 매장 변동을 함께 반영한 95% 신뢰구간은 0 포함"],
       "list sm")}</div>
</div>
<p class="g5-note">초기 학습률 1.5e-3 · 수집 750회 &nbsp;&nbsp;<a class="u" href="{V1_RESULTS_URL}">대조 실험 원자료</a></p>""")


def s_conclusion():
    blocks = [
        ("v2 테스트 매장 비용, GBDT Shelf-Aware 대비 5.6% 절감", [
            "최종 설계 · 튜닝에 쓰지 않은 테스트 매장의 78~91일 평균 총비용: RLOO-PPO 671.97 vs GBDT Shelf-Aware 712.12",
            "개발 중 평가한 두 매장군에서도 4.6% · 5.9% 절감(분석 7)"]),
        ("절감 비용 항목", [
            "v2 테스트 매장의 총비용 차이 −40.1: 용량 초과비 −14.8, 폐기비 −12.1, 고정 발주비 −11.1",
            "품절비 차이 −3.5 [−20.7, +13.6], 구간 0 포함. 적게, 한 번에 더 많이 발주(8.14회 vs 9.07회)"]),
        ("환경 요소와 알고리즘", [
            "용량 제약을 더한 단계부터 차이가 0 미만, 판촉 결정을 더한 v2에서 최대(분석 1)",
            "그룹 기반 advantage 2종만 두 구간 모두 0 미만, critic 기반 정책은 품절비 증가(분석 4)"]),
        ("평가 기간의 한계", [
            "v2는 세 매장군 모두 78~91일 한 구간에서만 평가. 테스트 매장과 시드를 재표집한 95% 구간 [−52.9, −27.9]에도 "
            "기간 변동은 미포함",
            "별도 43~56일 실험은 v1 결과(RLOO-PPO − GBDT −11.3 [−25.7, +3.1])"]),
    ]
    cells = "".join(f'<div>{kicker(h)}{ul(items)}</div>' for h, items in blocks)
    return (8, "결론 · RLOO-PPO가 비용을 줄인 조건과 한계", None, f'<div class="g5-quad">{cells}</div>')


def s_team():
    cards = "".join(f'<div class="panel g5-card"><p class="g5-who">{name} · {sid}</p>{ul(tasks, "list sm")}</div>'
                    for sid, name, tasks in TEAM_MEMBERS)
    links = [("GitHub 저장소", REPO_URL), ("학습된 모델 90개", RELEASE_URL),
             ("배포 모델 평가 명령", f"{REPO_URL}#model-evaluation"), ("실험 결과와 원자료", MAIN_RESULTS_URL)]
    line = '<span class="g5-sep">·</span>'.join(f'<a class="u" href="{u}">{t}</a>' for t, u in links)
    return (APPENDIX_CHAPTER, "팀원 기여와 공개 자료", "너굴맨 · 환경 구현, 알고리즘 비교, 재현과 보고서 작성",
            f'<div class="g5-team">{cards}</div><p class="g5-links"><span class="muted">공개 자료</span>{line}</p>')


def s_references():
    sources = [
        ("데이터", "Dingdong · FreshRetailNet-50K", DATASET_URL),
        ("PPO", "Schulman 외 (2017) · Proximal Policy Optimization", "https://arxiv.org/abs/1707.06347"),
        ("GAE", "Schulman 외 (2016) · Generalized Advantage Estimation", "https://arxiv.org/abs/1506.02438"),
        ("Double DQN", "van Hasselt 외 (2016) · Double Q-learning", "https://arxiv.org/abs/1509.06461"),
        ("RLOO", "Ahmadian 외 (2024) · Back to Basics", "https://arxiv.org/abs/2402.14740"),
        ("GRPO", "Shao 외 (2024) · DeepSeekMath", "https://arxiv.org/abs/2402.03300"),
        ("주 결과", "시행별 비용 · 신뢰구간 · 발주 분석", MAIN_RESULTS_URL),
        ("v1 대조 실험", "묶음 수집 · 추가 기간 평가", V1_RESULTS_URL),
    ]
    refs = table([["구분", "원문"]] + [[k, f'<a class="u" href="{u}">{t}</a>'] for k, t, u in sources],
                 align=["l", "l"], cls="data tight", widths=["24%", "76%"])
    return (APPENDIX_CHAPTER, "용어와 참고문헌", "데이터와 알고리즘의 출처 · 비용과 신뢰구간의 원자료",
            f"""<div class="cols c55">
<div>{kicker("실험을 읽는 단위")}{ul([
        ("시나리오", "매장 하나와 상품 하나의 연속 14일. 에피소드: 한 정책이 그 기간을 한 번 운영한 기록"),
        ("수집 회차", "학습 에피소드 64개를 모으는 단위. 학습 시드마다 별도 모델 학습"),
        ("SD / 95% 신뢰구간", "SD: 학습 시드별 평균의 표준편차. 비용 차이의 신뢰구간: 학습 시드 기준 Welch 구간이 기본, 매장 · 시드 재표집 구간은 별도 표기"),
        ("정책 이름", "GBDT: Gradient Boosted Decision Trees, PPO: Proximal Policy Optimization, RLOO: REINFORCE Leave-One-Out")],
       "list sm roomy")}</div>
<div>{kicker("데이터 · 방법 · 결과 원문")}{refs}</div>
</div>""")


BUILDERS = [s_cover, None, s_topic, s_questions, s_pipeline, s_dataset, s_preprocessing, s_mdp, s_reward,
            s_algorithms, s_baselines,
            s_split, s_setup, s_hparams,
            s_main_table, s_ci,
            s_ablation_v0_v2, s_curves_v2, s_policy_diagnostics, s_algo_cost_components, s_behavior_future, s_daily_behavior,
            s_dev_sets, s_promo_checks, s_budget_seeds,
            s_conclusion, s_hparam_rloo, s_v1_controls, s_team, s_references]


# ------------------------------------------------------------------ page assembly

# Fixed 16:9 stage base styles from the frontend-slides skill (viewport-base.css), compacted.
VIEWPORT = """
html, body { width: 100%; height: 100%; margin: 0; overflow: hidden; background: var(--stage-bg, #000); }
.deck-viewport { position: fixed; inset: 0; overflow: hidden; background: var(--stage-bg, #000); }
.deck-stage { position: absolute; left: 0; top: 0; width: 1920px; height: 1080px; overflow: hidden; transform-origin: 0 0;
  background: var(--slide-bg, #fff); }
.slide { position: absolute; inset: 0; width: 1920px; height: 1080px; overflow: hidden; display: block; visibility: hidden;
  opacity: 0; pointer-events: none; background: var(--slide-bg, #fff); }
.slide.active, .slide.visible { visibility: visible; opacity: 1; pointer-events: auto; z-index: 1; }
img, video, canvas, svg { max-width: 100%; max-height: 100%; }
@media print {
  html, body { width: 1920px; height: auto; overflow: visible; background: #fff; }
  .deck-viewport { position: static; overflow: visible; background: #fff; }
  .deck-stage { position: static; width: auto; height: auto; transform: none !important; background: none; }
  .slide { position: relative; display: block !important; visibility: visible !important; opacity: 1 !important;
    pointer-events: auto !important; width: 1920px; height: 1080px; break-after: page; page-break-after: always; }
  .slide:last-child { break-after: auto; page-break-after: auto; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.01ms !important; transition-duration: 0.2s !important; }
}
"""

CSS = """
/* === THEME TOKENS: change colors and fonts here === */
:root {
  --stage-bg: #e4e4e0; --slide-bg: #fbfbf9;
  --ink: #111111; --muted: #5f5f5a; --rule: #d9d9d4; --panel: #f0f0ec;
  --accent: #e2531c; --accent-2: #f0915f;
  --sans: 'Pretendard Variable', Pretendard, sans-serif;
  --mono: 'JetBrains Mono', 'Pretendard Variable', monospace;
  --ease: cubic-bezier(0.16, 1, 0.3, 1);
}
* { margin: 0; padding: 0; box-sizing: border-box; }
VIEWPORT_BASE

/* === SLIDE CHROME: grid paper, accent bar, chapter rail, page number === */
.slide { font-family: var(--sans); color: var(--ink); font-variant-numeric: tabular-nums; word-break: keep-all; text-wrap: pretty; }
.slide .bg { position: absolute; inset: 0; pointer-events: none; opacity: .5;
  background-image: linear-gradient(var(--rule) 1px, transparent 1px), linear-gradient(90deg, var(--rule) 1px, transparent 1px);
  background-size: 160px 120px; }
.slide::after { content: ""; position: absolute; left: 0; top: 0; width: 16px; height: 1080px; background: var(--accent); }
.top { position: absolute; left: 120px; right: 120px; top: 48px; display: flex; justify-content: space-between;
  align-items: center; padding-bottom: 16px; border-bottom: 1px solid var(--rule); }
.chap { font-size: 22px; color: var(--muted); }
.rail { display: flex; gap: 6px; } .rail i { width: 44px; height: 8px; background: var(--rule); } .rail i.on { background: var(--accent); }
.pg { position: absolute; right: 120px; bottom: 36px; font: 500 20px var(--mono); color: var(--muted); }

/* === SLIDE FRAME: title, lead, body flow inside fixed margins === */
.frame { position: absolute; left: 120px; right: 120px; top: 116px; bottom: 84px; display: flex; flex-direction: column; }
.title { font-size: 54px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.2; }
.lead { margin-top: 12px; font-size: 27px; line-height: 1.45; color: var(--muted); }
.body { flex: 1; min-height: 0; margin-top: 40px; display: flex; flex-direction: column; gap: 30px; }
.cols { display: grid; gap: 80px; min-height: 0; }
.c2 { grid-template-columns: 1fr 1fr; } .c55 { grid-template-columns: 1fr 1fr; }
.c64 { grid-template-columns: 1.55fr 1fr; } .c73 { grid-template-columns: 1.9fr 1fr; }
.kicker { font-size: 26px; font-weight: 500; color: var(--ink); border-top: 3px solid var(--ink); padding-top: 14px; margin-bottom: 18px; }
.kicker ~ .kicker { margin-top: 36px; }

/* === TEXT BLOCKS: bullets carry no bold; .h is a muted label === */
.list { list-style: none; display: flex; flex-direction: column; gap: 14px; }
.list li { position: relative; padding-left: 30px; font-size: 28px; line-height: 1.45; }
.list li::before { content: ""; position: absolute; left: 0; top: 0.62em; width: 10px; height: 10px; background: var(--accent); }
.list .h { color: var(--muted); margin-right: 12px; }
.list.sm li { font-size: 25px; } .list.sm { gap: 10px; }
.list.roomy { gap: 24px; }
.intro { font-size: 26px; color: var(--muted); margin-bottom: 22px; }
.muted { color: var(--muted); } .c { text-align: center; }
.steps { display: flex; flex-direction: column; }
.step { display: grid; grid-template-columns: 84px 1fr; gap: 8px; padding: 22px 0; border-bottom: 1px solid var(--rule); }
.step:first-child { padding-top: 4px; }
.step .no { font: 500 34px var(--mono); color: var(--accent); }
.step .st { font-size: 30px; font-weight: 500; margin-bottom: 4px; }
.step p { font-size: 25px; line-height: 1.45; }
.conclude { margin-top: 26px; font-size: 28px; color: var(--accent); }
.panel { background: var(--panel); padding: 24px 30px; margin-bottom: 20px; }
.panel p { font-size: 24px; line-height: 1.5; }
.panel .plab { font-size: 22px; color: var(--muted); }
.panel .eq { display: block; max-width: 100%; margin: 6px 0 10px; }
.panel.c .eq { margin-inline: auto; }
.panel .formula { font-size: 36px; letter-spacing: -0.01em; margin: 2px 0 6px; }

/* === TABLES: rank marks are the only bold / underline === */
table.data { width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 25px; margin-bottom: 20px; }
.data.main th { white-space: nowrap; }
.data th { font-weight: 500; font-size: 21px; color: var(--muted); padding: 10px 12px; line-height: 1.3; vertical-align: bottom;
  border-top: 2px solid var(--ink); border-bottom: 1px solid var(--ink); }
.data td { padding: 13px 12px; border-bottom: 1px solid var(--rule); line-height: 1.35; vertical-align: top; }
.data tbody tr:last-child td { border-bottom: 2px solid var(--ink); }
.data .l { text-align: left; } .data .r { text-align: right; } .data .c { text-align: center; }
.data.tight td { padding: 9px 12px; } .data.roomy td { padding: 36px 12px; font-size: 28px; line-height: 1.5; }
.data.main th { border-top: 5px solid var(--accent); font-size: 22px; }
.data.main td { padding: 3px 12px; font-size: 22px; }
.data tr.grp td { font-size: 17px; color: var(--muted); padding: 10px 12px 2px; border-bottom: 1.5px solid var(--ink); letter-spacing: .02em; }
.g6-main { grid-template-columns: 1040px 1fr; gap: 56px; }
.data.heat td { padding: 30px 12px; font-size: 30px; }
.tag { font-size: 18px; color: var(--muted); margin-left: 4px; }
.data.ci td { font-size: 22px; line-height: 1.2; padding: 6px 10px; } .data.ci .ci { font-size: 17px; color: var(--muted); }
.data.xs td { font-size: 21px; padding: 4px 12px; } table.data:last-child { margin-bottom: 0; }
.r1 { font-weight: 800; } .nw { white-space: nowrap; }
.r2 { text-decoration: underline; text-decoration-thickness: 2px; text-underline-offset: 5px; }
a { color: inherit; text-decoration: none; } a.u { color: var(--accent); }

/* === CHARTS (inline SVG): no rank marks; bold and underline are for tables only === */
svg.chart { display: block; max-width: 100%; height: auto; overflow: visible; }
.chart .grid { stroke: var(--rule); stroke-width: 1; } .chart .base { stroke: var(--ink); stroke-width: 2; }
.chart text { font-family: var(--sans); fill: var(--ink); }
.chart .ax { font: 500 20px var(--mono); fill: var(--muted); }
.chart .cat { font-size: 24px; } .chart .cat.sm { font-size: 21px; }
.chart .ptitle { font-size: 23px; fill: var(--muted); }
.chart .val { font-size: 20px; } .chart .val.r1 { font-weight: 800; } .chart .val.r2 { text-decoration: underline; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 30px; font-size: 23px; margin: 12px 0 18px; }
.legend .sw { display: inline-block; width: 18px; height: 18px; margin-right: 8px; vertical-align: -2px; }
.legend .ln { display: inline-block; width: 30px; margin-right: 8px; vertical-align: 5px; }
.panels { display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; }

/* === SLIDE-SPECIFIC LAYOUTS === */
.cover { position: absolute; inset: 0; }
.cover .k { position: absolute; left: 160px; top: 120px; font-size: 28px; color: var(--muted); }
.cover .sq { position: absolute; right: 120px; top: 150px; width: 620px; height: 620px; }
.cover h1 { position: absolute; left: 154px; top: 290px; font-size: 168px; font-weight: 850; line-height: .95; letter-spacing: -0.035em; }
.cover h1 em { font-style: normal; color: var(--accent); }
.cover .sub { position: absolute; left: 160px; top: 640px; font-size: 40px; font-weight: 500; letter-spacing: -0.01em; }
.cover .meta { position: absolute; left: 160px; right: 160px; bottom: 120px; display: grid; grid-template-columns: 480px 1fr;
  gap: 80px; font-size: 28px; line-height: 1.5; }
.cover .lab { display: block; font-size: 22px; color: var(--muted); margin-bottom: 12px; }
.cover .muted { font-size: 22px; margin-top: 6px; }
.agenda { list-style: none; display: grid; grid-template-columns: 1fr 1fr; gap: 0 80px; margin-top: 20px; }
.agenda li { display: grid; grid-template-columns: 96px 1fr auto; align-items: baseline; padding: 40px 0;
  border-bottom: 1px solid var(--rule); font-size: 40px; }
.agenda .no { font: 500 32px var(--mono); color: var(--accent); } .agenda li.extra .no { color: var(--muted); }
.agenda .pp { font: 500 24px var(--mono); color: var(--muted); }
.flow { display: flex; align-items: stretch; gap: 0; }
.flow .arrow { align-self: center; font-size: 40px; color: var(--accent); padding: 0 14px; }
.flow .arrow.sm { font-size: 30px; padding: 0 10px; }
.pbox { flex: 1; border: 2px solid var(--ink); padding: 40px 18px; text-align: center; }
.pbox .st { font-size: 29px; font-weight: 500; margin-bottom: 16px; }
.pbox p { font-size: 24px; line-height: 1.55; }
.pbox.dark { background: var(--ink); color: #fbfbf9; }
.dbox { flex: 1; border: 1px solid var(--ink); padding: 24px 8px; text-align: center; font-size: 25px; }
.dbox.act { color: var(--accent); border-color: var(--accent); }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 3px solid var(--ink); border-bottom: 1px solid var(--rule); }
.kpi { padding: 26px 30px 30px; } .kpi + .kpi { border-left: 1px solid var(--rule); }
.kpi .big { font-weight: 500; font-size: 104px; color: var(--ink); letter-spacing: -0.03em; line-height: 1.05; }
.kpi p { font-size: 25px; color: var(--muted); }
.timeline { position: relative; padding: 20px 0 8px; }
.tl-ticks { position: relative; margin-left: 280px; height: 28px; }
.tl-ticks span { position: absolute; transform: translateX(-50%); font: 500 21px var(--mono); color: var(--muted); }
.tl-ticks span:last-child { transform: translateX(-100%); }
.tl-row { display: flex; align-items: center; height: 56px; margin-bottom: 10px; }
.tl-lab { width: 280px; font-size: 26px; }
.tl-track { position: relative; width: 1400px; height: 100%; }
.seg { position: absolute; top: 0; height: 100%; display: flex; align-items: center; justify-content: center;
  font-size: 23px; border-right: 2px solid var(--slide-bg); }
.seg.train { background: var(--ink); color: #fbfbf9; } .seg.warm { background: #d6d6d0; color: var(--ink); }
.seg.eval { background: var(--accent); color: #fff; }
.bands { display: flex; flex-direction: column; border-top: 3px solid var(--ink); }
.band, .res { display: grid; grid-template-columns: 300px 1fr; gap: 40px; padding: 34px 0; border-bottom: 1px solid var(--rule); }
.band .bh, .res .bh { font-size: 31px; font-weight: 500; }
.res p { font-size: 28px; line-height: 1.45; } .res { padding: 36px 0; }

/* === SLIDE-SPECIFIC LAYOUTS (gN- = slide group) === */
.g1-flow .pbox { padding: 40px 30px; text-align: left; }
.g1-flow + div { margin-top: 24px; }
.g1-flow .pbox .st { margin-bottom: 10px; }
.g1-c3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 60px; }
.g1-check { border-left: 3px solid var(--accent); padding: 4px 0 4px 26px; }
.g1-check .st { font-size: 29px; font-weight: 500; margin-bottom: 8px; }
.g1-check p { font-size: 25px; line-height: 1.45; }
.g1-links { margin-top: auto; } .g1-links p { font-size: 26px; line-height: 1.5; }
.g1-links p + p { margin-top: 10px; font-size: 24px; }
.g1-lab { margin-right: 28px; } .g1-sep { color: var(--muted); padding: 0 18px; }
.g1-steps .step { padding: 12px 0; } .g1-steps .step:last-child { border-bottom: 0; } .g1-steps .step p + p { margin-top: 2px; }
.list.g2-sp { margin-bottom: 24px; }
.g3-cols { grid-template-columns: 700px 1fr; }
.g4-curves { grid-template-columns: 1000px 1fr; gap: 60px; }
.g4-abl { grid-template-columns: 940px 1fr; gap: 56px; }
.g4-tag { font-size: 20px; font-weight: 400; color: var(--muted); }
.g4-beh { grid-template-columns: 900px 1fr; gap: 64px; }
.g5-note { margin-top: auto; font-size: 22px; color: var(--muted); }
.g5-quad { display: grid; grid-template-columns: 1fr 1fr; gap: 60px 80px; }
.g5-team { display: grid; grid-template-columns: repeat(3, 1fr); gap: 40px; }
.g5-card { margin-bottom: 0; padding: 30px 32px; }
.panel .g5-who { font-size: 30px; font-weight: 500; margin-bottom: 20px; padding-bottom: 14px; border-bottom: 2px solid var(--ink); }
.g5-links { font-size: 26px; display: flex; flex-wrap: wrap; gap: 10px 0; }
.g5-links .muted { margin-right: 36px; }
.g5-sep { color: var(--muted); padding: 0 22px; }

/* === ANIMATION: one staggered reveal per slide === */
.frame > *, .cover > * { opacity: 0; transform: translateY(18px); transition: opacity .6s var(--ease), transform .6s var(--ease); }
.slide.visible .frame > *, .slide.visible .cover > * { opacity: 1; transform: none; }
.slide.visible .frame > :nth-child(2) { transition-delay: .08s; }
.slide.visible .frame > :nth-child(3) { transition-delay: .16s; }
@media print { .frame > *, .cover > * { opacity: 1 !important; transform: none !important; } }

/* === EDIT MODE (press E): outlines editable text === */
body.editing .frame, body.editing .cover { outline: 2px dashed var(--accent); outline-offset: 8px; }
"""

SCRIPT = """
/* === SLIDE PRESENTATION CONTROLLER: scaling, keys, wheel, touch, #slide hash, edit mode === */
class SlidePresentation {
  constructor() {
    this.slides = [...document.querySelectorAll('.slide')];
    this.stage = document.getElementById('deckStage');
    this.current = 0;
    const fit = () => {
      const f = Math.min(innerWidth / 1920, innerHeight / 1080);
      this.stage.style.transform = `translate(${(innerWidth - 1920 * f) / 2}px, ${(innerHeight - 1080 * f) / 2}px) scale(${f})`;
    };
    fit(); addEventListener('resize', fit);
    addEventListener('keydown', e => {
      if (e.target.isContentEditable) return;
      if (['ArrowRight', 'ArrowDown', 'PageDown', ' '].includes(e.key)) { e.preventDefault(); this.go(this.current + 1); }
      if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(e.key)) { e.preventDefault(); this.go(this.current - 1); }
      if (e.key === 'Home') this.go(0);
      if (e.key === 'End') this.go(this.slides.length - 1);
      if (e.key === 'e' || e.key === 'E') this.toggleEdit();
    });
    addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); this.save(); } });
    let lock = 0;
    addEventListener('wheel', e => {
      const now = Date.now(); if (now - lock < 600 || Math.abs(e.deltaY) < 20) return;
      lock = now; this.go(this.current + (e.deltaY > 0 ? 1 : -1));
    }, { passive: true });
    let x0 = null;
    addEventListener('touchstart', e => { x0 = e.touches[0].clientX; }, { passive: true });
    addEventListener('touchend', e => {
      if (x0 === null) return; const dx = e.changedTouches[0].clientX - x0; x0 = null;
      if (Math.abs(dx) > 50) this.go(this.current + (dx < 0 ? 1 : -1));
    });
    addEventListener('hashchange', () => this.fromHash());
    this.fromHash();
  }
  fromHash() { const n = parseInt(location.hash.replace('#', ''), 10); this.showSlide(Number.isFinite(n) ? n - 1 : 0); }
  go(i) { this.showSlide(i); history.replaceState(null, '', '#' + (this.current + 1)); }
  showSlide(i) {
    this.current = Math.max(0, Math.min(i, this.slides.length - 1));
    this.slides.forEach((s, k) => { s.classList.toggle('active', k === this.current); s.classList.toggle('visible', k === this.current); });
  }
  toggleEdit() {
    const on = document.body.classList.toggle('editing');
    document.querySelectorAll('.frame, .cover').forEach(el => { el.contentEditable = on; });
  }
  save() {
    document.body.classList.remove('editing');
    document.querySelectorAll('[contenteditable]').forEach(el => el.removeAttribute('contenteditable'));
    const blob = new Blob(['<!DOCTYPE html>\\n' + document.documentElement.outerHTML], { type: 'text/html' });
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: 'freshretail_inventory_rl.html' });
    a.click();
  }
}
window.deck = new SlidePresentation();
"""


def chrome(chap, page, total):
    if chap == 0:
        label = "목차"
    elif chap == APPENDIX_CHAPTER:
        label = APPENDIX
    else:
        label = f"{chap:02d} · {CHAPTERS[chap - 1]}"
    rail = "".join(f'<i class="{"on" if k == chap else ""}"></i>' for k in range(1, APPENDIX_CHAPTER))
    return (f'<div class="bg"></div><header class="top"><span class="chap">{label}</span><span class="rail">{rail}</span></header>'
            f'<div class="pg">{page:02d} / {total}</div>')


def keep_names(html):
    """Never line-break inside these names or a [lo, hi] interval in HTML text.
    SVG text does not wrap and a span there would hide it."""
    parts = re.split(r"(<svg.*?</svg>)", html, flags=re.S)
    names = "|".join(re.escape(n) for n in ("Shelf-Aware", "RLOO-PPO", "PPO-GAE", "PPO-MC", "Double DQN",
                                                        "Supervised Learning", "Reinforcement Learning", "학습 매장 이후 2주",
                                                        "Hindsight Oracle"))
    keep = re.compile(rf"{names}|\[[−+]?[\d.,]+, [−+]?[\d.,]+\]|학습 시드 \d+개")
    return "".join(p if p.startswith("<svg") else keep.sub(lambda m: f'<span class="nw">{m[0]}</span>', p) for p in parts)


def main():
    total = len(BUILDERS)
    built = [None if b is None else b() for b in BUILDERS]
    chapters = [0 if s is None else s[0] for s in built]
    ranges = {}
    for k in range(1, APPENDIX_CHAPTER + 1):
        pages = [i + 1 for i, c in enumerate(chapters) if c == k]
        ranges[k] = str(pages[0]) if len(pages) == 1 else f"{pages[0]}–{pages[-1]}"
    sections = []
    for i, slide in enumerate(built):
        chap, title, lead, body = slide or agenda(ranges)
        if title is None:  # cover
            inner = f'<div class="bg"></div>{body}'
        else:
            inner = (f'{chrome(chap, i + 1, total)}<div class="frame"><h2 class="title">{title}</h2>'
                     + (f'<p class="lead">{lead}</p>' if lead else '') + f'<div class="body">{body}</div></div>')
        sections.append(f'<section class="slide" id="s{i + 1}" aria-label="{escape(title or "표지")}">{keep_names(inner)}</section>')
    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FreshRetail Inventory RL · 강화학습개론 팀 프로젝트 보고서</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500&display=swap">
<style>{CSS.replace("VIEWPORT_BASE", VIEWPORT)}</style>
</head>
<body>
<div class="deck-viewport"><main class="deck-stage" id="deckStage">
{chr(10).join(sections)}
</main></div>
<script>{SCRIPT}</script>
</body>
</html>
"""
    OUT.write_text(html)
    print(OUT, total, "slides")


if __name__ == "__main__":
    main()
