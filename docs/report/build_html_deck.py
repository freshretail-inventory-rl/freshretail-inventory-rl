"""Build the HTML slide report: docs/report/freshretail_inventory_rl.html.

One self-contained file on a fixed 1920x1080 stage (scaled to the window), Swiss grid theme, Pretendard.
Emphasis rule: bold (.r1) marks only the lowest cost and underline (.r2) only the second lowest, and only when
ranking values down one column or list (never per row or per chart category); the hyperparameter heatmap, one
metric on a 2-D grid, is ranked as a whole. Hindsight Oracle is excluded from
ranks; with two items only the lower one is bold. Nothing else is bold except slide titles.
Numbers match build_deck.py; learning curves are read from the campaign zip.
Run from the repository root:
    python docs/report/build_html_deck.py
"""

import json
import zipfile
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "report" / "freshretail_inventory_rl.html"
CAMPAIGN = ROOT / "docs" / "results" / "campaigns" / "campaign_results_20261204.zip"
CURVES_MEMBER = "optimized_rl_campaign_20261204/validation_49_results.json"
REPO_URL = "https://github.com/freshretail-inventory-rl/freshretail-inventory-rl"

CHAPTERS = ["주제 및 목표", "환경 및 데이터셋", "State · Action · Reward", "알고리즘 · hyperparameter",
            "실험 셋업", "실험 결과", "토의 및 결론"]
APPENDIX = "팀원 기여 · 공개 자료"

# Palette (also in :root below). ACC = RLOO-PPO, ACC2 = GRPO, INK = GBDT Shelf-Aware.
INK, MUTED, RULE = "#111111", "#5f5f5a", "#d9d9d4"
ACC, ACC2 = "#e2531c", "#f0915f"
G1, G2, G3 = "#5c5c58", "#9a9a94", "#c9c9c3"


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
                   f'<text class="ax" x="{x0 - 12}" y="{y + 6:.1f}" text-anchor="end">{fmt.format(v)}</text>')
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
    bw = (gw * 0.82) / len(series)
    out = [svg_open(w, h), y_axis(x0, x0 + pw, y0, ph, 0, vmax, step)]
    for g, cat in enumerate(categories):
        gx = x0 + g * gw + gw * 0.09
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


def hbars(items, w, h, vmax, step):
    """items: (label, value, color). Lowest value bold, second underlined."""
    x0, y0, pw = 230, 20, w - 330
    bh = (h - 70) / len(items)
    marks = rank({i: v for i, (_, v, _) in enumerate(items)})
    out = [svg_open(w, h)]
    v = 0
    while v <= vmax:
        x = x0 + v / vmax * pw
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{y0}" y2="{y0 + bh * len(items)}"/>'
                   f'<text class="ax" x="{x:.1f}" y="{y0 + bh * len(items) + 34}" text-anchor="middle">{v}</text>')
        v += step
    for i, (label, value, color) in enumerate(items):
        y = y0 + i * bh
        bw = value / vmax * pw
        klass = " ".join(filter(None, ["val", marks.get(i)]))
        out.append(f'<text class="cat" x="{x0 - 16}" y="{y + bh / 2 + 8:.1f}" text-anchor="end">{label}</text>'
                   f'<rect x="{x0}" y="{y + bh * 0.18:.1f}" width="{bw:.1f}" height="{bh * 0.64:.1f}" fill="{color}"/>'
                   f'<text class="{klass}" x="{x0 + bw + 12:.1f}" y="{y + bh / 2 + 7:.1f}">{value:.1f}</text>')
    out.append("</svg>")
    return "".join(out)


def line_panel(title, curves, refs, w, h, vmin, vmax, step, xmax=750, show_y=True):
    """curves: (label, color, [(x, mean, sd)]); refs: (label, color, value, dash)."""
    x0, y0 = (78 if show_y else 24), 52
    pw, ph = w - x0 - 16, h - y0 - 58
    sx = lambda x: x0 + x / xmax * pw
    sy = lambda v: y0 + ph - (v - vmin) / (vmax - vmin) * ph
    out = [svg_open(w, h), f'<text class="ptitle" x="{x0}" y="30">{title}</text>']
    v = vmin
    while v <= vmax + 1e-9:
        out.append(f'<line class="grid" x1="{x0}" x2="{x0 + pw}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>')
        if show_y:
            out.append(f'<text class="ax" x="{x0 - 10}" y="{sy(v) + 6:.1f}" text-anchor="end">{v:.0f}</text>')
        v += step
    for x in (0, 250, 500, 750):
        out.append(f'<text class="ax" x="{sx(x):.1f}" y="{y0 + ph + 32}" text-anchor="middle">{x}</text>')
    for _, color, value, dash in refs:
        if vmin <= value <= vmax:
            out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{sy(value):.1f}" y2="{sy(value):.1f}" stroke="{color}" '
                       f'stroke-width="2.5" stroke-dasharray="{dash}"/>')
    for _, color, pts in curves:
        upper = " ".join(f"{sx(x):.1f},{sy(min(m + s, vmax)):.1f}" for x, m, s in pts)
        lower = " ".join(f"{sx(x):.1f},{sy(max(m - s, vmin)):.1f}" for x, m, s in reversed(pts))
        out.append(f'<polygon points="{upper} {lower}" fill="{color}" opacity="0.13"/>')
    for _, color, pts in curves:
        line = " ".join(f"{sx(x):.1f},{sy(m):.1f}" for x, m, _ in pts)
        out.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="3"/>')
        out.extend(f'<circle cx="{sx(x):.1f}" cy="{sy(m):.1f}" r="4.5" fill="{color}"/>' for x, m, _ in pts)
    out.append(f'<line class="base" x1="{x0}" x2="{x0 + pw}" y1="{y0 + ph}" y2="{y0 + ph}"/></svg>')
    return "".join(out)


def forest(rows, w, h, xmin=-55, xmax=20):
    """rows: (label, {algo: (diff, low, high)}) with algos RLOO-PPO / GRPO."""
    x0, y0, pw = 190, 20, w - 220
    rh = (h - 80) / len(rows)
    sx = lambda v: x0 + (v - xmin) / (xmax - xmin) * pw
    out = [svg_open(w, h)]
    for v in range(-50, 21, 10):
        out.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{y0}" y2="{y0 + rh * len(rows)}"/>'
                   f'<text class="ax" x="{sx(v):.1f}" y="{y0 + rh * len(rows) + 32}" text-anchor="middle">{num(v, "{:d}")}</text>')
    out.append(f'<line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{y0 - 6}" y2="{y0 + rh * len(rows)}" stroke="{INK}" '
               f'stroke-width="2" stroke-dasharray="6 5"/>')
    for i, (label, algos) in enumerate(rows):
        yc = y0 + i * rh + rh / 2
        if i in (3, 6):
            out.append(f'<line x1="20" x2="{x0 + pw}" y1="{y0 + i * rh:.1f}" y2="{y0 + i * rh:.1f}" stroke="{RULE}" stroke-width="2"/>')
        out.append(f'<text class="cat" x="{x0 - 16}" y="{yc + 7:.1f}" text-anchor="end">{label}</text>')
        for (name, (d, lo, hi)), color, dy in zip(algos.items(), (ACC, ACC2), (-9, 9)):
            y = yc + dy
            out.append(f'<line x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="3"/>'
                       f'<line x1="{sx(lo):.1f}" x2="{sx(lo):.1f}" y1="{y - 6:.1f}" y2="{y + 6:.1f}" stroke="{color}" stroke-width="2.5"/>'
                       f'<line x1="{sx(hi):.1f}" x2="{sx(hi):.1f}" y1="{y - 6:.1f}" y2="{y + 6:.1f}" stroke="{color}" stroke-width="2.5"/>')
            shape = (f'<circle cx="{sx(d):.1f}" cy="{y:.1f}" r="6.5" fill="{color}"/>' if name == "RLOO-PPO" else
                     f'<rect x="{sx(d) - 6:.1f}" y="{y - 6:.1f}" width="12" height="12" fill="{color}"/>')
            out.append(shape)
    out.append(f'<text class="cat sm" x="{sx(xmin) + 4:.1f}" y="{y0 + rh * len(rows) + 64}" fill="{MUTED}">← RL 비용이 낮음</text>'
               f'<text class="cat sm" x="{sx(xmax):.1f}" y="{y0 + rh * len(rows) + 64}" text-anchor="end" fill="{MUTED}">RL 비용 − GBDT Shelf-Aware 비용</text></svg>')
    return "".join(out)


def ablation_lines(steps, rl, gbdt, w, h, vmin=300, vmax=750, step=150):
    x0, y0, pw, ph = 70, 20, w - 110, h - 90
    sx = lambda i: x0 + 40 + i * (pw - 80) / (len(steps) - 1)
    sy = lambda v: y0 + ph - (v - vmin) / (vmax - vmin) * ph
    out = [svg_open(w, h), y_axis(x0, x0 + pw, y0, ph, vmin, vmax, step)]
    for i, s in enumerate(steps):
        out.append(f'<text class="cat sm" x="{sx(i):.1f}" y="{y0 + ph + 36}" text-anchor="middle">{s}</text>')
    for vals, color in ((gbdt, INK), (rl, ACC)):
        out.append(f'<polyline points="{" ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(vals))}" '
                   f'fill="none" stroke="{color}" stroke-width="3.5"/>')
        out.extend(f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="6" fill="{color}"/>' for i, v in enumerate(vals))
    out.append(f'<line class="base" x1="{x0}" x2="{x0 + pw}" y1="{y0 + ph}" y2="{y0 + ph}"/></svg>')
    return "".join(out)


# ------------------------------------------------------------------ slides
# Each builder returns (chapter, title, lead, body_html); chapter 0 = cover/agenda, 8 = appendix.

# Isometric rack + falling cost bars; the orange last bar is the lower cost of the learned policy.
COVER_SVG = (Path(__file__).with_name("cover_inventory.svg").read_text().strip()
             .replace("<svg ", '<svg class="sq" ', 1))


def cover():
    team = "".join(f"<p>{m}</p>" for m in ("학번 노승혁", "학번 이름", "학번 이름"))
    return (0, None, None, f"""
<div class="cover">
  <div class="k">강화학습개론 · 팀 프로젝트 보고서</div>
  {COVER_SVG}
  <h1>FreshRetail<br>Inventory <em>RL</em></h1>
  <p class="sub">실제 판매·품절 데이터 기반 신선식품 재고 발주·판촉 정책 학습</p>
  <div class="meta">
    <div><span class="lab">팀원</span>{team}</div>
    <div><span class="lab">GitHub</span><p><a href="{REPO_URL}">github.com/freshretail-inventory-rl/freshretail-inventory-rl</a></p>
      <p class="muted">코드 · README 실행 방법 · 학습된 모델 90개(Release)</p></div>
  </div>
</div>""")


def agenda(ranges):
    items = "".join(f'<li><span class="no">{k:02d}</span><span>{c}</span><span class="pp">{ranges[k]}</span></li>'
                    for k, c in enumerate(CHAPTERS, 1))
    items += f'<li class="extra"><span class="no">+</span><span>{APPENDIX}</span><span class="pp">{ranges[8]}</span></li>'
    return (0, "목차", None,
            f'<ol class="agenda">{items}</ol>')


def topic():
    cards = [("lead time 2일", "오늘 발주한 상품은 이틀 뒤 아침에 입고. 입고 전 이틀의 수요까지 고려해야 함"),
             ("유통기한 3일 (프리셋 v1 · v2)", "입고 후 3일 안에 팔지 못한 재고는 1단위당 폐기 비용 12"),
             ("고정 발주비 12 · 용량 50", "발주를 묶으면 고정 발주비는 줄지만 재고가 늘어 보관 · 용량 초과 비용이 커지는 trade-off")]
    rows = "".join(f'<div class="step"><span class="no">{i:02d}</span><div><p class="st">{h}</p><p>{b}</p></div></div>'
                   for i, (h, b) in enumerate(cards, 1))
    return (1, "프로젝트 목표: 14일 재고 총비용 최소화",
            "신선식품 매장의 일별 발주량과 판촉 실행 여부를 강화학습 정책으로 결정",
            f"""<div class="cols c2">
<div>{kicker("문제 정의")}{ul([
        ("의사결정", "매장 · 상품별 매일 발주량(0~40). 판촉 포함 환경(프리셋 v2)에서는 판촉 실행 여부도 결정"),
        ("목표", "14일 총비용 최소화. 보관 · 품절 · 폐기 · 고정 발주비 · 용량 초과 · 판촉 비용의 합"),
        ("데이터", "FreshRetailNet-50K의 실제 판매 · 품절 기록. 품절로 관측되지 않은 수요를 복원해 재생"),
        ("비교 대상", "수요 예측 후 규칙으로 발주하는 GBDT Shelf-Aware, 휴리스틱, 사후 최적 하한")], "list roomy")}</div>
<div>{kicker("강화학습 적용 이유")}<p class="intro">오늘의 발주 · 판촉이 며칠 뒤의 재고와 비용을 바꾸는 순차 의사결정</p>
<div class="steps">{rows}</div>
<p class="conclude">→ 14일 누적 reward(−비용)를 직접 최적화하는 정책을 학습</p></div>
</div>""")


def pipeline():
    boxes = [("실제 판매 · 품절 기록", ["FreshRetailNet-50K", "898개 매장", "50,000 series"]),
             ("수요 복원", ["품절 시간대 수요를", "empirical Bayes로 복원", "+ 판촉 lift 추정"]),
             ("재고 시뮬레이터", ["v0 → v1 → v2", "신선식품 조건을", "단계적으로 추가"]),
             ("정책 학습", ["RL 6종 · GBDT 3종", "CBS 휴리스틱", "Hindsight Oracle"]),
             ("평가", ["검증 기간", "미래 기간 · 새 매장", "512개 시나리오"])]
    flow = '<span class="arrow">→</span>'.join(
        f'<div class="pbox{" dark" if i in (2, 3) else ""}"><p class="st">{h}</p>{"".join(f"<p>{l}</p>" for l in ls)}</div>'
        for i, (h, ls) in enumerate(boxes))
    day = ["아침 입고", "관측(state)", "발주 · 판촉 결정(action)", "판매 · 미충족 수요 처리", "비용(reward) 계산"]
    days = '<span class="arrow sm">→</span>'.join(
        f'<div class="dbox{" act" if i == 2 else ""}">{t}</div>' for i, t in enumerate(day))
    return (2, "시스템 구성: 실제 데이터에서 정책 평가까지",
            "실제 기록으로 수요를 복원하고, 이를 재생하는 Gymnasium 시뮬레이터에서 정책을 학습 · 평가",
            f"""<div class="flow">{flow}</div>
{kicker("하루 진행 순서: 매장 하나 × 상품 하나 × 연속 14일 에피소드")}
<div class="flow days">{days}</div>
{ul(["발주는 1~12일째에만 가능하고 13~14일째는 입고 · 판매 · 비용 계산만 진행. 정책 하나를 여러 매장 · 상품이 공유",
     "같은 시나리오 ID와 seed로 초기 상태와 수요 경로를 재현. 모든 정책은 같은 시나리오와 같은 수요 노이즈로 평가"])}""")


def dataset():
    stats = [("898", "매장 (18개 도시)"), ("865", "상품"), ("50,000", "매장 · 상품 series"), ("97일", "2024-03-28 ~ 07-02")]
    kpis = "".join(f'<div class="kpi"><p class="big">{n}</p><p>{l}</p></div>' for n, l in stats)
    split = table([["분할", "매장 수", "series 수", "사용 단계"],
                   ["train", "627", "34,654", "학습 · 검증 기간 · 미래 기간"],
                   ["val", "136", "7,824", "사용하지 않음"],
                   ["eval", "135", "7,522", "새 매장 평가"]], align=["l", "r", "r", "l"],
                  widths=["16%", "17%", "20%", "47%"])
    return (2, "데이터셋: FreshRetailNet-50K 실제 판매 · 품절 기록",
            "중국 신선식품 유통업체 Dingdong이 공개한 매장 · 상품별 일별 · 시간별 판매와 품절 기록 (CC BY 4.0)",
            f"""<div class="kpis">{kpis}</div>
<div class="cols c2">
<div>{kicker("주요 열")}{ul([
        ("판매", "일 판매량(sale_amount, 정규화), 24시간 판매량(hours_sale)"),
        ("품절", "24시간 품절 여부(hours_stock_status), 품절 시간 포함 행 59.8%"),
        ("달력 · 행사", "할인율(discount), 휴일, 행사 여부(activity_flag)"),
        ("상품", "대분류~소분류 카테고리 ID")])}</div>
<div>{kicker("매장 분할: 도시별 층화, seed 42, 70% / 15% / 15%")}{split}</div>
</div>""")


def preprocessing():
    steps = [("원본 결합과 스케일 변환", "train · eval 파일을 결합해 97일 패널 구성. 판매량 ×10 스케일 변환, 복원 후 정수화"),
             ("품절 수요 복원", "시간대 수요 비중 p_h(상품 대분류 × 주말 여부)와 재고 가중치 c_h로 empirical Bayes 추정"),
             ("α · b 선택", "적합 기간 마지막 7일에 인위적 품절을 만들어 복원 오차(WAPE) 최저 조합 선택"),
             ("판촉 lift 추정 (v2)", "카테고리별 행사일 / 비행사일 판매량 비율, [1.10, 2.00]으로 제한")]
    rows = "".join(f'<div class="step"><span class="no">{i:02d}</span><div><p class="st">{h}</p><p>{b}</p></div></div>'
                   for i, (h, b) in enumerate(steps, 1))
    wape = table([["적합 기간", "평가 표본 수", "α", "b", "WAPE"],
                  ["1~49일", "12,504", "0.5", "1.0", "0.164"],
                  ["1~70일", "11,993", "0.5", "1.0", "0.158"]], widths=["24%", "26%", "16%", "16%", "18%"])
    return (2, "전처리: 품절로 가려진 수요 복원",
            "품절 시간에는 관측 판매량이 실제 수요보다 작으므로, 시간대별 판매 비중으로 수요를 복원해 시뮬레이터에서 재생",
            f"""<div class="cols c2">
<div class="steps">{rows}</div>
<div><div class="panel">
  <p class="plab">복원 수요</p>
  <p class="formula">D̂ = Y + (1 − W) · λ,&nbsp;&nbsp; λ = (b · μ + Y) / (b + W)</p>
  <p>Y: 재고 가중치가 있는 시간(c_h &gt; 0)의 판매 합, W = Σ c_h · p_h</p>
  <p>μ: 품절 없는 날 평균 판매, b: prior strength, α: 판매가 있던 품절 시간의 재고 가중치 c_h</p>
</div>{wape}{ul([
        "모든 통계는 train 매장의 적합 기간(1~49일 또는 1~70일) 자료로만 추정해 평가 기간 정보가 들어가지 않도록 함",
        "1~49일 적합 재생 데이터에서 복원 수요가 관측 판매량보다 큰 행 42.1%"], "list sm")}</div>
</div>""")


def mdp():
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
<div>{state}</div>
<div>{kicker("action")}
<div class="panel"><p class="plab">v0 · v1</p><p class="formula">Discrete(41)</p><p>발주량 0~40</p></div>
<div class="panel"><p class="plab">v2</p><p class="formula">Discrete(82)</p><p>promo_flag × 41 + 발주량</p></div>
{ul(["hurdle 정책: 발주 여부를 먼저 정하고 발주량 분포를 따로 출력", "마지막 2일은 발주 0으로 고정",
     "v1 · v2는 이 제약을 action_mask로 전달하고, v2는 마지막 2일에도 판촉 선택 가능"], "list sm")}</div>
</div>""")


def reward():
    coef = table([["계수", "의미", "v0", "v1", "v2"],
                  ["h (holding)", "기말 재고 1단위", "1", "1", "1"],
                  ["p (shortage)", "미충족 수요 1단위", "9", "9", "9"],
                  ["s (spoilage)", "폐기 1단위", "0", "12", "12"],
                  ["K (fixed order)", "발주한 날 1회", "0", "12", "12"],
                  ["o (overflow)", "용량 50 초과 1단위", "0", "12", "12"],
                  ["F (promo fixed)", "판촉한 날 1회", "0", "0", "2"],
                  ["u (promo unit)", "판촉일 판매 1단위", "0", "0", "1.2"],
                  ["φ", "당일 입고분에 대한 u 비율", "–", "–", "0.25"]],
                 align=["l", "l", "c", "c", "c"], cls="data tight", widths=["28%", "36%", "12%", "12%", "12%"])
    return (3, "Reward 설계: 일별 비용의 음수",
            "reward = −c_t / 100. 할인율 γ = 1이므로 에피소드 return은 14일 총비용의 음수에 비례",
            f"""<div class="panel wide"><p class="formula c">c_t = h·E_t + p·L_t + s·W_t + K·1[q_t &gt; 0] + o·O_t + 1[m_t = 1]·(F + u·(S_old + φ·S_fresh))</p>
<p class="c muted">E: 기말 재고 · L: 미충족 수요 · W: 폐기량 · q: 발주량 · O: 용량 초과량 · m: promo_flag · S_old · S_fresh: 판촉일 판매량 중 전날 이전 입고분 · 당일 입고분</p></div>
<div class="cols c64">
<div>{coef}</div>
<div>{kicker("프리셋별 환경 차이")}{ul([
        ("v0", "결정론적 복원 수요, FIFO"),
        ("v1", "유통기한 3일, 고정 발주비 · 용량, 수요 노이즈 표준편차 0.15, 최신 입고분부터 팔리는 수요 비율(LIFO 비율) 0.75"),
        ("v2", "판촉 결정 추가. 판촉일에는 카테고리별로 수요가 늘고 LIFO 비율이 0.10으로 낮아짐")], "list roomy")}</div>
</div>""")


def baselines():
    t = table([["정책", "방식", "역할"],
               ["Hindsight Oracle (MILP)", "14일 수요를 미리 알고 scipy MILP로 푼 최적해", "도달 불가능한 하한"],
               ["기본 CBS (capped base-stock)", "최근 비품절 판매량 × 3일치를 목표 재고로 발주, 상한 40", "기본 기준선"],
               ["Perishable CBS", "유통기한 코호트를 고려한 CBS", "휴리스틱"],
               ["튜닝 휴리스틱", "CBS · Perishable CBS의 목표 재고 배수를 학습 구간 시나리오로 선택", "휴리스틱"],
               ["GBDT Naive", "수요 quantile 회귀(τ = 0.90)로 목표 재고 결정", "예측 기반"],
               ["GBDT Tuned", "학습 구간에서 τ를 튜닝, 판촉 없음", "예측 기반"],
               ["GBDT Shelf-Aware", "3일 수요 quantile + 1일 median 예측, τ · 최소 발주량 · 판촉 기준 재고를 학습 구간 시나리오 48개로 튜닝",
                "주 비교 대상"]], align=["l", "l", "l"], widths=["25%", "58%", "17%"])
    return (4, "비교 정책: 사후 최적 하한, 휴리스틱, predict-then-optimize",
            "모든 비교 정책의 설정은 학습 구간 자료로만 선택하고, 검증 · 평가 시나리오는 튜닝에 사용하지 않음",
            t + ul(["GBDT Shelf-Aware는 HistGradientBoostingRegressor 두 개로 수요를 예측한 뒤 규칙으로 발주 · 판촉을 정하는 "
                    "predict-then-optimize 방식"]))


def algorithms():
    t = table([["알고리즘", "advantage · 타깃", "critic", "업데이트", "업데이트 1회당"],
               ["GRPO", "episode 총 reward − 같은 그룹 나머지 평균, 그룹 표준편차로 나눔", "없음", "PPO clip", "4 epoch"],
               ["RLOO-PPO", "발주 시점별 reward-to-go − 그룹 내 같은 시점 평균, 그룹 표준편차로 나눔", "없음", "PPO clip", "4 epoch"],
               ["PPO-GAE", "GAE (λ = 0.95)", "있음", "PPO clip", "4 epoch"],
               ["PPO-MC", "Monte Carlo reward-to-go − critic 가치", "있음", "PPO clip", "4 epoch"],
               ["A2C", "GAE (λ = 0.95)", "있음", "clip 없는 policy gradient", "2 epoch"],
               ["Double DQN", "online 네트워크가 고른 action을 target 네트워크로 평가한 TD 타깃", "Q-network", "Huber TD loss",
                "gradient step 8회"]], align=["l", "l", "c", "l", "l"], widths=["13%", "48%", "10%", "16%", "13%"])
    return (4, "RL 알고리즘 6종: advantage 추정 방식 비교",
            "policy gradient 5종은 정책 구조 · 학습량이 같고 advantage · critic · 업데이트 규칙만 다름. Double DQN은 Q-network와 전용 설정",
            f"""{t}<div class="cols c2">
<div>{kicker("그룹 기반 advantage (GRPO · RLOO-PPO)")}{ul([
        "같은 시나리오 ID와 seed를 8번 반복해 모은 episode를 한 그룹으로 보고, 그룹 안의 비교로 critic을 대신함",
        "GRPO는 한 episode의 12개 발주 시점이 같은 advantage, RLOO-PPO는 시점마다 다른 advantage"], "list sm")}</div>
<div>{kicker("정책 구조")}{ul([
        "policy gradient: 발주 여부 gate + 수요 스케일에 맞춘 이산 Gaussian 발주량 분포, hidden size 128",
        "Double DQN: 발주량에 대해 오목한 이차 함수 형태의 Q-head"], "list sm")}</div>
</div>""")


def hparams():
    common = table([["항목", "값"],
                    ["학습량", "750 collections × 64 episodes"],
                    ["hidden size · minibatch", "128 · 256"],
                    ["learning rate", "1.5e-3 (Adam), cosine decay로 초기값의 8%까지"],
                    ["entropy weight", "0.004 → 0.0006 선형 감소"],
                    ["group size (GRPO · RLOO-PPO)", "8"],
                    ["PPO clip · epoch", "0.2 · 4"],
                    ["GAE λ · value weight", "0.95 · 0.5"],
                    ["할인율 · reward scale", "1 · 1/100"],
                    ["gradient clipping", "최대 norm 1.0"]], align=["l", "l"], cls="data tight", widths=["42%", "58%"])
    dqn = table([["항목", "값"],
                 ["replay buffer", "transition 100,000개"],
                 ["ε-greedy", "0.5 → 0.02, 학습 처음 60% 동안 선형 감소"],
                 ["target network", "soft update τ = 0.02"],
                 ["gradient step", "collection당 8회"],
                 ["learning rate", "cosine decay로 초기값의 10%까지"]], align=["l", "l"], cls="data tight", widths=["34%", "66%"])
    return (4, "Hyperparameter: 6개 알고리즘 공통 설정",
            "learning rate 1.5e-3은 6개 알고리즘 공통, group size 8은 GRPO · RLOO-PPO에 적용. 두 값은 hyperparameter 비교 슬라이드에서 선택",
            f"""<div class="cols c2">
<div>{kicker("공통 설정")}{common}</div>
<div>{kicker("Double DQN 전용 설정")}{dqn}{ul([
        "collection: 현재 정책으로 episode 64개를 모은 뒤 정책을 한 번 업데이트하는 단위",
        "학습 seed 5개(42~46)로 각 설정을 독립 학습"], "list sm")}</div>
</div>""")


def split():
    scale = 1400 / 91

    def seg(start, end, label, kind):
        return (f'<div class="seg {kind}" style="left:{(start - 1) * scale:.1f}px;width:{(end - start + 1) * scale:.1f}px">'
                f'{label}</div>')

    rows = [("1차 학습 · 검증", [(1, 49, "학습 1~49일", "train"), (50, 56, "워밍업", "warm"), (57, 70, "검증 57~70일", "eval")]),
            ("재학습 · 미래 기간", [(1, 70, "재학습 1~70일", "train"), (71, 77, "워밍업", "warm"), (78, 91, "미래 78~91일", "eval")]),
            ("새 매장", [(71, 77, "워밍업", "warm"), (78, 91, "새 매장 78~91일", "eval")])]
    tl = "".join(f'<div class="tl-row"><span class="tl-lab">{n}</span><div class="tl-track">{"".join(seg(*s) for s in segs)}</div></div>'
                 for n, segs in rows)
    ticks = "".join(f'<span style="left:{(d - 1 if d == 1 else d) * scale:.1f}px">{d}일</span>' for d in (1, 49, 70, 91))
    t = table([["평가 구간", "매장", "학습 데이터", "용도"],
               ["검증 기간 (57~70일)", "train 627개", "1~49일", "알고리즘 · hyperparameter 선택"],
               ["미래 기간 (78~91일)", "train 627개 (학습 매장)", "1~70일 재학습", "최종 결과: 시간 일반화"],
               ["새 매장 (78~91일)", "eval 135개, 학습 미사용", "1~70일 재학습", "최종 결과: 매장 일반화"]],
              align=["l", "l", "l", "l"], widths=["23%", "25%", "20%", "32%"])
    return (5, "학습 · 평가 구간: 설정은 검증 기간, 최종 결과는 미래 기간과 새 매장",
            "검증 기간에서 설정을 고정한 뒤 1~70일로 처음부터 재학습해 78~91일을 한 번 평가. 워밍업 7일은 평가 시작 전 재고 상태 생성",
            f'<div class="timeline"><div class="tl-ticks">{ticks}</div>{tl}</div>{t}')


def setup():
    bands = [("평가 지표", ["시나리오 하나의 14일 총비용(6개 비용 항목의 합). 정책마다 평가 시나리오 512개의 평균, 낮을수록 좋음",
                         "절감률 = (비교 정책 비용 − 최고 RL 비용) / 비교 정책 비용. 비교 정책은 GBDT Shelf-Aware, 튜닝 휴리스틱"]),
             ("공정한 비교", ["평가 시나리오 512개를 seed 43으로 한 번 추출해 모든 정책이 공유. 같은 시나리오에는 같은 수요 난수"
                           "(common random numbers) 사용",
                           "학습 seed 5개(42~46)의 평균과 Welch 95% 신뢰구간"]),
             ("실행 환경", ["원 실험: Apple M5 8코어, 학습 · 평가 작업 256개, 총 4,702.6초",
                         "독립 재현: AMD Ryzen Threadripper PRO 3975WX, CPU 전용, 총 1,268.8초. 학습 없는 정책(Hindsight Oracle, "
                         "CBS 2종, GBDT 3종) 비용은 원 실험과 소수점 둘째 자리까지 일치",
                         "Python 3.12 · PyTorch · Gymnasium · scikit-learn, 단위 · 회귀 테스트 58개"])]
    rows = "".join(f'<div class="band"><p class="bh">{h}</p>{ul(items)}</div>' for h, items in bands)
    return (5, "실험 셋업: evaluation metric과 실험 환경", "512개 평가 시나리오 · 학습 seed 5개 · CPU 실행 환경",
            f'<div class="bands">{rows}</div>')


MAIN_ROWS = [
    ("v0 검증 기간", 174.55, 371.84, "GRPO", 366.36, 420.64, 616.44, "−1.5%", "11.6%"),
    ("v0 미래 기간", 226.08, 437.33, "GRPO", 441.53, 474.18, 750.01, "1.0%", "7.8%"),
    ("v0 새 매장", 218.97, 432.51, "GRPO", 433.75, 475.93, 731.49, "0.3%", "9.1%"),
    ("v1 검증 기간", 333.57, 665.51, "RLOO-PPO", 694.37, 753.89, 861.69, "4.2%", "11.7%"),
    ("v1 미래 기간", 374.56, 745.40, "RLOO-PPO", 759.94, 849.81, 1006.48, "1.9%", "12.3%"),
    ("v1 새 매장", 377.95, 746.41, "RLOO-PPO", 769.41, 851.60, 991.12, "3.0%", "12.4%"),
    ("v2 검증 기간", 326.76, 630.54, "RLOO-PPO", 672.55, 723.13, 861.69, "6.2%", "12.8%"),
    ("v2 미래 기간", 369.43, 714.34, "RLOO-PPO", 733.38, 805.84, 1006.48, "2.6%", "11.4%"),
    ("v2 새 매장", 371.22, 715.90, "RLOO-PPO", 744.23, 815.57, 991.12, "3.8%", "12.2%"),
]


def main_result():
    rows = [["프리셋 · 평가 구간", "Hindsight Oracle", "최고 RL", "GBDT Shelf-Aware", "튜닝 휴리스틱", "기본 CBS",
             "GBDT Shelf-Aware 대비 절감", "튜닝 휴리스틱 대비 절감"]]
    for name, orc, rl, algo, gb, tu, cbs, s1, s2 in MAIN_ROWS:
        rows.append([name, f"{orc:.2f}", f'{rl:.2f} <span class="tag">{algo}</span>', f"{gb:.2f}", f"{tu:.2f}",
                     f"{cbs:.2f}", s1, s2])
    t = table(rows, cls="data main", widths=["12%", "11%", "15%", "13%", "11%", "9%", "15%", "14%"])
    return (6, "주요 결과: v1 · v2 모든 평가 구간에서 Oracle 제외 최저 비용은 RLOO-PPO",
            "512개 평가 시나리오의 평균 14일 비용, 학습 seed 5개 평균. v0에서는 최고 RL과 GBDT Shelf-Aware의 차이가 2% 이내",
            t + ul(["최고 RL은 프리셋마다 검증 기간 비용이 가장 낮은 "
                    "알고리즘(v0 GRPO, v1 · v2 RLOO-PPO)",
                    "튜닝 휴리스틱: 학습 구간에서 배수를 고른 CBS · Perishable CBS 중 비용이 낮은 정책. 기본 CBS는 판촉 미사용으로 v1 · v2 비용 동일"],
                   "list sm"))


def v2_chart():
    series = [("Hindsight Oracle", (326.76, 369.43, 371.22)), ("RLOO-PPO", (630.54, 714.34, 715.90)),
              ("GRPO", (641.34, 719.30, 721.45)), ("GBDT Shelf-Aware", (672.55, 733.38, 744.23)),
              ("튜닝 휴리스틱", (723.13, 805.84, 815.57)), ("기본 CBS", (861.69, 1006.48, 991.12))]
    colors = [INK, ACC, ACC2, INK, G1, G3]
    svg = grouped_bars(["검증 기간", "미래 기간", "새 매장"], series, colors, 972, 600, 1100, 200,
                       outline=(0,))
    leg = legend([("Hindsight Oracle", INK, "outline"), ("RLOO-PPO", ACC, "box"), ("GRPO", ACC2, "box"),
                  ("GBDT Shelf-Aware", INK, "box"), ("튜닝 휴리스틱", G1, "box"), ("기본 CBS", G3, "box")])
    return (6, "v2 평가 구간별 비용: 미래 기간과 새 매장에서도 RLOO-PPO 최저",
            "검증 기간에서 고른 설정으로 1~70일 재학습해 미래 기간과 새 매장에 적용. 막대 위 숫자는 평균 비용",
            f"""<div class="cols c64"><div>{svg}{leg}</div>
<div>{kicker("RLOO-PPO vs GBDT Shelf-Aware")}{ul([
        "검증 기간: 630.54 vs 672.55, 차이 −42.0", "미래 기간: 714.34 vs 733.38, 차이 −19.0",
        "새 매장: 715.90 vs 744.23, 차이 −28.3"])}
{kicker("Hindsight Oracle과의 차이")}{ul([
        "미래 수요를 아는 사후 하한(점선 막대)", "RLOO-PPO − Hindsight Oracle: 검증 기간 303.8, 미래 기간 344.9"])}</div></div>""")


def algo_compare():
    items = [("RLOO-PPO", 630.5, ACC), ("GRPO", 641.3, ACC2), ("PPO-MC", 658.3, G2), ("PPO-GAE", 659.5, G2),
             ("GBDT Shelf-Aware", 672.6, INK), ("Double DQN", 700.1, G2), ("A2C", 1380.1, G2)]
    svg = hbars(items, 800, 660, 1400, 200)
    return (6, "알고리즘 비교: 그룹 기반 advantage가 가장 낮은 비용",
            "v2 검증 기간 평균 비용(학습 seed 5개). RLOO-PPO와 GRPO는 v0 · v1 · v2 모든 프리셋에서 RL 1 · 2위",
            f"""<div class="cols c55"><div>{svg}</div>
<div>{kicker("해석")}{ul([
        ("그룹 기반", "같은 시나리오를 8번 반복한 episode끼리 비교해 critic 없이 advantage를 계산"),
        ("v1 순서", "RLOO-PPO, GRPO, PPO-MC, PPO-GAE (665.51~695.13)"),
        ("v0 순서", "GRPO, RLOO-PPO, PPO-MC, PPO-GAE (371.84~386.53)"),
        ("A2C", "entropy가 2.19에서 0.04로 감소. A2C vs RLOO-PPO: seed 표준편차 136.45 vs 5.03, 평가 시 판촉 실행 비율 57.7% vs 14.7%"),
        ("Double DQN", "700.07 vs GBDT Shelf-Aware 672.55. 알고리즘별 hyperparameter 튜닝 없음")], "list roomy")}</div></div>""")


def learning_curves():
    results = json.loads(zipfile.ZipFile(CAMPAIGN).read(CURVES_MEMBER))["results"]
    algos = [("rl_rloo_ppo", "RLOO-PPO", ACC), ("rl_grpo", "GRPO", ACC2), ("rl_ppo_gae", "PPO-GAE", G1),
             ("rl_ppo_mc", "PPO-MC", G2)]
    panels = [("v0", "v0 결정론적 수요", 340, 460, 20), ("v1", "v1 유통기한 · 고정 발주비 · 수요 노이즈", 640, 800, 40),
              ("v2", "v2 + promo_flag", 600, 800, 50)]
    svgs = []
    for i, (preset, title, lo, hi, step) in enumerate(panels):
        stage = results[preset]["validation"]
        curves = []
        for key, label, color in algos:
            pts = sorted(stage["learning_curves"][key], key=lambda p: p["collections"])
            curves.append((label, color, [(p["collections"], p["mean_cost"], p["std_cost"]) for p in pts]))
        gbdt = stage["final_comparison"]["ml_gbdt_shelf_aware"]["mean_cost"]
        svgs.append(line_panel(title, curves, [("GBDT Shelf-Aware", INK, gbdt, "9 6")], 545, 500, lo, hi, step))
    leg = legend([(label, color, "line") for _, label, color in algos] + [("GBDT Shelf-Aware", INK, "dash")])
    return (6, "학습 곡선: policy gradient 4종 모두 750 collections에서 검증 비용 최저",
            "검증 기간 평균 비용, 학습 seed 5개 평균 ± 표준편차(음영). 가로축은 collection 수(collection당 episode 64개), 세로축 범위는 패널마다 다름",
            f"""<div class="panels">{"".join(svgs)}</div>{leg}
{ul(["v2 학습 중 approximate KL divergence는 최대 0.031~0.038에서 학습 종료 시점 0.0011~0.0023으로, clip fraction은 최대 21~23%에서 1.2~2.2%로 감소",
     "v0에서는 네 알고리즘 모두 GBDT Shelf-Aware(점선)보다 높은 비용에서 학습 종료. v1 · v2에서는 RLOO-PPO와 GRPO가 점선 아래로 내려감"],
    "list sm")}""")


def hparam_compare():
    grid = [["learning rate \\ group size", "2", "4", "8", "16"],
            ["5e-4", 679.4, 670.9, 658.9, 671.1],
            ["1.5e-3", 642.4, 634.9, 637.1, 655.3],
            ["3e-3", 635.0, 627.4, 633.8, 648.8],
            ["6e-3", 639.5, 633.6, 631.9, 649.7]]
    cells = {(r, c): grid[r][c] for r in range(1, 5) for c in range(1, 5)}
    lo, hi = min(cells.values()), max(cells.values())
    fills = {}
    for cell, v in cells.items():
        t = (v - lo) / (hi - lo)  # 0 = lowest cost = strongest tint
        fills[cell] = f"rgba(226, 83, 28, {0.30 * (1 - t) + 0.03:.3f})"
    marks = rank(cells)
    rows = [grid[0]] + [[grid[r][0]] + [f"{grid[r][c]:.1f}" + (' <span class="tag">채택</span>' if (r, c) == (2, 3) else "")
                                        for c in range(1, 5)] for r in range(1, 5)]
    t = table(rows, align=["l", "c", "c", "c", "c"], marks=marks, fills=fills, cls="data heat",
              widths=["32%", "17%", "17%", "17%", "17%"])
    return (6, "Hyperparameter 비교: learning rate가 가장 큰 영향",
            "v2 RLOO-PPO, 750 collections 시점 검증 기간 비용(학습 seed 3개 평균). 같은 시나리오의 GBDT Shelf-Aware는 672.55",
            f"""<div class="cols c55"><div>{t}{ul([
        "굵은 글씨는 최저 비용, 밑줄은 두 번째. 진한 칸일수록 비용이 낮음",
        "최저 조합(3e-3, group size 4)은 탐색 범위의 경계가 아닌 내부에 위치",
        "learning rate와 group size 외의 값(clip, entropy, 학습량)은 고정"], "list sm")}</div>
<div>{kicker("해석")}{ul([
        ("learning rate 5e-4", "750 collections 시점 미수렴. group size 8, 2250 collections 스케줄 추가 실행에서 750 vs 2250 collections: 648.6 vs 617.9"),
        ("group size 16", "업데이트당 서로 다른 시나리오가 64 / 16 = 4개뿐이라 업데이트 방향의 분산이 큼"),
        ("group size 2", "표준편차로 나눈 advantage가 ±2가 되어 비용 차이의 크기 정보가 사라짐"),
        ("최저 조합 vs 채택 설정", "(3e-3, group size 4) vs (1.5e-3, group size 8): 627.4 vs 637.1, 차이 −9.6 [−25.6, +6.3]. "
                                "95% 구간이 0을 포함해 채택 설정 유지")], "list roomy")}</div></div>""")


CI_ROWS = [
    ("v2 검증 기간", {"RLOO-PPO": (-37.9, -47.4, -28.4), "GRPO": (-27.6, -36.8, -18.4)}),
    ("v2 미래 기간", {"RLOO-PPO": (-18.4, -36.4, -0.4), "GRPO": (-9.8, -18.9, -0.6)}),
    ("v2 새 매장", {"RLOO-PPO": (-32.4, -50.7, -14.1), "GRPO": (-19.3, -28.3, -10.4)}),
    ("v1 검증 기간", {"RLOO-PPO": (-26.4, -39.0, -13.8), "GRPO": (-18.2, -27.6, -8.8)}),
    ("v1 미래 기간", {"RLOO-PPO": (-16.4, -25.3, -7.5), "GRPO": (-13.9, -23.6, -4.1)}),
    ("v1 새 매장", {"RLOO-PPO": (-23.0, -32.0, -13.9), "GRPO": (-21.8, -30.8, -12.9)}),
    ("v0 검증 기간", {"RLOO-PPO": (9.2, 3.7, 14.7), "GRPO": (4.8, -0.9, 10.6)}),
    ("v0 미래 기간", {"RLOO-PPO": (2.2, -3.3, 7.7), "GRPO": (-6.7, -10.1, -3.2)}),
    ("v0 새 매장", {"RLOO-PPO": (5.4, -5.6, 16.3), "GRPO": (-1.9, -12.9, 9.0)}),
]


def seed_ci():
    fmt = lambda d, lo, hi: f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]".replace("-", "−")
    rows = [["프리셋 · 구간", "RLOO-PPO", "GRPO"]] + [[n, fmt(*a["RLOO-PPO"]), fmt(*a["GRPO"])] for n, a in CI_ROWS]
    t = table(rows, cls="data tight", widths=["30%", "35%", "35%"])
    leg = legend([("RLOO-PPO", ACC, "box"), ("GRPO", ACC2, "box")])
    return (6, "Seed 신뢰구간: v1 · v2에서 RL 비용이 GBDT Shelf-Aware보다 낮음",
            "독립 재현, 학습 seed 5개. RL − GBDT Shelf-Aware 비용의 Welch 95% 구간(GBDT Shelf-Aware도 seed별 재학습), 음수는 RL 비용이 낮음",
            f"""<div class="cols c55"><div>{leg}{forest(CI_ROWS, 800, 640)}</div>
<div>{t}{ul(["v1 · v2의 RLOO-PPO · GRPO 12개 비교 모두 95% 구간 상한 0 미만",
              "상한이 0에 가장 가까운 v2 미래 기간: RLOO-PPO −0.4, GRPO −0.6",
              "v0 검증 기간: RLOO-PPO − GBDT Shelf-Aware = +9.2 [+3.7, +14.7]로 GBDT Shelf-Aware 비용이 낮음"], "list sm")}</div></div>""")


def robustness():
    rows = [["v2 알고리즘", "750", "1500", "1500 − 750"],
            ["RLOO-PPO", 634.7, 622.4, "−12.3 [−20.4, −4.1]"],
            ["GRPO", 645.0, 632.1, "−12.8 [−19.6, −6.1]"],
            ["PPO-GAE", 659.0, 642.8, "−16.2 [−27.3, −5.2]"],
            ["PPO-MC", 658.7, 650.8, "−7.8 [−27.2, +11.6]"],
            ["Double DQN", 696.3, 688.5, "−7.8 [−26.5, +10.9]"]]
    marks = {}
    for c in (1, 2):  # rank within each training-length column
        marks.update({(r, c): m for r, m in rank({r: rows[r][c] for r in range(1, 6)}).items()})
    left = table([rows[0]] + [[r[0], f"{r[1]:.1f}", f"{r[2]:.1f}", r[3]] for r in rows[1:]], marks=marks,
                 cls="data tight", widths=["27%", "18%", "18%", "37%"])
    right = table([["구간", "seed 42~46", "seed 42~56"],
                   ["검증 기간", "−37.9 [−47.4, −28.4]", "−37.6 [−42.8, −32.3]"],
                   ["미래 기간", "−18.4 [−36.4, −0.4]", "−25.9 [−34.0, −17.8]"],
                   ["새 매장", "−32.4 [−50.7, −14.1]", "−33.5 [−41.1, −26.0]"]], cls="data tight", widths=["24%", "38%", "38%"])
    return (6, "민감도 분석: 학습량 2배 · 학습 seed 15개에서도 결론 유지",
            "주요 결과 설정(750 collections, 학습 seed 5개)과 비교: 학습량 1500 collections(cosine 스케줄 연장), 학습 seed 15개",
            f"""<div class="cols c2">
<div>{kicker("학습량 750 → 1500 collections (v2 검증 기간)")}{left}{ul([
        "policy gradient 4종 × 3개 프리셋 12개 조합 모두 1500 vs 750 collections 비용 감소(평균 2.1%)",
        "상위 2개(GRPO, RLOO-PPO) · 하위 2개(Double DQN, A2C)와 프리셋별 최고 알고리즘은 동일. v1 · v2에서 PPO-GAE와 PPO-MC만 순위 교체",
        "750 collections 값은 독립 재현 기준(주요 결과 RLOO-PPO 630.54와 다름). 굵은 글씨 · 밑줄은 열별 1 · 2위"], "list sm")}</div>
<div>{kicker("학습 seed 5개 → 15개 (v2, RLOO-PPO − GBDT Shelf-Aware)")}{right}{ul([
        "값은 RLOO-PPO − GBDT Shelf-Aware와 Welch 95% 구간",
        "학습 seed 추가는 5개 결과 확인 후 결정: v2 미래 기간 95% 구간 상한(−0.4)이 0에 근접",
        "부호와 크기는 거의 같고 구간이 좁아짐",
        "미래 기간 차이 확대의 주원인: GBDT Shelf-Aware 비용 증가(seed 42~46 vs 47~56: 733.4 vs 742.8)"], "list sm")}</div>
</div>""")


def ablation():
    steps = ["v0", "+ 수요 노이즈", "+ 고정 발주비 · 용량", "+ 유통기한 · LIFO", "+ promo_flag"]
    rl = (371.84, 382.23, 535.32, 665.51, 630.54)
    gbdt = (366.36, 384.83, 560.60, 694.37, 672.55)
    algos = ("GRPO", "RLOO-PPO", "GRPO", "RLOO-PPO", "RLOO-PPO")
    names = ["v0 (결정론적 수요)", "+ 수요 노이즈", "+ 고정 발주비 · 용량", "+ 유통기한 · LIFO (v1)", "+ promo_flag (v2)"]
    rows = [["단계 (더한 요소)", "최고 RL (알고리즘)", "GBDT Shelf-Aware", "GBDT Shelf-Aware 대비 절감"]]
    for n, a, b, algo in zip(names, rl, gbdt, algos):
        rows.append([n, f'{a:.2f} <span class="tag">{algo}</span>', f"{b:.2f}", f"{(b - a) / b * 100:.1f}%".replace("-", "−")])
    t = table(rows, cls="data tight", widths=["30%", "27%", "21%", "22%"])
    leg = legend([("최고 RL", ACC, "line"), ("GBDT Shelf-Aware", INK, "line")])
    return (6, "Factor ablation: 고정 발주비 · 용량 추가 단계부터 RL 우위",
            "v0에서 시작해 환경 요소를 하나씩 더하며 검증 기간 비용을 비교",
            f"""<div class="cols c64"><div>{ablation_lines(steps, rl, gbdt, 972, 296)}{leg}{t}</div>
<div>{kicker("RLOO-PPO − GBDT Shelf-Aware, 독립 재현의 Welch 95% 구간")}{ul([
        ("수요 노이즈 추가", "+0.3 [−7.9, +8.4], 95% 구간이 0 포함"),
        ("고정 발주비 · 용량 추가", "−24.2 [−32.7, −15.7], 95% 구간 상한 0 미만")], "list roomy")}
{kicker("해석")}{ul(["발주를 묶을지, 재고를 용량보다 얼마나 낮게 둘지처럼 며칠 뒤 비용에 영향을 주는 결정이 생길 때 RL의 이점이 커짐"], "list roomy")}</div></div>""")


def behavior():
    cats = ["품절", "보관", "폐기", "고정 발주비", "용량 초과", "판촉"]
    series = [("RLOO-PPO", (393.0, 68.6, 46.2, 95.9, 6.9, 24.0)), ("GBDT Shelf-Aware", (394.8, 64.8, 58.9, 106.3, 24.4, 23.4))]
    svg = grouped_bars(cats, series, [ACC, INK], 800, 620, 450, 50)
    leg = legend([("RLOO-PPO", ACC, "box"), ("GBDT Shelf-Aware", INK, "box")])
    t = table([["비용 항목", "RLOO-PPO − GBDT Shelf-Aware"],
               ["총비용", "−37.9 [−47.4, −28.4]"], ["고정 발주비", "−10.4 [−18.7, −2.0]"],
               ["용량 초과", "−17.5 [−23.8, −11.2]"], ["폐기", "−12.7 [−23.0, −2.3]"]], cls="data tight", widths=["40%", "60%"])
    return (6, "발주 방식 분석: 묶음 발주로 고정 발주비와 용량 초과 감소",
            "독립 재현, v2 검증 기간 에피소드당 비용 항목, 학습 seed 5개. 표는 Welch 95% 구간",
            f"""<div class="cols c55"><div>{svg}{leg}</div>
<div>{t}{ul([
        ("묶음 발주", "고정 발주비 12 vs 단위당 하루 보관비 1. 에피소드당 발주 횟수 RLOO-PPO vs GBDT Shelf-Aware: 8.0 vs 8.9회"),
        ("용량 관리", "1단위 비용 용량 초과 vs 품절: 12 vs 9. 용량 근처에서 재고를 낮게 유지"),
        ("미래 기간", "같은 방향. RLOO-PPO vs GBDT Shelf-Aware 고정 발주비 94.2 vs 114.0, 용량 초과 8.7 vs 27.1"),
        ("약점", "일평균 수요 30 초과 시나리오(검증 기간의 7.2%)에서 1회 발주량 RLOO-PPO vs GBDT Shelf-Aware 32.0 vs 35.3으로 "
               "품절 증가, 총비용 차이 +85.1 [+37.7, +132.5]")], "list sm")}</div></div>""")


def discussion():
    return (7, "토의: 며칠 뒤 비용에 영향을 주는 결정이 있을 때 RL 우위",
            "실험 결과에 대한 해석과 결과를 읽을 때의 한계",
            f"""<div class="cols c2">
<div>{kicker("결과 해석")}{ul([
        "고정 발주비, 용량, 유통기한, 판촉처럼 오늘의 결정이 며칠 뒤 비용에 영향을 주는 요소가 있을 때 RL의 이점이 커짐(factor ablation)",
        "v1 · v2에서 RLOO-PPO는 세 평가 구간 모두 GBDT Shelf-Aware와 튜닝 휴리스틱보다 비용이 낮고, GBDT Shelf-Aware와의 seed 비교 6개 모두 95% 구간 상한이 0 미만",
        "v0(결정론적 수요) 검증 기간에서는 GBDT Shelf-Aware 비용이 낮음: GRPO 371.84 vs GBDT Shelf-Aware 366.36",
        "RL의 비용 감소는 묶음 발주와 용량 근처 재고 관리에서 나오며, 대량 수요 시나리오에서는 발주량 부족으로 품절이 증가"], "list roomy")}</div>
<div>{kicker("한계")}{ul([
        "시뮬레이터는 복원 수요를 재생하므로 실제 매장 운영에서의 검증은 별도로 필요",
        "평가 시나리오 512개를 모든 seed가 공유. 신뢰구간은 학습 seed의 변동만 반영",
        "Double DQN과 A2C는 공통 설정을 그대로 사용해 알고리즘별 튜닝 없이 비교"], "list roomy")}</div>
</div>""")


def conclusion():
    return (7, "결론과 개선 방향: v2에서 그룹 기반 advantage가 비용과 seed 변동 모두 최저",
            "보완 및 개선 사항과 프로젝트를 진행하며 느낀 점",
            f"""<div class="cols c2">
<div>{kicker("개선 방향")}{ul([
        ("학습량 확대", "1500 collections에서 policy gradient 4종의 검증 비용 평균 2.1% 감소"),
        ("알고리즘별 튜닝", "hyperparameter 비교는 v2 RLOO-PPO에만 수행. 다른 알고리즘에도 같은 탐색 적용"),
        ("대량 수요 시나리오", "일평균 수요 30 초과 시나리오(미래 기간의 8.0%)의 비용이 GBDT Shelf-Aware와 같아지면 "
                          "미래 기간 비용 차이(RLOO-PPO − GBDT Shelf-Aware)가 −18.4에서 −38.1로 확대")], "list roomy")}</div>
<div>{kicker("느낀 점")}{ul([
        "환경 요소를 하나씩 더하는 factor ablation으로 RL의 이점이 생기는 조건을 확인할 수 있었음",
        "평균 비용만으로는 차이의 신뢰도를 판단하기 어려워 학습 seed 신뢰구간과 독립 재현으로 확인",
        "v2 RL 6종 중 그룹 기반 advantage(RLOO-PPO, GRPO)가 비용과 seed 표준편차 모두 최저"], "list roomy")}</div>
</div>""")


def contribution():
    t = table([["팀원", "기여 내용"],
               ["노승혁 (학번)", "재고 시뮬레이터 v0~v2, 데이터 전처리, RL 알고리즘 구현(알고리즘 등록 구조, hurdle 정책), GBDT 3종과 "
                             "Hindsight Oracle, 전체 실험 일괄 실행 스크립트, 원 실험과 그래프"],
               ["(학번 이름)", "독립 재현과 seed 신뢰구간, hyperparameter 비교, 튜닝 휴리스틱 기준선, 학습량 · seed 수 민감도, 발주 방식 분석, "
                            "학습된 모델 공개, GitHub Actions 기반 continuous integration(CI)과 문서 정리"],
               ["(학번 이름)", "(기여 내용 작성 필요)"]], align=["l", "l"], cls="data roomy", widths=["18%", "82%"])
    return (8, "팀원 기여: 환경 · 알고리즘 구현, 독립 재현 · 통계 분석", "과제 명세에 따라 팀원별 기여 사항을 기재", t)


def resources():
    items = [("GitHub 저장소", f'<a href="{REPO_URL}">{REPO_URL}</a>'),
             ("학습된 모델 90개", "Release final-models-20261206 (6개 알고리즘 × 3개 프리셋 × 학습 seed 5개, 1~70일 학습)"),
             ("실행 방법", "README 빠른 시작: 환경 설치 · 테스트 58개 · 데이터 준비 · 평가 · 학습 · 전체 실험"),
             ("상세 문서", "docs/data.md · environment.md · training.md · experiments.md · results/"),
             ("보고서", "docs/report/ 의 PPTX · PDF · HTML 판, 같은 수치")]
    rows = "".join(f'<div class="res"><p class="bh">{h}</p><p>{b}</p></div>' for h, b in items)
    return (8, "공개 자료: 저장소, 학습된 모델 90개, 재실행 절차", "README의 명령으로 데이터 준비부터 전체 실험까지 재실행 가능",
            f'<div class="bands">{rows}</div>')


BUILDERS = [cover, None, topic, pipeline, dataset, preprocessing, mdp, reward, baselines, algorithms, hparams, split,
            setup, main_result, v2_chart, algo_compare, learning_curves, hparam_compare, seed_ci, robustness, ablation,
            behavior, discussion, conclusion, contribution, resources]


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
.slide { font-family: var(--sans); color: var(--ink); font-variant-numeric: tabular-nums; word-break: keep-all; }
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
.panel .formula { font-size: 36px; letter-spacing: -0.01em; margin: 2px 0 6px; }
.panel.wide .formula { font-size: 33px; }

/* === TABLES: rank marks are the only bold / underline === */
table.data { width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 25px; margin-bottom: 20px; }
.data th { font-weight: 500; font-size: 21px; color: var(--muted); padding: 10px 12px; line-height: 1.3; vertical-align: bottom;
  border-top: 2px solid var(--ink); border-bottom: 1px solid var(--ink); }
.data td { padding: 13px 12px; border-bottom: 1px solid var(--rule); line-height: 1.35; vertical-align: top; }
.data tbody tr:last-child td { border-bottom: 2px solid var(--ink); }
.data .l { text-align: left; } .data .r { text-align: right; } .data .c { text-align: center; }
.data.tight td { padding: 9px 12px; } .data.roomy td { padding: 36px 12px; font-size: 28px; line-height: 1.5; }
.data.main td { padding: 10px 12px; font-size: 26px; }
.data.heat td { padding: 30px 12px; font-size: 30px; }
.tag { font-size: 18px; color: var(--muted); margin-left: 4px; }
.r1 { font-weight: 800; }
.r2 { text-decoration: underline; text-decoration-thickness: 2px; text-underline-offset: 5px; }
a { color: inherit; text-decoration: none; }

/* === CHARTS (inline SVG): value labels follow the same rank marks === */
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
.kpi .big { font-weight: 500; font-size: 104px; letter-spacing: -0.03em; line-height: 1.05; }
.kpi p { font-size: 25px; color: var(--muted); }
.timeline { position: relative; padding: 36px 0 8px; }
.tl-ticks { position: relative; margin-left: 280px; height: 28px; }
.tl-ticks span { position: absolute; transform: translateX(-50%); font: 500 21px var(--mono); color: var(--muted); }
.tl-ticks span:last-child { transform: translateX(-100%); }
.tl-row { display: flex; align-items: center; height: 84px; margin-bottom: 14px; }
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
    elif chap == 8:
        label = APPENDIX
    else:
        label = f"{chap:02d} · {CHAPTERS[chap - 1]}"
    rail = "".join(f'<i class="{"on" if k == chap else ""}"></i>' for k in range(1, 8))
    return (f'<div class="bg"></div><header class="top"><span class="chap">{label}</span><span class="rail">{rail}</span></header>'
            f'<div class="pg">{page:02d} / {total}</div>')


def main():
    total = len(BUILDERS)
    built = [None if b is None else b() for b in BUILDERS]
    chapters = [0 if s is None else s[0] for s in built]
    ranges = {}
    for k in range(1, 9):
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
        sections.append(f'<section class="slide" id="s{i + 1}" aria-label="{escape(title or "표지")}">{inner}</section>')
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
