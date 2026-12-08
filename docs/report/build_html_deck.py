"""Build the HTML slide report: docs/report/freshretail_inventory_rl.html.

One self-contained file on a fixed 1920x1080 stage (scaled to the window), Swiss grid theme, Pretendard.
Emphasis rule: bold (.r1) marks only the lowest cost and underline (.r2) only the second lowest, and only when
ranking values down one column or list (never per row or per chart category); the hyperparameter heatmap, one
metric on a 2-D grid, is ranked as a whole. Hindsight Oracle is excluded from
ranks; with two items only the lower one is bold. Nothing else is bold except slide titles.
Numbers match build_deck.py and docs/results/main-20261208; learning curves and seed intervals are read from
that folder's JSON files.
Run from the repository root:
    python docs/report/build_html_deck.py
"""

import json
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "report" / "freshretail_inventory_rl.html"
RESULTS = ROOT / "docs" / "results" / "main-20261208"
REPO_URL = "https://github.com/freshretail-inventory-rl/freshretail-inventory-rl"
RELEASE_TAG = "final-models-20261208"

CHAPTERS = ["주제 및 목표", "환경 및 데이터셋", "State · Action · Reward", "알고리즘 · hyperparameter",
            "실험 셋업", "실험 결과", "토의 및 결론"]
APPENDIX = "팀원 기여 · 공개 자료"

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
                   f'<text class="{klass}" x="{x0 + bw + 12:.1f}" y="{y + bh / 2 + 7:.1f}">{value:.2f}</text>')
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
        if i and i % len(STAGES) == 0:  # rule between presets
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


def ablation_diff(steps, diffs, w, h, branches=(), vmin=-60, vmax=20, step=20):
    """Best RL − GBDT Shelf-Aware per rung with Welch 95% bars. diffs: (diff, low, high).
    branches: rungs that add one factor to the rung before the first branch (hollow markers on a shaded band)."""
    x0, y0, pw, ph = 80, 20, w - 100, h - 110
    cw = pw / len(steps)
    sx = lambda i: x0 + cw * (i + 0.5)
    sy = lambda v: y0 + ph - (v - vmin) / (vmax - vmin) * ph
    out = [svg_open(w, h)]
    if branches:
        bx = x0 + cw * min(branches)
        out.append(f'<rect x="{bx:.1f}" y="{y0}" width="{cw * len(branches):.1f}" height="{ph}" fill="{RULE}" opacity="0.45"/>'
                   f'<text class="cat sm" x="{bx + cw * len(branches) / 2:.1f}" y="{y0 + ph - 14}" text-anchor="middle" '
                   f'fill="{MUTED}">‘{steps[min(branches) - 1].replace(chr(10), " ")}’에 하나만 추가</text>')
    out.append(y_axis(x0, x0 + pw, y0, ph, vmin, vmax, step))
    out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{sy(0):.1f}" y2="{sy(0):.1f}" stroke="{INK}" stroke-width="2" '
               f'stroke-dasharray="6 5"/>')
    for i, (s_, (d, lo, hi)) in enumerate(zip(steps, diffs)):
        x = sx(i)
        spans = "".join(f'<tspan x="{x:.1f}" dy="{0 if k == 0 else 25}">{t}</tspan>' for k, t in enumerate(s_.split("\n")))
        out.append(f'<text class="cat sm" y="{y0 + ph + 36}" text-anchor="middle">{spans}</text>')
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{sy(lo):.1f}" y2="{sy(hi):.1f}" stroke="{ACC}" stroke-width="3"/>'
                   + "".join(f'<line x1="{x - 8:.1f}" x2="{x + 8:.1f}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{ACC}" '
                             f'stroke-width="2.5"/>' for v in (lo, hi)))
        fill = SLIDE_BG if i in branches else ACC
        near_zero = abs(d) < 6  # keep the label off the dashed zero line
        lx, ly, anchor = (x, sy(hi) - 12, "middle") if near_zero else (x + 14, sy(d) + 7, "start")
        halo = "" if i in branches else f' stroke="{SLIDE_BG}" stroke-width="6" paint-order="stroke"'
        out.append(f'<circle cx="{x:.1f}" cy="{sy(d):.1f}" r="7.5" fill="{fill}" stroke="{ACC}" stroke-width="3"/>'
                   f'<text class="val" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}"{halo}>{num(d, "{:+.1f}")}</text>')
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
{ul(["발주는 1~12일째에만 가능. 13~14일째는 입고 · 판매 · 비용 계산만 진행하고, v2는 13~14일째에도 판촉 결정. "
     "정책 하나를 여러 매장 · 상품이 공유",
     "같은 시나리오 ID와 seed로 초기 상태와 수요 경로를 재현. 모든 정책은 같은 시나리오와 같은 수요 노이즈로 평가"])}""")


def dataset():
    stats = [("898", "매장 (18개 도시)"), ("865", "상품"), ("50,000", "매장 · 상품 series"), ("97일", "2024-03-28 ~ 07-02")]
    kpis = "".join(f'<div class="kpi"><p class="big">{n}</p><p>{l}</p></div>' for n, l in stats)
    split = table([["분할", "매장 수", "series 수", "사용 단계"],
                   ["train", "627", "34,654", "학습 · 검증 기간 · 미래 기간"],
                   ["val", "136", "7,824", "추가 최종 확인(val 매장, 78~91일)"],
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
             ("판촉 lift 추정 (v2)", "카테고리별 행사일 / 비행사일 판매량 비율, [1.10, 2.00]으로 제한. 판촉일 수요 승수는 "
                            "이 비율에 표준편차 0.25 Gaussian 노이즈를 더한 뒤 [1.0, 2.5]로 제한해 판촉이 수요를 줄이지 않음")]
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
        "1~49일 적합 재생 데이터에서 복원 수요가 관측 판매량보다 큰 행 42.1%",
        "v2에서 원본 달력이 이미 행사일인 날에 판촉하면 판촉 추가 수요의 35%만 반영(historical_promo_attenuation 0.35)"],
       "list sm")}</div>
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
<div>{state}{ul(["정책 입력: state 키에 파생 특징 추가(v0 14개, v1 · v2 22개). 발주량 분포 중심은 base-stock 기준량(anchor)에서 출발"],
                "list sm")}</div>
<div>{kicker("action")}
<div class="panel"><p class="plab">v0 · v1</p><p class="formula">Discrete(41)</p><p>발주량 0~40</p></div>
<div class="panel"><p class="plab">v2</p><p class="formula">Discrete(82)</p><p>promo_flag × 41 + 발주량</p></div>
{ul(["hurdle 정책: 발주 여부를 먼저 정하고 발주량 분포를 따로 출력",
     "마지막 2일은 발주 0으로 고정(v1 · v2는 action_mask로 전달), v2는 이 2일에도 판촉 선택 가능",
     "에피소드당 결정 시점: v0 · v1 12개, v2 14개"], "list sm")}</div>
</div>""")


def reward():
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
    return (3, "Reward 설계: 일별 비용의 음수",
            "환경 reward = −c_t, RL 학습에서는 1/100로 scale. 할인율 γ = 1이므로 에피소드 return은 14일 총비용의 음수에 비례",
            f"""<div class="panel wide"><p class="formula c">c_t = h·E_t + p·L_t + s·W_t + K·1[q_t &gt; 0] + o·O_t + 1[m_t = 1]·(F + u·(S_old + φ·S_fresh))</p>
<p class="c muted">E: 기말 재고 · L: 판촉 추가 수요를 제외한 미충족 수요 · W: 폐기량 · q: 발주량 · O: 용량 초과량 · m: promo_flag · S_old · S_fresh: 판촉일 판매량 중 전날 이전 입고분 · 당일 입고분</p></div>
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
               ["GBDT Shelf-Aware", "3일 수요 quantile + 1일 median 예측, τ · 최소 발주량(1~12) · 판촉 기준 재고를 학습 구간 시나리오 256개로 튜닝",
                "주 비교 대상"]], align=["l", "l", "l"], widths=["25%", "58%", "17%"])
    return (4, "비교 정책: 사후 최적 하한, 휴리스틱, predict-then-optimize",
            "모든 비교 정책의 설정은 학습 구간 자료로만 선택하고, 검증 · 평가 시나리오는 튜닝에 사용하지 않음",
            t + ul(["GBDT Shelf-Aware는 HistGradientBoostingRegressor 두 개로 수요를 예측한 뒤 규칙으로 발주 · 판촉을 정하는 "
                    "predict-then-optimize 방식",
                    "Hindsight Oracle 값은 MILP 발주 계획을 시뮬레이터에서 재생한 비용. 평가 구간별 평균(재생 비용 − MILP 목적함수) 0.24 이하"]))


def algorithms():
    t = table([["알고리즘", "advantage · 타깃", "critic", "업데이트", "업데이트 1회당"],
               ["GRPO", "episode 총 reward − 같은 그룹 나머지 평균, 그룹 표준편차로 나눔", "없음", "PPO clip", "4 epoch"],
               ["RLOO-PPO", "발주 시점별 reward-to-go − 같은 그룹 나머지 episode의 같은 시점 평균, 그룹 표준편차로 나눔", "없음", "PPO clip", "4 epoch"],
               ["PPO-GAE", "GAE (λ = 0.95)", "있음", "PPO clip", "4 epoch"],
               ["PPO-MC", "Monte Carlo reward-to-go − critic 가치", "있음", "PPO clip", "4 epoch"],
               ["A2C", "GAE (λ = 0.95)", "있음", "clip 없는 policy gradient", "2 epoch"],
               ["Double DQN", "online 네트워크가 고른 action을 target 네트워크로 평가한 TD 타깃", "Q-network", "Huber TD loss",
                "gradient step 8회"]], align=["l", "l", "c", "l", "l"], cls="data tight", widths=["13%", "48%", "10%", "16%", "13%"])
    return (4, "RL 알고리즘 6종: advantage 추정 방식 비교",
            "policy gradient 5종은 정책 구조 · collection 수가 같고 advantage · critic · 업데이트 규칙 · learning rate가 다름. "
            "GRPO · RLOO-PPO는 CRN 그룹 샘플링",
            f"""{t}<div class="cols c2">
<div>{kicker("그룹 기반 advantage (GRPO · RLOO-PPO)")}{ul([
        "같은 시나리오 ID와 수요 노이즈 seed를 group size(4)만큼 반복해 모은 episode를 한 그룹으로 보고(CRN), "
        "그룹 안의 비교로 critic을 대신함",
        "GRPO는 한 episode의 모든 결정 시점(v0 · v1 12개, v2 14개)이 같은 advantage, RLOO-PPO는 시점마다 다른 advantage"],
       "list sm")}</div>
<div>{kicker("정책 구조")}{ul([
        "policy gradient: 발주 여부 gate + 수요 스케일에 맞춘 이산 Gaussian 발주량 분포, hidden size 128",
        "Double DQN: 발주량에 대해 오목한 이차 함수 형태의 Q-head"], "list sm")}</div>
</div>""")


def hparams():
    common = table([["항목", "값"],
                    ["학습량", "750 collections × 64 episodes"],
                    ["hidden size · minibatch", "128 · 256"],
                    ["learning rate", "알고리즘별, Adam, cosine decay로 초기값의 8%까지"],
                    ["entropy weight", "0.004 → 0.0006 선형 감소"],
                    ["group size (GRPO · RLOO-PPO)", "4"],
                    ["PPO clip · epoch", "0.2 · 4"],
                    ["GAE λ · value weight", "0.95 · 0.5"],
                    ["할인율 · reward scale", "1 · 1/100"],
                    ["gradient clipping", "최대 norm 1.0"]], align=["l", "l"], cls="data tight xs", widths=["39%", "61%"])
    per_algo = [("RLOO-PPO", "3e-3", "group size 4", 625.87), ("GRPO", "3e-3", "group size 4", 633.78),
                ("PPO-GAE", "6e-3", "–", 651.10), ("PPO-MC", "1.5e-3", "–", 656.99),
                ("Double DQN", "6e-3", "–", 687.21), ("A2C", "5e-4", "epoch 2", 691.04)]
    marks = {(r, 3): m for r, m in rank({r: v for r, (*_, v) in enumerate(per_algo, 1)}).items()}
    algo_t = table([["알고리즘", "learning rate", "기타", "v2 검증 비용 (seed 3개)"]]
                   + [[a, lr, o, f"{v:.2f}"] for a, lr, o, v in per_algo],
                   align=["l", "l", "l", "r"], cls="data tight", marks=marks, widths=["25%", "22%", "23%", "30%"])
    dqn = table([["Double DQN 전용", "값"],
                 ["replay buffer · gradient step", "transition 100,000개 · collection당 8회"],
                 ["ε-greedy", "0.5 → 0.02, 학습 처음 60% 동안 선형 감소"],
                 ["target network · learning rate", "soft update τ = 0.02 · cosine decay로 초기값의 10%까지"]],
                align=["l", "l"], cls="data tight xs", widths=["39%", "61%"])
    return (4, "Hyperparameter: 공통 설정과 알고리즘별 learning rate",
            "learning rate, group size(GRPO · RLOO-PPO), A2C epoch 수를 v2 검증 기간에서 알고리즘별로 선택해 v0 · v1에도 사용",
            f"""<div class="cols c2">
<div>{kicker("공통 설정")}{common}{dqn}{ul([
        "collection: episode 64개를 모은 뒤 정책을 한 번 업데이트하는 단위"], "list sm")}</div>
<div>{kicker("알고리즘별 선택")}{algo_t}{ul([
        "선택 기준: v2 검증 기간, 학습 seed 42~44, 750 collections 평균 비용 최저. learning rate {5e-4, 1.5e-3, 3e-3, 6e-3}, "
        "group size {2, 4, 8, 16}, A2C epoch {1, 2}",
        "격자 경계 값이 최저인 경우 바깥 값 하나 추가, 모두 선택값보다 비용 증가. 1.2e-2 vs 6e-3: PPO-GAE 677.10 vs 651.10, "
        "Double DQN 712.08 vs 687.21. 2.5e-4 vs 5e-4: A2C(2 epoch) 698.77 vs 691.04"], "list sm")}</div>
</div>""")


def split():
    scale = 1400 / 91

    def seg(start, end, label, kind):
        return (f'<div class="seg {kind}" style="left:{(start - 1) * scale:.1f}px;width:{(end - start + 1) * scale:.1f}px">'
                f'{label}</div>')

    rows = [("1차 학습 · 검증", [(1, 49, "학습 1~49일", "train"), (50, 56, "워밍업", "warm"), (57, 70, "검증 57~70일", "eval")]),
            ("재학습 · 미래 기간", [(1, 70, "재학습 1~70일", "train"), (71, 77, "워밍업", "warm"), (78, 91, "미래 78~91일", "eval")]),
            ("새 매장", [(71, 77, "워밍업", "warm"), (78, 91, "새 매장 78~91일", "eval")]),
            ("val 매장", [(71, 77, "워밍업", "warm"), (78, 91, "val 매장 78~91일", "eval")])]
    tl = "".join(f'<div class="tl-row"><span class="tl-lab">{n}</span><div class="tl-track">{"".join(seg(*s) for s in segs)}</div></div>'
                 for n, segs in rows)
    ticks = "".join(f'<span style="left:{(d - 1 if d == 1 else d) * scale:.1f}px">{d}일</span>' for d in (1, 49, 70, 91))
    t = table([["평가 구간", "매장", "학습 데이터", "용도"],
               ["검증 기간 (57~70일)", "train 627개", "1~49일", "알고리즘 · hyperparameter 선택"],
               ["미래 기간 (78~91일)", "train 627개 (학습 매장)", "1~70일 재학습", "최종 결과: 시간 일반화"],
               ["새 매장 (78~91일)", "eval 135개, 학습 미사용", "1~70일 재학습", "최종 결과: 매장 일반화"],
               ["val 매장 (78~91일)", "val 136개, 학습 미사용", "1~70일 재학습", "추가 확인: 매장 일반화"]],
              align=["l", "l", "l", "l"], cls="data tight", widths=["23%", "25%", "20%", "32%"])
    return (5, "학습 · 평가 구간: 설정은 검증 기간, 최종 결과는 미래 기간과 새 매장",
            "검증 기간에서 설정을 고정한 뒤 1~70일로 처음부터 재학습해 78~91일을 한 번 평가. 워밍업 7일은 평가 시작 전 재고 상태 생성",
            f'<div class="timeline"><div class="tl-ticks">{ticks}</div>{tl}</div>{t}'
            + ul(["미래 기간과 새 매장은 이전 실행에서도 평가한 구간. val 매장은 이번 실행에서 처음 평가"], "list sm"))


def setup():
    bands = [("평가 지표", ["시나리오 하나의 14일 총비용(6개 비용 항목의 합). 정책마다 평가 시나리오 512개의 평균, 낮을수록 좋음",
                         "절감률 = (비교 정책 비용 − 최고 RL 비용) / 비교 정책 비용. 비교 정책은 GBDT Shelf-Aware, 튜닝 휴리스틱"]),
             ("공정한 비교", ["평가 시나리오 512개를 seed 43으로 한 번 추출해 모든 정책이 공유. 같은 시나리오에는 같은 수요 난수"
                           "(common random numbers) 사용",
                           "학습 seed 5개(42~46)의 평균과 Welch 95% 신뢰구간, 비교마다 개별 구간(다중 비교 보정 없음)"]),
             ("실행 환경", ["AMD EPYC 74F3 2소켓(48코어, 96스레드), CPU 전용. 학습 · 평가 작업 370개, worker 64개, 총 2,070.5초",
                         "Python 3.12 · PyTorch 2.15 (CPU) · Gymnasium · scikit-learn, 단위 · 회귀 테스트 59개"])]
    rows = "".join(f'<div class="band"><p class="bh">{h}</p>{ul(items)}</div>' for h, items in bands)
    return (5, "실험 셋업: evaluation metric과 실험 환경", "512개 평가 시나리오 · 학습 seed 5개 · CPU 실행 환경",
            f'<div class="bands">{rows}</div>')


MAIN_ROWS = [
    ("v0 검증 기간", 174.55, "368.29 (3.37)", "GRPO", "366.77 (4.30)", 420.64, 616.44, "−0.4%", "12.4%"),
    ("v0 미래 기간", 226.08, "431.76 (3.15)", "GRPO", "437.98 (7.89)", 474.18, 750.01, "1.4%", "8.9%"),
    ("v0 새 매장", 218.97, "428.64 (5.31)", "GRPO", "428.85 (6.80)", 475.93, 731.49, "0.0%", "9.9%"),
    ("v1 검증 기간", 333.57, "663.44 (11.12)", "RLOO-PPO", "694.78 (6.62)", 753.89, 861.69, "4.5%", "12.0%"),
    ("v1 미래 기간", 374.56, "735.30 (5.93)", "RLOO-PPO", "757.53 (9.52)", 849.81, 1006.48, "2.9%", "13.5%"),
    ("v1 새 매장", 377.95, "740.57 (3.55)", "RLOO-PPO", "766.77 (9.17)", 851.60, 991.12, "3.4%", "13.0%"),
    ("v2 검증 기간", 326.45, "627.24 (6.45)", "RLOO-PPO", "669.88 (4.89)", 718.50, 861.69, "6.4%", "12.7%"),
    ("v2 미래 기간", 369.41, "699.04 (3.72)", "RLOO-PPO", "732.77 (6.12)", 802.98, 1006.48, "4.6%", "12.9%"),
    ("v2 새 매장", 371.05, "701.03 (4.40)", "RLOO-PPO", "744.74 (6.60)", 811.63, 991.12, "5.9%", "13.6%"),
]


def main_result():
    rows = [["프리셋 · 평가 구간", "Hindsight Oracle", "최고 RL", "GBDT Shelf-Aware", "튜닝 휴리스틱", "기본 CBS",
             "GBDT Shelf-Aware 대비 절감", "튜닝 휴리스틱 대비 절감"]]
    for name, orc, rl, algo, gb, tu, cbs, s1, s2 in MAIN_ROWS:
        rows.append([name, f"{orc:.2f}", f'{rl} <span class="tag">{algo}</span>', gb, f"{tu:.2f}",
                     f"{cbs:.2f}", s1, s2])
    t = table(rows, cls="data main", widths=["12%", "10%", "20%", "14%", "10%", "9%", "13%", "12%"])
    return (6, "주요 결과: v1 · v2 모든 평가 구간에서 Oracle 제외 최저 비용은 RLOO-PPO",
            "v0에서는 최고 RL(GRPO)과 GBDT Shelf-Aware의 차이 1.5% 이내. 값은 512개 시나리오 평균 비용, 괄호는 학습 seed 5개 표준편차",
            t + ul(["최고 RL은 프리셋마다 검증 기간 비용이 가장 낮은 "
                    "알고리즘(v0 GRPO, v1 · v2 RLOO-PPO)",
                    "튜닝 휴리스틱: 학습 구간에서 배수를 고른 CBS · Perishable CBS 중 비용이 낮은 정책. 기본 CBS는 판촉 미사용으로 v1 · v2 비용 동일"],
                   "list sm"))


def v2_chart():
    # 718.5039 is the raw mean: "{:.0f}" rounds 718.50 half-to-even to 718, while the PPTX label shows 719.
    series =[("Hindsight Oracle", (326.45, 369.41, 371.05)), ("RLOO-PPO", (627.24, 699.04, 701.03)),
              ("GRPO", (631.32, 709.04, 708.60)), ("GBDT Shelf-Aware", (669.88, 732.77, 744.74)),
              ("튜닝 휴리스틱", (718.5039, 802.98, 811.63)), ("기본 CBS", (861.69, 1006.48, 991.12))]
    colors = [INK, ACC, ACC2, INK, G1, G3]
    svg = grouped_bars(["검증 기간", "미래 기간", "새 매장"], series, colors, 972, 600, 1100, 200,
                       outline=(0,))
    leg = legend([("Hindsight Oracle", INK, "outline"), ("RLOO-PPO", ACC, "box"), ("GRPO", ACC2, "box"),
                  ("GBDT Shelf-Aware", INK, "box"), ("튜닝 휴리스틱", G1, "box"), ("기본 CBS", G3, "box")])
    return (6, "v2 평가 구간별 비용: 세 구간 모두 Oracle 제외 최저 비용은 RLOO-PPO",
            "검증 기간에서 고른 설정으로 1~70일 재학습해 미래 기간과 새 매장에 적용. 막대 위 숫자는 평균 비용",
            f"""<div class="cols c64"><div>{svg}{leg}</div>
<div>{kicker("RLOO-PPO vs GBDT Shelf-Aware")}{table([
        ["구간", "RLOO-PPO", "GBDT Shelf-Aware", "차이"],
        ["검증 기간", "627.24", "669.88", "−42.6 [−51.1, −34.2]"], ["미래 기간", "699.04", "732.77", "−33.7 [−41.4, −26.1]"],
        ["새 매장", "701.03", "744.74", "−43.7 [−52.1, −35.3]"], ["val 매장", "671.97", "712.12", "−40.1 [−47.1, −33.2]"]],
        cls="data tight xs", widths=["17%", "21%", "23%", "39%"])}
{kicker("Hindsight Oracle과의 차이")}{ul([
        "미래 수요를 아는 사후 하한(점선 막대)",
        "RLOO-PPO vs Hindsight Oracle: 검증 기간 627.24 vs 326.45, 차이 300.8. 미래 기간 699.04 vs 369.41, 차이 329.6",
        "검증 기간 품절 비용 RLOO-PPO vs Hindsight Oracle 384.77 vs 199.51, 차이 185.3(총비용 차이의 61.6%): "
        "Oracle은 14일 수요를 미리 앎"], "list sm")}</div></div>""")


def algo_compare():
    items = [("RLOO-PPO", 627.24, ACC), ("GRPO", 631.32, ACC2), ("PPO-GAE", 654.35, G2), ("PPO-MC", 654.46, G2),
             ("GBDT Shelf-Aware", 669.88, INK), ("A2C", 684.76, G2), ("Double DQN", 694.22, G2)]
    svg = hbars(items, 800, 660, 800, 200)
    return (6, "알고리즘 비교: 그룹 기반 advantage가 가장 낮은 비용",
            "v2 검증 기간 평균 비용(학습 seed 5개). RL 6종 중 RLOO-PPO와 GRPO가 모든 프리셋의 검증 기간에서 1 · 2위",
            f"""<div class="cols c55"><div>{svg}</div>
<div>{kicker("해석")}{ul([
        ("그룹 기반", "같은 시나리오를 4번 반복한 episode끼리 비교해 critic 없이 advantage를 계산"),
        ("v1 검증 기간", "RLOO-PPO, GRPO, PPO-GAE, PPO-MC 순서 (663.44~692.68)"),
        ("v0 검증 기간", "GRPO, RLOO-PPO, PPO-GAE, PPO-MC 순서 (368.29~382.98)"),
        ("A2C", "이전 공통 설정(learning rate 1.5e-3, 2 epoch)에서 학습 붕괴, 탐색 비용 1109.91 (SD 339.18). "
                "같은 learning rate 1 epoch 727.12. learning rate 5e-4에서 1 epoch 704.07, 2 epoch 691.04(선택), "
                "entropy 2.18 → 1.75"),
        ("Double DQN", "learning rate 튜닝 후에도 비용이 더 높음: Double DQN vs GBDT Shelf-Aware 694.22 vs 669.88"),
        ("CRN", "학습 CRN 제거 시 RLOO-PPO 640.06(기본 설정 627.24), PPO-GAE 654.35 · PPO-MC 654.46보다 여전히 낮음")], "list")}</div></div>""")


def learning_curves():
    results = json.loads((RESULTS / "validation_49_results.json").read_text())["results"]
    algos = [("rl_rloo_ppo", "RLOO-PPO", ACC), ("rl_grpo", "GRPO", ACC2), ("rl_ppo_gae", "PPO-GAE", G1),
             ("rl_ppo_mc", "PPO-MC", G2)]
    panels = [("v0", "v0 결정론적 수요", 340, 460, 20), ("v1", "v1 유통기한 · 고정 발주비 · 용량 · 수요 노이즈", 640, 800, 40),
              ("v2", "v2 + promo_flag", 600, 800, 50)]
    svgs = []
    for i, (preset, title, lo, hi, step) in enumerate(panels):
        stage = results[preset]["validation"]
        curves = []
        for key, label, color in algos:
            pts = sorted(stage["learning_curves"][key], key=lambda p: p["collections"])
            curves.append((label, color, [(p["collections"], p["mean_cost"], p["std_cost"]) for p in pts]))
        gbdt = stage["final_comparison"]["ml_gbdt_shelf_aware"]["mean_cost"]
        svgs.append(line_panel(title, curves, [("GBDT Shelf-Aware", INK, gbdt, "9 6")], 545, 440, lo, hi, step))
    leg = legend([(label, color, "line") for _, label, color in algos] + [("GBDT Shelf-Aware", INK, "dash")])
    return (6, "학습 곡선: 네 알고리즘 모두 750 collections에서 검증 비용 최저",
            "PPO 계열 4종(GRPO · RLOO-PPO · PPO-GAE · PPO-MC)의 검증 기간 평균 비용, 학습 seed 5개 평균 ± 표준편차(음영). "
            "가로축은 collection 수(collection당 episode 64개), 세로축 범위는 패널마다 다름",
            f"""<div class="panels">{"".join(svgs)}</div>{leg}
{ul(["v2 학습 중 approximate KL은 최대 0.0375~0.1563에서 종료 시점 0.0016~0.0030으로, "
     "clip fraction은 최대 24.9~41.0%에서 1.5~3.2%로 감소",
     "750 collections의 PPO 계열 4종 vs GBDT Shelf-Aware(점선): v0 368.29~382.98 vs 366.77(모두 높음), "
     "v1 663.44~692.68 vs 694.78, v2 627.24~654.46 vs 669.88(모두 낮음)"],
    "list sm")}""")


def hparam_compare():
    grid = [["learning rate \\ group size", "2", "4", "8", "16"],
            ["5e-4", 678.64, 663.47, 654.28, 670.45],
            ["1.5e-3", 640.89, 628.61, 633.70, 650.24],
            ["3e-3", 636.01, 625.87, 631.62, 662.80],
            ["6e-3", 633.28, 627.91, 630.95, 650.08]]
    cells = {(r, c): grid[r][c] for r in range(1, 5) for c in range(1, 5)}
    lo, hi = min(cells.values()), max(cells.values())
    fills = {}
    for cell, v in cells.items():
        t = (v - lo) / (hi - lo)  # 0 = lowest cost = strongest tint
        fills[cell] = f"rgba(226, 83, 28, {0.30 * (1 - t) + 0.03:.3f})"
    marks = rank(cells)
    rows = [grid[0]] + [[grid[r][0]] + [f"{grid[r][c]:.2f}" + ('<br><span class="tag">채택, 최저</span>' if (r, c) == (3, 2) else "")
                                        for c in range(1, 5)] for r in range(1, 5)]
    t = table(rows, align=["l", "c", "c", "c", "c"], marks=marks, fills=fills, cls="data heat",
              widths=["32%", "17%", "17%", "17%", "17%"])
    return (6, "Hyperparameter 비교: 낮은 learning rate와 큰 group size에서 비용 증가",
            "v2 RLOO-PPO, 750 collections 시점 검증 기간 비용(학습 seed 3개 평균). 같은 시나리오의 GBDT Shelf-Aware는 669.88",
            f"""<div class="cols c55"><div>{t}{ul([
        "굵은 글씨는 최저 비용, 밑줄은 두 번째. 진한 칸일수록 비용이 낮음",
        "learning rate와 group size 외의 값(clip, entropy, 학습량)은 고정"], "list sm")}</div>
<div>{kicker("해석")}{ul([
        ("learning rate 5e-4", "750 collections 시점 미수렴, 네 group size 모두 654.28~678.64. group size 4에서 5e-4 vs 3e-3 663.47 vs 625.87"),
        ("group size 16", "업데이트당 서로 다른 시나리오가 64 / 16 = 4개뿐이라 업데이트 방향의 분산이 큼. learning rate 3e-3에서 group size 16 vs 4 662.80 vs 625.87"),
        ("group size 2", "나머지 episode 평균을 빼고 그룹 표준편차로 나눈 advantage가 항상 ±2가 되어 비용 차이의 크기 정보가 사라짐"),
        ("채택 설정", "(3e-3, group size 4) 625.87은 격자 최저이며 탐색 범위의 경계가 아닌 내부에 위치"),
        ("다른 알고리즘", "같은 방식으로 learning rate(A2C는 epoch 수 포함) 선택(v2 검증 기간, 학습 seed 42~44)")], "list roomy")}</div></div>""")


SEED_CI = json.loads((RESULTS / "seed_ci_vs_gbdt_sa.json").read_text())
STAGES = [("validation", "검증 기간"), ("final", "미래 기간"), ("unseen", "새 매장"), ("unseen_val", "val 매장")]
RL_NAMES = [("rl_rloo_ppo", "RLOO-PPO"), ("rl_grpo", "GRPO"), ("rl_ppo_gae", "PPO-GAE"), ("rl_ppo_mc", "PPO-MC"),
            ("rl_dqn", "Double DQN"), ("rl_a2c", "A2C")]


def ci(preset, stage, model):
    """RL − GBDT Shelf-Aware difference and Welch 95% interval from seed_ci_vs_gbdt_sa.json."""
    d = next(r["difference"] for r in SEED_CI
             if (r["preset"], r["stage"], r["model"]) == (preset, stage, model) and r["phase"] != "ablation_49")
    return d["diff"], d["ci_low"], d["ci_high"]


def seed_ci():
    cell = lambda d, lo, hi: f'{num(d, "{:+.1f}")}<br><span class="ci">[{num(lo, "{:+.1f}")}, {num(hi, "{:+.1f}")}]</span>'
    rows = [(f"{p} {name}", {"RLOO-PPO": ci(p, st, "rl_rloo_ppo"), "GRPO": ci(p, st, "rl_grpo")})
            for p in ("v2", "v1", "v0") for st, name in STAGES]
    t = table([["v2 알고리즘"] + [name for _, name in STAGES]]
              + [[label] + [cell(*ci("v2", st, key)) for st, _ in STAGES] for key, label in RL_NAMES],
              cls="data tight ci", widths=["24%", "19%", "19%", "19%", "19%"])
    leg = legend([("RLOO-PPO", ACC, "box"), ("GRPO", ACC2, "box")])
    return (6, "Seed 신뢰구간: v1 · v2의 RLOO-PPO 비용이 GBDT Shelf-Aware보다 낮음",
            "학습 seed 5개. RL − GBDT Shelf-Aware 비용의 Welch 95% 구간(GBDT Shelf-Aware도 seed별 재학습), 음수는 RL 비용이 낮음",
            f"""<div class="cols c55"><div>{leg}{forest(rows, 800, 640)}</div>
<div>{kicker("v2 알고리즘별 RL − GBDT Shelf-Aware")}{t}{ul([
        "v1 · v2의 RLOO-PPO 8개 비교 모두 95% 구간 상한 0 미만",
        "GRPO는 v1 미래 기간만 0 포함: −11.4 [−23.4, +0.6]",
        "v0는 RLOO-PPO · GRPO 8개 구간 모두 0 포함",
        "비교마다 개별 95% 구간(다중 비교 보정 없음), 평가 시나리오 512개 고정"], "list sm")}</div></div>""")


def robustness():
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
    right = table([["구간", "seed 42~46", "seed 42~56"],
                   ["검증 기간", "−42.6 [−51.1, −34.2]", "−41.6 [−44.9, −38.3]"],
                   ["미래 기간", "−33.7 [−41.4, −26.1]", "−38.9 [−44.3, −33.5]"],
                   ["새 매장", "−43.7 [−52.1, −35.3]", "−42.1 [−46.5, −37.6]"],
                   ["val 매장", "−40.1 [−47.1, −33.2]", "−43.0 [−46.8, −39.2]"]], cls="data tight", widths=["24%", "38%", "38%"])
    return (6, "민감도 분석: 학습량 2배 · 학습 seed 15개에서도 결론 유지",
            "주요 결과 설정(750 collections, 학습 seed 5개)과 비교: 학습량 1500 collections(cosine 스케줄 연장), 학습 seed 15개",
            f"""<div class="cols c2">
<div>{kicker("학습량 750 → 1500 collections (v2 검증 기간)")}{left}{ul([
        "PPO 계열 4종(GRPO · RLOO-PPO · PPO-GAE · PPO-MC) × 3개 프리셋 12개 조합 모두 1500 vs 750 collections 비용 감소"
        "(평균 1.7%)",
        "프리셋별 최고 RL과 상위 2개(RLOO-PPO, GRPO)는 750 collections와 동일. 굵은 글씨 · 밑줄은 열별 1 · 2위",
        "v2 미래 기간 RLOO-PPO − GBDT Shelf-Aware, 1500 vs 750 collections: −37.5 [−51.7, −23.3] vs −33.7 [−41.4, −26.1]"],
       "list sm")}</div>
<div>{kicker("학습 seed 5개 → 15개 (v2, RLOO-PPO − GBDT Shelf-Aware)")}{right}{ul([
        "값은 RLOO-PPO − GBDT Shelf-Aware와 Welch 95% 구간. 주요 결과 표는 seed 42~46 유지",
        "부호와 크기는 거의 같고 구간이 좁아짐",
        "미래 기간 차이 확대: seed 47~56의 GBDT Shelf-Aware 비용 증가(seed 42~46 vs 47~56: 732.8 vs 738.7)"], "list sm")}</div>
</div>""")


def extra_checks():
    promo = table([["판촉 가정 (v2 검증 기간)", "GBDT Shelf-Aware", "RLOO-PPO", "RLOO-PPO − GBDT Shelf-Aware"],
                   ["기본 설정: lift 효과 ×1, 과거 행사일 추가 수요 35% 반영", "669.88 (4.89)", "627.24 (6.45)", "−42.6 [−51.1, −34.2]"],
                   ["lift 효과 ×0.5", "667.82 (5.15)", "629.21 (4.41)", "−38.6 [−45.6, −31.6]"],
                   ["lift 효과 ×1.5", "671.68 (4.59)", "625.37 (4.45)", "−46.3 [−52.9, −39.7]"],
                   ["과거 행사일 추가 수요 0% 반영", "669.35 (5.53)", "632.13 (1.55)", "−37.2 [−44.0, −30.5]"],
                   ["과거 행사일 추가 수요 100% 반영", "672.22 (4.04)", "628.68 (5.37)", "−43.5 [−50.6, −36.5]"]],
                  cls="data tight xs", widths=["43%", "17%", "15%", "25%"])
    arch = table([["변경 (v2 검증 기간)", "변경 후", "기본 설정", "변경 후 − 기본 설정", "변경 후 − GBDT Shelf-Aware"],
                  ["RLOO-PPO, base-stock anchor 제거", "630.98", "627.24", "+3.7 [−6.2, +13.6]", "−38.9 [−48.0, −29.8]"],
                  ["RLOO-PPO, 학습 CRN 제거", "640.06", "627.24", "+12.8 [+4.9, +20.7]", "−29.8 [−35.8, −23.8]"],
                  ["GRPO, 학습 CRN 제거", "655.91", "631.32", "+24.6 [+15.1, +34.1]", "−14.0 [−23.6, −4.3]"]],
                 cls="data tight xs", widths=["31%", "11%", "12%", "21%", "25%"])
    return (6, "추가 검증: 판촉 가정 · 기준 재고 anchor · CRN",
            "v2 검증 기간, 학습 seed 5개. 판촉 효과 가정, 발주량 분포의 base-stock anchor, 학습 그룹의 CRN을 하나씩 바꿔 재학습. 괄호는 표준편차",
            f"""{promo}{arch}{ul([
        "판촉 가정 5개 설정 모두 RLOO-PPO − GBDT Shelf-Aware 차이 −46.3 ~ −37.2, 95% 구간 상한 모두 0 미만",
        "RLOO-PPO anchor 제거 vs 기본 설정 630.98 vs 627.24, 차이 +3.7 [−6.2, +13.6]: anchor는 비용 감소의 원인이 아님",
        "CRN 제거 vs 기본 설정 RLOO-PPO 640.06 vs 627.24, GRPO 655.91 vs 631.32: 그룹 기반 방법 우위의 일부는 CRN 샘플링에서 나옴. "
        "CRN 없는 RLOO-PPO 640.06도 PPO-GAE 654.35 · PPO-MC 654.46보다 낮음"], "list sm")}""")


def ablation():
    steps = ["v0", "+ 수요\n노이즈", "+ 고정\n발주비만", "+ 용량만", "+ 고정 발주비\n· 용량", "+ 유통기한\n· LIFO", "+ promo_flag"]
    rl = (368.29, 379.45, 490.95, 421.40, 534.38, 663.44, 627.24)
    gbdt = (366.77, 383.26, 490.26, 444.18, 560.37, 694.78, 669.88)
    algos = ("GRPO", "RLOO-PPO", "GRPO", "GRPO", "RLOO-PPO", "RLOO-PPO", "RLOO-PPO")
    cis = ((1.5, -4.2, 7.2), (-3.8, -8.4, 0.7), (0.7, -8.4, 9.8), (-22.8, -26.2, -19.4),
           (-26.0, -30.2, -21.8), (-31.3, -45.2, -17.5), (-42.6, -51.1, -34.2))
    diffs = [f'{num(d, "{:+.1f}")} [{num(lo, "{:+.1f}")}, {num(hi, "{:+.1f}")}]' for d, lo, hi in cis]
    names = ["v0 (결정론적 수요)", "+ 수요 노이즈", "+ 고정 발주비만", "+ 용량만", "+ 고정 발주비 · 용량",
             "+ 유통기한 · LIFO (v1)", "+ promo_flag (v2)"]
    rows = [["단계 (더한 요소)", "최고 RL (알고리즘)", "GBDT Shelf-Aware", "최고 RL − GBDT Shelf-Aware"]]
    for n, a, b, algo, d in zip(names, rl, gbdt, algos, diffs):
        rows.append([n, f'{a:.2f} <span class="tag">{algo}</span>', f"{b:.2f}", d])
    t = table(rows, cls="data tight xs", widths=["28%", "25%", "20%", "27%"])
    return (6, "Factor ablation: 용량 제약이 있을 때 RL 우위",
            "검증 기간 비용. 모든 단계 학습 seed 5개, RL 6종 중 단계별 평균 비용이 가장 낮은 알고리즘을 최고 RL로 선택. "
            "그래프는 최고 RL − GBDT Shelf-Aware와 Welch 95% 구간, 음수는 RL 비용이 낮음",
            f"""<div class="cols c64"><div>{ablation_diff(steps, cis, 972, 340, branches=(2, 3))}{t}</div>
<div>{kicker("해석")}{ul([
        ("단일 요소 단계", "‘+ 고정 발주비만’과 ‘+ 용량만’은 모두 ‘+ 수요 노이즈’에서 출발"),
        ("고정 발주비만", "GRPO vs GBDT Shelf-Aware 490.95 vs 490.26, 차이 +0.7 [−8.4, +9.8]. "
                       "GBDT Shelf-Aware도 튜닝한 최소 발주량으로 발주를 묶음"),
        ("용량만", "GRPO vs GBDT Shelf-Aware 421.40 vs 444.18, 차이 −22.8 [−26.2, −19.4]. "
                 "용량 초과 1단위 비용 12로 재고를 미리 낮게 유지하는 결정에서 RL 이점")], "list")}</div></div>""")


def behavior():
    cats = ["품절", "보관", "폐기", "고정 발주비", "용량 초과", "판촉"]
    series = [("RLOO-PPO", (384.77, 69.15, 44.94, 94.31, 9.66, 24.40)),
              ("GBDT Shelf-Aware", (385.96, 68.25, 59.42, 103.22, 26.17, 26.86))]
    svg = grouped_bars(cats, series, [ACC, INK], 800, 620, 450, 50)
    leg = legend([("RLOO-PPO", ACC, "box"), ("GBDT Shelf-Aware", INK, "box")])
    t = table([["비용 항목", "RLOO-PPO − GBDT Shelf-Aware"],
               ["총비용", "−42.6 [−51.1, −34.2]"], ["용량 초과", "−16.5 [−26.1, −6.9]"],
               ["폐기", "−14.5 [−24.1, −4.8]"], ["고정 발주비", "−8.9 [−11.7, −6.2]"],
               ["품절", "−1.2 [−17.2, +14.9]"]], cls="data tight", widths=["40%", "60%"])
    return (6, "발주 방식 분석: 용량 초과 · 폐기 · 고정 발주비 감소",
            "v2 검증 기간 에피소드당 비용 항목, 학습 seed 5개 평균. 표는 RLOO-PPO − GBDT Shelf-Aware의 Welch 95% 구간",
            f"""<div class="cols c55"><div>{svg}{leg}</div>
<div>{t}{ul([
        ("발주 횟수", "에피소드당 RLOO-PPO vs GBDT Shelf-Aware 7.9 vs 8.6회. 일평균 수요 6 이하에서 5.55 vs 6.71회, "
                   "1회 발주량 11.0 vs 8.2"),
        ("용량 관리", "1단위 비용 용량 초과 12 vs 품절 9. 용량 근처 재고를 미리 낮춤"),
        ("미래 기간", "같은 방향. RLOO-PPO vs GBDT Shelf-Aware 고정 발주비 100.4 vs 110.5, 용량 초과 10.6 vs 27.3"),
        ("약점", "일평균 수요 30 초과 시나리오(검증 기간의 7.2%, 미래 기간의 8.0%): 검증 기간 RLOO-PPO vs GBDT Shelf-Aware "
               "1회 발주량 33.1 vs 35.7, 품절 수량 306.1 vs 284.3. RLOO-PPO − GBDT Shelf-Aware 비용 차이 "
               "검증 기간 +53.7 [−47.9, +155.4], 미래 기간 +106.5 [+40.1, +172.9]")],
       "list sm")}</div></div>""")


def discussion():
    return (7, "토의: 며칠 뒤 비용에 영향을 주는 결정이 있을 때 RL 우위",
            "실험 결과에 대한 해석과 결과를 읽을 때의 한계",
            f"""<div class="cols c2">
<div>{kicker("결과 해석")}{ul([
        "용량 제약, 유통기한, 판촉처럼 오늘의 결정이 며칠 뒤 비용에 영향을 주는 요소가 있을 때 RL의 이점이 커짐. "
        "고정 발주비만 추가한 단계에서는 차이 없음: GRPO vs GBDT Shelf-Aware 490.95 vs 490.26, 차이 +0.7 [−8.4, +9.8]",
        "v1 · v2에서 RLOO-PPO는 네 평가 구간 모두 GBDT Shelf-Aware보다, 튜닝 휴리스틱이 있는 세 구간 모두 튜닝 휴리스틱보다 비용이 낮음",
        "v0(결정론적 수요)에서는 차이 없음: 검증 기간 GRPO vs GBDT Shelf-Aware 368.29 vs 366.77, 차이 +1.5 [−4.2, +7.2]",
        "RL의 비용 감소는 용량 초과 · 폐기 · 고정 발주비 감소에서 나오며, 일평균 수요 30 초과 시나리오에서는 발주량 부족으로 품절 증가"],
       "list")}</div>
<div>{kicker("한계")}{ul([
        "시뮬레이터는 복원 수요를 재생하므로 실제 매장 운영에서의 검증은 별도로 필요",
        "판촉 효과는 관측 판매 기록에서 추정. 판촉 가정 민감도 분석으로 확인",
        "신뢰구간은 평가 시나리오 512개를 고정한 학습 seed 변동만 반영, 다중 비교 보정 없음",
        "hyperparameter는 v2에서 선택해 v0 · v1에 그대로 사용"], "list")}</div>
</div>""")


def conclusion():
    return (7, "결론과 개선 방향: v2에서 그룹 기반 advantage가 비용과 seed 변동 모두 최저",
            "보완 및 개선 사항과 프로젝트를 진행하며 느낀 점",
            f"""<div class="cols c2">
<div>{kicker("개선 방향")}{ul([
        ("학습량 확대", "1500 vs 750 collections에서 PPO 계열 4종(GRPO · RLOO-PPO · PPO-GAE · PPO-MC)의 검증 비용 평균 1.7% 감소"),
        ("대량 수요 시나리오", "미래 기간 시나리오의 8.0%인 일평균 수요 30 초과 시나리오의 비용이 GBDT Shelf-Aware와 같아지면 "
                          "미래 기간 RLOO-PPO − GBDT Shelf-Aware 비용 차이가 −33.7에서 −42.3으로 확대")], "list roomy")}</div>
<div>{kicker("느낀 점")}{ul([
        "고정 발주비와 용량을 나눈 factor ablation으로 RL 이점의 원인이 용량 제약임을 확인",
        "평균 비용만으로는 차이의 신뢰도를 판단하기 어려워 학습 seed 신뢰구간으로 확인",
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
    release = f"{REPO_URL}/releases/tag/{RELEASE_TAG}"
    items = [("GitHub 저장소", f'<a href="{REPO_URL}">{REPO_URL}</a>'),
             ("학습된 모델 90개", f'Release <a class="u" href="{release}">{RELEASE_TAG}</a> '
                             "(6개 알고리즘 × 3개 프리셋 × 학습 seed 5개, 1~70일 학습)"),
             ("실행 방법", "README 빠른 시작: 환경 설치 · 테스트 59개 · 데이터 준비 · 평가 · 학습 · 전체 실험"),
             ("상세 문서", "docs/data.md · environment.md · training.md · experiments.md · results/main-20261208"),
             ("보고서", "제출본 docs/report/freshretail_inventory_rl_html.pdf(HTML 판 PDF). PPTX 판은 같은 내용의 편집용 사본")]
    rows = "".join(f'<div class="res"><p class="bh">{h}</p><p>{b}</p></div>' for h, b in items)
    return (8, "공개 자료: 저장소, 학습된 모델 90개, 재실행 절차", "README의 명령으로 데이터 준비부터 전체 실험까지 재실행 가능",
            f'<div class="bands">{rows}</div>')


BUILDERS = [cover, None, topic, pipeline, dataset, preprocessing, mdp, reward, baselines, algorithms, hparams, split,
            setup, main_result, v2_chart, algo_compare, learning_curves, hparam_compare, seed_ci, robustness, extra_checks,
            ablation, behavior, discussion, conclusion, contribution, resources]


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
.data.ci td { font-size: 22px; line-height: 1.2; padding: 6px 10px; } .data.ci .ci { font-size: 17px; color: var(--muted); }
.data.xs td { font-size: 21px; padding: 4px 12px; } table.data:last-child { margin-bottom: 0; }
.r1 { font-weight: 800; } .nw { white-space: nowrap; }
.r2 { text-decoration: underline; text-decoration-thickness: 2px; text-underline-offset: 5px; }
a { color: inherit; text-decoration: none; } a.u { color: var(--accent); }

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


def keep_names(html):
    """Never line-break these names at their hyphen in HTML text. SVG text does not wrap and a span there would hide it."""
    parts = re.split(r"(<svg.*?</svg>)", html, flags=re.S)
    for name in ("Shelf-Aware", "RLOO-PPO", "PPO-GAE", "PPO-MC"):
        parts = [p if p.startswith("<svg") else p.replace(name, f'<span class="nw">{name}</span>') for p in parts]
    return "".join(parts)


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
