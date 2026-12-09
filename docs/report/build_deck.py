"""Build the project report deck (docs/report/freshretail_inventory_rl.pptx) with python-pptx.

Numbers come from docs/results/main-20261208 (summary.md, ordering_analysis.md and the CSV/JSON files there).
Bold marks only the lowest cost and underline the second lowest, ranked down one column (the hyperparameter
heatmap, one metric on a 2-D grid, is ranked as a whole); titles are the only other bold text.
Run from the repository root:
    python docs/report/plot_seed_ci.py
    python docs/report/plot_learning_curves.py
    python docs/report/build_deck.py
"""

import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scipy import stats

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("freshretail_inventory_rl.pptx")
REPO_URL = "https://github.com/freshretail-inventory-rl/freshretail-inventory-rl"
RELEASE_TAG = "final-models-20261208"
RELEASE_URL = f"{REPO_URL}/releases/tag/{RELEASE_TAG}"
TEAM_NAME = "너굴맨"
TEAM_MEMBERS = (
    (
        "20211021", "노승혁",
        "재고 환경·데이터 전처리, RL 알고리즘·hurdle 정책, "
        "GBDT·Oracle, 전체 실험 실행과 그래프",
    ),
    (
        "20230741", "박광웅",
        "재현·신뢰구간·튜닝·민감도 분석, "
        "발주 분석, 모델 공개, GitHub Actions와 문서",
    ),
    (
        "120260607", "신대니",
        "v1 묶음 수집·추가 기간 평가, 매장별 신뢰구간 분석, 배포 모델 평가 명령과 보고서",
    ),
)

FONT = "Noto Sans KR"
GREEN = RGBColor(0x1E, 0x4D, 0x3A)      # dominant: deep green
LEAF = RGBColor(0x4C, 0x9A, 0x5E)       # supporting green
TINT = RGBColor(0xEC, 0xF4, 0xEE)       # card background
ORANGE = RGBColor(0xD9, 0x6C, 0x1E)     # accent: RL highlight
TEXT = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x55, 0x60, 0x6B)
RULE = RGBColor(0x9A, 0xA5, 0xAE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRAY_BAR = RGBColor(0xA9, 0xB3, 0xBA)
BLUE = RGBColor(0x2F, 0x6F, 0xA8)        # GBDT Shelf-Aware
LIGHT_ORANGE = RGBColor(0xF0, 0xA4, 0x6A)  # GRPO next to RLOO-PPO
PALE = RGBColor(0xB9, 0xD7, 0xC2)        # label text on dark slides
CARD_DARK = RGBColor(0x2A, 0x62, 0x4B)   # card fill on dark slides

SLIDE_W, SLIDE_H = 13.333, 7.5
LEFT, CONTENT_W = 0.6, 12.13
TOP = 1.75


# ---------------------------------------------------------------- text helpers

def style_run(run, size, bold=False, color=TEXT, italic=False, underline=False):
    font = run.font
    font.size, font.bold, font.italic, font.underline, font.name = Pt(size), bold, italic, underline, FONT
    font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", FONT)


def set_bullet(paragraph, level=0):
    ppr = paragraph._p.get_or_add_pPr()
    indent = 0.22 + 0.25 * level
    ppr.set("marL", str(int(Inches(indent))))
    ppr.set("indent", str(int(-Inches(0.2))))
    bu_font = etree.SubElement(ppr, qn("a:buFont"))
    bu_font.set("typeface", "Arial")
    bu = etree.SubElement(ppr, qn("a:buChar"))
    bu.set("char", "•" if level == 0 else "–")


def add_text(slide, x, y, w, h, items, size=15, color=TEXT, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, space_before=6, line_spacing=1.05, bold=False):
    """items: list of paragraphs. A paragraph is a str, or a dict with keys
    runs (list of (text, {bold, color, size})) / text, bullet (level or None), bold, color, size, align."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    for i, item in enumerate(items):
        item = {"text": item} if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = item.get("align", align)
        p.line_spacing = line_spacing
        if i:
            p.space_before = Pt(item.get("space_before", space_before))
        if item.get("bullet") is not None:
            set_bullet(p, item["bullet"])
        runs = item.get("runs") or [(item["text"], {})]
        for text, opts in runs:
            r = p.add_run()
            r.text = text
            style_run(r, opts.get("size", item.get("size", size)), opts.get("bold", item.get("bold", bold)),
                      opts.get("color", item.get("color", color)), opts.get("italic", False))
            if opts.get("link"):
                r.hyperlink.address = opts["link"]
    return box


def bullets(texts, level=0, **kw):
    return [{"text": t, "bullet": level, **kw} if isinstance(t, str) else {"bullet": level, **kw, **t} for t in texts]


def head_body(head, body):
    """Muted 'head:' label followed by body text in one bullet (never bold; bold marks rank 1 only)."""
    return {"runs": [(head + ": ", {"color": MUTED}), (body, {})]}


# ---------------------------------------------------------------- shape helpers

def add_box(slide, x, y, w, h, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None, radius=0.06):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    shp.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    return shp


def box_text(shp, items, size=14, color=TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE, margin=0.12):
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.06)
    tf.vertical_anchor = anchor
    for i, item in enumerate(items):
        item = {"text": item} if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = item.get("align", align)
        if i:
            p.space_before = Pt(item.get("space_before", 4))
        for text, opts in item.get("runs") or [(item["text"], {})]:
            r = p.add_run()
            r.text = text
            style_run(r, opts.get("size", item.get("size", size)), opts.get("bold", item.get("bold", False)),
                      opts.get("color", item.get("color", color)))
            if opts.get("link"):
                r.hyperlink.address = opts["link"]


def number_badge(slide, x, y, n, d=0.42, fill=GREEN):
    c = add_box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    box_text(c, [{"text": str(n), "color": WHITE, "align": PP_ALIGN.CENTER}], size=14, margin=0)
    return c


def arrow(slide, x, y, w=0.36, h=0.3, color=LEAF):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = color
    a.line.fill.background()
    return a


def add_picture(slide, path, x, y, w=None, h=None):
    kwargs = {}
    if w:
        kwargs["width"] = Inches(w)
    if h:
        kwargs["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kwargs)


# ---------------------------------------------------------------- table helper

def _cell_border(cell, top=None, bottom=None):
    tcpr = cell._tc.get_or_add_tcPr()
    for child in list(tcpr):
        tcpr.remove(child)
    for tag, spec in (("a:lnL", None), ("a:lnR", None), ("a:lnT", top), ("a:lnB", bottom)):
        ln = etree.SubElement(tcpr, qn(tag))
        if spec is None:
            ln.set("w", "0")
            etree.SubElement(ln, qn("a:noFill"))
        else:
            width, color = spec
            ln.set("w", str(int(Pt(width))))
            fill = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(fill, qn("a:srgbClr")).set("val", str(color))
    return tcpr


def add_table(slide, x, y, col_widths, rows, size=12, header_rows=1, align=None, highlight=None,
              fills=None, row_h=0.34, bold_cells=None, underline_cells=None):
    """Booktabs-style table: rules at top, below the header and at the bottom; no vertical lines.
    align: per-column 'l'/'c'/'r'. highlight: {(r, c): RGBColor} text color. fills: {(r, c): RGBColor}.
    bold_cells / underline_cells: {(r, c)} marking 1st / 2nd place."""
    n_rows, n_cols = len(rows), len(col_widths)
    gs = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(sum(col_widths)),
                                Inches(row_h * n_rows))
    table = gs.table
    tbl_pr = gs._element.graphic.graphicData.tbl.tblPr
    for attr in ("firstRow", "bandRow"):
        tbl_pr.set(attr, "0")
    style = tbl_pr.find(qn("a:tableStyleId"))
    if style is not None:
        tbl_pr.remove(style)
    for c, w in enumerate(col_widths):
        table.columns[c].width = Inches(w)
    align = align or ["l"] + ["r"] * (n_cols - 1)
    al = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
    highlight, fills = highlight or {}, fills or {}
    bold_cells, underline_cells = bold_cells or set(), underline_cells or set()
    for r in range(n_rows):
        table.rows[r].height = Inches(row_h)
        for c in range(n_cols):
            cell = table.cell(r, c)
            top = (1.2, "1F2933") if r == 0 else None
            bottom = (0.75, "1F2933") if r == header_rows - 1 else ((1.2, "1F2933") if r == n_rows - 1 else None)
            tcpr = _cell_border(cell, top, bottom)
            fill = fills.get((r, c))
            if fill is None:
                etree.SubElement(tcpr, qn("a:noFill"))
            else:
                sf = etree.SubElement(tcpr, qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr")).set("val", str(fill))
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = al[align[c]] if r >= header_rows else (PP_ALIGN.LEFT if align[c] == "l" else PP_ALIGN.CENTER)
            bold = (r, c) in bold_cells  # rank 1 only
            for k, line in enumerate(str(rows[r][c]).split("\n")):
                if k:
                    p.add_line_break()
                run = p.add_run()
                run.text = line
                style_run(run, size, bold, highlight.get((r, c), TEXT), underline=(r, c) in underline_cells)
    return table


def rank_cells(rows, cols):
    """Cells of the lowest and second-lowest cost in each column.
    Header row 0 is skipped; a cell's value is its first token, e.g. "627.24 (RLOO-PPO)"."""
    value = lambda r, c: float(rows[r][c].split()[0].replace("\u2212", "-"))
    groups = [[(r, c) for r in range(1, len(rows))] for c in cols]
    best, second = set(), set()
    for group in groups:
        ranked = sorted(group, key=lambda cell: value(*cell))
        best.add(ranked[0])
        if len(ranked) > 2:  # with two items an underline would only mark the loser
            second.add(ranked[1])
    return best, second


# ---------------------------------------------------------------- chart helper

def style_chart(chart, size=11, legend=True):
    chart.font.size = Pt(size)
    chart.font.name = FONT
    chart.font.color.rgb = TEXT
    txpr = chart._chartSpace.find(qn("c:txPr"))
    if txpr is not None:
        for rpr in txpr.iter(qn("a:defRPr")):
            ea = etree.SubElement(rpr, qn("a:ea"))
            ea.set("typeface", FONT)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
    va = chart.value_axis
    va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xE2, 0xE6)
    va.format.line.fill.background()
    chart.category_axis.format.line.color.rgb = RULE
    chart.category_axis.tick_labels.font.size = Pt(size)
    va.tick_labels.font.size = Pt(size)


def bar_chart(slide, x, y, w, h, categories, series, colors, horizontal=False, labels=True, number_format="0.0",
              gap=60, overlap=0, size=11, legend=True, label_size=None, value_min=None, value_max=None):
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    chart = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    style_chart(chart, size, legend)
    chart.has_title = False
    plot = chart.plots[0]
    plot.gap_width, plot.overlap = gap, overlap
    for s, color in zip(plot.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = color
        s.format.line.fill.background()
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = number_format, False
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        dl.font.size = Pt(label_size or size - 1)
        dl.font.name = FONT
    if value_min is not None:
        chart.value_axis.minimum_scale = value_min
    if value_max is not None:
        chart.value_axis.maximum_scale = value_max
    if horizontal:
        chart.category_axis.reverse_order = True
    return chart


# ---------------------------------------------------------------- slide frames

class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0
        # Text hyperlinks take the theme's link colors, not the run color: use the body text color.
        theme = self.prs.slide_master.part.part_related_by(RT.THEME)
        theme._blob = re.sub(rb'(<a:(?:hlink|folHlink)><a:srgbClr val=")[0-9A-F]{6}', rb"\g<1>" + str(TEXT).encode(),
                             theme.blob)

    def slide(self, title=None, lead=None, dark=False):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = GREEN if dark else WHITE
        if title:
            add_text(s, LEFT, 0.42, CONTENT_W, 0.62, [title], size=26, bold=True, color=WHITE if dark else GREEN)
        if lead:
            add_text(s, LEFT, 1.08, CONTENT_W, 0.5, [lead], size=15, color=RGBColor(0xD8, 0xE8, 0xDD) if dark else MUTED)
        if self.n > 1:
            add_text(s, SLIDE_W - 1.1, SLIDE_H - 0.42, 0.6, 0.3, [str(self.n)], size=10,
                     color=RGBColor(0xC8, 0xDA, 0xCE) if dark else MUTED, align=PP_ALIGN.RIGHT)
        return s

    def save(self):
        self.prs.save(OUT)
        print(OUT, self.n, "slides")


# ---------------------------------------------------------------- slides

def title_slide(d):
    s = d.slide(dark=True)
    add_text(s, 0.9, 1.25, 11.5, 0.5, ["강화학습개론 팀 프로젝트"], size=16, color=PALE)
    add_text(s, 0.9, 1.75, 11.5, 1.0, ["FreshRetail Inventory RL"], size=44, bold=True, color=WHITE)
    add_text(s, 0.9, 2.75, 11.5, 0.9, ["실제 판매·품절 데이터 기반 신선식품 재고 발주·판촉 정책 학습"], size=22,
             color=WHITE)
    team = add_box(s, 0.9, 4.15, 5.0, 1.95, fill=CARD_DARK)
    box_text(team, [
        {"text": f"{TEAM_NAME} · 팀원 {len(TEAM_MEMBERS)}명", "color": PALE, "size": 15},
        *({"text": f"{student_number}  {name}", "color": WHITE, "size": 17}
          for student_number, name, _ in TEAM_MEMBERS),
    ], margin=0.25)
    link = add_box(s, 6.2, 4.15, 6.25, 1.95, fill=CARD_DARK)
    box_text(link, [
        {"text": "GitHub", "color": PALE, "size": 13},
        {"text": "github.com/freshretail-inventory-rl/freshretail-inventory-rl", "color": WHITE, "size": 14},
        {"text": "코드 · README 실행 방법 · 학습된 모델 90개(Release)", "color": RGBColor(0xD8, 0xE8, 0xDD), "size": 12,
         "space_before": 10},
    ], margin=0.25)
    link.click_action.hyperlink.address = REPO_URL


def topic_slide(d):
    s = d.slide("프로젝트 목표: 14일 재고 총비용 최소화",
                "신선식품 매장의 일별 발주량과 판촉 실행 여부를 강화학습 정책으로 결정")
    add_text(s, LEFT, TOP, 5.9, 4.9, [
        {"text": "문제 정의", "color": GREEN, "size": 18},
        *bullets([
            head_body("의사결정", "매장·상품별 매일 발주량(0~40), 판촉 포함 환경(프리셋 v2)에서는 판촉 실행 여부"),
            head_body("목표", "14일 총비용 최소화. 재고 보유비·품절비·폐기비·고정 발주비·용량 초과비·판촉비의 합"),
            head_body("데이터", "FreshRetailNet-50K의 실제 판매·품절 기록. 품절로 관측되지 않은 수요를 복원해 재생"),
            head_body("비교 대상", "수요 예측 후 규칙으로 발주하는 GBDT Shelf-Aware, 휴리스틱, 미래 수요를 아는 Hindsight Oracle"),
        ], size=15),
    ], space_before=28)
    add_text(s, 6.9, TOP, 5.8, 0.75, [{"text": "강화학습 적용 이유", "color": GREEN, "size": 18},
                                    {"text": "오늘의 발주·판촉이 며칠 뒤의 재고와 비용을 바꾸는 순차 의사결정", "size": 14,
                                     "color": MUTED}], space_before=2)
    cards = [
        ("lead time 2일", "오늘 발주한 상품은 이틀 뒤 아침에 입고. 입고 전 이틀의 수요까지 고려해야 함"),
        ("유통기한 3일 (프리셋 v1·v2)", "입고 후 3일 안에 팔지 못한 재고는 1단위당 폐기 비용 12"),
        ("고정 발주비 12 · 용량 50", "한 번에 많이 발주하면 고정 발주비를 아낄 수 있지만 재고 보유비와 용량 초과비가 커질 수 있다."),
    ]
    for i, (head, body) in enumerate(cards):
        y = TOP + 0.95 + i * 1.3
        add_box(s, 6.9, y, 5.8, 1.12)
        number_badge(s, 7.08, y + 0.35, i + 1)
        add_text(s, 7.7, y, 4.85, 1.12, [{"text": head, "size": 15}, {"text": body, "size": 13}],
                 space_before=3, anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, 6.9, TOP + 4.95, 5.8, 0.4, ["→ 14일 누적 reward(−비용)를 직접 최적화하는 정책을 학습"], size=14,
             color=ORANGE)


def pipeline_slide(d):
    s = d.slide("시스템 구성: 실제 데이터에서 정책 평가까지",
                "실제 기록으로 수요를 복원하고, 이를 재생하는 Gymnasium 시뮬레이터에서 정책을 학습·평가")
    steps = [
        ("실제 판매·품절 기록", "FreshRetailNet-50K\n898개 매장\n50,000 series"),
        ("수요 복원", "품절 시간대 수요를\nempirical Bayes로 복원\n+ 판촉 lift 추정"),
        ("재고 시뮬레이터", "v0 → v1 → v2\n신선식품 조건을\n단계적으로 추가"),
        ("정책 학습", "RL 6종 · GBDT 3종\n목표 재고 보충 규칙(CBS)\nHindsight Oracle"),
        ("평가", "검증 기간에서 설정 선택\n최종 평가 매장군 3개\n각 512개 시나리오"),
    ]
    w, gap = 2.066, 0.45
    for i, (head, body) in enumerate(steps):
        x = LEFT + i * (w + gap)
        dark = i in (2, 3)
        b = add_box(s, x, TOP + 0.2, w, 2.1, fill=GREEN if dark else TINT)
        box_text(b, [{"text": head, "size": 15, "color": WHITE if dark else GREEN, "align": PP_ALIGN.CENTER},
                     *[{"text": line, "size": 12.5, "color": WHITE if dark else TEXT, "align": PP_ALIGN.CENTER,
                        "space_before": 8 if j == 0 else 0} for j, line in enumerate(body.split("\n"))]], margin=0.08)
        if i < len(steps) - 1:
            arrow(s, x + w + 0.05, TOP + 1.1, w=0.35)
    add_text(s, LEFT, TOP + 2.75, CONTENT_W, 0.4, ["시나리오는 매장 하나 × 상품 하나 × 연속 14일이며, 아래 과정을 매일 반복한다"], size=16,
             color=GREEN)
    day = ["아침 입고", "관측(state)", "발주·판촉 결정(action)", "판매 · 미충족 수요 처리", "비용(reward) 계산"]
    w2, gap2 = 2.15, 0.345
    for i, txt in enumerate(day):
        x = LEFT + i * (w2 + gap2)
        b = add_box(s, x, TOP + 3.3, w2, 0.75, fill=WHITE, line=LEAF)
        box_text(b, [{"text": txt, "size": 13, "align": PP_ALIGN.CENTER, "color": ORANGE if i == 2 else TEXT}],
                 margin=0.05)
        if i < len(day) - 1:
            arrow(s, x + w2 + 0.04, TOP + 3.55, w=0.27, h=0.25)
    add_text(s, LEFT, TOP + 4.3, CONTENT_W, 1.0, bullets([
        "발주는 1~12일째에만 가능하고 13~14일째는 입고·판매·비용 계산만 진행(v2는 13~14일째에도 판촉 결정). "
        "정책 하나를 여러 매장·상품이 공유",
        "같은 시나리오 ID와 시드로 초기 상태와 수요 경로를 재현. 모든 정책은 같은 시나리오와 같은 수요 노이즈로 평가",
    ], size=14), space_before=5)


def data_slide(d):
    s = d.slide("데이터셋: FreshRetailNet-50K 실제 판매·품절 기록",
                "중국 신선식품 유통업체 Dingdong이 공개한 매장·상품별 일별·시간별 판매와 품절 기록 (CC BY 4.0)")
    stats = [("898", "매장 (18개 도시)"), ("865", "상품"), ("50,000", "매장·상품 series"), ("97일", "2024-03-28 ~ 07-02")]
    for i, (num, label) in enumerate(stats):
        b = add_box(s, LEFT + i * 3.07, TOP, 2.85, 1.45)
        box_text(b, [{"text": num, "size": 34, "color": GREEN, "align": PP_ALIGN.CENTER},
                     {"text": label, "size": 13, "color": MUTED, "align": PP_ALIGN.CENTER, "space_before": 0}])
    add_text(s, LEFT, TOP + 1.8, 6.25, 0.4, ["주요 열"], size=16, color=GREEN)
    add_text(s, LEFT, TOP + 2.25, 6.25, 2.8, bullets([
        head_body("판매", "일 판매량(sale_amount, 정규화), 24시간 판매량(hours_sale)"),
        head_body("품절", "24시간 품절 여부(hours_stock_status), 품절 시간 포함 행 59.8%"),
        head_body("달력·행사", "할인율(discount), 휴일, 행사 여부(activity_flag)"),
        head_body("상품", "대분류~소분류 카테고리 ID"),
    ], size=14), space_before=6)
    add_text(s, 7.05, TOP + 1.8, 5.65, 0.4, ["매장 분할: 도시별 층화, 시드 42, 70% / 15% / 15%"], size=16,
             color=GREEN)
    add_table(s, 7.05, TOP + 2.3, [0.85, 0.95, 1.1, 2.75], [
        ["분할", "매장 수", "series 수", "사용 단계"],
        ["train", "627", "34,654", "학습 · 검증 기간 · 미래 기간"],
        ["val", "136", "7,824", "보류 매장 · 최종 평가"],
        ["eval", "135", "7,522", "새 매장 · 최종 평가"],
    ], size=13, align=["l", "r", "r", "l"], row_h=0.42)


def preprocessing_slide(d):
    s = d.slide("전처리: 품절로 가려진 수요 복원",
                "품절 시간에는 관측 판매량이 실제 수요보다 작으므로, 시간대별 판매 비중으로 수요를 복원해 시뮬레이터에서 재생")
    steps = [
        ("원본 결합과 스케일 변환", ["train·eval 파일을 결합해 97일 패널 구성", "판매량 ×10 스케일 변환, 복원 후 정수화"]),
        ("품절 수요 복원", ["시간대 수요 비중 p_h(상품 대분류 × 주말 여부), 재고 가중치 c_h로 empirical Bayes 추정"]),
        ("α · b 선택", ["적합 기간 마지막 7일에 인위적 품절을 만들어 가중 절대 백분율 오차(WAPE)가 가장 작은 조합 선택"]),
        ("판촉 lift 추정 (v2)", ["카테고리별 행사일 / 비행사일 판매량 비율, [1.10, 2.00]으로 제한",
                               "판촉일 수요 승수: lift + 표준편차 0.25 Gaussian 노이즈, [1.0, 2.5]로 제한해 판촉이 수요를 줄이지 않음",
                               "재생 기록상 이미 행사·할인일인 날의 판촉은 추가 수요의 35%만 반영(감쇠 0.35)"]),
    ]
    for i, (head, lines) in enumerate(steps):
        y = TOP + i * 1.05
        number_badge(s, LEFT, y + 0.12, i + 1)
        add_text(s, LEFT + 0.6, y, 5.55, 1.05, [{"text": head, "size": 15},
                                               *[{"text": t, "size": 13, "space_before": 2 if j == 0 else 0}
                                                 for j, t in enumerate(lines)]], space_before=2)
    f = add_box(s, 7.25, TOP, 5.45, 1.75)
    box_text(f, [{"text": "복원 수요", "color": GREEN, "size": 14},
                 {"text": "D̂ = Y + (1 − W)·λ,   λ = (b·μ + Y) / (b + W)", "size": 17},
                 {"text": "Y: 재고 가중치가 있는 시간(c_h > 0)의 판매 합, W = Σ c_h·p_h", "size": 13},
                 {"text": "μ: 품절 없는 날 평균 판매, b: prior strength", "size": 13, "space_before": 0},
                 {"text": "α: 판매가 있던 품절 시간의 재고 가중치 c_h", "size": 13, "space_before": 0}],
             anchor=MSO_ANCHOR.TOP)
    add_table(s, 7.25, TOP + 2.0, [1.45, 1.4, 0.8, 0.8, 1.0], [
        ["적합 기간", "평가 표본 수", "α", "b", "WAPE"],
        ["1~49일", "12,504", "0.5", "1.0", "0.164"],
        ["1~70일", "11,993", "0.5", "1.0", "0.158"],
    ], size=13, row_h=0.4)
    add_text(s, 7.25, TOP + 3.4, 5.45, 1.8, bullets([
        "모든 통계는 train 매장의 적합 기간(1~49일 또는 1~70일) 자료로만 추정해 평가 기간 정보가 들어가지 않도록 함",
        "WAPE = 복원 절대오차의 합 / 품절로 가리기 전 판매량의 합. 1~70일 적합 시 15.8%.",
    ], size=13), space_before=6)


def mdp_slide(d):
    s = d.slide("MDP 설계: state와 action", "프리셋 v0 → v1 → v2로 신선식품 조건과 판촉 결정을 단계적으로 추가")
    add_table(s, LEFT, TOP, [2.3, 1.05, 3.3, 0.95], [
        ["state 키", "shape", "내용", "프리셋"],
        ["inventory", "(1,)", "아침 입고 후 현재 재고", "전체"],
        ["next_arrival", "(1,)", "내일 아침 입고 예정량(어제 발주분)", "전체"],
        ["history", "(7, 3)", "직전 7일 판매량 · 기말 재고 · 품절 여부", "전체"],
        ["category", "(1,)", "상품 대분류 ID", "전체"],
        ["days_remaining", "(1,)", "남은 에피소드 일수", "전체"],
        ["calendar", "(3, 4)", "오늘~모레 요일 · 휴일 · 할인 · 행사", "전체"],
        ["order_allowed", "스칼라", "오늘 발주 가능 여부", "전체"],
        ["inventory_by_age", "(3,)", "유통기한 코호트별 재고", "v1 · v2"],
        ["aux_history", "(7, 2)", "직전 7일 폐기량 · promo_flag", "v1 · v2"],
        ["action_mask", "(41,) / (82,)", "오늘 선택 가능한 action", "v1 · v2"],
    ], size=12, align=["l", "l", "l", "l"], row_h=0.36)
    add_text(s, 8.6, TOP, 4.1, 0.4, ["action"], size=16, color=GREEN)
    a = add_box(s, 8.6, TOP + 0.45, 4.1, 0.9)
    box_text(a, [{"runs": [("v0 · v1  ", {"color": MUTED}), ("Discrete(41)", {})]},
                 {"text": "발주량 0~40", "size": 13, "color": MUTED}])
    b = add_box(s, 8.6, TOP + 1.5, 4.1, 0.9)
    box_text(b, [{"runs": [("v2  ", {"color": MUTED}), ("Discrete(82)", {})]},
                 {"text": "promo_flag × 41 + 발주량", "size": 13, "color": MUTED}])
    add_text(s, 8.6, TOP + 2.65, 4.1, 2.0, bullets([
        "hurdle 정책: 발주 여부를 먼저 정하고 발주량 분포를 따로 출력",
        "마지막 2일은 발주 0으로 고정",
        "v1·v2는 이 제약을 action_mask로 전달하고, v2는 마지막 2일에도 판촉 선택 가능",
    ], size=13), space_before=6)
    add_text(s, LEFT, TOP + 4.15, 7.7, 1.1, bullets([
        "에피소드당 의사결정 시점: v0·v1 12회(1~12일), v2 14회(13~14일은 판촉만 결정)",
        "정책 입력: state와 함께 수요 추정 · 재고 투영 · 용량 여유 등 파생 특징(v0 14개, v1·v2 22개). "
        "hurdle 정책은 이 특징으로 계산한 base-stock 기준 재고(anchor)를 발주량 분포의 중심으로 사용",
    ], size=12.5), space_before=4)


def reward_slide(d):
    s = d.slide("보상 설계 · 강화학습 정책이 줄이는 비용",
                "환경 reward = −c_t, RL 학습에서는 1/100로 스케일. 할인율 γ = 1이므로 에피소드 return은 14일 총비용의 음수에 비례")
    f = add_box(s, LEFT, TOP, CONTENT_W, 1.05)
    box_text(f, [{"text": "c_t = h·E_t + p·L_t + s·W_t + K·1[q_t > 0] + o·O_t + 1[m_t = 1]·(F + u·(S_old + φ·S_fresh))",
                  "size": 17, "align": PP_ALIGN.CENTER},
                 {"text": "E: 기말 재고 · L: 미충족 일반(비판촉) 수요 · W: 폐기량 · q: 발주량 · O: 용량 초과량 · m: promo_flag · "
                          "S_old · S_fresh: 판촉일 판매량 중 전날 이전 입고분 · 당일 입고분",
                  "size": 12, "color": MUTED, "align": PP_ALIGN.CENTER}])
    add_table(s, LEFT, TOP + 1.35, [2.2, 2.5, 0.85, 0.85, 0.85], [
        ["계수", "의미", "v0", "v1", "v2"],
        ["h (holding)", "기말 재고 1단위", "1", "1", "1"],
        ["p (shortage)", "미충족 일반 수요 1단위", "9", "9", "9"],
        ["s (spoilage)", "폐기 1단위", "0", "12", "12"],
        ["K (fixed order)", "발주한 날 1회", "0", "12", "12"],
        ["o (overflow)", "용량 50 초과 1단위", "0", "12", "12"],
        ["F (promo fixed)", "판촉한 날 1회", "0", "0", "2"],
        ["u (promo unit)", "판촉일 판매 1단위", "0", "0", "1.2"],
        ["φ", "당일 입고분에 대한 u 비율", "–", "–", "0.25"],
    ], size=13, align=["l", "l", "c", "c", "c"], row_h=0.37)
    add_text(s, 8.2, TOP + 1.35, 4.5, 0.4, ["프리셋별 환경 차이"], size=16, color=GREEN)
    add_text(s, 8.2, TOP + 1.8, 4.5, 3.5, bullets([
        head_body("비용 단위", "품절 1단위에 9, 재고 1단위 보유에 하루 1을 부과해 품절에 더 큰 비용을 뒀다. 계수는 가정값이며, 결과는 이 비용 구조에서 얻었다."),
        head_body("v0", "결정론적 복원 수요, FIFO"),
        head_body("v1", "유통기한 3일, 고정 발주비 · 용량, 수요 노이즈 표준편차 0.15, "
                        "최신 입고분부터 팔리는 수요 비율(LIFO 비율) 0.75"),
        head_body("v2", "판촉 결정 추가. 판촉일에는 카테고리별로 수요가 늘고 LIFO 비율이 0.10으로 낮아짐"),
    ], size=13), space_before=8)


def baselines_slide(d):
    s = d.slide("비교 정책 · 휴리스틱, 수요 예측, 사후 계획",
                "주 비교 대상은 수요를 예측한 뒤 발주량과 판촉 여부를 정하는 GBDT Shelf-Aware다.")
    add_table(s, LEFT, TOP, [3.0, 6.85, 2.28], [
        ["정책", "발주·판촉 방법", "비교 목적"],
        ["Hindsight Oracle (MILP)", "혼합정수선형계획(MILP)으로 14일 발주·판촉을 결정", "미래 정보의 가치"],
        ["기본 CBS", "Capped Base-Stock. 최근 비품절 판매량의 3일치를 목표 재고로 설정", "기본 발주 규칙"],
        ["Perishable CBS", "잔여 유통기한을 반영해 CBS 발주량을 조정", "폐기 위험 반영"],
        ["튜닝 휴리스틱", "CBS 두 종류의 목표 재고 배수를 학습 기간에서 선택", "규칙 튜닝 효과"],
        ["GBDT Naive", "수요의 90% 분위수로 목표 재고를 설정", "수요 예측"],
        ["GBDT Tuned", "학습 기간에서 목표 분위수를 선택", "예측 규칙 튜닝"],
        ["GBDT Shelf-Aware", "3일 수요 분위수와 1일 중앙값으로 발주·판촉 결정", "주 비교 정책"],
    ], size=13, align=["l", "l", "l"], row_h=0.48, highlight={(7, 0): BLUE})
    add_text(s, LEFT, TOP + 4.05, CONTENT_W, 1.25, bullets([
        "주 실험에서 GBDT Shelf-Aware의 분위수·최소 발주량·판촉 기준은 학습 기간의 시나리오 256개로 선택했다.",
        {"runs": [("Oracle은 14일 수요를 미리 알고 세운 계획을 시뮬레이터에서 재생한다. 재생 비용은 최적화 목적값보다 클 수 있다. ", {}),
                  ("재생 비용과 목적값 대조", {"link": f"{REPO_URL}/blob/main/docs/results/main-20261208/final_unseen_70_results.json#L10080-L10081"})]},
    ], size=13.5), space_before=5)


def algorithms_slide(d):
    s = d.slide("RL 알고리즘 6종: advantage 추정 방식 비교",
                "정책 경사법 5종은 정책 구조와 수집량을 공유한다. 행동의 상대적 가치를 추정하는 방식(advantage), "
                "가치 추정기(critic), 업데이트 규칙과 학습률이 다르다.")
    add_table(s, LEFT, TOP, [1.6, 5.75, 1.2, 2.05, 1.5], [
        ["알고리즘", "advantage · 타깃", "critic", "업데이트", "수집 회차당"],
        ["GRPO", "에피소드 총 reward − 같은 그룹 나머지 평균, 그룹 표준편차로 나눔", "없음", "PPO clip", "4 epoch"],
        ["RLOO-PPO", "발주 시점별 reward-to-go − 같은 그룹 나머지 에피소드의 같은 시점 평균, 그룹 표준편차로 나눔", "없음", "PPO clip",
         "4 epoch"],
        ["PPO-GAE", "GAE (λ = 0.95)", "있음", "PPO clip", "4 epoch"],
        ["PPO-MC", "Monte Carlo reward-to-go − critic 가치", "있음", "PPO clip", "4 epoch"],
        ["A2C", "GAE (λ = 0.95)", "있음", "clip 없는 policy gradient", "2 epoch"],
        ["Double DQN", "online 네트워크가 고른 action을 target 네트워크로 평가한 TD 타깃", "Q-network", "Huber TD loss",
         "gradient step 8회"],
    ], size=12.5, align=["l", "l", "c", "l", "l"], row_h=0.5, highlight={(1, 0): ORANGE, (2, 0): ORANGE})
    add_text(s, LEFT, TOP + 3.75, 6.0, 0.4, ["그룹 기반 advantage (GRPO · RLOO-PPO)"], size=15, color=GREEN)
    add_text(s, LEFT, TOP + 4.15, 6.0, 1.2, bullets([
        "같은 시나리오 ID와 수요 노이즈를 그룹 크기(4)만큼 반복한 에피소드를 한 그룹으로 보고(CRN), "
        "그룹 안의 비교로 critic을 대신함",
        "GRPO는 한 에피소드의 모든 의사결정 시점(v0·v1 12개, v2 14개)이 같은 advantage, RLOO-PPO는 시점마다 다른 advantage",
    ], size=13), space_before=5)
    add_text(s, 6.9, TOP + 3.75, 5.8, 0.4, ["정책 구조"], size=15, color=GREEN)
    add_text(s, 6.9, TOP + 4.15, 5.8, 1.2, bullets([
        "policy gradient: 발주 여부 gate + 수요 스케일에 맞춘 이산 Gaussian 발주량 분포, hidden size 128",
        "Double DQN: 발주량에 대해 오목한 이차 함수 형태의 Q-head",
    ], size=13), space_before=5)


def hparams_slide(d):
    s = d.slide("공통 학습 설정과 알고리즘별 학습률",
                "학습률 · 그룹 크기(GRPO · RLOO-PPO) · A2C epoch는 v2 검증 기간에서 학습 시드 42~44 · 수집 750회 평균 비용이 가장 낮은 값으로 선택")
    add_text(s, LEFT, TOP, 6.0, 0.4, ["공통 설정"], size=16, color=GREEN)
    add_table(s, LEFT, TOP + 0.5, [2.9, 3.1], [
        ["항목", "값"],
        ["학습량", "수집 750회 × 회차당 에피소드 64개"],
        ["hidden size · minibatch", "128 · 256"],
        ["학습률", "알고리즘별 선택값, Adam,\ncosine decay로 초기값의 8%까지"],
        ["entropy weight", "0.004 → 0.0006 선형 감소"],
        ["그룹 크기 (GRPO · RLOO-PPO)", "4"],
        ["PPO clip · epoch", "0.2 · 4"],
        ["GAE λ · value weight", "0.95 · 0.5"],
        ["할인율 · reward scale", "1 · 1/100"],
        ["gradient clipping", "최대 norm 1.0"],
    ], size=12.5, align=["l", "l"], row_h=0.35)
    add_text(s, LEFT, TOP + 4.3, 6.0, 1.0, bullets([
        "최종 보고 시드 42~46에는 설정 선택에 쓴 42~44가 포함돼 검증 비용에 선택 효과가 남는다.",
        "RL은 v2 검증 비용으로, GBDT는 학습 기간의 시나리오 256개로 설정을 골랐다.",
    ], size=12.5), space_before=4)
    add_text(s, 6.95, TOP, 5.75, 0.4, ["알고리즘별 설정 (v2 검증 기간, 학습 시드 3개)"], size=16, color=GREEN)
    rows = [
        ["알고리즘", "학습률", "기타", "검증 비용"],
        ["RLOO-PPO", "3e-3", "그룹 크기 4", "625.87"],
        ["GRPO", "3e-3", "그룹 크기 4", "633.78"],
        ["PPO-GAE", "6e-3", "–", "651.10"],
        ["PPO-MC", "1.5e-3", "–", "656.99"],
        ["Double DQN", "6e-3", "–", "687.21"],
        ["A2C", "5e-4", "epoch 2", "691.04"],
    ]
    best, second = rank_cells(rows, cols=(3,))
    add_table(s, 6.95, TOP + 0.45, [1.5, 1.35, 1.6, 1.3], rows, size=12.5, align=["l", "r", "l", "r"], row_h=0.31,
              bold_cells=best, underline_cells=second)
    add_text(s, 6.95, TOP + 2.72, 5.75, 0.7, bullets([
        "탐색 범위: 학습률 5e-4 · 1.5e-3 · 3e-3 · 6e-3, 그룹 크기 2 · 4 · 8 · 16, A2C epoch 1 · 2. "
        "선택값이 경계이면 바깥 값 1개 추가(PPO-GAE · Double DQN 1.2e-2, A2C 2.5e-4), 모두 비용 증가",
    ], size=12), space_before=4)
    add_table(s, 6.95, TOP + 3.55, [1.85, 3.9], [
        ["Double DQN 전용 설정", "값"],
        ["replay buffer", "transition 100,000개"],
        ["ε-greedy", "0.5 → 0.02, 학습 처음 60% 동안 선형 감소"],
        ["target network", "soft update τ = 0.02, 수집 회차당 gradient step 8회"],
        ["학습률", "cosine decay로 초기값의 10%까지"],
    ], size=11.5, align=["l", "l"], row_h=0.28)


def split_slide(d):
    s = d.slide("검증 기간에서 설정을 고른 뒤 세 매장군에서 최종 평가",
                "57~70일에는 학습 매장에서 설정을 고른다. 1~70일 자료로 다시 학습한 뒤 모든 매장군을 같은 78~91일에 평가한다.")
    x0, scale = LEFT + 1.9, 10.0 / 91  # inches per day

    def bar(row_y, start, end, label, fill):
        b = add_box(s, x0 + (start - 1) * scale, row_y, (end - start + 1) * scale, 0.5, fill=fill,
                    shape=MSO_SHAPE.RECTANGLE)
        box_text(b, [{"text": label, "size": 12, "color": TEXT if fill == GRAY_BAR else WHITE,
                      "align": PP_ALIGN.CENTER}], margin=0.02)

    rows = [
        ("1차 학습 · 검증", TOP + 0.45, [(1, 49, "학습 1~49일", LEAF), (50, 56, "워밍업", GRAY_BAR),
                                       (57, 70, "검증 57~70일", ORANGE)]),
        ("재학습 · 미래 기간", TOP + 1.1, [(1, 70, "재학습 1~70일", LEAF), (71, 77, "워밍업", GRAY_BAR),
                                       (78, 91, "미래 78~91일", ORANGE)]),
        ("새 매장", TOP + 1.75, [(71, 77, "워밍업", GRAY_BAR), (78, 91, "78~91일", GREEN)]),
        ("보류 매장", TOP + 2.4, [(71, 77, "워밍업", GRAY_BAR), (78, 91, "78~91일", GREEN)]),
    ]
    for name, y, segs in rows:
        add_text(s, LEFT, y, 1.8, 0.5, [name], size=13, anchor=MSO_ANCHOR.MIDDLE)
        for seg in segs:
            bar(y, *seg)
    for day in (1, 49, 70, 91):
        add_text(s, x0 + (day - 1 if day == 1 else day) * scale - 0.35, TOP + 0.05, 0.7, 0.3, [f"{day}일"], size=11,
                 color=MUTED, align=PP_ALIGN.CENTER)
    add_text(s, LEFT, TOP + 3.03, CONTENT_W, 0.69, [
        "개발 중 미래 기간과 새 매장(eval)의 결과를 확인한 뒤 정책 구조를 수정했다.",
        "최종 실험의 RL 설정은 학습 매장의 검증 기간에서 골랐다. 보류 매장(val)은 최종 실험의 설계·튜닝에 쓰지 않았다."],
        size=13, space_before=3)
    add_table(s, LEFT, TOP + 3.82, [2.6, 2.6, 3.4, 3.5], [
        ["평가 구간", "매장", "학습 데이터", "용도"],
        ["검증 기간 (57~70일)", "train 627개", "1~49일", "알고리즘 · 학습 설정 선택"],
        ["미래 기간(학습 매장)", "train 627개 (학습 매장)", "1~70일 재학습", "최종 결과: 시간 일반화"],
        ["새 매장(eval)", "eval 135개, 학습 미사용", "1~70일 재학습", "최종 결과: 매장 일반화"],
        ["보류 매장(val)", "val 136개, 학습 미사용", "1~70일 재학습", "최종 평가 · 매장 일반화"],
    ], size=12.5, align=["l", "l", "l", "l"], row_h=0.30)


def setup_slide(d):
    s = d.slide("평가 지표와 실행 환경", "512개 평가 시나리오 · 학습 시드 5개 · CPU 실행 환경")
    bands = [
        ("평가 지표", ["주 지표는 평균 14일 총비용이다. 평가 시나리오마다 6개 비용을 모두 더한 뒤 512개 시나리오의 평균을 낸다.",
                   "비용 차이 = RL − 비교 정책(음수가 유리). 절감률(%) = 100 × (비교 정책 − RL) / 비교 정책."]),
        ("공정한 비교", ["평가 시나리오 512개를 시드 43으로 한 번 추출해 모든 정책이 공유, 같은 시나리오에는 같은 수요 노이즈"
                    "(common random numbers) 사용",
                    "학습 시드 5개(42~46)의 평균과 Welch 95% 신뢰구간, 비교마다 개별 구간(다중 비교 보정 없음)"]),
        ("실행 환경", ["학습과 평가는 모두 CPU(AMD EPYC 74F3)에서 실행했다.",
                      "Python 3.12 · PyTorch 2.15 (CPU) · Gymnasium · scikit-learn, 단위·회귀 테스트 61개"]),
    ]
    heights = (1.4, 1.4, 1.4)
    y = TOP
    for (head, items), h in zip(bands, heights):
        add_box(s, LEFT, y, CONTENT_W, h)
        add_text(s, LEFT + 0.25, y, 1.9, h, [head], size=18, color=GREEN, anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, 2.85, y, 9.7, h, bullets(items, size=14), space_before=4, anchor=MSO_ANCHOR.MIDDLE)
        y += h + 0.2


def main_result_slide(d):
    s = d.slide("최종 평가 · 같은 78~91일에 매장군을 바꿔 비교",
                "1~70일로 재학습한 정책의 평균 14일 총비용. 각 매장군에서 정책들이 같은 512개 시나리오를 공유했다.")
    rows = [
        ["환경", "평가 매장군", "RL 정책", "RL 비용 (SD)", "GBDT Shelf-Aware (SD)", "절감률", "튜닝 휴리스틱"],
        ["v0", "미래 기간(학습 매장)", "GRPO", "431.76 (3.15)", "437.98 (7.89)", "1.4%", "474.18"],
        ["v0", "새 매장(eval)", "GRPO", "428.64 (5.31)", "428.85 (6.80)", "0.0%", "475.93"],
        ["v0", "보류 매장(val)", "GRPO", "414.51 (3.74)", "418.01 (6.69)", "0.8%", "456.83"],
        ["v1", "미래 기간(학습 매장)", "RLOO-PPO", "735.30 (5.93)", "757.53 (9.52)", "2.9%", "849.81"],
        ["v1", "새 매장(eval)", "RLOO-PPO", "740.57 (3.55)", "766.77 (9.17)", "3.4%", "851.60"],
        ["v1", "보류 매장(val)", "RLOO-PPO", "709.01 (2.41)", "733.20 (3.96)", "3.3%", "808.03"],
        ["v2", "미래 기간(학습 매장)", "RLOO-PPO", "699.04 (3.72)", "732.77 (6.12)", "4.6%", "802.98"],
        ["v2", "새 매장(eval)", "RLOO-PPO", "701.03 (4.40)", "744.74 (6.60)", "5.9%", "811.63"],
        ["v2", "보류 매장(val)", "RLOO-PPO", "671.97 (5.46)", "712.12 (3.73)", "5.6%", "767.88"],
    ]
    add_table(s, LEFT, TOP, [0.68, 2.35, 1.55, 1.92, 2.55, 1.1, 1.98], rows, size=12.5,
              align=["l", "l", "l", "r", "r", "r", "r"], row_h=0.405)
    add_text(s, LEFT, TOP + 4.29, CONTENT_W, 1.03, bullets([
        "RL 정책은 프리셋별 검증 기간(57~70일) 평균으로 골랐다. 괄호는 학습 시드 5개의 표준편차(SD)다.",
        "절감률은 GBDT Shelf-Aware 대비 값이다. 튜닝 휴리스틱은 학습 기간에서 각각 튜닝한 두 CBS 중 해당 평가 구간의 낮은 비용이다.",
    ], size=13), space_before=4)


def v2_chart_slide(d):
    s = d.slide("v2 정책별 비용과 GBDT Shelf-Aware 대비 차이",
                "막대는 검증 기간·미래 기간·새 매장의 정책별 평균 비용이다. 보류 매장(val) 결과는 오른쪽에 함께 표시했다.")
    series = [
        ("Hindsight Oracle", (326.45, 369.41, 371.05)),
        ("RLOO-PPO", (627.24, 699.04, 701.03)),
        ("GRPO", (631.32, 709.04, 708.60)),
        ("GBDT Shelf-Aware", (669.88, 732.77, 744.74)),
        ("튜닝 휴리스틱", (718.50, 802.98, 811.63)),
        ("기본 CBS", (861.69, 1006.48, 991.12)),
    ]
    colors = [RGBColor(0x5B, 0x66, 0x70), ORANGE, LIGHT_ORANGE, BLUE, RGBColor(0x8F, 0xB8, 0xDC), GRAY_BAR]
    chart = bar_chart(s, LEFT, TOP - 0.1, 7.6, 5.3, ["검증 기간", "미래 기간", "새 매장"], series, colors,
                      number_format="0", gap=70, size=11, label_size=9, value_min=0)
    pairs = []
    for period, pair, diff in (("검증 기간", "627.24 vs 669.88", "−42.6 [−51.1, −34.2]"),
                               ("미래 기간", "699.04 vs 732.77", "−33.7 [−41.4, −26.1]"),
                               ("새 매장", "701.03 vs 744.74", "−43.7 [−52.1, −35.3]"),
                               ("보류 매장(val)", "671.97 vs 712.12", "−40.1 [−47.1, −33.2]")):
        pairs += bullets([f"{period}: {pair}"], size=13) + bullets([f"차이 {diff}"], level=1, size=13, space_before=1)
    add_text(s, 8.4, TOP, 4.3, 5.3, [
        {"text": "RLOO-PPO vs GBDT Shelf-Aware", "size": 15, "color": GREEN},
        *pairs,
        {"text": "Hindsight Oracle과의 차이", "size": 15, "color": GREEN, "space_before": 14},
        *bullets(["미래 수요를 아는 MILP 계획의 재생 비용",
                  "RLOO-PPO vs Hindsight Oracle: 검증 기간 627.24 vs 326.45, 차이 300.8. 미래 기간 699.04 vs 369.41, 차이 329.6",
                  "검증 기간 차이 300.8 중 185.3(61.6%)이 품절비: RLOO-PPO vs Hindsight Oracle 384.77 vs 199.51"], size=13),
    ], space_before=5)


def ci_slide(d):
    s = d.slide("RL과 GBDT Shelf-Aware의 비용 차이",
                "학습 시드 5개, RL − GBDT Shelf-Aware 비용의 Welch 95% 구간(GBDT Shelf-Aware도 시드별 재학습). 음수는 RL 비용이 낮음")
    add_picture(s, ROOT / "docs" / "report" / "fig_seed_ci.png", LEFT, TOP - 0.1, h=5.25)
    add_text(s, 6.15, TOP - 0.1, 6.55, 0.35, ["v2 알고리즘별 RL − GBDT Shelf-Aware"], size=14, color=GREEN)
    rows = [
        ["알고리즘", "검증 기간", "미래 기간", "새 매장", "보류 매장"],
        ["RLOO-PPO", "−42.6\n[−51.1, −34.2]", "−33.7\n[−41.4, −26.1]", "−43.7\n[−52.1, −35.3]", "−40.1\n[−47.1, −33.2]"],
        ["GRPO", "−38.6\n[−45.3, −31.8]", "−23.7\n[−34.2, −13.3]", "−36.1\n[−45.4, −26.9]", "−36.4\n[−43.4, −29.3]"],
        ["PPO-GAE", "−15.5\n[−26.6, −4.5]", "+16.8\n[−11.1, +44.7]", "+3.1\n[−19.4, +25.7]", "+0.7\n[−19.4, +20.7]"],
        ["PPO-MC", "−15.4\n[−24.4, −6.5]", "−4.5\n[−16.4, +7.4]", "−15.1\n[−27.9, −2.3]", "−13.7\n[−24.0, −3.4]"],
        ["Double DQN", "+24.3\n[+10.3, +38.4]", "+43.1\n[+16.6, +69.7]", "+40.0\n[+16.5, +63.6]", "+31.2\n[+9.8, +52.6]"],
        ["A2C", "+14.9\n[+1.0, +28.7]", "+59.8\n[+18.9, +100.7]", "+55.2\n[+15.4, +95.0]", "+45.4\n[+6.5, +84.4]"],
    ]
    best, second = rank_cells(rows, cols=(1, 2, 3, 4))
    add_table(s, 6.15, TOP + 0.3, [1.15, 1.35, 1.35, 1.35, 1.35], rows, size=11, align=["l", "c", "c", "c", "c"],
              row_h=0.48, bold_cells=best, underline_cells=second)
    add_text(s, 6.15, TOP + 3.75, 6.55, 1.6, bullets([
        "v1·v2의 최종 평가 6개 비교에서 RLOO-PPO 비용 차이의 95% 구간 상한은 모두 0 미만",
        "GRPO의 v1 미래 기간은 −11.4 [−23.4, +0.6]으로 비용 우위가 불확실",
        "v0: RLOO-PPO · GRPO의 모든 구간이 0 포함",
        "표는 학습 시드 기준 개별 Welch 구간이다. 매장과 시드 재표집 결과는 24쪽 참조.",
    ], size=12), space_before=3)


def v2_future_trials():
    """Seed-level results shared by the policy and cost breakdown slides."""
    path = ROOT / "docs/results/main-20261208/all_trials.csv"
    models = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            stage = row["phase"], row["preset"], row["stage"]
            if stage == ("refit_70", "v2", "final") and row["collections"] in ("0", "750"):
                models[row["model"]].append(row)
    return models


def cost_difference(trials, reference, field):
    values = [float(row[field]) for row in trials]
    baseline = [float(row[field]) for row in reference]
    interval = stats.ttest_ind(values, baseline, equal_var=False).confidence_interval()
    return f"{mean(values) - mean(baseline):+.1f} [{interval.low:+.1f}, {interval.high:+.1f}]".replace("-", "−")


def algo_compare_slide(d):
    s = d.slide("용량 초과비는 여섯 정책 모두 줄었고, 품절비 차이는 컸다",
                "v2 미래 기간(78~91일, 학습 매장) · 14일 평균 비용 차이(각 정책 − GBDT Shelf-Aware). "
                "대괄호는 고정된 512개 시나리오에서 학습 시드 5개의 변동을 반영한 개별 Welch 95% 신뢰구간이다.")
    trials = v2_future_trials()
    baseline = trials["ml_gbdt_shelf_aware"]
    policies = [("RLOO-PPO", "rl_rloo_ppo"), ("GRPO", "rl_grpo"), ("PPO-MC", "rl_ppo_mc"),
                ("PPO-GAE", "rl_ppo_gae"), ("Double DQN", "rl_dqn"), ("A2C", "rl_a2c")]
    fields = ["mean_cost", "mean_overflow_cost", "mean_shortage_cost"]
    rows = [["정책", "총비용 차이", "용량 초과비 차이", "품절비 차이"]]
    for name, model in policies:
        rows.append([name, *(cost_difference(trials[model], baseline, field) for field in fields)])
    add_table(s, LEFT, TOP, [2.05, 3.36, 3.36, 3.36], rows, size=15, row_h=0.44, align=["l", "r", "r", "r"])
    add_text(s, LEFT, TOP + 3.39, CONTENT_W, 1.9, [
        {"text": "PPO-GAE는 품절비 차이가 커졌고, A2C와 Double DQN은 더 자주 발주했다", "size": 16, "color": GREEN},
        *bullets([
            "PPO-GAE의 총비용 차이는 검증 기간 −15.5에서 미래 기간 +16.8로, 품절비 차이는 +17.0 [+5.4, +28.6]에서 +62.0으로 바뀌었다. 학습 자료와 평가 기간이 함께 달라졌고, 미래 기간 총비용 차이의 구간은 0을 포함한다.",
            "A2C와 Double DQN은 14일 동안 각각 11.24회, 9.98회 발주했다(GBDT 9.21회). 고정 발주비도 각각 +24.4 [+15.9, +32.8], +9.2 [+1.8, +16.7] 높았다.",
        ], size=14),
    ], space_before=5)


def curves_slide(d):
    s = d.slide("수집 750회까지의 학습 곡선",
                "PPO 계열 4종은 이 실행에서 관측한 시점 중 마지막인 750회에서 검증 비용이 가장 낮았다. 음영은 시드 간 표준편차다.")
    add_picture(s, ROOT / "docs" / "report" / "fig_learning_curves.png", LEFT, TOP, w=CONTENT_W)
    add_text(s, LEFT, TOP + 4.45, CONTENT_W, 0.8, bullets([
        "v2 PPO 계열 4종의 approximate KL divergence는 최대 0.0375~0.1563에서 학습 종료 시점 0.0016~0.0030으로, "
        "clip fraction은 최대 24.9~41.0%에서 1.5~3.2%로 감소(최대값이 가장 큰 알고리즘: PPO-GAE, 학습률 6e-3)",
    ], size=14))


def hparam_compare_slide(d):
    s = d.slide("v2 RLOO-PPO의 학습률과 그룹 크기 선택",
                "v2 RLOO-PPO, 수집 750회 시점 검증 기간 비용(학습 시드 3개 평균). "
                "같은 시나리오의 GBDT Shelf-Aware(학습 시드 5개)는 669.88")
    grid = [
        ["학습률 \\ 그룹 크기", "2", "4", "8", "16"],
        ["5e-4", "678.64", "663.47", "654.28", "670.45"],
        ["1.5e-3", "640.89", "628.61", "633.70", "650.24"],
        ["3e-3", "636.01", "625.87 (채택, 최저)", "631.62", "662.80"],
        ["6e-3", "633.28", "627.91", "630.95", "650.08"],
    ]
    cells = [(r, c) for r in range(1, 5) for c in range(1, 5)]
    values = {cell: float(grid[cell[0]][cell[1]].split()[0]) for cell in cells}
    lo, hi = min(values.values()), max(values.values())
    fills = {}
    for cell, v in values.items():
        t = (v - lo) / (hi - lo)  # 0 = lowest cost = darkest
        fills[cell] = RGBColor(int(0xC8 + 0x37 * t), int(0xE0 + 0x1F * t), int(0xCF + 0x30 * t))
    first, second = sorted(cells, key=values.get)[:2]
    add_table(s, LEFT, TOP, [2.5, 1.0, 1.75, 1.0, 1.0], grid, size=13, align=["l", "c", "c", "c", "c"], row_h=0.6,
              fills=fills, bold_cells={first}, underline_cells={second})
    add_text(s, LEFT, TOP + 3.25, 7.25, 1.5, bullets([
        "굵은 글씨는 최저 비용, 밑줄은 두 번째. 진한 칸일수록 비용이 낮음",
        "채택 조합(3e-3, 그룹 크기 4)은 최저 비용이며 탐색 범위의 안쪽에 위치",
        "학습률과 그룹 크기 외의 값(clip, entropy, 학습량)은 고정",
    ], size=14), space_before=5)
    add_text(s, 8.2, TOP, 4.5, 5.2, [
        {"text": "해석", "size": 17, "color": GREEN},
        *bullets([
            head_body("학습률", "그룹 크기 4에서 학습률 5e-4의 비용은 663.47, 3e-3의 비용은 625.87이었다."),
            head_body("그룹 크기", "한 회차는 64개 에피소드다. 그룹 크기 16이면 시나리오를 네 번 뽑고, 4이면 열여섯 번 뽑는다."),
            head_body("선택 범위", "625.87은 설정 선택에 쓴 학습 시드 3개의 평균이다. 최종 평가에는 선택한 설정을 고정했다."),
        ], size=13.5),
    ], space_before=8)


def ablation_slide(d):
    s = d.slide("환경 요인 비교 · 용량 제약을 더한 경우의 비용 차이",
                "검증 기간 비용, 모든 단계 학습 시드 5개 · RL 6종. 단계마다 평균 비용이 가장 낮은 RL을 최고 RL로 선택")
    # Explicit breaks keep each chart label split at a word boundary.
    steps = ["v0", "+ 수요 노이즈", "+ 고정 발주비만", "+ 용량만", "+ 고정\n발주비·용량", "+ 유통기한·\nLIFO (v1)",
             "+ promo_flag\n(v2)"]
    rl = (368.29, 379.45, 490.95, 421.40, 534.38, 663.44, 627.24)
    gbdt = (366.77, 383.26, 490.26, 444.18, 560.37, 694.78, 669.88)
    bar_chart(s, LEFT, TOP - 0.15, 7.75, 2.75, steps, [("최고 RL", rl), ("GBDT Shelf-Aware", gbdt)], [ORANGE, BLUE],
              number_format="0", gap=50, size=10, label_size=8.5, value_min=0)
    rows = [
        ["단계 (더한 요소)", "최고 RL (알고리즘)", "GBDT Shelf-Aware", "최고 RL − GBDT Shelf-Aware"],
        ["v0 (결정론적 수요)", "368.29 (GRPO)", "366.77", "+1.5 [−4.2, +7.2]"],
        ["+ 수요 노이즈", "379.45 (RLOO-PPO)", "383.26", "−3.8 [−8.4, +0.7]"],
        ["+ 고정 발주비만", "490.95 (GRPO)", "490.26", "+0.7 [−8.4, +9.8]"],
        ["+ 용량만", "421.40 (GRPO)", "444.18", "−22.8 [−26.2, −19.4]"],
        ["+ 고정 발주비 · 용량", "534.38 (RLOO-PPO)", "560.37", "−26.0 [−30.2, −21.8]"],
        ["+ 유통기한 · LIFO (v1)", "663.44 (RLOO-PPO)", "694.78", "−31.3 [−45.2, −17.5]"],
        ["+ promo_flag (v2)", "627.24 (RLOO-PPO)", "669.88", "−42.6 [−51.1, −34.2]"],
    ]
    add_table(s, LEFT, TOP + 2.65, [1.9, 1.75, 1.5, 2.6], rows, size=11.5, row_h=0.31)
    add_text(s, 8.65, TOP, 4.05, 5.3, [
        {"text": "단계 구성", "size": 15, "color": GREEN},
        *bullets([
            "\"+ 고정 발주비만\"과 \"+ 용량만\"은 모두 \"+ 수요 노이즈\"에서 출발한 별도 단계(누적 아님)",
            "차이는 Welch 95% 구간",
        ], size=13),
        {"text": "해석", "size": 15, "color": GREEN, "space_before": 14},
        *bullets([
            head_body("동일 정책 비교", "RLOO-PPO를 고정하면 GBDT Shelf-Aware와의 차이는 고정 발주비만 더했을 때 +6.5 [−1.6, +14.7], 용량 제약만 더했을 때 −22.5 [−25.6, −19.3]이다."),
            head_body("해석", "고정 발주비가 있어도 GBDT는 최소 발주량 규칙으로 발주를 묶을 수 있다. RL의 비용 절감이 뚜렷했던 조건은 용량 제약을 더한 경우였다."),
        ], size=13),
    ], space_before=6)


def behavior_slide(d):
    s = d.slide("RLOO-PPO의 미래 기간 절감액은 어디서 나왔나",
                "v2 미래 기간(78~91일, 학습 매장) · 왼쪽은 14일 평균 비용, 오른쪽은 RLOO-PPO − GBDT Shelf-Aware와 학습 시드 5개의 Welch 95% 신뢰구간이다.")
    trials = v2_future_trials()
    rl, gbdt = trials["rl_rloo_ppo"], trials["ml_gbdt_shelf_aware"]
    components = [("품절비", "mean_shortage_cost"), ("재고 보유비", "mean_holding_cost"), ("폐기비", "mean_spoilage_cost"),
                  ("고정 발주비", "mean_order_cost"), ("용량 초과비", "mean_overflow_cost"), ("판촉비", "mean_promo_cost")]
    series = [(name, [mean(float(row[field]) for row in group) for _, field in components])
              for name, group in (("RLOO-PPO", rl), ("GBDT Shelf-Aware", gbdt))]
    bar_chart(s, LEFT, TOP - 0.1, 6.45, 5.15, [name for name, _ in components], series, [ORANGE, BLUE],
              number_format="0.0", gap=60, size=11, label_size=9, value_min=0)
    rows = [["항목", "14일 평균 비용 차이 [95% 구간]"]]
    for name, field in [("총비용", "mean_cost"), *components]:
        rows.append([name, cost_difference(rl, gbdt, field)])
    add_table(s, 7.35, TOP, [1.60, 3.78], rows, size=12.5, align=["l", "r"], row_h=0.33)
    add_text(s, 7.35, TOP + 2.85, 5.38, 2.45, bullets([
        "14일 평균 발주는 8.4회 대 9.2회였다(RLOO-PPO, GBDT 순). 일평균 기본 수요 6 이하에서는 5.60회 대 7.18회, 1회 발주량은 11.1 대 7.8이었다.",
        "고수요 41개 사례에서 발주 횟수는 11.95회 대 11.93회였다. 발주 가능일 2,460일 중 상한 40개 발주는 1,096일(44.6%) 대 1,615일(65.7%), 회당 발주량은 34.4 대 35.6이었다.",
    ], size=13), space_before=7)


def robustness_slide(d):
    s = d.slide("학습량과 시드 수에 따른 v2 결과",
                "수집 750회·학습 시드 5개를 기준으로, 수집 회차와 학습률 스케줄을 함께 늘린 실험 및 시드를 늘린 실험을 각각 비교했다.")
    add_text(s, LEFT, TOP, 6.0, 0.4, ["수집 750 → 1500회 (v2 검증 기간)"], size=16, color=GREEN)
    rows = [
        ["v2 알고리즘", "750", "1500", "1500 − 750"],
        ["RLOO-PPO", "627.24", "617.60", "−9.6 [−17.5, −1.8]"],
        ["GRPO", "631.32", "622.56", "−8.8 [−16.2, −1.3]"],
        ["PPO-GAE", "654.35", "649.15", "−5.2 [−19.4, +9.0]"],
        ["PPO-MC", "654.46", "644.87", "−9.6 [−19.0, −0.1]"],
        ["Double DQN", "694.22", "690.32", "−3.9 [−19.9, +12.1]"],
        ["A2C", "684.76", "693.16", "+8.4 [−40.8, +57.6]"],
    ]
    # Per column (750, 1500): lowest cost bold, second underlined.
    best, second = rank_cells(rows, cols=(1, 2))
    add_table(s, LEFT, TOP + 0.5, [1.7, 1.15, 1.15, 2.0], rows, size=12.5, row_h=0.36, bold_cells=best,
              underline_cells=second)
    add_text(s, LEFT, TOP + 3.2, 6.0, 2.0, bullets([
        "PPO 계열 4종 × 프리셋 3개에서 수집 1500회의 검증 비용이 750회보다 낮았다. 12개 조합의 평균 절감률은 1.7%였다.",
        "두 학습량 모두에서 프리셋별 상위 두 정책은 RLOO-PPO와 GRPO였다.",
        "수집 1500회에서 RLOO-PPO − GBDT Shelf-Aware 차이 확대: v2 미래 기간 −33.7 → −37.5 [−51.7, −23.3]",
    ], size=13), space_before=5)
    add_text(s, 6.9, TOP, 5.8, 0.4, ["학습 시드 5개 → 15개 (v2 비용 차이)"], size=16, color=GREEN)
    add_table(s, 6.9, TOP + 0.5, [1.5, 2.15, 2.15], [
        ["구간", "시드 42~46", "시드 42~56"],
        ["검증 기간", "−42.6 [−51.1, −34.2]", "−41.6 [−44.9, −38.3]"],
        ["미래 기간", "−33.7 [−41.4, −26.1]", "−38.9 [−44.3, −33.5]"],
        ["새 매장", "−43.7 [−52.1, −35.3]", "−42.1 [−46.5, −37.6]"],
        ["보류 매장", "−40.1 [−47.1, −33.2]", "−43.0 [−46.8, −39.2]"],
    ], size=12.5, align=["l", "r", "r"], row_h=0.36)
    add_text(s, 6.9, TOP + 2.5, 5.8, 2.7, bullets([
        "값은 RLOO-PPO − GBDT Shelf-Aware와 Welch 95% 구간",
        "부호와 크기는 거의 같고 구간이 좁아짐",
        "주요 결과 표는 학습 시드 42~46 결과 유지",
    ], size=13), space_before=5)


def checks_slide(d):
    s = d.slide("유통기한이 임박한 재고가 있을 때 두 정책은 얼마나 판촉했나",
                "v2 검증 기간(57~70일, 학습 매장) · 학습 시드 5개. 왼쪽은 관측된 행동, 오른쪽은 판촉 가정과 정책 구조를 바꾼 결과다.")
    add_text(s, LEFT, TOP, 5.7, 0.4, ["만료 임박 재고와 판촉 실행률"], size=17, color=GREEN)
    add_table(s, LEFT, TOP + 0.58, [2.32, 1.36, 2.02], [
        ["당일 재고 상태", "RLOO-PPO", "GBDT Shelf-Aware"],
        ["만료 임박 재고 있음", "53.1%", "52.4%"],
        ["만료 임박 재고 없음", "0.2%", "0.0%"],
    ], size=13.5, align=["l", "r", "r"], row_h=0.50)
    add_text(s, LEFT, TOP + 2.34, 5.7, 2.67, [
        "두 정책 모두 만료 임박 재고가 있는 날에 판촉을 집중했다.",
        "각 정책이 경험한 상태에서 2~14일차의 조건별 판촉 실행률을 구하고, 날짜별 비율을 같은 비중으로 평균했다. 이 비율에는 신뢰구간을 산출하지 않았다.",
        "검증 기간의 판촉비 차이(RLOO-PPO − GBDT Shelf-Aware)는 −2.5 [−8.6, +3.7]이었다.",
    ], size=14, space_before=8)
    right = 6.82
    add_text(s, right, TOP, 5.9, 0.4, ["판촉 가정을 바꾼 경우"], size=17, color=GREEN)
    add_table(s, right, TOP + 0.58, [2.70, 3.20], [
        ["수요 증가 효과·감쇠 설정", "RLOO-PPO − GBDT [95% 구간]"],
        ["기본 설정", "−42.6 [−51.1, −34.2]"],
        ["수요 증가 효과 ×0.5", "−38.6 [−45.6, −31.6]"],
        ["수요 증가 효과 ×1.5", "−46.3 [−52.9, −39.7]"],
        ["과거 행사일 감쇠 0", "−37.2 [−44.0, −30.5]"],
        ["과거 행사일 감쇠 1", "−43.5 [−50.6, −36.5]"],
    ], size=13, align=["l", "r"], row_h=0.40)
    add_text(s, right, TOP + 3.14, 5.9, 0.48, ["발주 기준점을 없앤 경우"], size=16, color=GREEN)
    add_text(s, right, TOP + 3.72, 5.9, 1.60, [
        "발주 기준점이 없는 정책의 비용은 GBDT 대비 −38.9 [−48.0, −29.8], 기본 RLOO-PPO 대비 +3.7 [−6.2, +13.6]이었다. 정책 구조도 함께 달라져 기준점 자체의 효과는 불확실하다.",
    ], size=14)


def v1_controls_slide(d):
    s = d.slide("v1 대조 실험 · 묶음 수집과 추가 기간 평가", "각 실험에서 함께 실행한 정책끼리 비교했다. 평가마다 시나리오 512개, 학습 시드 5개를 사용했다.")
    right = 6.83
    add_text(s, LEFT, TOP, 5.7, 0.4, ["묶음 수집 · 검증 기간 57~70일"], size=17, color=GREEN)
    add_text(s, LEFT, TOP + 0.52, 5.7, 0.78, [
        "각 PPO의 어드밴티지 계산과 업데이트 규칙을 유지했다. 같은 시나리오·수요 노이즈로 에피소드 8개씩 수집한 경우와 기본 수집을 비교했다.",
    ], size=14)
    add_table(s, LEFT, TOP + 1.52, [1.45, 1.0, 1.0, 2.25], [
        ["정책", "기본 비용", "묶음 비용", "묶음 − 기본 [Welch 95%]"],
        ["PPO-GAE", "682.2", "692.4", "+10.2 [+3.9, +16.4]"],
        ["PPO-MC", "692.7", "705.0", "+12.3 [−2.3, +26.8]"],
    ], size=11.5, align=["l", "r", "r", "r"], row_h=0.46)
    add_text(s, LEFT, TOP + 3.08, 5.7, 1.58, [
        "묶음 수집 후 PPO-GAE의 비용은 10.2 늘었고, PPO-MC의 변화는 불확실했다. 같은 방식으로 수집한 RLOO-PPO의 비용은 668.0으로, 묶음 PPO-GAE보다 24.4 낮았다.",
        "같은 그룹의 다른 에피소드에서 기준값을 구하는 방식이 이득에 기여했을 수 있다. 이 실험은 그 효과만 따로 측정하지 않았다.",
    ], size=13.5, space_before=5)

    add_text(s, right, TOP, 5.7, 0.4, ["추가 기간 평가 · 43~56일"], size=17, color=GREEN)
    add_text(s, right, TOP + 0.52, 5.7, 0.78, [
        "1~35일 자료로 학습한 정책을 학습 매장 311곳의 43~56일에 평가했다. GBDT Shelf-Aware 비용은 686.5다.",
    ], size=14)
    add_table(s, right, TOP + 1.52, [1.4, 1.0, 1.25, 2.05], [
        ["정책", "평균 비용", "비용 차이", "95% 신뢰구간"],
        ["RLOO-PPO", "675.2", "−11.3", "[−25.7, +3.1]"],
        ["GRPO", "684.5", "−2.1", "[−15.4, +11.3]"],
    ], size=11.5, align=["l", "r", "r", "r"], row_h=0.46)
    add_text(s, right, TOP + 3.13, 5.7, 1.3, [
        "두 RL 정책 모두 평균 비용은 낮았다. 시드와 매장 변동을 함께 반영한 95% 신뢰구간은 0을 포함해 이 기간의 우위는 불확실하다.",
    ], size=14)

    add_text(s, LEFT, TOP + 4.97, CONTENT_W, 0.38, [
        {"runs": [("초기 학습률 1.5e-3 · 수집 750회   ", {}),
                  ("대조 실험 원자료", {"link": f"{REPO_URL}/tree/main/docs/results/v1-controls-20261208"})]},
    ], size=11.5, color=MUTED)


def discussion_slide(d):
    s = d.slide("결론 · RLOO-PPO가 비용을 줄인 조건과 한계", dark=True)
    blocks = [
        ("v2 보류 매장(val)에서 비용 5.6% 절감", [
            "최종 설계·튜닝에 쓰지 않은 보류 매장의 78~91일 평균 총비용은 RLOO-PPO 671.97, GBDT Shelf-Aware 712.12였다.",
            "같은 기간 학습 매장은 4.6%, 새 매장(eval)은 5.9% 낮았다. 두 집합은 개발 중에 이전 정책을 평가할 때도 사용했다.",
            "v1의 세 매장군에서는 2.9~3.4% 절감했고, v0의 우위는 불확실했다.",
        ]),
        ("무엇이 평균 비용을 낮췄나", [
            "v2 미래 기간(학습 매장)의 총비용 차이는 −33.7이었다. 용량 초과비 16.8, 고정 발주비 10.1, 폐기비 8.9가 줄었다.",
            "품절비 차이는 +2.8 [−13.9, +19.6]으로, 품절 감소가 절감을 설명한다는 근거는 약하다.",
        ]),
        ("고수요에서는 비용이 역전", [
            "v2 미래 기간의 고수요 시나리오 41개(8.0%)에서는 비용 차이가 +106.5 [+40.1, +172.9]였다.",
            "발주 가능일 중 상한 40개를 선택한 비율은 RLOO-PPO 44.6%, GBDT 65.7%였다. 두 정책 모두 거의 매일 발주했지만 수량이 달랐다.",
        ]),
        ("기간과 불확실성의 범위", [
            "별도 v1 추가 기간 평가(43~56일)에서는 −11.3 [−25.7, +3.1]이었다. 매장 변동까지 반영하면 우위는 불확실하다.",
            "v2 보류 매장에서는 비용 차이 −40.1의 95% 구간이 매장 125곳과 학습 시드를 함께 재표집해도 [−52.9, −27.9]였다. 평가 날짜는 고정했다.",
        ]),
    ]
    for i, (head, items) in enumerate(blocks):
        x, y = (LEFT, 6.73)[i % 2], (1.35, 4.2)[i // 2]
        add_box(s, x, y, 6.0, 2.7, fill=CARD_DARK)
        add_text(s, x + 0.2, y + 0.15, 5.6, 2.45, [{"text": head, "size": 17, "color": WHITE},
                                                 *bullets(items, size=13.5, color=WHITE)], space_before=6)


def contribution_slide(d):
    s = d.slide("팀원 기여와 공개 자료",
                "README의 명령으로 데이터 준비부터 전체 실험까지 재실행 가능")
    table = add_table(s, LEFT, TOP, [2.4, 9.7], [
        ["팀원", "기여 내용"],
        *([f"{name} ({student_number})", contribution] for student_number, name, contribution in TEAM_MEMBERS),
    ], size=14, align=["l", "l"], row_h=0.68)
    table.rows[0].height = Inches(0.5)
    add_text(s, LEFT, 4.55, 6.0, 0.4, ["공개 자료"], size=16, color=GREEN)
    items = [
        ("GitHub 저장소", [(REPO_URL, {})]),
        ("학습된 모델 90개", [("Release ", {}), (RELEASE_TAG, {"link": RELEASE_URL}),
                         (" (6개 알고리즘 × 3개 프리셋 × 학습 시드 5개, 1~70일 학습)", {})]),
        ("배포 모델 평가", [("README 평가 명령", {"link": f"{REPO_URL}#model-evaluation"}),
                          (" · v2 미래 기간의 학습 시드 42 비용 698.92 · 시드 5개 평균 699.04", {})]),
        ("상세 문서", [("docs/data.md · environment.md · training.md · experiments.md · results/main-20261208", {})]),
    ]
    for i, (head, runs) in enumerate(items):
        b = add_box(s, LEFT, 5.0 + i * 0.47, CONTENT_W, 0.4)
        box_text(b, [{"runs": [(head + "   ", {"color": GREEN}), *runs]}], size=14)
        if i == 0:
            b.click_action.hyperlink.address = REPO_URL


def references_slide(d):
    s = d.slide("용어와 참고문헌", "데이터와 알고리즘의 출처 · 비용과 신뢰구간의 원자료")
    add_text(s, LEFT, TOP, 5.35, 0.42, ["실험을 읽는 단위"], size=18, color=GREEN)
    add_text(s, LEFT, TOP + 0.63, 5.35, 4.65, bullets([
        head_body("시나리오", "매장 하나와 상품 하나의 연속 14일. 에피소드는 한 정책이 그 기간을 한 번 운영한 기록이다."),
        head_body("수집 회차", "학습 에피소드 64개를 모으는 단위다. 학습 시드가 바뀌면 별도 모델을 학습한다."),
        head_body("SD / 95% 신뢰구간", "SD는 학습 시드별 평균의 표준편차다. 비용 차이의 신뢰구간은 비교 조건에 따라 15쪽과 23쪽에 따로 표시했다."),
        head_body("정책 이름", "GBDT는 경사 부스팅 결정 트리, PPO는 근접 정책 최적화, RLOO는 그룹 내 나머지 표본의 평균을 이용하는 방식이다."),
    ], size=14), space_before=14)
    add_text(s, 6.55, TOP, 6.15, 0.42, ["데이터·방법·결과 원문"], size=18, color=GREEN)
    sources = [
        ("데이터", "Dingdong · FreshRetailNet-50K", "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K"),
        ("PPO", "Schulman 외 (2017) · Proximal Policy Optimization", "https://arxiv.org/abs/1707.06347"),
        ("GAE", "Schulman 외 (2016) · Generalized Advantage Estimation", "https://arxiv.org/abs/1506.02438"),
        ("Double DQN", "van Hasselt 외 (2016) · Double Q-learning", "https://arxiv.org/abs/1509.06461"),
        ("RLOO", "Ahmadian 외 (2024) · Back to Basics", "https://arxiv.org/abs/2402.14740"),
        ("GRPO", "Shao 외 (2024) · DeepSeekMath", "https://arxiv.org/abs/2402.03300"),
        ("주 결과", "시행별 비용·신뢰구간·발주 분석", f"{REPO_URL}/tree/main/docs/results/main-20261208"),
        ("v1 대조 실험", "묶음 수집·추가 기간 평가", f"{REPO_URL}/tree/main/docs/results/v1-controls-20261208"),
    ]
    for index, (label, title, url) in enumerate(sources):
        item = add_box(s, 6.55, TOP + 0.6 + index * 0.55, 6.15, 0.49)
        box_text(item, [{"runs": [(label + "   ", {"color": GREEN}), (title, {"link": url})]}], size=12.4)


def main():
    d = Deck()
    for build in (title_slide, topic_slide, pipeline_slide, data_slide, preprocessing_slide, mdp_slide, reward_slide,
                  baselines_slide, algorithms_slide, hparams_slide, split_slide, setup_slide, main_result_slide,
                  v2_chart_slide, ci_slide, algo_compare_slide, curves_slide, hparam_compare_slide, ablation_slide,
                  behavior_slide, robustness_slide, checks_slide, v1_controls_slide, discussion_slide,
                  contribution_slide, references_slide):
        build(d)
    d.save()


if __name__ == "__main__":
    main()
