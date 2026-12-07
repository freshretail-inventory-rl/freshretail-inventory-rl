"""Build the project report deck (docs/report/freshretail_inventory_rl.pptx) with python-pptx.

Numbers come from README.md, docs/experiments.md, docs/training.md and docs/results/*.
Bold marks only the lowest cost and underline the second lowest, ranked down one column (the hyperparameter
heatmap, one metric on a 2-D grid, is ranked as a whole); titles are the only other bold text.
Run from the repository root:
    python docs/report/plot_seed_ci.py
    python docs/report/plot_learning_curves.py
    python docs/report/build_deck.py
"""

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("freshretail_inventory_rl.pptx")
REPO_URL = "https://github.com/freshretail-inventory-rl/freshretail-inventory-rl"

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
            run = p.add_run()
            run.text = str(rows[r][c])
            bold = (r, c) in bold_cells  # rank 1 only
            style_run(run, size, bold, highlight.get((r, c), TEXT), underline=(r, c) in underline_cells)
    return table


def rank_cells(rows, cols):
    """Cells of the lowest and second-lowest cost in each column.
    Header row 0 is skipped; a cell's value is its first token, e.g. "630.54 (RLOO-PPO)"."""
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
        {"text": "팀원", "color": PALE, "size": 13},
        {"text": "학번  노승혁", "color": WHITE, "size": 17},
        {"text": "학번  이름", "color": WHITE, "size": 17},
        {"text": "학번  이름", "color": WHITE, "size": 17},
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
            head_body("목표", "14일 총비용 최소화. 보관·품절·폐기·고정 발주비·용량 초과·판촉 비용의 합"),
            head_body("데이터", "FreshRetailNet-50K의 실제 판매·품절 기록. 품절로 관측되지 않은 수요를 복원해 재생"),
            head_body("비교 대상", "수요 예측 후 규칙으로 발주하는 GBDT Shelf-Aware, 휴리스틱, 사후 최적 하한"),
        ], size=15),
    ], space_before=28)
    add_text(s, 6.9, TOP, 5.8, 0.75, [{"text": "강화학습 적용 이유", "color": GREEN, "size": 18},
                                    {"text": "오늘의 발주·판촉이 며칠 뒤의 재고와 비용을 바꾸는 순차 의사결정", "size": 14,
                                     "color": MUTED}], space_before=2)
    cards = [
        ("lead time 2일", "오늘 발주한 상품은 이틀 뒤 아침에 입고. 입고 전 이틀의 수요까지 고려해야 함"),
        ("유통기한 3일 (프리셋 v1·v2)", "입고 후 3일 안에 팔지 못한 재고는 1단위당 폐기 비용 12"),
        ("고정 발주비 12 · 용량 50", "발주를 묶으면 고정 발주비는 줄지만 재고가 늘어 보관·용량 초과 비용이 커지는 trade-off"),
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
        ("정책 학습", "RL 6종 · GBDT 3종\nCBS 휴리스틱\nHindsight Oracle"),
        ("평가", "검증 기간\n미래 기간 · 새 매장\n512개 시나리오"),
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
    add_text(s, LEFT, TOP + 2.75, CONTENT_W, 0.4, ["하루 진행 순서: 매장 하나 × 상품 하나 × 연속 14일 에피소드"], size=16,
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
        "발주는 1~12일째에만 가능하고 13~14일째는 입고·판매·비용 계산만 진행. 정책 하나를 여러 매장·상품이 공유",
        "같은 시나리오 ID와 seed로 초기 상태와 수요 경로를 재현. 모든 정책은 같은 시나리오와 같은 수요 노이즈로 평가",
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
    add_text(s, 7.05, TOP + 1.8, 5.65, 0.4, ["매장 분할: 도시별 층화, seed 42, 70% / 15% / 15%"], size=16,
             color=GREEN)
    add_table(s, 7.05, TOP + 2.3, [0.85, 0.95, 1.1, 2.75], [
        ["분할", "매장 수", "series 수", "사용 단계"],
        ["train", "627", "34,654", "학습 · 검증 기간 · 미래 기간"],
        ["val", "136", "7,824", "사용하지 않음"],
        ["eval", "135", "7,522", "새 매장 평가"],
    ], size=13, align=["l", "r", "r", "l"], row_h=0.42)


def preprocessing_slide(d):
    s = d.slide("전처리: 품절로 가려진 수요 복원",
                "품절 시간에는 관측 판매량이 실제 수요보다 작으므로, 시간대별 판매 비중으로 수요를 복원해 시뮬레이터에서 재생")
    steps = [
        ("원본 결합과 스케일 변환", ["train·eval 파일을 결합해 97일 패널 구성", "판매량 ×10 스케일 변환, 복원 후 정수화"]),
        ("품절 수요 복원", ["시간대 수요 비중 p_h(상품 대분류 × 주말 여부), 재고 가중치 c_h로 empirical Bayes 추정"]),
        ("α · b 선택", ["적합 기간 마지막 7일에 인위적 품절을 만들어 복원 오차(WAPE) 최저 조합 선택"]),
        ("판촉 lift 추정 (v2)", ["카테고리별 행사일 / 비행사일 판매량 비율, [1.10, 2.00]으로 제한"]),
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
        "1~49일 적합 재생 데이터에서 복원 수요가 관측 판매량보다 큰 행 42.1%",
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


def reward_slide(d):
    s = d.slide("Reward 설계: 일별 비용의 음수",
                "reward = −c_t / 100, 할인율 γ = 1이므로 에피소드 return은 14일 총비용의 음수에 비례")
    f = add_box(s, LEFT, TOP, CONTENT_W, 1.05)
    box_text(f, [{"text": "c_t = h·E_t + p·L_t + s·W_t + K·1[q_t > 0] + o·O_t + 1[m_t = 1]·(F + u·(S_old + φ·S_fresh))",
                  "size": 17, "align": PP_ALIGN.CENTER},
                 {"text": "E: 기말 재고 · L: 미충족 수요 · W: 폐기량 · q: 발주량 · O: 용량 초과량 · m: promo_flag · "
                          "S_old · S_fresh: 판촉일 판매량 중 전날 이전 입고분 · 당일 입고분",
                  "size": 12, "color": MUTED, "align": PP_ALIGN.CENTER}])
    add_table(s, LEFT, TOP + 1.35, [2.2, 2.5, 0.85, 0.85, 0.85], [
        ["계수", "의미", "v0", "v1", "v2"],
        ["h (holding)", "기말 재고 1단위", "1", "1", "1"],
        ["p (shortage)", "미충족 수요 1단위", "9", "9", "9"],
        ["s (spoilage)", "폐기 1단위", "0", "12", "12"],
        ["K (fixed order)", "발주한 날 1회", "0", "12", "12"],
        ["o (overflow)", "용량 50 초과 1단위", "0", "12", "12"],
        ["F (promo fixed)", "판촉한 날 1회", "0", "0", "2"],
        ["u (promo unit)", "판촉일 판매 1단위", "0", "0", "1.2"],
        ["φ", "당일 입고분에 대한 u 비율", "–", "–", "0.25"],
    ], size=13, align=["l", "l", "c", "c", "c"], row_h=0.37)
    add_text(s, 8.2, TOP + 1.35, 4.5, 0.4, ["프리셋별 환경 차이"], size=16, color=GREEN)
    add_text(s, 8.2, TOP + 1.8, 4.5, 3.5, bullets([
        head_body("v0", "결정론적 복원 수요, FIFO"),
        head_body("v1", "유통기한 3일, 고정 발주비 · 용량, 수요 노이즈 표준편차 0.15, "
                        "최신 입고분부터 팔리는 수요 비율(LIFO 비율) 0.75"),
        head_body("v2", "판촉 결정 추가. 판촉일에는 카테고리별로 수요가 늘고 LIFO 비율이 0.10으로 낮아짐"),
    ], size=13), space_before=8)


def baselines_slide(d):
    s = d.slide("비교 정책: 사후 최적 하한, 휴리스틱, predict-then-optimize",
                "모든 비교 정책의 설정은 학습 구간 자료로만 선택하고, 검증·평가 시나리오는 튜닝에 사용하지 않음")
    add_table(s, LEFT, TOP, [3.1, 6.2, 2.8], [
        ["정책", "방식", "역할"],
        ["Hindsight Oracle (MILP)", "14일 수요를 미리 알고 scipy MILP로 푼 최적해", "도달 불가능한 하한"],
        ["기본 CBS (capped base-stock)", "최근 비품절 판매량 × 3일치를 목표 재고로 발주, 상한 40", "기본 기준선"],
        ["Perishable CBS", "유통기한 코호트를 고려한 CBS", "휴리스틱"],
        ["튜닝 휴리스틱", "CBS · Perishable CBS의 목표 재고 배수를 학습 구간 시나리오로 선택", "휴리스틱"],
        ["GBDT Naive", "수요 quantile 회귀(τ = 0.90)로 목표 재고 결정", "예측 기반"],
        ["GBDT Tuned", "학습 구간에서 τ를 튜닝, 판촉 없음", "예측 기반"],
        ["GBDT Shelf-Aware", "3일 수요 quantile + 1일 median 예측, τ · 최소 발주량 · 판촉 기준 재고를 학습 구간 시나리오 48개로 튜닝",
         "주 비교 대상"],
    ], size=13, align=["l", "l", "l"], row_h=0.48, highlight={(7, 0): BLUE})
    add_text(s, LEFT, TOP + 4.25, CONTENT_W, 0.9, bullets([
        "GBDT Shelf-Aware는 HistGradientBoostingRegressor 두 개로 수요를 예측한 뒤 규칙으로 발주·판촉을 정하는 predict-then-optimize 방식",
    ], size=14))


def algorithms_slide(d):
    s = d.slide("RL 알고리즘 6종: advantage 추정 방식 비교",
                "policy gradient 5종은 정책 구조·학습량이 같고 advantage·critic·업데이트 규칙만 다름. Double DQN은 Q-network와 전용 설정")
    add_table(s, LEFT, TOP, [1.6, 5.75, 1.2, 2.05, 1.5], [
        ["알고리즘", "advantage · 타깃", "critic", "업데이트", "업데이트 1회당"],
        ["GRPO", "episode 총 reward − 같은 그룹 나머지 평균, 그룹 표준편차로 나눔", "없음", "PPO clip", "4 epoch"],
        ["RLOO-PPO", "발주 시점별 reward-to-go − 그룹 내 같은 시점 평균, 그룹 표준편차로 나눔", "없음", "PPO clip",
         "4 epoch"],
        ["PPO-GAE", "GAE (λ = 0.95)", "있음", "PPO clip", "4 epoch"],
        ["PPO-MC", "Monte Carlo reward-to-go − critic 가치", "있음", "PPO clip", "4 epoch"],
        ["A2C", "GAE (λ = 0.95)", "있음", "clip 없는 policy gradient", "2 epoch"],
        ["Double DQN", "online 네트워크가 고른 action을 target 네트워크로 평가한 TD 타깃", "Q-network", "Huber TD loss",
         "gradient step 8회"],
    ], size=12.5, align=["l", "l", "c", "l", "l"], row_h=0.5, highlight={(1, 0): ORANGE, (2, 0): ORANGE})
    add_text(s, LEFT, TOP + 3.75, 6.0, 0.4, ["그룹 기반 advantage (GRPO · RLOO-PPO)"], size=15, color=GREEN)
    add_text(s, LEFT, TOP + 4.15, 6.0, 1.2, bullets([
        "같은 시나리오 ID와 seed를 8번 반복해 모은 episode를 한 그룹으로 보고, 그룹 안의 비교로 critic을 대신함",
        "GRPO는 한 episode의 12개 발주 시점이 같은 advantage, RLOO-PPO는 시점마다 다른 advantage",
    ], size=13), space_before=5)
    add_text(s, 6.9, TOP + 3.75, 5.8, 0.4, ["정책 구조"], size=15, color=GREEN)
    add_text(s, 6.9, TOP + 4.15, 5.8, 1.2, bullets([
        "policy gradient: 발주 여부 gate + 수요 스케일에 맞춘 이산 Gaussian 발주량 분포, hidden size 128",
        "Double DQN: 발주량에 대해 오목한 이차 함수 형태의 Q-head",
    ], size=13), space_before=5)


def hparams_slide(d):
    s = d.slide("Hyperparameter: 6개 알고리즘 공통 설정",
                "learning rate 1.5e-3은 6개 알고리즘 공통, group size 8은 GRPO · RLOO-PPO에 적용. 최저 조합과의 차이 95% 구간이 0 포함")
    add_text(s, LEFT, TOP, 6.85, 0.4, ["공통 설정"], size=16, color=GREEN)
    add_table(s, LEFT, TOP + 0.5, [2.75, 4.1], [
        ["항목", "값"],
        ["학습량", "750 collections × 64 episodes"],
        ["hidden size · minibatch", "128 · 256"],
        ["learning rate", "1.5e-3 (Adam), cosine decay로 초기값의 8%까지"],
        ["entropy weight", "0.004 → 0.0006 선형 감소"],
        ["group size (GRPO · RLOO-PPO)", "8"],
        ["PPO clip · epoch", "0.2 · 4"],
        ["GAE λ · value weight", "0.95 · 0.5"],
        ["할인율 · reward scale", "1 · 1/100"],
        ["gradient clipping", "최대 norm 1.0"],
    ], size=13, align=["l", "l"], row_h=0.4)
    add_text(s, 7.75, TOP, 4.95, 0.4, ["Double DQN 전용 설정"], size=16, color=GREEN)
    add_table(s, 7.75, TOP + 0.5, [1.5, 3.45], [
        ["항목", "값"],
        ["replay buffer", "transition 100,000개"],
        ["ε-greedy", "0.5 → 0.02, 학습 처음 60% 동안 선형 감소"],
        ["target network", "soft update τ = 0.02"],
        ["gradient step", "collection당 8회"],
        ["learning rate", "cosine decay로 초기값의 10%까지"],
    ], size=13, align=["l", "l"], row_h=0.4)
    add_text(s, 7.75, TOP + 3.15, 4.95, 1.5, bullets([
        "collection: 현재 정책으로 episode 64개를 모은 뒤 정책을 한 번 업데이트하는 단위",
        "학습 seed 5개(42~46)로 각 설정을 독립 학습",
    ], size=13), space_before=6)


def split_slide(d):
    s = d.slide("학습·평가 구간: 설정은 검증 기간, 최종 결과는 미래 기간과 새 매장",
                "검증 기간에서 설정을 고정한 뒤 1~70일로 처음부터 재학습해 78~91일을 한 번 평가")
    x0, scale = LEFT + 1.9, 10.0 / 91  # inches per day

    def bar(row_y, start, end, label, fill):
        b = add_box(s, x0 + (start - 1) * scale, row_y, (end - start + 1) * scale, 0.62, fill=fill,
                    shape=MSO_SHAPE.RECTANGLE)
        box_text(b, [{"text": label, "size": 12, "color": TEXT if fill == GRAY_BAR else WHITE,
                      "align": PP_ALIGN.CENTER}], margin=0.02)

    rows = [
        ("1차 학습 · 검증", TOP + 0.55, [(1, 49, "학습 1~49일", LEAF), (50, 56, "워밍업", GRAY_BAR),
                                       (57, 70, "검증 57~70일", ORANGE)]),
        ("재학습 · 미래 기간", TOP + 1.45, [(1, 70, "재학습 1~70일", LEAF), (71, 77, "워밍업", GRAY_BAR),
                                        (78, 91, "미래 78~91일", ORANGE)]),
        ("새 매장", TOP + 2.35, [(71, 77, "워밍업", GRAY_BAR), (78, 91, "새 매장 78~91일", GREEN)]),
    ]
    for name, y, segs in rows:
        add_text(s, LEFT, y, 1.8, 0.62, [name], size=13, anchor=MSO_ANCHOR.MIDDLE)
        for seg in segs:
            bar(y, *seg)
    for day in (1, 49, 70, 91):
        add_text(s, x0 + (day - 1 if day == 1 else day) * scale - 0.35, TOP + 0.1, 0.7, 0.3, [f"{day}일"], size=11,
                 color=MUTED, align=PP_ALIGN.CENTER)
    add_text(s, LEFT, TOP + 3.15, 6.0, 0.3, ["워밍업 7일: 평가 시작 전 재고 상태 생성"], size=13)
    add_table(s, LEFT, TOP + 3.6, [2.6, 2.6, 3.4, 3.5], [
        ["평가 구간", "매장", "학습 데이터", "용도"],
        ["검증 기간 (57~70일)", "train 627개", "1~49일", "알고리즘 · hyperparameter 선택"],
        ["미래 기간 (78~91일)", "train 627개 (학습 매장)", "1~70일 재학습", "최종 결과: 시간 일반화"],
        ["새 매장 (78~91일)", "eval 135개, 학습 미사용", "1~70일 재학습", "최종 결과: 매장 일반화"],
    ], size=13, align=["l", "l", "l", "l"], row_h=0.4)


def setup_slide(d):
    s = d.slide("실험 셋업: 평가 지표와 실행 환경", "512개 평가 시나리오 · 학습 seed 5개 · CPU 실행 환경")
    bands = [
        ("평가 지표", ["시나리오 하나의 14일 총비용(6개 비용 항목의 합). 정책마다 평가 시나리오 512개의 평균, 낮을수록 좋음",
                   "절감률 = (비교 정책 비용 − 최고 RL 비용) / 비교 정책 비용. 비교 정책은 GBDT Shelf-Aware, 튜닝 휴리스틱"]),
        ("공정한 비교", ["평가 시나리오 512개를 seed 43으로 한 번 추출해 모든 정책이 공유, 같은 시나리오에는 같은 수요 난수"
                    "(common random numbers) 사용",
                    "학습 seed 5개(42~46)의 평균과 Welch 95% 신뢰구간"]),
        ("실행 환경", ["원 실험: Apple M5 8코어, 학습·평가 작업 256개, 총 4,702.6초 · 독립 재현: AMD Ryzen Threadripper PRO "
                   "3975WX, CPU 전용, 총 1,268.8초",
                   "독립 재현의 학습 없는 정책(Hindsight Oracle, CBS 2종, GBDT 3종) 비용은 원 실험과 소수점 둘째 자리까지 일치",
                   "Python 3.12 · PyTorch · Gymnasium · scikit-learn, 단위·회귀 테스트 58개"]),
    ]
    heights = (1.3, 1.3, 1.7)
    y = TOP
    for (head, items), h in zip(bands, heights):
        add_box(s, LEFT, y, CONTENT_W, h)
        add_text(s, LEFT + 0.25, y, 1.9, h, [head], size=18, color=GREEN, anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, 2.85, y, 9.7, h, bullets(items, size=14), space_before=4, anchor=MSO_ANCHOR.MIDDLE)
        y += h + 0.2


def main_result_slide(d):
    s = d.slide("주요 결과: v1·v2 모든 평가 구간에서 Oracle 제외 최저 비용은 RLOO-PPO",
                "v0에서는 최고 RL과 GBDT Shelf-Aware의 차이가 2% 이내. 값은 512개 시나리오 평균 비용(학습 seed 5개 평균)")
    rows = [
        ["프리셋 · 평가 구간", "Oracle", "최고 RL", "GBDT Shelf-Aware", "튜닝 휴리스틱", "기본 CBS",
         "GBDT Shelf-Aware 대비 절감", "튜닝 휴리스틱 대비 절감"],
        ["v0 검증 기간", "174.55", "371.84 (GRPO)", "366.36", "420.64", "616.44", "−1.5%", "11.6%"],
        ["v0 미래 기간", "226.08", "437.33 (GRPO)", "441.53", "474.18", "750.01", "1.0%", "7.8%"],
        ["v0 새 매장", "218.97", "432.51 (GRPO)", "433.75", "475.93", "731.49", "0.3%", "9.1%"],
        ["v1 검증 기간", "333.57", "665.51 (RLOO-PPO)", "694.37", "753.89", "861.69", "4.2%", "11.7%"],
        ["v1 미래 기간", "374.56", "745.40 (RLOO-PPO)", "759.94", "849.81", "1006.48", "1.9%", "12.3%"],
        ["v1 새 매장", "377.95", "746.41 (RLOO-PPO)", "769.41", "851.60", "991.12", "3.0%", "12.4%"],
        ["v2 검증 기간", "326.76", "630.54 (RLOO-PPO)", "672.55", "723.13", "861.69", "6.2%", "12.8%"],
        ["v2 미래 기간", "369.43", "714.34 (RLOO-PPO)", "733.38", "805.84", "1006.48", "2.6%", "11.4%"],
        ["v2 새 매장", "371.22", "715.90 (RLOO-PPO)", "744.23", "815.57", "991.12", "3.8%", "12.2%"],
    ]
    add_table(s, LEFT, TOP, [1.6, 0.9, 1.85, 1.95, 1.25, 1.05, 1.85, 1.68], rows, size=12.5,
              align=["l", "r", "r", "r", "r", "r", "r", "r"], row_h=0.4)
    add_text(s, LEFT, TOP + 4.3, CONTENT_W, 1.0, bullets([
        "최고 RL: 프리셋마다 검증 기간 비용이 가장 낮은 알고리즘(v0 GRPO, v1·v2 RLOO-PPO)",
        "튜닝 휴리스틱: 학습 구간에서 배수를 고른 CBS · Perishable CBS 중 비용이 낮은 정책",
        "기본 CBS는 판촉 미사용으로 v1 · v2 비용 동일",
    ], size=12.5), space_before=4)


def v2_chart_slide(d):
    s = d.slide("v2 평가 구간별 비용: 시간·매장 일반화",
                "RLOO-PPO는 검증 기간에서 고른 설정 그대로 미래 기간과 새 매장에서도 GBDT Shelf-Aware보다 비용이 낮음")
    series = [
        ("Hindsight Oracle", (326.76, 369.43, 371.22)),
        ("RLOO-PPO", (630.54, 714.34, 715.90)),
        ("GRPO", (641.34, 719.30, 721.45)),
        ("GBDT Shelf-Aware", (672.55, 733.38, 744.23)),
        ("튜닝 휴리스틱", (723.13, 805.84, 815.57)),
        ("기본 CBS", (861.69, 1006.48, 991.12)),
    ]
    colors = [RGBColor(0x5B, 0x66, 0x70), ORANGE, LIGHT_ORANGE, BLUE, RGBColor(0x8F, 0xB8, 0xDC), GRAY_BAR]
    chart = bar_chart(s, LEFT, TOP - 0.1, 8.0, 5.3, ["검증 기간", "미래 기간", "새 매장"], series, colors,
                      number_format="0", gap=70, size=11, label_size=9, value_min=0)
    add_text(s, 8.85, TOP + 0.3, 3.9, 5.0, [
        {"text": "RLOO-PPO vs GBDT Shelf-Aware", "size": 16, "color": GREEN},
        *bullets(["검증 기간: 630.54 vs 672.55, 차이 −42.0", "미래 기간: 714.34 vs 733.38, 차이 −19.0",
                  "새 매장: 715.90 vs 744.23, 차이 −28.3"], size=14),
        {"text": "Hindsight Oracle과의 차이", "size": 16, "color": GREEN, "space_before": 18},
        *bullets(["미래 수요를 아는 사후 하한",
                  "RLOO-PPO − Hindsight Oracle: 검증 기간 303.8, 미래 기간 344.9"], size=14),
    ], space_before=6)


def ci_slide(d):
    s = d.slide("Seed 신뢰구간: v1·v2에서 RL 비용이 GBDT Shelf-Aware보다 낮음",
                "독립 재현, 학습 seed 5개, RL − GBDT Shelf-Aware 비용의 Welch 95% 구간(GBDT Shelf-Aware도 seed별 재학습). 음수는 RL 비용이 낮음")
    add_picture(s, ROOT / "docs" / "report" / "fig_seed_ci.png", LEFT, TOP - 0.05, h=5.0)
    add_table(s, 7.0, TOP, [1.5, 2.1, 2.1], [
        ["프리셋 · 구간", "RLOO-PPO", "GRPO"],
        ["v2 검증 기간", "−37.9 [−47.4, −28.4]", "−27.6 [−36.8, −18.4]"],
        ["v2 미래 기간", "−18.4 [−36.4, −0.4]", "−9.8 [−18.9, −0.6]"],
        ["v2 새 매장", "−32.4 [−50.7, −14.1]", "−19.3 [−28.3, −10.4]"],
        ["v1 검증 기간", "−26.4 [−39.0, −13.8]", "−18.2 [−27.6, −8.8]"],
        ["v1 미래 기간", "−16.4 [−25.3, −7.5]", "−13.9 [−23.6, −4.1]"],
        ["v1 새 매장", "−23.0 [−32.0, −13.9]", "−21.8 [−30.8, −12.9]"],
        ["v0 검증 기간", "+9.2 [+3.7, +14.7]", "+4.8 [−0.9, +10.6]"],
        ["v0 미래 기간", "+2.2 [−3.3, +7.7]", "−6.7 [−10.1, −3.2]"],
        ["v0 새 매장", "+5.4 [−5.6, +16.3]", "−1.9 [−12.9, +9.0]"],
    ], size=12, align=["l", "r", "r"], row_h=0.36)
    add_text(s, 7.0, TOP + 3.85, 5.7, 1.4, bullets([
        "v1·v2의 RLOO-PPO · GRPO 12개 비교 모두 95% 구간 상한 0 미만",
        "상한이 0에 가장 가까운 v2 미래 기간: RLOO-PPO −0.4, GRPO −0.6",
        "v0 검증 기간: RLOO-PPO − GBDT Shelf-Aware = +9.2 [+3.7, +14.7]로 GBDT Shelf-Aware 비용이 낮음",
    ], size=12.5), space_before=4)


def algo_compare_slide(d):
    s = d.slide("알고리즘 비교: 그룹 기반 advantage가 가장 낮은 비용",
                "v2 검증 기간 평균 비용(학습 seed 5개). RLOO-PPO와 GRPO는 모든 프리셋에서 1·2위")
    cats = ["RLOO-PPO", "GRPO", "PPO-MC", "PPO-GAE", "GBDT Shelf-Aware", "Double DQN", "A2C"]
    vals = (630.5, 641.3, 658.3, 659.5, 672.6, 700.1, 1380.1)
    chart = bar_chart(s, LEFT, TOP - 0.1, 5.9, 5.2, cats, [("v2 검증 기간 비용", vals)], [LEAF], horizontal=True,
                      number_format="0.0", gap=45, legend=False, size=12, value_min=0)
    pts = chart.plots[0].series[0].points
    for i, color in ((0, ORANGE), (1, ORANGE), (4, BLUE)):
        pts[i].format.fill.solid()
        pts[i].format.fill.fore_color.rgb = color
    for i, attr in ((0, "bold"), (1, "underline")):
        label = pts[i].data_label
        label.position = XL_LABEL_POSITION.OUTSIDE_END
        label.font.size, label.font.name = Pt(11), FONT
        setattr(label.font, attr, True)
    add_text(s, 6.8, TOP, 5.9, 5.1, [
        {"text": "해석", "size": 17, "color": GREEN},
        *bullets([
            head_body("그룹 기반", "같은 시나리오를 8번 반복한 episode끼리 비교해 critic 없이 advantage를 계산"),
            head_body("v1 순서", "RLOO-PPO, GRPO, PPO-MC, PPO-GAE (665.51~695.13)"),
            head_body("v0 순서", "GRPO, RLOO-PPO, PPO-MC, PPO-GAE (371.84~386.53)"),
            head_body("A2C", "entropy가 2.19에서 0.04로 감소. A2C vs RLOO-PPO: seed 표준편차 136.45 vs 5.03, "
                             "평가 시 판촉 실행 비율 57.7% vs 14.7%"),
            head_body("Double DQN", "700.07 vs GBDT Shelf-Aware 672.55, 알고리즘별 hyperparameter 튜닝 없음"),
        ], size=14),
    ], space_before=8)


def curves_slide(d):
    s = d.slide("학습 곡선: policy gradient 4종 모두 750 collections에서 검증 비용 최저",
                "GRPO · RLOO-PPO · PPO-GAE · PPO-MC, 학습 seed 5개 평균 ± 표준편차")
    add_picture(s, ROOT / "docs" / "report" / "fig_learning_curves.png", LEFT, TOP, w=CONTENT_W)
    add_text(s, LEFT, TOP + 4.45, CONTENT_W, 0.8, bullets([
        "v2 학습 중 approximate KL divergence는 최대 0.031~0.038에서 학습 종료 시점 0.0011~0.0023으로, "
        "clip fraction은 최대 21~23%에서 1.2~2.2%로 감소",
    ], size=14))


def hparam_compare_slide(d):
    s = d.slide("Hyperparameter 비교: learning rate가 가장 큰 영향",
                "v2 RLOO-PPO, 750 collections 시점 검증 기간 비용(학습 seed 3개 평균). 같은 시나리오의 GBDT Shelf-Aware는 672.55")
    grid = [
        ["learning rate \\ group size", "2", "4", "8", "16"],
        ["5e-4", "679.4", "670.9", "658.9", "671.1"],
        ["1.5e-3", "642.4", "634.9", "637.1 (채택)", "655.3"],
        ["3e-3", "635.0", "627.4 (최저)", "633.8", "648.8"],
        ["6e-3", "639.5", "633.6", "631.9", "649.7"],
    ]
    cells = [(r, c) for r in range(1, 5) for c in range(1, 5)]
    values = {cell: float(grid[cell[0]][cell[1]].split()[0]) for cell in cells}
    lo, hi = min(values.values()), max(values.values())
    fills = {}
    for cell, v in values.items():
        t = (v - lo) / (hi - lo)  # 0 = lowest cost = darkest
        fills[cell] = RGBColor(int(0xC8 + 0x37 * t), int(0xE0 + 0x1F * t), int(0xCF + 0x30 * t))
    first, second = sorted(cells, key=values.get)[:2]
    add_table(s, LEFT, TOP, [2.5, 1.0, 1.3, 1.3, 1.0], grid, size=13, align=["l", "c", "c", "c", "c"], row_h=0.6,
              fills=fills, bold_cells={first}, underline_cells={second})
    add_text(s, LEFT, TOP + 3.25, 7.1, 1.5, bullets([
        "굵은 글씨는 최저 비용, 밑줄은 두 번째. 진한 칸일수록 비용이 낮음",
        "최저 조합(3e-3, group size 4)은 탐색 범위의 경계가 아닌 내부에 위치",
        "learning rate와 group size 외의 값(clip, entropy, 학습량)은 고정",
    ], size=14), space_before=5)
    add_text(s, 8.0, TOP, 4.7, 5.2, [
        {"text": "해석", "size": 17, "color": GREEN},
        *bullets([
            head_body("learning rate 5e-4", "750 collections 시점 미수렴. group size 8, 2250 collections 스케줄 추가 실행에서 "
                                            "750 vs 2250 collections: 648.6 vs 617.9"),
            head_body("group size 16", "업데이트당 서로 다른 시나리오가 64 / 16 = 4개뿐이라 업데이트 방향의 분산이 큼"),
            head_body("group size 2", "표준편차로 나눈 advantage가 ±2가 되어 비용 차이의 크기 정보가 사라짐"),
            head_body("최저 조합 vs 채택 설정", "(3e-3, group size 4) vs (1.5e-3, group size 8): 627.4 vs 637.1, "
                                           "차이 −9.6 [−25.6, +6.3], 95% 구간이 0 포함"),
        ], size=13.5),
    ], space_before=8)


def ablation_slide(d):
    s = d.slide("Factor ablation: 고정 발주비·용량 추가 단계부터 RL 우위",
                "v0에서 시작해 환경 요소를 하나씩 더하며 검증 기간 비용을 비교")
    steps = ["v0", "+ 수요 노이즈", "+ 고정 발주비·용량", "+ 유통기한·LIFO", "+ promo_flag"]
    rl = (371.84, 382.23, 535.32, 665.51, 630.54)
    gbdt = (366.36, 384.83, 560.60, 694.37, 672.55)
    data = CategoryChartData()
    data.categories = steps
    data.add_series("최고 RL", rl)
    data.add_series("GBDT Shelf-Aware", gbdt)
    chart = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(LEFT), Inches(TOP - 0.1), Inches(7.6), Inches(3.15),
                               data).chart
    style_chart(chart, 11)
    chart.has_title = False
    chart.value_axis.minimum_scale = 300
    for series, color in zip(chart.plots[0].series, (ORANGE, BLUE)):
        series.smooth = False
        series.format.line.color.rgb = color
        series.format.line.width = Pt(2.25)
        series.marker.style = XL_MARKER_STYLE.CIRCLE
        series.marker.format.fill.solid()
        series.marker.format.fill.fore_color.rgb = color
        series.marker.format.line.color.rgb = color
    rows = [
        ["단계 (더한 요소)", "최고 RL (알고리즘)", "GBDT Shelf-Aware", "GBDT Shelf-Aware 대비 절감"],
        ["v0 (결정론적 수요)", "371.84 (GRPO)", "366.36", "−1.5%"],
        ["+ 수요 노이즈", "382.23 (RLOO-PPO)", "384.83", "0.7%"],
        ["+ 고정 발주비 · 용량", "535.32 (GRPO)", "560.60", "4.5%"],
        ["+ 유통기한 · LIFO (v1)", "665.51 (RLOO-PPO)", "694.37", "4.2%"],
        ["+ promo_flag (v2)", "630.54 (RLOO-PPO)", "672.55", "6.2%"],
    ]
    add_table(s, LEFT, TOP + 3.15, [2.2, 1.8, 1.75, 1.85], rows, size=12, row_h=0.33)
    add_text(s, 8.5, TOP, 4.2, 5.2, [
        {"text": "RLOO-PPO − GBDT Shelf-Aware", "size": 15, "color": GREEN},
        {"text": "독립 재현의 Welch 95% 구간", "size": 13.5, "space_before": 2},
        *bullets([
            head_body("수요 노이즈 추가", "+0.3 [−7.9, +8.4], 95% 구간이 0 포함"),
            head_body("고정 발주비 · 용량 추가", "−24.2 [−32.7, −15.7], 95% 구간 상한 0 미만"),
        ], size=13.5),
        {"text": "해석", "size": 15, "color": GREEN, "space_before": 16},
        *bullets(["발주를 묶을지, 재고를 용량보다 얼마나 낮게 둘지처럼 며칠 뒤 비용에 영향을 주는 결정이 생길 때 RL의 이점이 커짐"],
                 size=13.5),
    ], space_before=7)


def behavior_slide(d):
    s = d.slide("발주 방식 분석: 묶음 발주로 고정 발주비와 용량 초과 감소",
                "독립 재현, v2 검증 기간 에피소드당 비용 항목, 학습 seed 5개. 차이는 RLOO-PPO − GBDT Shelf-Aware의 Welch 95% 구간")
    cats = ["품절", "보관", "폐기", "고정 발주비", "용량 초과", "판촉"]
    bar_chart(s, LEFT, TOP - 0.1, 6.6, 5.2, cats, [("RLOO-PPO", (393.0, 68.6, 46.2, 95.9, 6.9, 24.0)),
                                                   ("GBDT Shelf-Aware", (394.8, 64.8, 58.9, 106.3, 24.4, 23.4))],
              [ORANGE, BLUE], number_format="0.0", gap=60, size=11, label_size=9, value_min=0)
    add_table(s, 7.5, TOP, [2.0, 3.2], [
        ["항목", "RLOO-PPO − GBDT Shelf-Aware"],
        ["총비용", "−37.9 [−47.4, −28.4]"],
        ["고정 발주비", "−10.4 [−18.7, −2.0]"],
        ["용량 초과", "−17.5 [−23.8, −11.2]"],
        ["폐기", "−12.7 [−23.0, −2.3]"],
    ], size=12.5, align=["l", "r"], row_h=0.36)
    add_text(s, 7.5, TOP + 2.0, 5.2, 3.4, bullets([
        head_body("묶음 발주", "고정 발주비 12 vs 단위당 하루 보관비 1. 에피소드당 발주 횟수 RLOO-PPO vs GBDT Shelf-Aware: "
                           "8.0 vs 8.9회"),
        head_body("용량 관리", "1단위 비용 용량 초과 vs 품절: 12 vs 9. 용량 근처에서 재고를 낮게 유지"),
        head_body("미래 기간", "같은 방향(RLOO-PPO vs GBDT Shelf-Aware), 고정 발주비 94.2 vs 114.0, 용량 초과 8.7 vs 27.1"),
        head_body("약점", "일평균 수요 30 초과 시나리오(검증 기간의 7.2%)에서 1회 발주량 RLOO-PPO vs GBDT Shelf-Aware "
                         "32.0 vs 35.3으로 품절 증가, 총비용 차이 +85.1 [+37.7, +132.5]"),
    ], size=12.5), space_before=6)


def robustness_slide(d):
    s = d.slide("민감도 분석: 학습량 2배 · 학습 seed 15개에서도 결론 유지",
                "주요 결과 설정(750 collections, 학습 seed 5개)과 비교: 학습량 1500 collections(cosine 스케줄 연장), 학습 seed 15개")
    add_text(s, LEFT, TOP, 6.0, 0.4, ["학습량 750 → 1500 collections (v2 검증 기간)"], size=16, color=GREEN)
    rows = [
        ["v2 알고리즘", "750", "1500", "1500 − 750"],
        ["RLOO-PPO", "634.7", "622.4", "−12.3 [−20.4, −4.1]"],
        ["GRPO", "645.0", "632.1", "−12.8 [−19.6, −6.1]"],
        ["PPO-GAE", "659.0", "642.8", "−16.2 [−27.3, −5.2]"],
        ["PPO-MC", "658.7", "650.8", "−7.8 [−27.2, +11.6]"],
        ["Double DQN", "696.3", "688.5", "−7.8 [−26.5, +10.9]"],
    ]
    # Per column (750, 1500): lowest cost bold, second underlined.
    best, second = rank_cells(rows, cols=(1, 2))
    add_table(s, LEFT, TOP + 0.5, [1.9, 1.2, 1.2, 1.7], rows, size=12.5, row_h=0.38, bold_cells=best,
              underline_cells=second)
    add_text(s, LEFT, TOP + 2.95, 6.0, 2.2, bullets([
        "policy gradient 4종 × 3개 프리셋 12개 조합 모두 1500 vs 750 collections 비용 감소(평균 2.1%)",
        "상위 2개(GRPO, RLOO-PPO) · 하위 2개(Double DQN, A2C)와 프리셋별 최고 알고리즘은 동일, "
        "v1 · v2에서 PPO-GAE와 PPO-MC만 순위 교체",
        "750 collections 값은 독립 재현 기준(주요 결과 RLOO-PPO 630.54와 다름)",
    ], size=13), space_before=5)
    add_text(s, 6.9, TOP, 5.8, 0.4, ["학습 seed 5개 → 15개 (v2 비용 차이)"], size=16, color=GREEN)
    add_table(s, 6.9, TOP + 0.5, [1.5, 2.15, 2.15], [
        ["구간", "seed 42~46", "seed 42~56"],
        ["검증 기간", "−37.9 [−47.4, −28.4]", "−37.6 [−42.8, −32.3]"],
        ["미래 기간", "−18.4 [−36.4, −0.4]", "−25.9 [−34.0, −17.8]"],
        ["새 매장", "−32.4 [−50.7, −14.1]", "−33.5 [−41.1, −26.0]"],
    ], size=12.5, align=["l", "r", "r"], row_h=0.38)
    add_text(s, 6.9, TOP + 2.2, 5.8, 3.0, bullets([
        "값은 RLOO-PPO − GBDT Shelf-Aware와 Welch 95% 구간",
        "학습 seed 추가는 5개 결과 확인 후 결정: v2 미래 기간 95% 구간 상한(−0.4)이 0에 근접",
        "부호와 크기는 거의 같고 구간이 좁아짐",
        "미래 기간 차이 확대의 주원인: GBDT Shelf-Aware 비용 증가(seed 42~46 vs 47~56: 733.4 vs 742.8)",
    ], size=13), space_before=5)


def discussion_slide(d):
    s = d.slide("토의 및 결론: 며칠 뒤 비용에 영향을 주는 결정이 있을 때 RL 우위", dark=True)
    blocks = [
        ("결과 해석", [
            "고정 발주비, 용량, 유통기한, 판촉처럼 오늘의 결정이 며칠 뒤 비용에 영향을 주는 요소가 있을 때 RL의 이점이 커짐",
            "v1 · v2에서 RLOO-PPO는 세 평가 구간 모두 GBDT Shelf-Aware와 튜닝 휴리스틱보다 비용이 낮음",
            "v0(결정론적 수요) 검증 기간에서는 GBDT Shelf-Aware 비용이 낮음: GRPO 371.84 vs GBDT Shelf-Aware 366.36",
        ]),
        ("한계", [
            "시뮬레이터는 복원 수요를 재생하므로 실제 매장 운영에서의 검증은 별도로 필요",
            "학습 seed 5개, 평가 시나리오 512개를 모든 seed가 공유. 신뢰구간은 학습 seed의 변동만 반영",
            "Double DQN과 A2C는 공통 설정을 그대로 사용",
        ]),
        ("개선 방향", [
            "학습량 확대: 1500 collections에서 policy gradient 4종의 검증 비용 평균 2.1% 감소",
            "알고리즘별 hyperparameter 튜닝: hyperparameter 비교는 v2 RLOO-PPO에만 수행",
            "일평균 수요 30 초과 시나리오(미래 기간의 8.0%) 발주량 개선: 이 시나리오 비용이 GBDT Shelf-Aware와 같아지면 "
            "미래 기간 비용 차이(RLOO-PPO − GBDT Shelf-Aware)가 −18.4에서 −38.1로 확대",
        ]),
        ("느낀 점", [
            "환경 요소를 하나씩 더하는 factor ablation으로 RL의 이점이 생기는 조건을 확인할 수 있었음",
            "평균 비용만으로는 차이의 신뢰도를 판단하기 어려워 학습 seed 신뢰구간과 독립 재현으로 확인",
            "v2 RL 6종 중 그룹 기반 advantage(RLOO-PPO, GRPO)가 비용과 seed 표준편차 모두 최저",
        ]),
    ]
    for i, (head, items) in enumerate(blocks):
        x, y = (LEFT, 6.73)[i % 2], (1.35, 4.2)[i // 2]
        add_box(s, x, y, 6.0, 2.7, fill=CARD_DARK)
        add_text(s, x + 0.2, y + 0.15, 5.6, 2.45, [{"text": head, "size": 17, "color": WHITE},
                                                 *bullets(items, size=13.5, color=WHITE)], space_before=6)


def contribution_slide(d):
    s = d.slide("팀원 기여와 공개 자료: 저장소, 학습된 모델 90개, 재실행 절차",
                "README의 명령으로 데이터 준비부터 전체 실험까지 재실행 가능")
    table = add_table(s, LEFT, TOP, [2.4, 9.7], [
        ["팀원", "기여 내용"],
        ["노승혁 (학번)", "재고 시뮬레이터 v0~v2, 데이터 전처리, RL 알고리즘 구현(알고리즘 등록 구조, hurdle 정책), "
                    "GBDT 3종과 Hindsight Oracle, 전체 실험 일괄 실행 스크립트, 원 실험과 그래프"],
        ["(학번 이름)", "독립 재현과 seed 신뢰구간, hyperparameter 비교, 튜닝 휴리스틱 기준선, 학습량 · seed 수 민감도, "
                    "발주 방식 분석, 학습된 모델 공개, GitHub Actions 기반 continuous integration(CI)과 문서 정리"],
        ["(학번 이름)", "(기여 내용 작성 필요)"],
    ], size=14, align=["l", "l"], row_h=0.68)
    table.rows[0].height = Inches(0.5)
    add_text(s, LEFT, 4.55, 6.0, 0.4, ["공개 자료"], size=16, color=GREEN)
    items = [
        ("GitHub 저장소", REPO_URL),
        ("학습된 모델 90개", "Release final-models-20261206 (6개 알고리즘 × 3개 프리셋 × 학습 seed 5개, 1~70일 학습)"),
        ("실행 방법", "README 빠른 시작: 환경 설치 · 테스트 58개 · 데이터 준비 · 평가 · 학습 · 전체 실험"),
        ("상세 문서", "docs/data.md · environment.md · training.md · experiments.md · results/"),
    ]
    for i, (head, body) in enumerate(items):
        b = add_box(s, LEFT, 5.0 + i * 0.47, CONTENT_W, 0.4)
        box_text(b, [{"runs": [(head + "   ", {"color": GREEN}), (body, {})]}], size=14)
        if i == 0:
            b.click_action.hyperlink.address = REPO_URL


def main():
    d = Deck()
    for build in (title_slide, topic_slide, pipeline_slide, data_slide, preprocessing_slide, mdp_slide, reward_slide,
                  baselines_slide, algorithms_slide, hparams_slide, split_slide, setup_slide, main_result_slide,
                  v2_chart_slide, ci_slide, algo_compare_slide, curves_slide, hparam_compare_slide, ablation_slide,
                  behavior_slide, robustness_slide, discussion_slide, contribution_slide):
        build(d)
    d.save()


if __name__ == "__main__":
    main()
