"""Build docs/slides/cc_lobster.pptx (22 slides) from the HTML deck (docs/slides) on the lobster_template.pptx master.

usage (from the repo root on main; needs python-pptx, Pillow):
  python docs/slides/build_pptx.py docs/slides/slides/lobster_template.pptx docs/slides/slides figures docs/slides/cc_lobster.pptx
No LibreOffice on the cluster: text fit is checked by a character-width estimate (printed at the end).
Speaker notes = each slide's <aside>. Figures are the PNGs in figures/.
"""
import html
import math
import re
import shutil
import sys
import tempfile
import zipfile

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt
from PIL import Image

TPL, HTML, FIG, OUT = sys.argv[1:5]
PURPLE, LILAC, TINT, HL = "8F2E93", "B075D3", "F6EFF8", "EBDDF1"
INK, BODY, WARN, GRAY = "1F1F1F", "404040", "C2521A", "8A8F99"
EA = "Microsoft JhengHei"
FIGS = {"e1": "e1_speedup_heatmap.png", "skew": "e3_thread_busy_kron21.png", "biglittle": "e3_thread_busy_road-USA.png",
        "sched": "e3_schedules_mixed8.png", "scaling": "e2_scaling.png", "ablation": "e4_ablation.png",
        "reorder": "e5_reorder.png", "counters": "e7_hugepages.png", "initfirst": "e8_init_first.png", "unseen": "e9_unseen_graphs.png",
        "gpuhalf": "gpu_half.png", "gpuzc": "gpu_zc.png"}
WARNINGS = []

# ---- template with a CJK east-asian theme font -------------------------------------------------
tmp = tempfile.mkdtemp()
tpl2 = f"{tmp}/tpl.pptx"
with zipfile.ZipFile(TPL) as zi, zipfile.ZipFile(tpl2, "w", zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        data = zi.read(it.filename)
        if it.filename == "ppt/theme/theme1.xml":
            data = data.decode().replace('<a:ea typeface=""/>', f'<a:ea typeface="{EA}"/>').encode()
        zo.writestr(it, data)
prs = Presentation(tpl2)
LAYOUT_TITLE_ONLY = [l for l in prs.slide_layouts if l.name == "只有標題"][0]


# ---- html helpers -------------------------------------------------------------------------------
def read(name):
    return open(f"{HTML}/{name}.html", encoding="utf-8").read()


def runs(frag):
    """html fragment -> list of paragraphs, each a list of (text, bold)."""
    frag = re.sub(r"<br\s*/?>", "\n", frag)
    paras, cur, bold = [], [], False
    for tok in re.split(r"(<[^>]+>)", frag):
        if not tok:
            continue
        if tok.startswith("<"):
            if re.match(r"<b\b", tok):
                bold = True
            elif tok.startswith("</b"):
                bold = False
            continue
        parts = html.unescape(tok).split("\n")
        for i, p in enumerate(parts):
            if i:
                paras.append(cur)
                cur = []
            if p:
                cur.append((p, bold))
    paras.append(cur)
    return [[(t, b) for t, b in p] for p in paras]


def plain(frag):
    return "".join(t for p in runs(frag) for t, _ in p)


def aside(src):
    return plain(re.search(r"<aside>(.*?)</aside>", src, re.S).group(1))


def field(src, pattern):
    m = re.search(pattern, src, re.S)
    return m.group(1) if m else None


def cards(src):
    out = []
    for m in re.finditer(r'<div class="card[^"]*"[^>]*>(.*?)</div>', src, re.S):
        c = m.group(1)
        d = {}
        lab = re.search(r'<p class="(k|ko)"[^>]*>(.*?)</p>', c, re.S)
        if lab:
            d["label"], d["warn"] = plain(lab.group(2)), lab.group(1) == "ko"
        h = re.search(r"<h3>(.*?)</h3>", c, re.S)
        if h:
            d["head"] = plain(h.group(1))
        n = re.search(r'<p class="(num|num-o)"[^>]*>(.*?)</p>', c, re.S)
        if n:
            d["num"], d["numwarn"] = plain(n.group(2)), n.group(1) == "num-o"
        b = re.search(r'<p class="small"[^>]*>(.*?)</p>', c, re.S)
        if b:
            d["body"] = runs(b.group(1))
        out.append(d)
    return out


def table_rows(src):
    t = re.search(r"<table[^>]*>(.*?)</table>", src, re.S).group(1)
    rows = []
    for tr in re.finditer(r"<tr([^>]*)>(.*?)</tr>", t, re.S):
        cells = [(plain(c.group(3)), c.group(1) == "th", 'class="r"' in c.group(2) or "class=\"r\"" in c.group(2),
                  "<b>" in c.group(3), "orange" in c.group(2))
                 for c in re.finditer(r"<(th|td)([^>]*)>(.*?)</t[hd]>", tr.group(2), re.S)]
        rows.append(("hl" in tr.group(1), cells))
    return rows


# ---- text size estimate (no renderer here: wrap by character widths) ----------------------------
def text_w(s, pt):
    w = 0
    for ch in s:
        o = ord(ch)
        w += pt if (o >= 0x2E80 or ch in "，。：；、（）「」×→") else (0.30 * pt if ch in " .,:;'|il1" else 0.56 * pt)
    return w / 72


def est_h(paras, pt, width, spacing=1.2):
    lines = 0
    for p in paras:
        s = "".join(t for t, _ in p) if isinstance(p, list) else p
        lines += max(1, math.ceil(text_w(s, pt) / max(width, 0.1) - 1e-6))
    return lines * pt * spacing / 72


# ---- shape helpers ------------------------------------------------------------------------------
def rgb(h):
    return RGBColor.from_string(h)


def tb(slide, x, y, w, h, paras, pt=14, color=BODY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
       name=None, check=True, spacing=1.15, after=0):
    """paras: list of str or list of (text,bold) runs."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    norm = [[(p, bold)] if isinstance(p, str) else p for p in paras]
    for i, p in enumerate(norm):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.line_spacing = spacing
        if after:
            para.space_after = Pt(after)
        for t, b in p:
            r = para.add_run()
            r.text = t
            r.font.size = Pt(pt)
            r.font.bold = b or bold
            r.font.color.rgb = rgb(color)
    if check:
        need = est_h(norm, pt, w - 0.08, spacing * 1.05) + len(norm) * after / 72 + 0.04
        if need > h + 0.02:
            WARNINGS.append(f"{slide._name}: text box '{(norm[0][0][0] if norm and norm[0] else '')[:24]}' needs {need:.2f}in > {h:.2f}in")
    return box


def card(slide, x, y, w, h, d, pt=13, pad=0.16):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(TINT)
    shp.line.fill.background()
    shp.shadow.inherit = False
    shp.name = "card: " + d.get("label", d.get("num", ""))[:30]
    cy, iw = y + pad, w - 2 * pad
    if "label" in d:
        tb(slide, x + pad, cy, iw, 0.3, [d["label"]], pt=12, color=WARN if d.get("warn") else PURPLE, bold=True)
        cy += est_h([d["label"]], 12, iw - 0.08) + 0.06
    if "num" in d:
        tb(slide, x + pad, cy, iw, 0.62, [d["num"]], pt=30, color=WARN if d.get("numwarn") else PURPLE, bold=True)
        cy += 0.62
    if "head" in d:
        hh = est_h([d["head"]], 16, iw - 0.08) + 0.05
        tb(slide, x + pad, cy, iw, hh, [d["head"]], pt=16, color=INK, bold=True)
        cy += hh + 0.04
    if "body" in d:
        tb(slide, x + pad, cy, iw, y + h - pad - cy, d["body"], pt=pt, color=BODY)
    return shp


def picture(slide, name, x, y, w, h, alt=""):
    path = f"{FIG}/{name}"
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    pic = slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic.name = name
    if alt:
        pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def table(slide, rows, x, y, w, colw, pt=11, rowh=0.28):
    nr, nc = len(rows), len(rows[0][1])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(rowh * nr))
    t = gt.table
    tblPr = t._tbl.tblPr
    for k in ("firstRow", "bandRow"):
        tblPr.set(k, "0")
    style = tblPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId")
    if style is not None:
        tblPr.remove(style)
    tot = sum(colw)
    for j, cw in enumerate(colw):
        t.columns[j].width = Inches(w * cw / tot)
    for i, (hl, cells) in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, (txt, th, right, b, orange) in enumerate(cells):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(PURPLE if th else (HL if hl else ("FFFFFF" if i % 2 else TINT)))
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if right else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = txt
            r.font.size = Pt(pt)
            r.font.bold = th or b or hl
            r.font.color.rgb = rgb("FFFFFF" if th else (WARN if orange else INK))
            if text_w(txt, pt) > w * colw[j] / tot - 0.12 + 0.01:
                WARNINGS.append(f"{slide._name}: table cell '{txt[:20]}' wraps")
    return gt


def new_slide(name, src):
    s = prs.slides.add_slide(LAYOUT_TITLE_ONLY)
    s._name = name
    eyebrow = plain(field(src, r'<p class="eyebrow"[^>]*>(.*?)</p>'))
    title = plain(field(src, r'<h2 class="t"[^>]*>(.*?)</h2>'))
    tb(s, 2.95, 0.27, 7.2, 0.36, [eyebrow], pt=12, color=PURPLE, bold=True, name="eyebrow")
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.5), Inches(0.78), Inches(11.15), Inches(0.62)
    tf = t.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.text = title
    tsz = 26 if text_w(title, 26) <= 11.05 else 24
    for r in tf.paragraphs[0].runs:
        r.font.size = Pt(tsz)
        r.font.bold = True
        r.font.color.rgb = rgb(INK)
    if text_w(title, tsz) > 11.05:
        WARNINGS.append(f"{name}: title wraps ({text_w(title, 26):.1f}in)")
    s.notes_slide.notes_text_frame.text = aside(src)
    return s


def row_cards(s, cs, x, y, w, h, gap=0.3, pt=13):
    cw = (w - gap * (len(cs) - 1)) / len(cs)
    for i, d in enumerate(cs):
        card(s, x + i * (cw + gap), y, cw, h, d, pt=pt)


def caption(s, src, x, y, w, h, pt=11):
    tb(s, x, y, w, h, runs(field(src, r'<p class="cap"[^>]*>(.*?)</p>')), pt=pt, color=GRAY)


def line(s, x1, y1, x2, y2, color, wpt):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(wpt)


def dot(s, cx, cy, r, color, ring="FFFFFF"):
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r))
    o.fill.solid()
    o.fill.fore_color.rgb = rgb(color)
    o.line.color.rgb = rgb(ring)
    o.line.width = Pt(2)
    o.shadow.inherit = False


def svg_drawing(s, src, x0, y0, wbox, ring):
    svg = re.search(r'<svg[^>]*viewBox="0 0 (\d+) (\d+)"[^>]*>(.*?)</svg>', src, re.S)
    sc = wbox / float(svg.group(1))
    body = svg.group(3)
    for e in re.finditer(r'<ellipse cx="(\d+)" cy="(\d+)" rx="(\d+)" ry="(\d+)" fill="#(\w+)" stroke="#(\w+)"', body):
        cx, cy, rx, ry = (float(v) * sc for v in e.groups()[:4])
        o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x0 + cx - rx), Inches(y0 + cy - ry), Inches(2 * rx), Inches(2 * ry))
        o.fill.solid()
        o.fill.fore_color.rgb = rgb("F1E4F6")
        o.line.color.rgb = rgb(PURPLE)
        o.line.width = Pt(2)
        o.shadow.inherit = False
    for g in re.finditer(r'<g stroke="#(\w+)" stroke-width="\d+">(.*?)</g>', body, re.S):
        for l in re.finditer(r'<line x1="(\d+)" y1="(\d+)" x2="(\d+)" y2="(\d+)"', g.group(2)):
            a = [float(v) * sc for v in l.groups()]
            line(s, x0 + a[0], y0 + a[1], x0 + a[2], y0 + a[3], "9AA5B8", 2)
    for l in re.finditer(r'<line x1="(\d+)" y1="(\d+)" x2="(\d+)" y2="(\d+)" stroke="#(\w+)" stroke-width="8"', body):
        a = [float(v) * sc for v in l.groups()[:4]]
        line(s, x0 + a[0], y0 + a[1], x0 + a[2], y0 + a[3], WARN, 4.5)
    colors = {"257DE0": PURPLE, "F47230": "F47230", "00A888": "00A888"}
    for g in re.finditer(r'<g fill="#(\w+)"[^>]*>(.*?)</g>', body, re.S):
        for c in re.finditer(r'<circle cx="(\d+)" cy="(\d+)" r="(\d+)"', g.group(2)):
            cx, cy, r = (float(v) * sc for v in c.groups())
            dot(s, x0 + cx, y0 + cy, r, colors.get(g.group(1), g.group(1)), ring)


# ---- slides --------------------------------------------------------------------------------------
X, W = 0.5, 12.33          # content left / width
Y0, Y1 = 1.55, 6.72        # content top / bottom (master: logos above, purple rule below)

# 1 cover: reuse the template's own title slide
src = read("cover")
cov = prs.slides[0]
cov._name = "cover"
for ph in cov.placeholders:
    if ph.placeholder_format.type == 3:  # center title
        ph.text_frame.text = plain(field(src, r'<h1 class="cover-title">(.*?)</h1>')).replace("：", "：\n", 1)
        for p in ph.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(38)
                r.font.bold = True
                r.font.color.rgb = rgb(PURPLE)
    elif ph.placeholder_format.idx == 1:
        tf = ph.text_frame
        tf.text = plain(field(src, r'<p class="cover-sub">(.*?)</p>'))
        p2 = tf.add_paragraph()
        p2.text = plain(field(src, r'<p class="cover-meta">(.*?)</p>'))
        tf.paragraphs[0].runs[0].font.size = Pt(18)
        tf.paragraphs[0].runs[0].font.color.rgb = rgb(BODY)
        p2.runs[0].font.size = Pt(16)
        p2.runs[0].font.color.rgb = rgb(PURPLE)
        p2.space_before = Pt(18)
tb(cov, 1.524, 0.75, 9.144, 0.4, [plain(field(src, r'<p class="eyebrow">(.*?)</p>'))], pt=14, color=LILAC, bold=True,
   align=PP_ALIGN.CENTER, name="eyebrow")
cov.notes_slide.notes_text_frame.text = aside(src)

# 2 problem
src = read("problem")
s = new_slide("problem", src)
svg_drawing(s, src, X + 0.1, Y0 + 0.05, 4.4, "FFFFFF")
tb(s, X, Y0 + 2.95, 4.7, 1.3, runs(field(src, r'<p class="body">(.*?)</p>')), pt=14)
cs = cards(src)
for i, d in enumerate(cs):
    card(s, 5.6, Y0 + i * 1.75, 7.23, 1.5, d)

# 3 ecl
src = read("ecl")
s = new_slide("ecl", src)
cs = cards(src)
ws = [3.45, 4.55, 3.45]
gap = (W - sum(ws)) / 2
x = X
for i, d in enumerate(cs):
    card(s, x, Y0, ws[i], 2.85, d)
    if i < 2:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + ws[i] + gap / 2 - 0.17), Inches(Y0 + 1.25), Inches(0.34), Inches(0.36))
        a.fill.solid()
        a.fill.fore_color.rgb = rgb(LILAC)
        a.line.fill.background()
    x += ws[i] + gap
for i, m in enumerate(re.finditer(r'<div class="col" style="flex:1;gap:8px"><p class="k"[^>]*>(.*?)</p><p class="body">(.*?)</p>', src, re.S)):
    xx = X + i * (W / 2 + 0.15)
    tb(s, xx, Y0 + 3.25, W / 2 - 0.15, 0.35, [plain(m.group(1))], pt=14, color=PURPLE, bold=True)
    tb(s, xx, Y0 + 3.65, W / 2 - 0.15, 1.1, runs(m.group(2)), pt=15)

# 4 rq
src = read("rq")
s = new_slide("rq", src)
for i, m in enumerate(re.finditer(r'<p class="tag">(.*?)</p><div[^>]*><p class="q">(.*?)</p><p class="small">(.*?)</p>', src, re.S)):
    y = Y0 + 0.1 + i * 1.68
    line(s, X, y, X + W, y, "D9C6E3", 1.5)
    tb(s, X, y + 0.15, 1.3, 0.6, [plain(m.group(1))], pt=26, color=PURPLE, bold=True)
    tb(s, X + 1.5, y + 0.15, W - 1.5, 0.45, [plain(m.group(2))], pt=19, color=INK, bold=True)
    tb(s, X + 1.5, y + 0.65, W - 1.5, 0.9, runs(m.group(3)), pt=14)
line(s, X, Y0 + 0.1 + 3 * 1.68, X + W, Y0 + 0.1 + 3 * 1.68, "D9C6E3", 1.5)

# 5 setup
src = read("setup")
s = new_slide("setup", src)
cs = cards(src)
card(s, X, Y0, 3.3, 2.15, cs[0])
card(s, X, Y0 + 2.4, 3.3, 2.35, cs[1])
table(s, table_rows(src), 4.1, Y0, 8.73, [2.0, 1.15, 0.85, 0.95, 0.85, 1.0, 0.85], pt=11, rowh=0.3)
caption(s, src, 4.1, Y0 + 13 * 0.3 + 0.1, 8.73, 0.75)

# 6 e1
src = read("e1")
s = new_slide("e1", src)
picture(s, FIGS["e1"], X, Y0 - 0.05, 4.6, 5.25)
for i, d in enumerate(cards(src)):
    card(s, 5.4, Y0 + i * 1.75, 7.43, 1.55, d)

# 7 e1take
src = read("e1take")
s = new_slide("e1take", src)
cs = cards(src)
row_cards(s, cs[:3], X, Y0, W, 3.3)
d = cs[3]
c = card(s, X, Y0 + 3.55, W, 1.55, {})
tb(s, X + 0.2, Y0 + 3.7, 1.6, 0.4, [d["label"]], pt=14, color=WARN, bold=True)
tb(s, X + 1.9, Y0 + 3.7, W - 2.1, 1.3, d["body"], pt=13)


def fig_cards(name, figh, cardh, pt=13, gap=0.3):
    src = read(name)
    s = new_slide(name, src)
    picture(s, FIGS[name], X, Y0, W, figh)
    row_cards(s, cards(src), X, Y0 + figh + 0.2, W, cardh, gap=gap, pt=pt)
    return s, src


# 8-9 skew, biglittle
fig_cards("skew", 3.1, 1.85)
fig_cards("biglittle", 3.1, 1.85)

# 10 sched
src = read("sched")
s = new_slide("sched", src)
picture(s, FIGS["sched"], X, Y0, W, 4.35)
caption(s, src, X, Y0 + 4.45, W, 0.72, pt=12)

# 11 scaling
src = read("scaling")
s = new_slide("scaling", src)
picture(s, FIGS["scaling"], X, Y0, 7.6, 5.15)
cs = cards(src)
hs = [1.85, 1.6, 1.3]
y = Y0
for d, h in zip(cs, hs):
    card(s, 8.35, y, 4.48, h, d)
    y += h + 0.2

# 12 opts
src = read("opts")
s = new_slide("opts", src)
cs = cards(src)
for i, d in enumerate(cs):
    card(s, X + (i % 2) * (W / 2 + 0.15), Y0 + (i // 2) * 2.6, W / 2 - 0.15, 2.4, d)

# 13 sampling
src = read("sampling")
s = new_slide("sampling", src)
svg_drawing(s, src, X, Y0 + 0.1, 4.9, "F1E4F6")
tb(s, X, Y0 + 3.55, 4.9, 1.0, runs(field(src, r'</svg>\s*<p class="small">(.*?)</p>')), pt=13)
for i, d in enumerate(cards(src)):
    card(s, 5.75, Y0 + i * 1.3, 7.08, 1.17, d, pt=12.5, pad=0.12)

# 14 ablation
src = read("ablation")
s = new_slide("ablation", src)
picture(s, FIGS["ablation"], X, Y0, W, 3.15)
table(s, table_rows(src), X, Y0 + 3.25, W, [1.9, 0.8, 1.0, 1.0, 0.9, 1.0, 1.0, 0.85, 1.25, 0.9], pt=11, rowh=0.32)
caption(s, src, X, Y0 + 3.98, W, 1.15, pt=12)

# 15-16 reorder, counters
fig_cards("reorder", 3.3, 1.6)
fig_cards("counters", 3.25, 1.7, pt=12.5, gap=0.22)

# 17 initfirst
src = read("initfirst")
s = new_slide("initfirst", src)
picture(s, FIGS["initfirst"], X, Y0, W, 2.95)
table(s, table_rows(src), X, Y0 + 3.0, W, [2.6, 1.0, 1.25, 1.55, 0.9, 1.0, 1.05], pt=11, rowh=0.3)
caption(s, src, X, Y0 + 4.3, W, 0.85, pt=12)

# 18 unseen (E9)
src = read("unseen")
s = new_slide("unseen", src)
picture(s, FIGS["unseen"], X, Y0, W, 2.7)
table(s, table_rows(src), X, Y0 + 2.75, W, [2.5, 4.1, 1.45, 4.28], pt=10.5, rowh=0.4)
caption(s, src, X, Y0 + 4.42, W, 0.75, pt=11.5)

# 18 gpu
src = read("gpu")
s = new_slide("gpu", src)
table(s, table_rows(src), X, Y0, 8.45, [1.75, 1.05, 0.95, 1.05, 1.05, 0.8, 1.35], pt=10.5, rowh=0.27)
caption(s, src, X, Y0 + 13 * 0.27 + 0.08, 8.45, 1.55, pt=10.5)
for i, d in enumerate(cards(src)):
    card(s, 9.2, Y0 + i * 1.75, 3.63, 1.6, d, pt=11.5, pad=0.13)

# 19 gpuhalf
fig_cards("gpuhalf", 3.45, 1.55, pt=12.5)

# 21 gpuzc (zero-copy): figure left, cards right (same frame as scaling)
src = read("gpuzc")
s = new_slide("gpuzc", src)
picture(s, FIGS["gpuzc"], X, Y0, 7.1, 5.2)
cs = cards(src)
hs = [2.0, 1.4, 1.4]
y = Y0
for d, h in zip(cs, hs):
    card(s, 7.85, y, 4.98, h, d, pt=12.5)
    y += h + 0.15

# 22 conclusion
src = read("conclusion")
s = new_slide("conclusion", src)
items = list(re.finditer(r'<p class="tag"[^>]*>(.*?)</p><div><p class="q"[^>]*>(.*?)</p><p class="small">(.*?)</p>', src, re.S))
rh = 1.18
for i, m in enumerate(items):
    y = Y0 + i * rh
    line(s, X, y, X + W, y, "D9C6E3", 1.5)
    tb(s, X, y + 0.1, 1.2, 0.5, [plain(m.group(1))], pt=22, color=PURPLE, bold=True)
    tb(s, X + 1.3, y + 0.08, W - 1.3, 0.62, [plain(m.group(2))], pt=15, color=INK, bold=True)
    tb(s, X + 1.3, y + 0.66, W - 1.3, 0.5, runs(m.group(3)), pt=12)
line(s, X, Y0 + len(items) * rh, X + W, Y0 + len(items) * rh, "D9C6E3", 1.5)
tb(s, X, Y0 + len(items) * rh + 0.12, W, 0.35, [plain(field(src, r'<p class="small mono"[^>]*>(.*?)</p>'))], pt=12,
   color=PURPLE)

# order check against deck.json
import json
order = json.load(open(f"{HTML}/../deck.json"))["order"]
built = [sl._name for sl in prs.slides]
assert built == order, (built, order)
prs.save(OUT)
print(f"wrote {OUT}: {len(built)} slides")
print("\n".join(WARNINGS) if WARNINGS else "fit check: no overflow estimated")
