"""그림 2 (MR-HRN 구조)를 편집 가능한 PowerPoint 도형으로 만든다.

    python figures/make_fig2_pptx.py   ->  figures/out/fig2_architecture.pptx

상자·원·화살표·글자가 모두 개별 도형이라 PowerPoint 에서 바로 고칠 수 있다.
흑백, 한글 맑은 고딕, 수식 기호 Times New Roman 이탤릭.
"""
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

OUT = Path(__file__).resolve().parent / "out" / "fig2_architecture.pptx"
OUT.parent.mkdir(exist_ok=True)
W, H = 7.7, 8.1
KO, MATH = "맑은 고딕", "Times New Roman"
BLACK, GRAY, MID = RGBColor(0, 0, 0), RGBColor(0x59, 0x59, 0x59), RGBColor(0x40, 0x40, 0x40)
LW = Pt(1.25)
S_BOX, S_MATH, S_LAB, S_SMALL = 15, 18, 13, 12

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
slide = prs.slides.add_slide(prs.slide_layouts[6])
sh = slide.shapes


# ---------- 글자 ----------
def _run(p, text, kind, size):
    """kind: k(한글) m(수식 이탤릭) r(수식 정체) s(아래첨자 이탤릭) sr(아래첨자 정체)"""
    r = p.add_run()
    r.text = text
    f = r.font
    f.size = Pt(size)
    f.color.rgb = BLACK
    face = KO if kind == "k" else MATH
    f.name = face
    rPr = r._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
    ea.set("typeface", face)
    if kind in ("m", "s"):
        f.italic = True
    if kind in ("s", "sr"):
        rPr.set("baseline", "-25000")


def fill_text(tf, lines, size, align=PP_ALIGN.CENTER):
    """lines: [[(text, kind), ...], ...]  한 줄 = 런 목록"""
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, runs in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = 1.05
        for text, kind in runs:
            _run(p, text, kind, size)


def label(x, y, w, h, lines, size=S_MATH, align=PP_ALIGN.LEFT, name=None):
    tb = sh.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_text(tb.text_frame, lines, size, align)
    if name:
        tb.name = name
    return tb


def K(text):
    return [[(text, "k")]]


# ---------- 도형 ----------
def _outline(shape, color=BLACK, width=LW):
    shape.line.color.rgb = color
    shape.line.width = width
    shape.shadow.inherit = False


def box(cx, y0, w, h, lines, name):
    s = sh.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx - w / 2), Inches(y0), Inches(w), Inches(h))
    s.adjustments[0] = 0.18
    s.fill.solid()
    s.fill.fore_color.rgb = RGBColor(255, 255, 255)
    _outline(s)
    fill_text(s.text_frame, lines, S_BOX)
    s.name = name
    return s


def circle(cx, cy, d, lines, name):
    s = sh.add_shape(MSO_SHAPE.OVAL, Inches(cx - d / 2), Inches(cy - d / 2), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = RGBColor(255, 255, 255)
    _outline(s)
    fill_text(s.text_frame, lines, S_MATH)
    s.name = name
    return s


def rect(x, y, w, h, color, name=None):
    s = sh.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def polyline(points, arrow=True, color=BLACK, width=LW, closed=False, name=None):
    """points: [(x, y), ...] 인치. arrow=True 면 마지막 점에 화살촉."""
    fb = sh.build_freeform(Inches(points[0][0]), Inches(points[0][1]), scale=1.0)
    fb.add_line_segments([(Inches(x), Inches(y)) for x, y in points[1:]], close=closed)
    s = fb.convert_to_shape()
    s.fill.background()
    _outline(s, color, width)
    if arrow:
        ln = s.line._get_or_add_ln()
        tail = etree.SubElement(ln, qn("a:tailEnd"))
        tail.set("type", "triangle")
        tail.set("w", "med")
        tail.set("len", "med")
    if name:
        s.name = name
    return s


def arrow_v(x, y0, y1, name=None):
    return polyline([(x, y0), (x, y1)], name=name)


# ---------- 배치 ----------
CX = 2.85                 # 깔때기 중심
RX = 5.85                 # 저빈도 열 중심
FT, FB = 0.6, 5.3         # 깔때기 위·아래
HT, HB = 1.6, 0.8         # 위·아래 반폭


def edge(y):              # 깔때기 오른쪽 변의 x
    return CX + HT - (HT - HB) * (y - FT) / (FB - FT)


# 시간 척도 축
AX = 1.0
label(AX - 0.6, 0.0, 1.2, 0.32, K("시간 척도"), S_LAB, PP_ALIGN.CENTER, "축 제목")
polyline([(AX, 8.0), (AX, 0.38)], color=BLACK, width=Pt(3), name="시간 척도 축")
ROW_X, ROW_D, ROW_E = 1.025, 2.625, 4.175
for y, text in [(ROW_X, "관측 척도"), (ROW_D, "일 척도"), (ROW_E, "주 척도")]:
    polyline([(AX - 0.08, y), (AX + 0.08, y)], arrow=False, width=Pt(1.5), name=f"눈금 {text}")
    label(0.02, y - 0.16, AX - 0.14, 0.32, K(text), S_LAB, PP_ALIGN.RIGHT, f"라벨 {text}")

# 깔때기
polyline([(CX - HT, FT), (CX + HT, FT), (CX + HB, FB), (CX - HB, FB)],
         arrow=False, color=GRAY, width=Pt(1.25), closed=True, name="깔때기")

# 관측 척도: 가는 막대 두 묶음
for g in (-1, 1):
    for k in range(7):
        x = CX + g * (0.42 + k * 0.1)
        rect(x - 0.018, ROW_X - 0.17, 0.036, 0.34, GRAY)
label(CX - 0.3, ROW_X - 0.17, 0.6, 0.34, [[("⋯", "r")]], S_MATH, PP_ALIGN.CENTER)
label(edge(ROW_X) + 0.14, ROW_X - 0.18, 1.0, 0.36,
      [[("x", "m"), ("1", "sr"), (" ⋯ ", "r"), ("x", "m"), ("T", "s")]], name="x 라벨")
label(5.6, ROW_X - 0.17, 1.2, 0.34, K("고빈도 계층"), S_LAB, name="고빈도 계층")

# 상자 A
A_T, A_B = 1.45, 2.1
box(CX, A_T, 2.4, A_B - A_T, [[("양방향 순환 신경망", "k")], [("관측 수준 어텐션", "k")]], "상자 A")
label(edge(1.6) + 0.12, 1.42, 0.6, 0.34, [[("α", "m"), ("t", "s")]], name="alpha")
label(edge(1.6) + 0.12, 1.76, 0.6, 0.3, [[("×", "r"), ("N", "m")]], S_LAB + 2, name="xN")

# 일 척도: 굵은 막대 6개
for dx in (-0.75, -0.55, -0.35, 0.35, 0.55, 0.75):
    rect(CX + dx - 0.04, ROW_D - 0.17, 0.08, 0.34, MID)
label(CX - 0.3, ROW_D - 0.17, 0.6, 0.34, [[("⋯", "r")]], S_MATH, PP_ALIGN.CENTER)
label(edge(ROW_D) + 0.12, ROW_D - 0.18, 1.0, 0.36,
      [[("d", "m"), ("1", "sr"), (" ⋯ ", "r"), ("d", "m"), ("N", "s")]], name="d 라벨")

# 상자 B
B_T, B_B = 3.1, 3.75
B_MID = (B_T + B_B) / 2
box(CX, B_T, 1.95, B_B - B_T, [[("순환 신경망", "k")], [("생육 조건부 가중", "k")]], "상자 B")
label(edge(B_MID) + 0.1, B_MID - 0.42, 0.75, 0.36, [[("β", "m"), ("j,i", "s")]], name="beta")
label(edge(B_MID) + 0.1, B_MID + 0.06, 0.6, 0.3, [[("×", "r"), ("L", "m")]], S_LAB + 2, name="xL")

# 주 척도: 검은 사각형 3개
for dx in (-0.6, -0.25, 0.5):
    rect(CX + dx - 0.125, ROW_E - 0.125, 0.25, 0.25, BLACK)
label(CX - 0.05, ROW_E - 0.17, 0.4, 0.34, [[("⋯", "r")]], S_MATH, PP_ALIGN.CENTER)
label(edge(ROW_E) + 0.12, ROW_E - 0.18, 1.5, 0.36,
      [[("e", "m"), ("w−L+1", "s"), (" ⋯ ", "r"), ("e", "m"), ("w", "s")]], name="e 라벨")

# 평균 → c_w → 헤드 → ŷ
M_T, M_B = 4.6, 5.0
box(CX, M_T, 1.2, M_B - M_T, K("평균")[0:1], "평균")
C_CY, C_D = 5.85, 0.55
circle(CX, C_CY, C_D, [[("c", "m"), ("w", "s")]], "c_w")
H_T, H_B = 6.45, 6.9
H_MID = (H_T + H_B) / 2
box(CX, H_T, 1.2, H_B - H_T, K("헤드"), "헤드")
Y_CY, Y_D = 7.55, 0.6
circle(CX, Y_CY, Y_D, [[("ŷ", "m"), ("w+1", "s")]], "y_hat")

# 저빈도 열: g_w → 질의 구성·결측 처리 → q_w
G_CY, G_D = 1.95, 0.55
circle(RX, G_CY, G_D, [[("g", "m"), ("w", "s")]], "g_w")
label(RX + G_D / 2 + 0.1, G_CY - 0.17, 1.2, 0.34, K("저빈도 계층"), S_LAB, name="저빈도 계층")
Q_T, Q_B, Q_W = 2.35, 2.95, 1.25
box(RX, Q_T, Q_W, Q_B - Q_T, [[("질의 구성", "k")], [("결측 처리", "k")]], "상자 C")
Q_MID = (Q_T + Q_B) / 2
QW_CY, QW_D = B_MID, 0.55
circle(RX, QW_CY, QW_D, [[("q", "m"), ("w", "s")]], "q_w")
QE_X = RX + Q_W / 2 + 0.47                     # q_∅ 글자 왼쪽 끝
label(QE_X - 0.35, Q_MID - 0.5, 1.0, 0.28, K("조사 없는 주"), S_SMALL, PP_ALIGN.CENTER, "조사 없는 주")
label(QE_X, Q_MID - 0.18, 0.4, 0.36, [[("q", "m"), ("∅", "sr")]], name="q_empty")

# ---------- 화살표 13개 ----------
arrow_v(CX, ROW_X + 0.2, A_T, "1 x→A")
arrow_v(CX, A_B, ROW_D - 0.2, "2 A→d")
arrow_v(CX, ROW_D + 0.2, B_T, "3 d→B")
arrow_v(CX, B_B, ROW_E - 0.15, "4 B→e")
arrow_v(CX, ROW_E + 0.15, M_T, "5 e→평균")
arrow_v(CX, M_B, C_CY - C_D / 2, "6 평균→c")
arrow_v(CX, C_CY + C_D / 2, H_T, "7 c→헤드")
arrow_v(CX, H_B, Y_CY - Y_D / 2, "8 헤드→y")
arrow_v(RX, G_CY + G_D / 2, Q_T, "9 g→C")
polyline([(QE_X - 0.03, Q_MID), (RX + Q_W / 2, Q_MID)], name="10 q∅→C")
arrow_v(RX, Q_B, QW_CY - QW_D / 2, "11 C→q")
polyline([(RX - QW_D / 2, QW_CY), (CX + 1.95 / 2, QW_CY)], name="12 q→B")
polyline([(RX, QW_CY + QW_D / 2), (RX, H_MID), (CX + 0.6, H_MID)], name="13 q→헤드")

prs.save(OUT)
print(OUT)
