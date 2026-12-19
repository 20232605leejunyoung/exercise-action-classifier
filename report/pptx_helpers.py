"""보고서 생성용 python-pptx 도우미 (Assignment 02 보고서 코드에서 가져옴)"""
import os
import sys
import json
import copy

import numpy as np
import pandas as pd
from PIL import Image
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.oxml.ns import qn

BLUE = RGBColor(0x00, 0x6C, 0xB8)
TEAL = RGBColor(0x49, 0xA0, 0x9A)
RED = RGBColor(0xE4, 0x57, 0x2E)
TXT = RGBColor(0x33, 0x33, 0x33)
MUTED = RGBColor(0x6B, 0x72, 0x80)
LINE = RGBColor(0xD5, 0xDB, 0xE3)
TINT = RGBColor(0xF3, 0xF7, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "맑은 고딕"


# ------------------------------------------------------------------ helpers
def remove(shape):
    el = shape._element
    el.getparent().remove(el)


def set_text_keep_format(shape, text):
    """첫 run 서식을 유지하고 텍스트만 교체."""
    p = shape.text_frame.paragraphs[0]
    runs = p.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    for extra in shape.text_frame.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)


def _word_wrap_rules(paragraph):
    """템플릿 마스터가 latinLnBrk/eaLnBrk=1 (단어 중간 줄바꿈 허용)이라
    '3|0 fps', '위팔|이' 처럼 끊기므로, 직접 만든 문단은 띄어쓰기 단위로 줄바꿈."""
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("latinLnBrk", "0")
    pPr.set("eaLnBrk", "0")


def _add_runs(paragraph, text, apply_font):
    """'\n' 이 들어간 텍스트는 줄바꿈(<a:br/>)으로 나눠 run 을 만든다."""
    parts = text.split("\n")
    for k, part in enumerate(parts):
        if k > 0:
            paragraph.add_line_break()
        r = paragraph.add_run()
        r.text = part
        apply_font(r.font)
        _korean_lang(r)


def _korean_lang(run):
    """run 언어를 ko-KR 로 지정 — PowerPoint 가 한글을 단어(어절) 단위로 줄바꿈하도록."""
    rPr = run._r.get_or_add_rPr()
    rPr.set("lang", "ko-KR")
    rPr.set("altLang", "en-US")


def _bullet(paragraph, char="•", indent_in=0.16, color="006CB8"):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent_in))))
    pPr.set("indent", str(-int(Inches(indent_in))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont", "a:buClr"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    srgb = etree.SubElement(buClr, qn("a:srgbClr"))
    srgb.set("val", color)
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", "Arial")
    buChar = etree.SubElement(pPr, qn("a:buChar"))
    buChar.set("char", char)


def add_text(slide, x, y, w, h, paras, size=11, color=TXT, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, margin=0.0, space_after=0, line_spacing=None, name=None):
    """paras: list of paragraphs; each paragraph is str or list of (text, {opts}) runs.
    paragraph-level opts via dict {"runs": [...], "bullet": True, "align": ...}"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    m = Inches(margin)
    tf.margin_left = tf.margin_right = m
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        popts = {}
        if isinstance(para, dict):
            popts = para
            runs = para["runs"]
        elif isinstance(para, str):
            runs = [(para, {})]
        else:
            runs = para
        p.alignment = popts.get("align", align)
        if space_after or popts.get("space_after"):
            p.space_after = Pt(popts.get("space_after", space_after))
        if line_spacing:
            p.line_spacing = line_spacing
        _word_wrap_rules(p)
        if popts.get("bullet"):
            _bullet(p, color=popts.get("bullet_color", "006CB8"))
        for text, o in runs:
            def fmt(f, o=o):
                f.size = Pt(o.get("size", popts.get("size", size)))
                f.bold = o.get("bold", bold)
                f.italic = o.get("italic", False)
                f.color.rgb = o.get("color", popts.get("color", color))
                f.name = o.get("font", FONT)
            _add_runs(p, text, fmt)
    return tb


def add_box(slide, x, y, w, h, fill=WHITE, line=LINE, radius=0.06, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            line_w=0.75, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(line_w)
    s.shadow.inherit = False
    s.text_frame.text = ""
    return s


def box_text(shape, paras, size=10, color=TXT, bold=False, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, margin=0.05):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = anchor
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _word_wrap_rules(p)
        runs = [(para, {})] if isinstance(para, str) else para
        for text, o in runs:
            def fmt(f, o=o):
                f.size = Pt(o.get("size", size))
                f.bold = o.get("bold", bold)
                f.color.rgb = o.get("color", color)
                f.name = FONT
            _add_runs(p, text, fmt)


def add_badge(slide, x, y, d, text, fill=BLUE, size=10):
    s = add_box(slide, x, y, d, d, fill=fill, line=None, shape=MSO_SHAPE.OVAL)
    box_text(s, [text], size=size, color=WHITE, bold=True, margin=0)
    return s


def add_picture_fit(slide, path, x, y, max_w, max_h, center=True, name=None):
    im = Image.open(path)
    ar = im.size[1] / im.size[0]
    w = max_w
    h = w * ar
    if h > max_h:
        h = max_h
        w = h / ar
    px = x + (max_w - w) / 2 if center else x
    pic = slide.shapes.add_picture(path, Inches(px), Inches(y), Inches(w), Inches(h))
    if name:
        pic.name = name
    return pic, (px, y, w, h)


def add_arrow(slide, x, y, w=0.22, h=0.22, color=MUTED):
    s = add_box(slide, x, y, w, h, fill=color, line=None, shape=MSO_SHAPE.RIGHT_ARROW)
    return s


def card(slide, x, y, w, h, num, title, num_fill=BLUE, title_color=BLUE, name=None):
    add_box(slide, x, y, w, h, name=name)
    if num:
        add_badge(slide, x + 0.12, y + 0.11, 0.27, num, fill=num_fill, size=10)
        add_text(slide, x + 0.46, y + 0.08, w - 0.55, 0.32, [title], size=12, bold=True,
                 color=title_color, anchor=MSO_ANCHOR.MIDDLE)
    else:
        add_text(slide, x + 0.14, y + 0.08, w - 0.25, 0.32, [title], size=12, bold=True,
                 color=title_color, anchor=MSO_ANCHOR.MIDDLE)


def style_chart_axes(chart, size=9):
    from pptx.enum.chart import XL_TICK_LABEL_POSITION  # noqa: F401
    ca, va = chart.category_axis, chart.value_axis
    for ax in (ca, va):
        ax.tick_labels.font.size = Pt(size)
        ax.tick_labels.font.color.rgb = TXT
        ax.tick_labels.font.name = FONT
        ax.format.line.color.rgb = LINE
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE6, 0xE9, 0xEE)
    va.major_gridlines.format.line.width = Pt(0.5)
    ca.has_major_gridlines = False


def _tick_skip_one(axis):
    """카테고리 라벨을 하나도 건너뛰지 않도록 <c:tickLblSkip val=1/> 지정."""
    ax = axis._element
    for el in ax.findall(qn("c:tickLblSkip")):
        ax.remove(el)
    skip = etree.SubElement(ax, qn("c:tickLblSkip"))
    skip.set("val", "1")
    # schema order: tickLblSkip must come after c:lblOffset / before c:tickMarkSkip, c:noMultiLvlLbl
    nm = ax.find(qn("c:noMultiLvlLbl"))
    if nm is not None:
        nm.addprevious(skip)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text

