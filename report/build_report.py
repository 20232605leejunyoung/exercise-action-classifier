"""
report/build_report.py
---------------------------------------------------------------
기말 프로젝트 보고서 템플릿(report/Final_Project_Report_Template.pptx)을 채워 보고서 PPT 를 만든다.
results/ 의 실험 표·그림(run_experiments.py, p5, p6 결과)을 읽는다. 테스트 결과가 있으면 자동으로 들어간다.

Usage:
    python report/build_report.py [output.pptx]
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from pptx_helpers import *  # noqa: E402,F401,F403
from pptx_helpers import _add_runs, _word_wrap_rules  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402
from utils.action_lib import CLASSES  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
TEMPLATE = HERE / "Final_Project_Report_Template.pptx"
REPO_URL = "https://github.com/20232605leejunyoung/exercise-action-classifier"
DARK = RGBColor(0x1F, 0x29, 0x37)
GREEN = RGBColor(0x2E, 0x8B, 0x57)
CLS_KO = {"jumping_jack": "점핑잭", "lunge": "런지", "squat": "스쿼트"}

SECTIONS = {1: "01  데이터셋  Dataset", 2: "02  모델과 실험  Model & Experiments",
            3: "03  분석과 시각화  Analysis & Visualization", 4: "04  재현성  Reproducibility"}


# ------------------------------------------------------------------ slide plumbing
def clone_slide(prs, src, keep_code=False):
    new = prs.slides.add_slide(src.slide_layout)
    for ph in list(new.placeholders):
        remove(ph)
    for el in src.shapes._spTree.iterchildren():
        if el.tag.split("}")[1] in ("sp", "grpSp", "pic", "cxnSp", "graphicFrame"):
            new.shapes._spTree.append(copy.deepcopy(el))
    if not keep_code:
        for sh in list(new.shapes):
            if sh.name == "Code":
                remove(sh)
    return new


def body_slide(prs, tmpl, sec, title, message, keep_code=False):
    s = clone_slide(prs, tmpl[sec], keep_code)
    add_text(s, 0.6, 1.42, 12.1, 0.42, [title], size=20, bold=True, color=DARK)
    if message:
        add_text(s, 0.6, 1.86, 12.1, 0.36, [message], size=12.5, color=BLUE)
    return s


def bullets(slide, x, y, w, h, items, size=11, space=4):
    paras = []
    for it in items:
        if isinstance(it, tuple):
            runs = [(it[0] + "  ", {"bold": True, "color": BLUE}), (it[1], {})]
        else:
            runs = [(it, {})]
        paras.append({"runs": runs, "bullet": True, "space_after": space})
    return add_text(slide, x, y, w, h, paras, size=size, line_spacing=1.05)


def titled_card(slide, x, y, w, h, title, items, size=10.5, num=None, fill=TINT):
    add_box(slide, x, y, w, h, fill=fill)
    if num:
        add_badge(slide, x + 0.12, y + 0.11, 0.27, num, size=10)
        add_text(slide, x + 0.46, y + 0.08, w - 0.55, 0.32, [title], size=12, bold=True, color=BLUE,
                 anchor=MSO_ANCHOR.MIDDLE)
    else:
        add_text(slide, x + 0.15, y + 0.08, w - 0.3, 0.32, [title], size=12, bold=True, color=BLUE,
                 anchor=MSO_ANCHOR.MIDDLE)
    if items:
        bullets(slide, x + 0.15, y + 0.48, w - 0.3, h - 0.55, items, size=size)


def add_table(slide, x, y, rows, col_w, row_h=0.34, size=10, fills=None, bold_cells=(), aligns=None,
              header_fill=BLUE):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(col_w)),
                                 Inches(row_h * len(rows)))
    tbl = shp.table
    tblPr = tbl._tbl.tblPr
    for k in ("bandRow", "firstRow"):
        tblPr.set(k, "0")
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = header_fill
            else:
                c.fill.fore_color.rgb = (fills or {}).get(i, WHITE if i % 2 else TINT)
            p = c.text_frame.paragraphs[0]
            c.text_frame.word_wrap = True
            p.alignment = (aligns[j] if aligns else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER))
            _word_wrap_rules(p)

            def fmt(f, i=i, j=j):
                f.size = Pt(size)
                f.bold = i == 0 or (i, j) in bold_cells
                f.color.rgb = WHITE if i == 0 else TXT
                f.name = FONT
            _add_runs(p, str(val), fmt)
    return shp


def flow(slide, x, y, w, h, boxes, gap=0.32, size=10):
    n = len(boxes)
    bw = (w - gap * (n - 1)) / n
    for k, (title, body) in enumerate(boxes):
        bx = x + k * (bw + gap)
        b = add_box(slide, bx, y, bw, h, fill=WHITE, line=BLUE, line_w=1.0)
        box_text(b, [[(title, {"bold": True, "color": BLUE, "size": size + 1})], body], size=size)
        if k < n - 1:
            add_arrow(slide, bx + bw + 0.05, y + h / 2 - 0.11, w=gap - 0.1, color=BLUE)


def code_box(slide, x, y, w, h, lines, size=10.5):
    shp = [s for s in slide.shapes if s.name == "Code"][0]
    shp.left, shp.top, shp.width, shp.height = Inches(x), Inches(y), Inches(w), Inches(h)
    tf = shp.text_frame
    p0 = tf.paragraphs[0]
    proto = copy.deepcopy(p0._p)
    for extra in tf.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    p0._p.getparent().remove(p0._p)
    for line in lines:
        p = copy.deepcopy(proto)
        runs = p.findall(qn("a:r"))
        for r in runs[1:]:
            p.remove(r)
        runs[0].find(qn("a:t")).text = line
        rpr = runs[0].find(qn("a:rPr"))
        rpr.set("sz", str(int(size * 100)))
        is_comment = line.lstrip().startswith("#")
        fill = rpr.find(qn("a:solidFill"))
        if fill is not None:
            for ch in list(fill):
                fill.remove(ch)
            clr = etree.SubElement(fill, qn("a:srgbClr"))
            clr.set("val", "9AA5B1" if is_comment else "E8EDF2")
        tf._txBody.append(p)


def pic(slide, name, x, y, w, h, center=True):
    path = str(name) if Path(name).is_absolute() else str(FIG / name)
    return add_picture_fit(slide, path, x, y, w, h, center=center)[1]


def caption(slide, x, y, w, text, size=9):
    add_text(slide, x, y, w, 0.28, [text], size=size, color=MUTED, align=PP_ALIGN.CENTER)


# ------------------------------------------------------------------ data
def load():
    ex = pd.read_csv(RES / "experiments.csv").drop_duplicates("id", keep="last").set_index("id")
    causes = pd.read_csv(RES / "e4_error_causes.csv", index_col=0)
    test = pd.read_csv(RES / "test_predictions.csv") if (RES / "test_predictions.csv").exists() else None
    from utils.action_lib import CLASSES, Config, build_xy, load_split
    V = load_split("train")
    _, y, _ = build_xy(V, Config())
    stats = {"clips": {c: sum(1 for v in V if v["label"] == k) for k, c in enumerate(CLASSES)},
             "windows": dict(zip(CLASSES, np.bincount(y, minlength=3).tolist())),
             "len": {c: int(np.median([len(v["xyz"]) for v in V if v["label"] == k])) for k, c in enumerate(CLASSES)}}
    return ex, causes, test, stats


def acc(ex, i):
    return f"{ex.loc[i, 'vid_acc']:.3f} ± {ex.loc[i, 'vid_acc_sd']:.3f}"


def rec(ex, i, c):
    return f"{ex.loc[i, f'recall_{c}']:.2f}"


def cm(ex, i):
    return json.loads(ex.loc[i, "confusion"])


# ------------------------------------------------------------------ slides
def s_title(s):
    light = RGBColor(0xD6, 0xE9, 0xF8)
    add_text(s, 0.74, 4.42, 11.0, 0.42, ["맨몸 운동 동작 분류 — 스쿼트 · 런지 · 점핑잭"], size=18, color=light)
    add_text(s, 0.74, 4.92, 11.0, 0.36, ["MediaPipe BlazePose 3D 키포인트 + PyTorch 1D 시간 CNN"], size=14, color=light)
    add_text(s, 0.74, 5.4, 6.0, 0.36, ["이준영 · 20232605"], size=14, color=light)
    tb = add_text(s, 0.74, 5.82, 11.0, 0.32, [[("Code  ", {"bold": True}), (REPO_URL.replace("https://", ""), {})]],
                  size=12, color=light)
    run = tb.text_frame.paragraphs[0].runs[-1]
    run.hyperlink.address = REPO_URL
    hl = run._r.find(qn("a:rPr")).find(qn("a:hlinkClick"))
    ext = etree.SubElement(etree.SubElement(hl, qn("a:extLst")), qn("a:ext"), uri="{A12FA001-AC4F-418D-AE19-62706E023703}")
    etree.SubElement(ext, "{http://schemas.microsoft.com/office/drawing/2018/hyperlinkcolor}hlinkClr",
                     nsmap={"ahyp": "http://schemas.microsoft.com/office/drawing/2018/hyperlinkcolor"}, val="tx")


def s_contents(s):
    for sh in list(s.shapes):
        if sh.has_text_frame and sh.text_frame.text.startswith("3쪽부터"):
            remove(sh)


def d1_problem(prs, T, ex, st):
    s = body_slide(prs, T, 1, "문제 정의 · 데이터 선택 · 라벨 규칙",
                   "‘무릎을 굽혔다 펴는’ 스쿼트와 런지를 구분하는 것이 핵심 — 점핑잭은 팔·다리를 함께 쓰는 대조군")
    pic(s, "fig_samples.png", 0.6, 2.35, 7.6, 2.55)
    titled_card(s, 8.45, 2.35, 4.28, 2.6, "왜 UCF101 인가", [
        "공개·인용 가능한 행동 데이터셋 (Soomro et al., 2012)",
        "클래스당 112~127개 영상 (요구: 5개 이상)",
        "25개 그룹(사람·장소) 정보 → 그룹 단위로 나눠 ‘처음 보는 사람’으로 평가 가능",
        "실내·실외, 정면·측면, 저화질 등 조건이 다양",
    ], size=10.5)
    defs = [("squat", "BodyWeightSquats", "두 발을 고정한 채 양 무릎을 함께 굽혀 엉덩이를 내림"),
            ("lunge", "Lunges", "한 발을 앞으로 내딛고 뒷무릎을 바닥 쪽으로 내림 (좌우 교대)"),
            ("jumping_jack", "JumpingJack", "점프하며 팔·다리를 동시에 벌렸다 모음")]
    for k, (c, u, d) in enumerate(defs):
        x = 0.6 + k * 2.6
        add_box(s, x, 5.15, 2.45, 1.95, fill=WHITE)
        add_text(s, x + 0.12, 5.22, 2.2, 0.32, [c], size=13, bold=True, color=BLUE)
        add_text(s, x + 0.12, 5.55, 2.2, 0.28, [f"UCF101 {u} · {st['clips'][c]}개"], size=9.5, color=MUTED)
        add_text(s, x + 0.12, 5.88, 2.2, 1.1, [d], size=10.5)
    titled_card(s, 8.45, 5.15, 4.28, 1.95, "라벨 규칙", [
        "영상 1개 = 라벨 1개 (클립이 이미 동작 단위로 잘려 있음)",
        "라벨 = UCF101 클래스 폴더, 수동 수정 없음 · 변형 동작도 원래 라벨 유지",
        "사람이 한 번도 검출되지 않은 1개(JumpingJack_g13_c01) 제외",
    ], size=10)


def d2_acquire(prs, T, ex, st):
    s = body_slide(prs, T, 1, "데이터 획득 과정과 어려움",
                   "YouTube 수집 실패 → UCF101 전체(6.9 GB) 대신 필요한 3개 클래스 구간(143 MB)만 받아 해결")
    steps = [("YouTube 검색 수집 (pytubefix)", "클래스당 쓸 만한 결과 0~3개 + ‘재생 불가’ 오류 → 클래스당 5개도 못 모음", RED),
             ("UCF101 전체 압축 파일 받기", "6.9 GB, 약 1 MB/s → 2시간 이상. 중간에 끊겨 처음부터 다시 받아야 함", RED),
             ("필요한 클래스 구간만 받기", "RAR 파일 헤더를 HTTP Range 요청으로 이진 탐색 → 3개 클래스 구간(39+27+77 MB)만 받아 압축 해제\n→ scripts/p0_download_ucf101_subset.py", GREEN)]
    for k, (t, d, col) in enumerate(steps):
        y = 2.4 + k * 1.12
        add_box(s, 0.6, y, 5.9, 1.0, fill=WHITE)
        add_badge(s, 0.72, y + 0.12, 0.3, str(k + 1), fill=col)
        add_text(s, 1.15, y + 0.08, 5.2, 0.3, [t], size=12, bold=True, color=col)
        add_text(s, 1.15, y + 0.4, 5.25, 0.6, [d], size=10)
    bullets(s, 0.6, 5.85, 5.9, 1.3, [
        ("검출 실패", "런지 검출률 0.947 (19개 영상은 90% 미만) · 점핑잭 1개 영상은 0% → 제외"),
        ("가려짐", "하체 관절 visibility < 0.5 비율 13~19% (발이 화면 밖·가림)"),
        ("불균형", f"런지 클립이 길어 창 수가 점핑잭의 약 {st['windows']['lunge'] / st['windows']['jumping_jack']:.1f}배 → E2 에서 확인"),
    ], size=10.5)
    rows = [["", "squat", "lunge", "jumping_jack"],
            ["영상 수", st["clips"]["squat"], st["clips"]["lunge"], f"{st['clips']['jumping_jack']} (+1 제외)"],
            ["그룹(사람·장소)", 25, 25, 25],
            ["길이 중앙값 (프레임, 25 fps)", st["len"]["squat"], st["len"]["lunge"], st["len"]["jumping_jack"]],
            ["1회 반복 주기 (프레임)", 41, 74, 29],
            ["사람 검출률", "0.999", "0.947", "0.988"],
            ["30프레임 창 수", st["windows"]["squat"], st["windows"]["lunge"], st["windows"]["jumping_jack"]]]
    add_table(s, 6.85, 2.4, rows, [2.4, 1.1, 1.1, 1.28], row_h=0.36, size=10.5)
    pic(s, "fig_data_stats.png", 6.85, 5.0, 5.88, 2.15)


def d3_preprocess(prs, T, ex, st):
    s = body_slide(prs, T, 1, "전처리와 입력 텐서",
                   "카메라 위치·사람 크기가 달라도 같은 동작이 같은 숫자가 되도록 ‘몸 기준 좌표’로 바꾼 뒤 30프레임씩 자른다")
    flow(s, 0.6, 2.45, 12.13, 1.45, [
        ("① 3D 키포인트", "BlazePose world landmark\n33관절 × (x, y, z)\n25 fps"),
        ("② 몸 기준 정규화", "골반 중심 = 원점\n좌→우 골반 방향 = +x 로 회전\n몸통 길이로 나눔"),
        ("③ 창 자르기", "30프레임 (1.2초)\nstride 15 (50% 겹침)"),
        ("④ 표준화", "학습 세트의\n특징별 평균·표준편차"),
        ("⑤ 입력 텐서", "(N, 30, 99)\nCNN 은 (N, 99, 30)"),
    ], size=10)
    titled_card(s, 0.6, 4.2, 6.9, 2.95, "왜 이렇게 했나", [
        ("영상마다 Pose 새로 생성", "제공 코드는 Pose 객체 하나를 계속 써서 앞 영상의 추적 상태가 다음 영상 첫 프레임에 남음"),
        ("회전은 영상당 한 번", "영상 전체의 골반 방향 중앙값으로 돌림 — 프레임마다 돌리면 몸을 트는 움직임 자체가 지워짐"),
        ("몸통 길이로 나눔", "카메라 거리·키 차이 제거"),
        ("월드 좌표 사용", "이미지 좌표(픽셀)는 화면 속 위치·크기에 따라 값이 바뀜"),
    ], size=10.5)
    titled_card(s, 7.75, 4.2, 4.98, 2.95, "그 밖의 처리", [
        "사람이 검출되지 않은 프레임은 제외 (보간하지 않음)",
        "가장 짧은 클립도 47프레임 → 모든 영상에서 창 1개 이상",
        "테스트 영상(휴대폰 30/60 fps)은 학습과 같은 25 fps 간격으로 다시 샘플링",
        "제공 후처리(저역통과 필터)는 E8 에서 효과를 따로 확인",
    ], size=10.5)


def d4_split(prs, T, ex, st, test):
    s = body_slide(prs, T, 1, "데이터 분할과 테스트 독립성",
                   "같은 그룹(같은 사람·장소)이 학습과 검증에 함께 들어가지 않도록 그룹 단위 5겹 교차검증")
    x0, y0, cw, ch = 1.25, 2.75, 0.215, 0.32
    add_text(s, 0.6, 2.4, 6.0, 0.3, ["UCF101 그룹 g01 ~ g25   (■ 검증  □ 학습)"], size=10, color=MUTED)
    for f in range(5):
        add_text(s, 0.6, y0 + f * (ch + 0.1), 0.6, ch, [f"폴드 {f + 1}"], size=10, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        for g in range(25):
            val = f * 5 <= g < f * 5 + 5
            add_box(s, x0 + g * cw, y0 + f * (ch + 0.1), cw - 0.03, ch, fill=BLUE if val else TINT,
                    line=None, shape=MSO_SHAPE.RECTANGLE)
    titled_card(s, 0.6, 5.0, 6.15, 2.15, "왜 이렇게 나눴나", [
        ("그룹 단위", "같은 그룹 영상은 사람·배경·카메라가 같음 → 영상 단위로 섞으면 ‘본 사람’을 맞히는 문제가 됨"),
        ("교차검증", "g01~g07 한 번만 나누면 검증 영상 103개뿐이라 설정 간 차이(1~3%p)가 시드에 따른 흔들림에 묻힘"),
    ], size=10.5)
    if test is not None:
        t = test[test.model == "final"]
        n = t.groupby("truth").size()
        tline = f"총 {len(t)}개 — " + ", ".join(f"{c} {n.get(c, 0)}" for c in ["squat", "lunge", "jumping_jack"])
    else:
        tline = "클래스별 2개 이상 (촬영 후 개수 기입)"
    titled_card(s, 7.0, 2.4, 5.73, 2.45, "평가 절차", [
        "폴드 5개 × 시드 2개 = 설정마다 10번 학습",
        "지표: 영상 단위 정확도 (창 확률 평균 → argmax), 폴드 평균 ± 표준편차",
        "최종 모델: 설정을 확정한 뒤 25개 그룹 전체로 다시 학습 (30 epoch)",
    ], size=10.5)
    titled_card(s, 7.0, 5.0, 5.73, 2.15, "테스트 세트 — 공개 운동 영상", [
        tline + " (정면·측면·변형 동작 포함)",
        "허리 디스크 부상으로 직접 촬영 불가 → 인터넷 공개 영상 사용 (출처 README)",
        "UCF101 에 없는 사람·장소·카메라 (세로 휴대폰 영상)",
        "학습·검증·설정 선택에 쓰지 않고, 최종 모델 확정 후 한 번만 평가",
    ], size=10)


def m1_model(prs, T, ex, st):
    s = body_slide(prs, T, 2, "베이스라인과 최종 모델 구조",
                   "MLP 는 펼쳐서 ‘몇 번째 프레임에 어떤 자세’를 통째로 외우고, 1D CNN 은 시간축을 따라 같은 필터를 밀며 본다")

    def stack(x, title, sub, layers, col):
        add_text(s, x, 2.4, 3.6, 0.32, [title], size=13, bold=True, color=col)
        add_text(s, x, 2.72, 3.6, 0.28, [sub], size=9.5, color=MUTED)
        for k, (a, b) in enumerate(layers):
            y = 3.1 + k * 0.66
            bx = add_box(s, x, y, 3.6, 0.5, fill=TINT if k else WHITE, line=col)
            box_text(bx, [[(a, {"bold": True}), ("   " + b, {"color": MUTED, "size": 9})]], size=10.5)
            if k < len(layers) - 1:
                add_box(s, x + 1.72, y + 0.51, 0.16, 0.14, fill=col, line=None, shape=MSO_SHAPE.DOWN_ARROW)
    stack(0.6, "베이스라인 MLP (E0)", "제공 p3_train_mlp.py, num_classes=3 · 388,739 파라미터",
          [("입력", "(30, 99)"), ("Flatten", "2970"), ("Linear 128 + ReLU", ""), ("Linear 64 + ReLU", ""),
           ("Linear 3", "softmax")], MUTED)
    stack(4.5, "1D 시간 CNN (E4, 최종)", "73,411 파라미터 (MLP 의 1/5)",
          [("입력", "(99, 30) 관절좌표=채널"), ("Conv1d k5 · 64 + BN + ReLU", "×3"), ("시간축 평균 풀링", "64"),
           ("Dropout 0.3", ""), ("Linear 3", "softmax")], BLUE)
    rows = [["항목", "값"],
            ["손실 / 옵티마이저", "Cross-entropy / Adam, lr 1e-3"],
            ["배치 / 에폭", "16 / 30 (제공 코드와 동일)"],
            ["가중치 선택", "CV: 검증 정확도 최고 epoch\n최종: 30 epoch 마지막"],
            ["영상 판정", "창별 softmax 평균 → argmax\n(제공 p4 방식)"],
            ["반복", "5 폴드 × 시드 2"],
            ["환경", "Python 3.10, PyTorch 2.5.1 (CPU)"]]
    add_table(s, 8.5, 2.4, rows, [1.55, 2.68], row_h=0.5, size=10, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])
    add_text(s, 8.5, 6.05, 4.23, 1.1, [
        "CNN 은 같은 5프레임 필터를 창 전체에 적용하므로, 반복 동작이 창 안 어디에서 시작하든 같은 특징을 얻는다 (시간 이동에 강함)."],
        size=10, color=TXT)


EXP_TEXT = {
    "E0": ("—", "제공 베이스라인 MLP", "기준"),
    "E1": ("카메라 각도가 영상마다 다름", "몸 기준 좌표 정규화", "유지"),
    "E2": ("런지 창이 점핑잭의 3배", "클래스 가중치 손실", "되돌림"),
    "E3": ("런지 1회(74f) > 창(30f)", "창 30 → 60", "되돌림"),
    "E4": ("MLP 가 창 속 위치를 외움", "MLP → 1D CNN", "최종"),
    "E5": ("CNN 에서 창 길이 재확인", "창 30 → 60", "효과 없음"),
    "E6": ("검증 런지 앞다리 좌우 편향", "좌우 반전 증강", "효과 없음"),
    "E7": ("실패 영상의 발목 신뢰도 낮음", "visibility 33개 입력 추가", "오답 이동"),
    "E8": ("BlazePose 프레임 떨림", "저역통과 필터 6 Hz", None),
    "A1": ("E1 효과를 CNN 에서 확인", "E4 에서 정규화만 제거", "정규화 필요"),
}


def e8_verdict(ex):
    d = ex.loc["E8", "vid_acc"] - ex.loc["E4", "vid_acc"]
    return "효과 없음" if abs(d) < 0.01 else ("개선" if d > 0 else "악화")


def m2_table(prs, T, ex, st):
    s = body_slide(prs, T, 2, "실험 요약 — 한 번에 한 가지씩 바꾸기",
                   "5겹 그룹 교차검증 × 시드 2, 영상 단위 정확도 (폴드 평균 ± 표준편차) · 재현율은 영상 단위")
    rows = [["ID", "진단", "바꾼 한 가지", "정확도", "JJ", "Lunge", "Squat", "판단"]]
    ids = [i for i in ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "A1"] if i in ex.index]
    fills, bold = {}, set()
    for r, i in enumerate(ids, 1):
        diag, change, verdict = EXP_TEXT[i]
        verdict = verdict or e8_verdict(ex)
        rows.append([i, diag, change, acc(ex, i), rec(ex, i, "jumping_jack"), rec(ex, i, "lunge"),
                     rec(ex, i, "squat"), verdict])
        if i == "E4":
            fills[r] = RGBColor(0xDC, 0xEB, 0xF7)
            bold |= {(r, j) for j in range(8)}
        if i == "A1":
            fills[r] = RGBColor(0xF4, 0xF4, 0xF4)
    L, C = PP_ALIGN.LEFT, PP_ALIGN.CENTER
    add_table(s, 0.6, 2.4, rows, [0.6, 3.1, 2.75, 1.55, 0.75, 0.75, 0.75, 1.88], row_h=0.41, size=10.5,
              fills=fills, bold_cells=bold, aligns=[C, L, L, C, C, C, C, C])
    add_text(s, 0.6, 2.4 + 0.41 * len(rows) + 0.1, 12.1, 0.5, [
        "JJ = jumping_jack.  E1~E3 은 MLP 기준, E5~E8 은 E4(CNN) 기준에서 한 가지만 바꿈.  A1 은 E4 에서 정규화만 뺀 대조 실험(ablation)."],
        size=9.5, color=MUTED)


def exp_card(s, x, y, w, h, eid, title, diag, change, result, interp, col=BLUE, size=10.5):
    add_box(s, x, y, w, h, fill=WHITE, line=col)
    add_badge(s, x + 0.12, y + 0.12, 0.42, eid, fill=col, size=10)
    add_text(s, x + 0.62, y + 0.12, w - 0.7, 0.42, [title], size=12.5, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE)
    paras = []
    for lab, txt in [("진단", diag), ("변경", change), ("결과", result), ("해석 → 다음", interp)]:
        paras.append({"runs": [(lab, {"bold": True, "color": col, "size": size - 0.5})], "space_after": 1})
        paras.append({"runs": [(txt, {})], "space_after": 9 if size > 11 else 5})
    add_text(s, x + 0.15, y + 0.62, w - 0.3, h - 0.7, paras, size=size, line_spacing=1.1)


def m3_input(prs, T, ex, st):
    s = body_slide(prs, T, 2, "E1 ~ E3 · 입력과 데이터 쪽 변경 (MLP)",
                   "세 가지 모두 평균 정확도를 올리지 못했다 — 문제는 입력보다 ‘MLP 구조’ 쪽이라는 단서")
    c0, c1, c2, c3 = cm(ex, "E0"), cm(ex, "E1"), cm(ex, "E2"), cm(ex, "E3")
    w = 3.95
    exp_card(s, 0.6, 2.4, w, 4.75, "E1", "몸 기준 좌표 정규화",
             "카메라를 향한 방향(골반 기준)이 영상마다 다름. 학습 런지 중앙값 136°, 검증(g01~07) 런지 99° — 측면 영상이 많음",
             "골반 원점·수직축 회전·몸통 길이 스케일 (전처리 ②)",
             f"{acc(ex, 'E0')} → {acc(ex, 'E1')}\n스쿼트 재현율 {rec(ex, 'E0', 'squat')} → {rec(ex, 'E1', 'squat')}, 점핑잭 {rec(ex, 'E0', 'jumping_jack')} → {rec(ex, 'E1', 'jumping_jack')}",
             f"MLP 에서는 평균이 그대로. 그러나 CNN 에서 정규화를 빼면(A1) {ex.loc['E4', 'vid_acc']:.3f} → {ex.loc['A1', 'vid_acc']:.3f} 이므로 유지", size=12)
    exp_card(s, 0.6 + (w + 0.12), 2.4, w, 4.75, "E2", "클래스 가중치 손실",
             f"런지 창이 점핑잭의 약 3배이고, E0 오답이 런지 쪽으로 쏠림 (점핑잭→런지 {c0[0][1]}건)",
             "손실에 클래스별 가중치 N / (K · n_k) 적용",
             f"{acc(ex, 'E1')} → {acc(ex, 'E2')}\n점핑잭→런지 {c1[0][1]} → {c2[0][1]}건",
             "쏠림의 원인은 개수 불균형이 아님 → 되돌림. 영상 판정은 창 평균이라 창 개수 차이의 영향이 작음", size=12)
    exp_card(s, 0.6 + 2 * (w + 0.12), 2.4, w, 4.75, "E3", "창 길이 30 → 60",
             "런지 1회 반복이 약 74프레임 — 30프레임 창에는 동작의 일부만 들어감",
             "seq_len 60 (짧은 클립은 앞뒤 반복으로 채움)",
             f"{acc(ex, 'E1')} → {acc(ex, 'E3')}\n점핑잭 재현율 {rec(ex, 'E1', 'jumping_jack')} → {rec(ex, 'E3', 'jumping_jack')}, 점핑잭→런지 {c3[0][1]}건",
             "입력이 5940차원으로 커져 MLP 가 더 외우고, 짧은 점핑잭 클립(중앙 85프레임)은 창이 1~2개뿐 → 되돌림. 다음: 창 속 위치에 덜 민감한 구조",
             col=RED, size=12)


def m4_model(prs, T, ex, st):
    s = body_slide(prs, T, 2, "E4 ~ E8 · 모델 쪽 변경 (1D CNN)",
                   "CNN 으로 바꾼 E4 가 가장 크게 올랐고, 그 위에 더한 변경들은 표준편차 안의 차이였다")
    exp_card(s, 0.6, 2.4, 6.0, 4.75, "E4", "MLP → 1D 시간 CNN",
             "E0 학습 1.00 vs 검증 창 0.90 — Flatten MLP 가 ‘몇 번째 프레임에 어떤 자세’를 외움",
             "Conv1d ×3 + 시간축 평균 풀링 (파라미터 1/5)",
             f"{acc(ex, 'E1')} → {acc(ex, 'E4')} · 가장 나쁜 폴드 {min(json.loads(ex.loc['E1', 'fold_acc'])):.3f} → {min(json.loads(ex.loc['E4', 'fold_acc'])):.3f}",
             "학습–검증 차이가 줄어듦(아래) → 최종 모델. 다음: CNN 에서 창·증강·입력 재확인", size=10.5)
    pic(s, "fig_curves.png", 0.75, 5.32, 5.7, 1.55)
    caption(s, 0.75, 6.86, 5.7, "학습(점선)·검증(실선) 창 정확도, 5폴드 × 시드 2 평균", size=8.5)
    small = [("E5", "창 60 (CNN)", f"{acc(ex, 'E5')}", "CNN 은 30프레임으로 충분. 점핑잭 재현율은 오히려 ↓"),
             ("E6", "좌우 반전 증강", f"{acc(ex, 'E6')}", f"스쿼트 {rec(ex, 'E4', 'squat')}→{rec(ex, 'E6', 'squat')} ↑, 점핑잭 {rec(ex, 'E4', 'jumping_jack')}→{rec(ex, 'E6', 'jumping_jack')} ↓ — 평균 동일"),
             ("E7", "visibility 입력", f"{acc(ex, 'E7')}", f"점핑잭→런지 {cm(ex, 'E4')[0][1]}→{cm(ex, 'E7')[0][1]}, 점핑잭→스쿼트 {cm(ex, 'E4')[0][2]}→{cm(ex, 'E7')[0][2]} — 오답이 옮겨감")]
    if "E8" in ex.index:
        small.append(("E8", "저역통과 6 Hz", f"{acc(ex, 'E8')}", e8_text(ex)))
    for k, (eid, t, a, d) in enumerate(small):
        x = 6.8 + (k % 2) * 3.03
        y = 2.4 + (k // 2) * 1.68
        add_box(s, x, y, 2.9, 1.55, fill=TINT)
        add_badge(s, x + 0.1, y + 0.1, 0.4, eid, fill=MUTED, size=9)
        add_text(s, x + 0.58, y + 0.08, 2.25, 0.3, [t], size=11.5, bold=True, color=TXT)
        add_text(s, x + 0.58, y + 0.38, 2.25, 0.25, [a], size=10.5, bold=True, color=BLUE)
        add_text(s, x + 0.12, y + 0.72, 2.68, 0.8, [d], size=9.5)
    b = add_box(s, 6.8, 5.78, 5.93, 1.37, fill=WHITE, line=BLUE)
    add_text(s, 6.95, 5.85, 5.65, 1.25, [
        {"runs": [("E5 ~ E8 해석", {"bold": True, "color": BLUE})], "space_after": 3},
        {"runs": [("E4 와의 차이(0.001~0.005)가 폴드 표준편차(약 ±0.04)보다 훨씬 작음 → 의미 있는 개선이 아님. 같은 성능이면 더 단순한 E4 유지.", {})], "bullet": True, "space_after": 3},
        {"runs": [("남은 오류는 모델보다 데이터 쪽 원인 → 03 장에서 영상을 다시 봄.", {})], "bullet": True},
    ], size=10)


def e8_text(ex):
    v = e8_verdict(ex)
    if v == "효과 없음":
        return "떨림은 CNN 의 시간 필터·창 평균이 이미 흡수 — 차이 없음"
    return f"E4 대비 {ex.loc['E8', 'vid_acc'] - ex.loc['E4', 'vid_acc']:+.3f}"


def m5_baseline(prs, T, ex, st):
    s = body_slide(prs, T, 2, "베이스라인 대비 결과와 최종 선택",
                   f"최종 E4: 영상 정확도 {ex.loc['E0', 'vid_acc']:.3f} → {ex.loc['E4', 'vid_acc']:.3f}, 파라미터는 1/5")
    pic(s, "fig_experiments.png", 0.6, 2.35, 7.3, 3.2)
    caption(s, 0.6, 5.55, 7.3, "실험별 영상 단위 정확도 (막대 = 5폴드 평균, 오차 막대 = 폴드 간 표준편차)")
    e0f, e4f = json.loads(ex.loc["E0", "fold_acc"]), json.loads(ex.loc["E4", "fold_acc"])
    win = sum(b >= a for a, b in zip(e0f, e4f))
    stats = [("영상 정확도", f"{ex.loc['E0', 'vid_acc']:.3f}", f"{ex.loc['E4', 'vid_acc']:.3f}"),
             ("가장 나쁜 폴드", f"{min(e0f):.3f}", f"{min(e4f):.3f}"),
             ("점핑잭 재현율", rec(ex, "E0", "jumping_jack"), rec(ex, "E4", "jumping_jack")),
             ("파라미터 수", "388,739", "73,411")]
    add_text(s, 8.2, 2.35, 4.5, 0.3, [[("베이스라인 E0", {"color": MUTED}), ("   →   ", {}), ("최종 E4", {"color": BLUE, "bold": True})]],
             size=11, align=PP_ALIGN.CENTER)
    for k, (lab, a, b) in enumerate(stats):
        y = 2.75 + k * 0.72
        add_box(s, 8.2, y, 4.53, 0.62, fill=TINT, line=None)
        add_text(s, 8.32, y, 1.6, 0.62, [lab], size=10.5, color=TXT, anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, 9.9, y, 1.2, 0.62, [a], size=16, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, 11.05, y, 0.3, 0.62, ["→"], size=14, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, 11.35, y, 1.3, 0.62, [b], size=18, bold=True, color=BLUE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    bullets(s, 0.6, 5.95, 12.1, 1.2, [
        ("정직한 해석", f"향상폭 +{ex.loc['E4', 'vid_acc'] - ex.loc['E0', 'vid_acc']:.3f} 은 폴드 표준편차({ex.loc['E0', 'vid_acc_sd']:.3f})와 비슷한 크기 — 다만 5개 폴드 중 {win}개에서 E4 ≥ E0 이고, 가장 나쁜 폴드가 크게 좋아짐"),
        ("최종 선택", "E4 (몸 기준 정규화 + 1D CNN, 창 30). E5~E8 은 차이가 없어 더 단순한 E4 유지 → checkpoints/final_model.pt"),
    ], size=10.5)


def a1_confusion(prs, T, ex, st, causes):
    s = body_slide(prs, T, 3, "혼동 행렬 — 무엇을 헷갈리나",
                   "런지는 거의 완벽, 오답은 대부분 ‘점핑잭 → 런지 / 스쿼트’ — 그리고 몇몇 그룹에 몰려 있다")
    pic(s, RES / "exp_E0_confusion.png", 0.6, 2.35, 3.9, 3.4)
    pic(s, RES / "exp_E4_confusion.png", 4.6, 2.35, 3.9, 3.4)
    caption(s, 0.6, 5.75, 3.9, "베이스라인 E0")
    caption(s, 4.6, 5.75, 3.9, "최종 E4")
    c0, c4 = cm(ex, "E0"), cm(ex, "E4")
    total = int(causes["n"].sum())
    top = causes.iloc[0]
    bullets(s, 8.75, 2.45, 3.98, 4.7, [
        ("런지", f"재현율 {rec(ex, 'E0', 'lunge')} → {rec(ex, 'E4', 'lunge')}. 한 다리만 앞으로 나가는 비대칭 자세가 뚜렷"),
        ("점핑잭 → 런지", f"{c0[0][1]} → {c4[0][1]}건 (가장 크게 줄어듦)"),
        ("점핑잭 → 스쿼트", f"{c0[0][2]} → {c4[0][2]}건 (오히려 늘어남)"),
        ("스쿼트 → 런지·점핑잭", f"{c0[2][1]}+{c0[2][0]} → {c4[2][1]}+{c4[2][0]}건"),
        ("몰림", f"E4 오답 {total}건 중 {int(top['n'])}건이 g06·g08 두 그룹 → 다음 장에서 영상을 다시 확인"),
    ], size=10.5, space=7)
    add_text(s, 0.6, 6.1, 7.9, 0.9, [
        "10번 학습(5폴드 × 시드 2)의 합계라 영상 1개가 2번씩 집계됨. 행 = 정답, 열 = 예측. 저장 코드: sklearn confusion_matrix + ConfusionMatrixDisplay (scripts/run_experiments.py)"],
        size=9.5, color=MUTED)


def a2_failures(prs, T, ex, st, causes):
    s = body_slide(prs, T, 3, "틀린 영상 다시 보기 — 데이터 쪽 원인 vs 모델 쪽 원인",
                   "E4 오답 31건을 영상으로 다시 확인: 대부분은 포즈 추정·촬영 문제라 모델을 바꿔도 남는다")
    pic(s, "fig_failures.png", 0.6, 2.3, 12.13, 2.75)
    side = {"다른 사람 추적": ("데이터 · 포즈 추정", "화면에 여러 명 → MediaPipe 가 운동하지 않는 사람을 추적 (①②)"),
            "몸 일부 화면 밖": ("데이터 · 촬영", "근접 촬영으로 발이 잘림, 발목 visibility 0.28 (③)"),
            "변형 동작(팔 벌림)": ("데이터 · 라벨 정의", "팔을 옆으로 벌리는 스쿼트 → 점핑잭의 팔 동작과 닮음 (④)"),
            "측면 시점": ("데이터 · 분포", "벌리는 동작이 카메라 깊이 방향 → 단안 3D 추정이 부정확"),
            "정상 영상(모델 오류)": ("모델", "사람·각도·추적 모두 정상인데 틀림 (점핑잭 g04, g12)")}
    rows = [["원인 (영상을 보고 분류)", "오답 / 영상", "어느 쪽", "근거"]]
    model_n = 0
    for name, r in causes.iterrows():
        sd, why = side.get(name, ("", ""))
        rows.append([name, f"{int(r['n'])}건 / {int(r['videos'])}개", sd, why])
        if sd == "모델":
            model_n += int(r["n"])
    fills = {i: RGBColor(0xFD, 0xEE, 0xE8) for i, r in enumerate(rows) if r[2] == "모델"}
    add_table(s, 0.6, 5.2, rows, [2.3, 1.35, 1.75, 6.73], row_h=0.3, size=9.5, fills=fills,
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT])
    total = int(causes["n"].sum())
    add_text(s, 0.6, 5.2 + 0.3 * len(rows) + 0.05, 12.1, 0.3, [[
        ("→ ", {"bold": True, "color": BLUE}),
        (f"{total}건 중 {total - model_n}건({(total - model_n) / total:.0%})이 데이터 쪽 원인. ", {"bold": True}),
        ("실험 E5~E8 에서 모델을 더 바꿔도 오르지 않은 이유와 일치한다.", {})]], size=10.5)


def a3_test(prs, T, ex, st, test):
    s = body_slide(prs, T, 3, "처음 보는 영상(테스트) 결과",
                   "학습에 쓰지 않은 사람·장소·카메라 영상 6개 — 기본 동작은 모두 맞혔고, 점핑잭 변형 모음 1개를 틀렸다")
    if test is None:
        b = add_box(s, 0.6, 2.4, 12.13, 4.75, fill=TINT, line=LINE)
        box_text(b, ["테스트 영상을 넣은 뒤 자동으로 채워짐",
                     "python scripts/p1_1_extract_keypoints.py --split test  →  python scripts/p5_evaluate_test.py"],
                 size=14, color=MUTED)
        return
    f, b_ = test[test.model == "final"], test[test.model == "baseline"]
    accf, accb = (f.truth == f.pred).mean(), (b_.truth == b_.pred).mean()
    pic(s, RES / "test_confusion_final.png", 0.6, 2.3, 2.65, 2.3)
    pic(s, RES / "test_confusion_baseline.png", 3.3, 2.3, 2.65, 2.3)
    caption(s, 0.6, 4.6, 2.65, f"최종 E4 — {(f.truth == f.pred).sum()}/{len(f)}")
    caption(s, 3.3, 4.6, 2.65, f"베이스라인 E0 — {(b_.truth == b_.pred).sum()}/{len(b_)}")
    rows = [["영상", "정답", "예측", "확신도 (E4 / E0)", "창 정답률 (E4 / E0)"]]
    fills = {}
    bmap = b_.set_index("video")
    for k, r in enumerate(f.itertuples(), 1):
        rb = bmap.loc[r.video]
        rows.append([r.video.split("/")[-1], r.truth, r.pred, f"{r.conf:.2f} / {rb.conf:.2f}",
                     f"{r.window_acc:.2f} / {rb.window_acc:.2f}"])
        if r.truth != r.pred:
            fills[k] = RGBColor(0xFD, 0xEE, 0xE8)
    add_table(s, 6.15, 2.3, rows, [2.2, 1.05, 0.95, 1.15, 1.23], row_h=0.3, size=8.5, fills=fills)
    wrong = f[f.truth != f.pred]
    if len(wrong):
        w, wb = wrong.iloc[0], bmap.loc[wrong.iloc[0].video]
        bullets(s, 6.15, 4.5, 6.6, 0.75, [
            ("확신도", f"둘 다 틀렸지만 E4 는 {w.conf:.2f} 로 덜 확신하며 틀림 (E0 {wb.conf:.2f}) · 창 정답률 {w.window_acc:.2f} vs {wb.window_acc:.2f}"),
        ], size=9.5)
    pic(s, "fig_test_failure.png", 0.6, 5.0, 12.13, 1.6)
    add_text(s, 0.6, 6.62, 12.13, 0.55, [[
        ("실패 영상 다시 보기  ", {"bold": True, "color": BLUE}),
        ("점핑잭 변형 8가지를 이어 붙인 영상. 1번(기본)·4번만 점핑잭으로 맞히고 나머지 변형은 스쿼트로 예측 — "
         "UCF101 점핑잭은 기본형 위주라 팔 동작이 바뀌면 일반화하지 못함 (데이터 쪽 원인: 라벨 정의·분포). "
         "CV 실패 ④(팔을 벌린 스쿼트 → 점핑잭)와 같은 종류의 실패.", {})]], size=9.5)


def a4_vis(prs, T, ex, st, test):
    s = body_slide(prs, T, 3, "시각화 — 데모 영상에서 무엇을 보여주나",
                   "무엇으로 분류했는지, 언제 틀렸는지, 얼마나 확신하는지를 한 화면에 표시")
    demo = FIG / "fig_demo_test.png"
    pic(s, demo if demo.exists() else FIG / "fig_demo_ucf.png", 0.6, 2.35, 7.6, 4.0, center=False)
    caption(s, 0.6, 6.4, 7.6, ("테스트 영상(점핑잭 변형 모음) 데모 캡처 — 왼쪽: 맞힌 순간(1번 기본형), 오른쪽: 틀린 순간(2번 변형)"
                               if demo.exists() else "scripts/p4_demo_video.py 출력 화면 캡처"))
    items = [("① 상단 바", "현재 시점 예측 클래스 + 확신도. 색 = 클래스"),
             ("② 스켈레톤", "MediaPipe 이미지 좌표 관절을 영상 위에 그림 — 추적 대상이 맞는지 바로 보임"),
             ("③ 확률 막대", "세 클래스 확률. 프레임 t 의 확률 = t 를 포함하는 창(stride 5)들의 평균"),
             ("④ 타임라인", "영상 전체의 프레임별 예측 색. 빨간 표시 = 정답과 다른 구간"),
             ("⑤ 틀린 순간", "빨간 테두리 + WRONG 표시"),
             ("⑥ 전체 판정", "창 확률 평균 (보고서의 영상 단위 정확도와 같은 방식)")]
    bullets(s, 8.45, 2.4, 4.28, 4.75, items, size=10.5, space=7)


def a5_future(prs, T, ex, st, causes):
    s = body_slide(prs, T, 3, "다른 사람·각도에서는? — 예상 실패와 개선 방향",
                   "실패 분석에서 확인한 약점을 근거로, 새로운 환경에서 무너질 지점과 고칠 방법을 정리")
    titled_card(s, 0.6, 2.4, 6.0, 3.25, "예상 실패 (근거)", [
        ("여러 사람이 나오는 영상", "추적 대상이 바뀌면 그대로 오답 — 현재 오답의 45%"),
        ("측면 촬영", "점핑잭의 벌림이 깊이 방향이 됨 (g11), 측면 스쿼트 → 런지 (g04)"),
        ("근접·하체 잘림", "발목이 안 보이면 스쿼트 → 런지 (g03)"),
        ("변형 동작", "팔을 벌리는 스쿼트, 반쯤만 하는 점핑잭"),
        ("세 동작이 아닌 움직임", "서 있기·걷기도 셋 중 하나로 예측 (‘기타’ 클래스 없음)"),
        ("아주 느린 반복", "30프레임(1.2초) 창에 동작 일부만 들어감 (런지 1회 약 3초)"),
    ], size=10.5)
    titled_card(s, 6.85, 2.4, 2.85, 3.25, "데이터 쪽 개선", [
        "여러 명 검출 후 가장 크게 움직이는 사람만 추적",
        "측면·근접 영상 보강 (직접 촬영)",
        "‘기타/정지’ 클래스 추가",
        "visibility 낮은 프레임 제외·표시",
    ], size=10.5)
    titled_card(s, 9.88, 2.4, 2.85, 3.25, "모델 쪽 개선", [
        "수직축 회전 증강 (±90°) 으로 시점 다양화",
        "속도 증강 (0.8~1.2배) 으로 반복 속도 다양화",
        "창 30·60 을 함께 쓰는 다중 스케일 구조",
        "확신도 낮으면 ‘모름’ 출력",
    ], size=10.5)
    c4 = cm(ex, "E4")
    n_all, n_err = int(np.sum(c4)), int(np.sum(c4) - np.trace(c4))
    n_trk = int(causes.loc["다른 사람 추적", "n"])
    add_box(s, 0.6, 5.85, 12.13, 1.3, fill=WHITE, line=BLUE, line_w=1.25)
    add_badge(s, 0.78, 6.2, 0.55, "1순위", size=9)
    add_text(s, 1.5, 5.95, 11.1, 1.1, [
        [("가장 먼저: 추적 대상 고정", {"bold": True, "color": BLUE, "size": 13})],
        f"‘다른 사람 추적’ 오답 {n_trk}건만 없어져도 CV 영상 정확도는 {(n_all - n_err) / n_all:.3f} → {(n_all - n_err + n_trk) / n_all:.3f} (상한 추정, 10회 학습 합계 {n_all}건 기준). "
        "모델 구조를 바꾼 E5~E8 의 변화(±0.005)보다 훨씬 큰 효과가 예상된다.",
    ], size=10.5, anchor=MSO_ANCHOR.MIDDLE)


def r1_repro(prs, T, ex, st):
    s = body_slide(prs, T, 4, "재현성 — GitHub 레포와 실행 순서",
                   "영상 없이 키포인트·라벨·학습된 모델만으로 학습·평가·데모를 다시 돌릴 수 있게 구성")
    code_el = [sh for sh in T[3].shapes if sh.name == "Code"][0]._element
    s.shapes._spTree.append(copy.deepcopy(code_el))
    tb = add_text(s, 0.6, 2.35, 6.0, 0.35, [[("GitHub  ", {"bold": True, "color": BLUE}), (REPO_URL.replace("https://", ""), {})]], size=12)
    tb.text_frame.paragraphs[0].runs[-1].hyperlink.address = REPO_URL
    rows = [["폴더 / 파일", "내용"],
            ["data/raw_keypoints/", "UCF101 361개 영상 키포인트 (npz, 제공 형식)"],
            ["data/test_keypoints/", "테스트 영상 6개 키포인트"],
            ["data/ucf101_manifest.csv", "영상 ↔ 클래스 ↔ 그룹 (라벨)"],
            ["utils/action_lib.py", "전처리 · 모델 · 학습/평가"],
            ["scripts/ p0 ~ p6", "다운로드 · 추출 · 실험 · 학습 · 데모"],
            ["checkpoints/", "final_model.pt, baseline_mlp.pt"],
            ["results/", "실험 표 · 혼동 행렬 · 그림"],
            ["README.md, requirements.txt", "Python 3.10, 설치·실행 방법"]]
    add_table(s, 0.6, 2.8, rows, [2.45, 3.75], row_h=0.36, size=10, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])
    add_text(s, 0.6, 6.12, 6.2, 1.0, [
        "영상(.avi/.mp4)은 .gitignore 로 제외. UCF101 원본은 p0 스크립트로 다시 받을 수 있음."], size=9.5, color=MUTED)
    code_box(s, 7.05, 2.35, 5.68, 4.2, [
        "# 1) 설치 (Python 3.10)",
        "pip install -r requirements.txt",
        "",
        "# 2) 학습 → checkpoints/final_model.pt",
        "python scripts/p3_train_final.py",
        "",
        "# 3) 테스트 평가 (data/test_videos/<class>/)",
        "python scripts/p1_1_extract_keypoints.py --split test",
        "python scripts/p5_evaluate_test.py",
        "",
        "# 4) 데모 영상 → data/output/demo/",
        "python scripts/p4_demo_video.py --all",
        "python scripts/p7_make_demo_montage.py  # 1~3분 합본",
        "",
        "# (선택) 실험 표 재현 · 그림 · 보고서",
        "python scripts/run_experiments.py",
        "python scripts/p6_make_figures.py",
    ], size=10.5)


# ------------------------------------------------------------------ main
def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "Final_Project_Report.pptx"
    ex, causes, test, st = load()
    prs = Presentation(str(TEMPLATE))
    orig = list(prs.slides)
    T = {1: orig[2], 2: orig[3], 3: orig[4], 4: orig[5]}
    s_title(orig[0])
    s_contents(orig[1])
    n0 = len(prs.slides)
    d1_problem(prs, T, ex, st); d2_acquire(prs, T, ex, st); d3_preprocess(prs, T, ex, st); d4_split(prs, T, ex, st, test)
    m1_model(prs, T, ex, st); m2_table(prs, T, ex, st); m3_input(prs, T, ex, st); m4_model(prs, T, ex, st)
    m5_baseline(prs, T, ex, st)
    a1_confusion(prs, T, ex, st, causes); a2_failures(prs, T, ex, st, causes); a3_test(prs, T, ex, st, test)
    a4_vis(prs, T, ex, st, test); a5_future(prs, T, ex, st, causes)
    r1_repro(prs, T, ex, st)
    # 순서: 표지, 구성, 본문..., 감사 / 템플릿의 빈 섹션 슬라이드 4장은 삭제
    lst = prs.slides._sldIdLst
    ids = list(lst)
    new = ids[n0:]
    for el in ids[2:6]:
        prs.part.drop_rel(el.get(qn("r:id")))
    for el in ids[2:]:
        lst.remove(el)
    for el in new:
        lst.append(el)
    lst.append(ids[6])
    prs.save(str(out))
    print(f"Saved → {out}  (본문 {len(new)}장)")


if __name__ == "__main__":
    main()
