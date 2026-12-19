"""
p6_make_figures.py
---------------------------------------------------------------
보고서용 그림 생성 -> results/figures/
  fig_samples.png      : 클래스별 UCF101 예시 프레임(+스켈레톤)
  fig_experiments.png  : 실험별 5겹 CV 영상 정확도
  fig_failures.png     : 최종 모델(E4)이 반복해서 틀린 영상 캡처
  fig_data_stats.png   : 클래스별 클립 길이·창 수·반복 주기
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.action_lib import CLASSES, Config, body_frame, build_xy, load_split, split_by_group  # noqa: E402

FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]


def frame_with_pose(video, t):
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, t)
    ok, fr = cap.read()
    cap.release()
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2) as pose:
        res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    if res.pose_landmarks:
        h, w = fr.shape[:2]
        lm = res.pose_landmarks.landmark
        for a, b in EDGES:
            cv2.line(fr, (int(lm[a].x * w), int(lm[a].y * h)), (int(lm[b].x * w), int(lm[b].y * h)),
                     (0, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)


def fig_samples():
    picks = {"squat": "v_BodyWeightSquats_g10_c02", "lunge": "v_Lunges_g10_c02", "jumping_jack": "v_JumpingJack_g10_c02"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (c, n) in zip(axes, picks.items()):
        ax.imshow(frame_with_pose(ROOT / "data" / "raw_videos" / c / f"{n}.avi", 30))
        ax.set_title(f"{c}\n{n}", fontsize=9); ax.axis("off")
    plt.tight_layout(pad=1.2); plt.savefig(FIG / "fig_samples.png", dpi=170, bbox_inches="tight"); plt.close()


def fig_experiments():
    df = pd.read_csv(ROOT / "results" / "experiments.csv")
    df = df[df["id"].str.startswith("E")]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    best = df.loc[df["vid_acc"].idxmax(), "id"]
    cols = ["#1e6fb8" if i == best else "#9db7d5" for i in df["id"]]
    ax.bar(df["id"], df["vid_acc"], yerr=df["vid_acc_sd"], color=cols, capsize=3)
    for x, (a, s) in enumerate(zip(df["vid_acc"], df["vid_acc_sd"])):
        ax.text(x, a + s + 0.004, f"{a:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0.8, 1.025); ax.set_ylabel("영상 단위 정확도 (5겹 그룹 CV)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(FIG / "fig_experiments.png", dpi=170); plt.close()


def fig_failures():
    picks = [("jumping_jack", "v_JumpingJack_g08_c01", 40, "① JJ → lunge (g08)\n뛰는 사람 대신 앞에 선 사람을 추적"),
             ("jumping_jack", "v_JumpingJack_g06_c01", 35, "② JJ → squat (g06)\n가만히 선 옆 사람을 추적"),
             ("squat", "v_BodyWeightSquats_g03_c04", 50, "③ squat → lunge (g03)\n근접 촬영, 발이 화면 밖"),
             ("squat", "v_BodyWeightSquats_g14_c03", 50, "④ squat → jumping_jack (g14)\n팔을 옆으로 벌리는 변형 스쿼트")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.0))
    for ax, (c, n, t, cap) in zip(axes, picks):
        ax.imshow(frame_with_pose(ROOT / "data" / "raw_videos" / c / f"{n}.avi", t))
        ax.set_title(cap, fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.savefig(FIG / "fig_failures.png", dpi=170); plt.close()


def fig_data_stats():
    V = load_split("train")
    tr, _ = split_by_group(V, [])
    X, y, _ = build_xy(V, Config())
    lens = {c: [len(v["xyz"]) for v in V if CLASSES[v["label"]] == c] for c in CLASSES}
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    axes[0].boxplot([lens[c] for c in CLASSES], labels=CLASSES)
    axes[0].axhline(30, color="red", ls="--", lw=1); axes[0].text(3.3, 32, "창 30", color="red", fontsize=8)
    axes[0].set_ylabel("검출 프레임 수 (25 fps)"); axes[0].set_title("클립 길이", fontsize=10)
    cnt = np.bincount(y, minlength=3)
    axes[1].bar(CLASSES, cnt, color=["#3cb44b", "#1e8ce6", "#c846c8"])
    for i, n in enumerate(cnt):
        axes[1].text(i, n + 20, str(n), ha="center", fontsize=9)
    axes[1].set_title("학습 창(30프레임, stride 15) 개수", fontsize=10)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(FIG / "fig_data_stats.png", dpi=170); plt.close()


def fig_curves():
    """E0(MLP)·E3(MLP, 창 60)·E4(CNN) 학습/검증 창 정확도 — 5폴드 x 시드 2 평균"""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for e, c in [("E0", "#9aa3ad"), ("E3", "#e4572e"), ("E4", "#1e6fb8")]:
        d = pd.read_csv(ROOT / "results" / f"exp_{e}_curve.csv").groupby("epoch").mean()
        ax.plot(d.index, d["train_acc"], color=c, ls="--", lw=1.2)
        ax.plot(d.index, d["val_acc"], color=c, lw=2, label=f"{e} 검증")
    ax.plot([], [], color="k", ls="--", lw=1.2, label="학습 (점선)")
    ax.set_xlabel("epoch"); ax.set_ylabel("창 단위 정확도"); ax.set_ylim(0.8, 1.005)
    ax.legend(fontsize=8, ncol=2, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(FIG / "fig_curves.png", dpi=170); plt.close()


# 실패 영상을 직접 다시 보고 붙인 원인 (그룹 단위로 같은 촬영 조건)
ERROR_CAUSE = {
    "v_JumpingJack_g06": "다른 사람 추적", "v_JumpingJack_g08": "다른 사람 추적",
    "v_BodyWeightSquats_g03": "몸 일부 화면 밖", "v_JumpingJack_g11": "측면 시점",
    "v_BodyWeightSquats_g04": "측면 시점", "v_BodyWeightSquats_g14": "변형 동작(팔 벌림)",
    "v_JumpingJack_g04": "정상 영상(모델 오류)", "v_JumpingJack_g12": "정상 영상(모델 오류)",
}


def error_causes():
    e = pd.read_csv(ROOT / "results" / "exp_E4_errors.csv")
    e["cause"] = e["video"].str.split("/").str[1].str[:-4].map(ERROR_CAUSE).fillna("기타")
    t = e.groupby("cause").agg(n=("video", "size"), videos=("video", "nunique")).sort_values("n", ascending=False)
    t.to_csv(ROOT / "results" / "e4_error_causes.csv", encoding="utf-8-sig")
    print(t)


def fig_test_failure():
    """테스트 실패 영상(점핑잭 변형 모음)의 시간별 예측 — 어떤 변형에서 틀렸는지"""
    from utils.action_lib import load_bundle, predict_proba
    v = [v for v in load_split("test") if v["name"].endswith("jumping_jack_variants")][0]
    model, cfg, mu, sd = load_bundle(ROOT / "checkpoints" / "final_model.pt")
    cfg.stride = 5
    X, _, _ = build_xy([v], cfg)
    p = predict_proba(model, X, mu, sd)
    x = (np.arange(len(p)) * 5 + 15) / 25.0
    fig, ax = plt.subplots(figsize=(11, 2.2))
    bottom = np.zeros(len(p))
    for k, (c, col) in enumerate(zip(CLASSES, ["#3cb44b", "#1e8ce6", "#c846c8"])):
        ax.fill_between(x, bottom, bottom + p[:, k], color=col, step="mid", lw=0, label=c)
        bottom += p[:, k]
    # 영상 자막에 나오는 변형 이름 (프레임을 직접 보고 시점 확인)
    for t, name in [(4, "1 기본"), (13, "2 두 손 모아"), (19, "3 팔꿈치 뒤로"), (27, "4 팔꿈치 아래로"),
                    (35, "5 주먹 만세"), (42, "6 한쪽씩 만세"), (48, "7 두 팔 쭉쭉"), (55, "8 양팔 벌려")]:
        ax.text(t, 1.04, name, ha="center", fontsize=8.5)
    ax.set_xlim(0, x[-1]); ax.set_ylim(0, 1); ax.set_yticks([0, 1]); ax.set_ylabel("확률")
    ax.set_xlabel("시간 (초)")
    ax.legend(ncol=3, fontsize=8, loc="upper right", bbox_to_anchor=(1, -0.25))
    plt.tight_layout(); plt.savefig(FIG / "fig_test_failure.png", dpi=170, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    for f in sys.argv[1:] or ["fig_samples", "fig_experiments", "fig_failures", "fig_data_stats", "fig_curves",
                              "error_causes", "fig_test_failure"]:
        globals()[f]()
        print("saved", f)
