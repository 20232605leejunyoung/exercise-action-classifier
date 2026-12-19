"""
p5_evaluate_test.py
---------------------------------------------------------------
직접 촬영한 테스트 영상(data/test_keypoints, 학습·검증에 전혀 쓰지 않음)으로
최종 모델과 베이스라인을 평가한다.

출력: results/test_predictions.csv, results/test_confusion_<model>.png, results/test_timeline.png
Usage:
    python scripts/p1_1_extract_keypoints.py --split test
    python scripts/p5_evaluate_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.action_lib import CLASSES, build_xy, load_bundle, load_split, predict_proba, video_level  # noqa: E402
from run_experiments import save_cm  # noqa: E402

RES = ROOT / "results"


def main():
    videos = load_split("test")
    if not videos:
        raise SystemExit("data/test_keypoints 가 비어 있습니다. 먼저 p1_1_extract_keypoints.py --split test 실행")
    rows, timelines = [], {}
    for tag, ck in [("final", "final_model.pt"), ("baseline", "baseline_mlp.pt")]:
        model, cfg, mu, sd = load_bundle(ROOT / "checkpoints" / ck)
        cfg.stride = 5                                  # 시간 해상도를 높여 구간별 예측을 본다
        X, y, vid = build_xy(videos, cfg)
        prob = predict_proba(model, X, mu, sd)
        P = video_level(prob, vid, len(videos))
        yt = np.array([v["label"] for v in videos])
        yp = P.argmax(1)
        for i, v in enumerate(videos):
            m = vid == i
            rows.append(dict(model=tag, video=v["name"], truth=CLASSES[yt[i]], pred=CLASSES[yp[i]],
                             conf=round(P[i].max(), 3), window_acc=round((prob[m].argmax(1) == yt[i]).mean(), 3),
                             **{f"p_{c}": round(P[i, k], 3) for k, c in enumerate(CLASSES)}))
            if tag == "final":
                timelines[v["name"]] = prob[m]
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        save_cm(cm, RES / f"test_confusion_{tag}.png", f"Test (own videos) - {tag}")
        print(f"{tag:8s} test video acc {(yp == yt).mean():.3f} ({(yp == yt).sum()}/{len(yt)})  "
              f"window acc {(prob.argmax(1) == y).mean():.3f}  cm={cm.tolist()}")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(df[df.model == "final"].to_string(index=False))
    plot_timelines(timelines)


def plot_timelines(tl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"jumping_jack": "#3cb44b", "lunge": "#1e8ce6", "squat": "#c846c8"}
    fig, axes = plt.subplots(len(tl), 1, figsize=(9, 0.9 * len(tl) + 0.6), squeeze=False)
    for ax, (name, p) in zip(axes[:, 0], tl.items()):
        x = np.arange(len(p)) * 5 / 25.0
        bottom = np.zeros(len(p))
        for k, c in enumerate(CLASSES):
            ax.fill_between(x, bottom, bottom + p[:, k], color=colors[c], step="mid", lw=0, label=c)
            bottom += p[:, k]
        ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_xlim(0, max(x[-1], 1))
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    axes[-1, 0].set_xlabel("time (s)")
    axes[0, 0].legend(ncol=3, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig(RES / "test_timeline.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
