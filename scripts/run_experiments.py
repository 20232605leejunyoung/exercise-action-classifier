"""
run_experiments.py
---------------------------------------------------------------
실험 표(보고서)의 모든 실험을 같은 분할·같은 시드로 다시 돌린다.
각 실험은 바로 앞 실험에서 '한 가지'만 바꾼다. (진단·변경 내용은 EXPERIMENTS 의 note 참고)

    평가: UCF101 25개 그룹을 5겹 그룹 교차검증 (g01-05, g06-10, ..., g21-25 를 차례로 검증)
          -> 같은 사람·장소가 학습과 검증에 동시에 들어가지 않는다.
    폴드마다 시드 2개(0,1). 지표는 '영상 단위' 정확도(창 확률 평균 -> argmax, 제공 p4 방식)
    단일 분할(g01-07)만 쓰면 같은 설정도 0.88~0.95 로 흔들려서 비교가 불가능했기 때문에 CV 를 쓴다.

Usage:
    python scripts/run_experiments.py            # 전체
    python scripts/run_experiments.py E0 E1      # 일부
결과: results/experiments.csv, results/exp_<ID>_confusion.png, results/exp_<ID>_curve.csv
"""
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.action_lib import Config, CLASSES, load_split, split_by_group, train_one, video_level  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)

E0 = Config(name="E0")
E1 = replace(E0, norm="body")
E2 = replace(E1, class_weight=True)
E3 = replace(E1, seq_len=60)
E4 = replace(E1, model="cnn")
E5 = replace(E4, seq_len=60)
E6 = replace(E4, mirror_aug=True)
EXPERIMENTS = {
    "E0": (E0, "제공 베이스라인 MLP (raw world xyz, 30x99, num_classes=3)"),
    "E1": (E1, "E0 + 몸 기준 좌표 정규화(골반 원점·수직축 회전·몸통 길이 스케일)"),
    "E2": (E2, "E1 + 클래스 가중치 손실 (런지 창이 3배 많음)"),
    "E3": (E3, "E1 + 창 길이 30->60 (런지 1회 약 74프레임)"),
    "E4": (E4, "E1 + MLP -> 1D 시간 CNN (창 30)"),
    "E5": (E5, "E4 + 창 길이 30->60 (CNN 에서 다시 확인)"),
    "E6": (E6, "E4 + 좌우 반전 증강"),
    "E7": (replace(E4, features="xyz_vis"), "E4 + 관절 visibility 33개 입력 추가 (실패 영상의 발목 신뢰도가 낮음)"),
    "E8": (replace(E4, smooth_hz=6.0), "E4 + 저역통과 필터 6 Hz (과제 2 후처리, BlazePose 떨림 제거)"),
    "A1": (replace(E4, norm="raw"), "[ablation] E4 에서 몸 기준 정규화만 제거 (E1 의 효과를 CNN 에서 확인)"),
}


FOLDS = [range(1, 6), range(6, 11), range(11, 16), range(16, 21), range(21, 26)]
SEEDS = [0, 1]


def run(exp_id):
    cfg, note = EXPERIMENTS[exp_id]
    cfg = replace(cfg, name=exp_id, seeds=SEEDS)
    videos = load_split("train")
    rows, cms, curves, errors = [], np.zeros((3, 3), int), [], []
    for fi, fold in enumerate(FOLDS):
        tr, va = split_by_group(videos, fold)
        for seed in SEEDS:
            r = train_one(cfg, tr, va, seed)
            yp = r["prob"].argmax(1)
            P = video_level(r["prob"], r["vid"], len(va))
            has = np.array([(r["vid"] == i).any() for i in range(len(va))])
            yv = np.array([v["label"] for v in va])[has]
            pv = P[has].argmax(1)
            cms += confusion_matrix(yv, pv, labels=[0, 1, 2])
            names = [v["name"] for v, h in zip(va, has) if h]
            errors += [dict(fold=fi, seed=seed, video=n, truth=CLASSES[t], pred=CLASSES[p], conf=float(P[has][j].max()))
                       for j, (n, t, p) in enumerate(zip(names, yv, pv)) if t != p]
            rows.append(dict(fold=fi, win_acc=(yp == r["y"]).mean(), vid_acc=(pv == yv).mean(),
                             macro_f1=f1_score(yv, pv, average="macro"), train_acc=r["curve"][-1]["train_acc"],
                             **{f"recall_{c}": ((pv == yv) & (yv == k)).sum() / max((yv == k).sum(), 1)
                                for k, c in enumerate(CLASSES)}))
            curves += [dict(fold=fi, seed=seed, **c) for c in r["curve"]]
    df = pd.DataFrame(rows)
    fold_acc = df.groupby("fold")["vid_acc"].mean()
    summary = {"id": exp_id, "note": note, "n_feat": r["n_feat"], "seq_len": cfg.seq_len,
               "vid_acc": round(fold_acc.mean(), 4), "vid_acc_sd": round(fold_acc.std(ddof=0), 4),
               "fold_acc": json.dumps([round(a, 3) for a in fold_acc])}
    for k in ["win_acc", "macro_f1", "train_acc"] + [f"recall_{c}" for c in CLASSES]:
        summary[k] = round(df[k].mean(), 4)
    pd.DataFrame(errors).to_csv(RES / f"exp_{exp_id}_errors.csv", index=False)
    summary["confusion"] = json.dumps(cms.tolist())
    summary["config"] = json.dumps(asdict(cfg), ensure_ascii=False)
    pd.DataFrame(curves).to_csv(RES / f"exp_{exp_id}_curve.csv", index=False)
    save_cm(cms, RES / f"exp_{exp_id}_confusion.png", f"{exp_id}: video-level, 5-fold CV x 2 seeds")
    return summary


def save_cm(cm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues", colorbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    ids = sys.argv[1:] or list(EXPERIMENTS)
    out = RES / "experiments.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    for e in ids:
        s = run(e)
        print(f"{e}: win {s['win_acc']:.3f}  video {s['vid_acc']:.3f}±{s['vid_acc_sd']:.3f} {s['fold_acc']}  "
              f"F1 {s['macro_f1']:.3f}  train {s['train_acc']:.3f}  recall "
              + " ".join(f"{c}={s['recall_' + c]:.2f}" for c in CLASSES) + f"  cm={s['confusion']}", flush=True)
        if len(old):
            old = old[old["id"] != e]
        old = pd.concat([old, pd.DataFrame([s])], ignore_index=True)
    order = {k: i for i, k in enumerate(EXPERIMENTS)}
    old = old.sort_values("id", key=lambda c: c.map(order).fillna(99))
    old.to_csv(out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
