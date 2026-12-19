"""
p4_demo_video.py
---------------------------------------------------------------
처음 보는 영상(직접 촬영한 테스트 영상)에 최종 모델을 돌려 예측을 영상 위에 그린다.

화면 구성
  - 왼쪽: 원본 영상 + BlazePose 스켈레톤
  - 위 띠: 현재 예측 라벨 · 확신도. 정답(폴더 이름)과 다르면 빨간 테두리와 'WRONG' 표시
  - 오른쪽: 세 클래스 확률 막대 + 아래 타임라인(지금까지 프레임별 예측 색 띠)

예측 방식: 학습과 같은 길이의 창을 stride 5 로 밀며 예측하고, 각 프레임에는 그 프레임을
덮는 창들의 확률 평균을 쓴다(구간 단위 표시). 영상 단위 판정은 p5 와 같이 전체 평균.

Usage:
    python scripts/p4_demo_video.py data/test_videos/squat/my_squat_01.mp4 [--model checkpoints/final_model.pt]
    python scripts/p4_demo_video.py --all          # data/test_videos 전체 -> data/output/demo/
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.action_lib import CLASSES, load_bundle, make_features, windows  # noqa: E402

COLORS = {"jumping_jack": (60, 180, 75), "lunge": (230, 140, 30), "squat": (200, 70, 200)}   # BGR
NAMES = {"jumping_jack": "Jumping Jack", "lunge": "Lunge", "squat": "Squat"}
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30)]


def run_pose(path):
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames, world, img, det = [], [], [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        # 원본 해상도(1080x1920, 60 fps 1분 = 22 GB)를 그대로 쌓으면 메모리가 부족하므로 높이 720 으로 줄여 보관
        h, w = fr.shape[:2]
        frames.append(cv2.resize(fr, (round(w * 720 / h), 720)) if h > 720 else fr)
        if res.pose_world_landmarks:
            world.append([(l.x, -l.y, l.z) for l in res.pose_world_landmarks.landmark])
            img.append([(l.x, l.y) for l in res.pose_landmarks.landmark])
            det.append(True)
        else:
            world.append(world[-1] if world else [(0, 0, 0)] * 33)
            img.append(None)
            det.append(False)
    cap.release(); pose.close()
    return frames, np.asarray(world, np.float32), img, np.asarray(det), fps


def resample(xyz, fps, target=25.0):
    """학습 데이터(UCF101, 25 fps)와 같은 시간 간격이 되도록 프레임 인덱스를 다시 뽑는다."""
    idx = np.round(np.arange(0, len(xyz), fps / target)).astype(int)
    idx = idx[idx < len(xyz)]
    return xyz[idx], idx


def frame_probs(model, cfg, mu, sd, xyz, fps, stride=5):
    xs, idx = resample(xyz, fps)
    f = make_features(xs, cfg)
    W = windows(f, cfg.seq_len, stride, pad_short=True)
    if mu is not None:
        W = (W - mu) / sd
    with torch.no_grad():
        P = torch.softmax(model(torch.from_numpy(W.astype(np.float32))), 1).numpy()
    acc = np.zeros((len(xs), len(CLASSES))); cnt = np.zeros(len(xs))
    for k, s in enumerate(range(0, max(1, len(xs) - cfg.seq_len + 1), stride)):
        acc[s:s + cfg.seq_len] += P[k]; cnt[s:s + cfg.seq_len] += 1
    acc[cnt == 0] = P.mean(0); cnt[cnt == 0] = 1
    ps = acc / cnt[:, None]
    # 원래 프레임으로 되돌림
    out = np.zeros((len(xyz), len(CLASSES)))
    for j in range(len(xyz)):
        out[j] = ps[min(np.searchsorted(idx, j, side="right") - 1, len(ps) - 1)]
    return out, P.mean(0)


def render(path, out_path, model, cfg, mu, sd, truth=None):
    frames, world, img, det, fps = run_pose(path)
    probs, video_p = frame_probs(model, cfg, mu, sd, world, fps)
    H = 720
    scale = H / frames[0].shape[0]
    VW = int(frames[0].shape[1] * scale)
    PW = 420
    W = VW + PW
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    timeline = []
    for t, fr in enumerate(frames):
        canvas = np.full((H, W, 3), 28, np.uint8)
        v = cv2.resize(fr, (VW, H))
        if img[t] is not None:
            pts = [(int(x * VW), int(y * H)) for x, y in img[t]]
            for a, b in EDGES:
                cv2.line(v, pts[a], pts[b], (255, 255, 255), 3, cv2.LINE_AA)
            for i in range(11, 33):
                cv2.circle(v, pts[i], 4, (0, 200, 255), -1, cv2.LINE_AA)
        canvas[:, :VW] = v
        p = probs[t]; k = int(p.argmax()); name = CLASSES[k]
        timeline.append(k)
        wrong = truth is not None and name != truth
        # 상단 라벨 띠
        cv2.rectangle(canvas, (0, 0), (VW, 70), COLORS[name], -1)
        label = f"{NAMES[name]}  {p[k] * 100:.0f}%"
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 1.4, 2)[0][0]
        fs = min(1.4, 1.4 * (VW - 36) / tw)          # 세로 영상(폭이 좁음)에서도 띠 안에 들어가도록
        cv2.putText(canvas, label, (18, 50), cv2.FONT_HERSHEY_DUPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
        if not det[t]:
            cv2.putText(canvas, "no pose", (18, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        if wrong:
            cv2.rectangle(canvas, (2, 2), (VW - 3, H - 3), (0, 0, 255), 8)
            # 세로 영상은 폭이 좁아 위 띠와 겹치므로 띠 바로 아래 왼쪽에 빨간 상자로 표시
            cv2.rectangle(canvas, (12, 82), (178, 128), (0, 0, 220), -1)
            cv2.putText(canvas, "WRONG", (22, 117), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        # 오른쪽 패널
        x0 = VW + 25
        cv2.putText(canvas, "Prediction", (x0, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 2)
        if truth:
            cv2.putText(canvas, f"Ground truth: {NAMES[truth]}", (x0, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (180, 180, 180), 1, cv2.LINE_AA)
        for i, c in enumerate(CLASSES):
            y = 130 + i * 70
            cv2.putText(canvas, NAMES[c], (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x0, y + 10), (x0 + 360, y + 38), (70, 70, 70), -1)
            cv2.rectangle(canvas, (x0, y + 10), (x0 + int(360 * p[i]), y + 38), COLORS[c], -1)
            cv2.putText(canvas, f"{p[i] * 100:.0f}%", (x0 + 300, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 1, cv2.LINE_AA)
        ty = 380
        cv2.putText(canvas, "Timeline", (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 230, 230), 1, cv2.LINE_AA)
        n = len(frames)
        for j, kk in enumerate(timeline):
            xa = x0 + int(360 * j / n); xb = x0 + int(360 * (j + 1) / n) + 1
            cv2.rectangle(canvas, (xa, ty + 15), (xb, ty + 55), COLORS[CLASSES[kk]], -1)
            if truth and CLASSES[kk] != truth:
                cv2.rectangle(canvas, (xa, ty + 58), (xb, ty + 66), (0, 0, 255), -1)
        cv2.rectangle(canvas, (x0, ty + 15), (x0 + 360, ty + 55), (120, 120, 120), 1)
        vk = int(video_p.argmax())
        cv2.putText(canvas, f"Whole clip: {NAMES[CLASSES[vk]]} ({video_p[vk] * 100:.0f}%)", (x0, ty + 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, "red marks = wrong frames", (x0, ty + 135), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (150, 150, 150), 1, cv2.LINE_AA)
        writer.write(canvas)
    writer.release()
    return probs, video_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--model", default=str(ROOT / "checkpoints" / "final_model.pt"))
    args = ap.parse_args()
    model, cfg, mu, sd = load_bundle(Path(args.model))
    out_dir = ROOT / "data" / "output" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    vids = sorted((ROOT / "data" / "test_videos").glob("*/*")) if args.all else [Path(args.video)]
    for v in vids:
        truth = v.parent.name if v.parent.name in CLASSES else None
        _, vp = render(v, out_dir / f"{v.stem}_demo.mp4", model, cfg, mu, sd, truth)
        print(f"{v.name}: truth={truth}  pred={CLASSES[int(vp.argmax())]}  " +
              " ".join(f"{c}={p:.2f}" for c, p in zip(CLASSES, vp)))


if __name__ == "__main__":
    main()
