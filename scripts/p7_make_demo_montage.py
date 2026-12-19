"""
p7_make_demo_montage.py
---------------------------------------------------------------
p4_demo_video.py --all 로 만든 테스트 영상별 데모를 이어 붙여 제출용 데모 MP4(1~3분)를 만든다.
과제 조건: 클래스마다 최소 1번, 실패 장면 최소 1번, 모델 설명 없음(클래스 이름 자막만).

출력: data/output/demo/final_demo.mp4  (1280x720, 25 fps)
Usage:
    python scripts/p7_make_demo_montage.py
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "data" / "output" / "demo"
W, H, FPS = 1280, 720, 25

# (클래스 자막, [(데모 파일 이름, 시작 초, 끝 초), ...])
PLAN = [
    ("Squat", [("squat_front_demo.mp4", 0, 20), ("squat_side_demo.mp4", 0, 12)]),
    ("Lunge", [("lunge_front_demo.mp4", 0, 18), ("lunge_side_demo.mp4", 0, 20)]),
    ("Jumping Jack", [("jumping_jack_front_demo.mp4", 0, 99), ("jumping_jack_variants_demo.mp4", 0, 34)]),
]


def fit(fr):
    h, w = fr.shape[:2]
    s = min(W / w, H / h)
    fr = cv2.resize(fr, (int(w * s), int(h * s)))
    canvas = np.zeros((H, W, 3), np.uint8)
    y, x = (H - fr.shape[0]) // 2, (W - fr.shape[1]) // 2
    canvas[y:y + fr.shape[0], x:x + fr.shape[1]] = fr
    return canvas


def title(text, n=FPS * 3 // 2):
    img = np.zeros((H, W, 3), np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 2.2, 3)
    cv2.putText(img, text, ((W - tw) // 2, (H + th) // 2), cv2.FONT_HERSHEY_DUPLEX, 2.2, (255, 255, 255), 3, cv2.LINE_AA)
    return [img] * n


def clip(name, t0, t1):
    cap = cv2.VideoCapture(str(DEMO / name))
    src = cap.get(cv2.CAP_PROP_FPS) or FPS
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * src))
    for _ in range(int(t0 * src), min(n, int(t1 * src))):
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    keep = np.round(np.arange(0, len(frames), src / FPS)).astype(int)   # 원본 fps -> 25 fps
    return [fit(frames[i]) for i in keep if i < len(frames)]


def main():
    out = DEMO / "final_demo.mp4"
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    total = 0
    for cap_text, parts in PLAN:
        for f in title(cap_text):
            wr.write(f); total += 1
        for name, t0, t1 in parts:
            for f in clip(name, t0, t1):
                wr.write(f); total += 1
    wr.release()
    print(f"saved {out}  ({total / FPS:.1f} s)")


if __name__ == "__main__":
    main()
