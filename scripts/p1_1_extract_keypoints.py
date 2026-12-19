"""
p1_1_extract_keypoints.py
---------------------------------------------------------------
클래스 폴더별 영상에서 MediaPipe BlazePose 3D world landmark 를 추출한다.

    data/raw_videos/<class>/*.avi|mp4   ->  data/raw_keypoints/<class>/<stem>.npz   (학습·검증)
    data/test_videos/<class>/*.mp4      ->  data/test_keypoints/<class>/<stem>.npz  (테스트, --split test)

저장 형식과 BlazePose 설정(model_complexity=2, y 반전)은 수업 제공 코드
p1_create_raw_keypoints.extract_3d_keypoints 와 동일하다.
차이점: 영상마다 Pose 객체를 새로 만든다. 제공 코드는 모듈 전역 Pose 하나를 재사용해서
여러 영상을 연속 처리하면 앞 영상의 추적(tracking) 상태가 다음 영상 첫 프레임에 남는다.

Usage:
    python scripts/p1_1_extract_keypoints.py                 # 학습·검증 영상
    python scripts/p1_1_extract_keypoints.py --split test    # 직접 촬영한 테스트 영상
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXT = {".avi", ".mp4", ".mov", ".mkv"}


def extract_one(args):
    video_path, out_path = args
    import cv2
    import numpy as np
    import mediapipe as mp

    if out_path.exists():
        return out_path.name, -1, -1
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  enable_segmentation=False, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    rows, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append((idx, i, lm.x, -lm.y, lm.z, lm.visibility))
        idx += 1
    cap.release()
    pose.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # data 는 제공 형식 그대로, fps 는 테스트 영상(휴대폰 30/60 fps)을 학습 데이터(25 fps)에 맞추는 데 쓴다
    np.savez(out_path, data=np.asarray(rows, dtype=np.float64).reshape(-1, 6), fps=fps)
    return out_path.name, idx, len(rows) // 33


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = ap.parse_args()

    src = ROOT / "data" / ("raw_videos" if args.split == "train" else "test_videos")
    dst = ROOT / "data" / ("raw_keypoints" if args.split == "train" else "test_keypoints")
    jobs = [(v, dst / v.parent.name / f"{v.stem}.npz")
            for v in sorted(src.glob("*/*")) if v.suffix.lower() in VIDEO_EXT]
    print(f"{len(jobs)} videos  ({src} -> {dst}),  workers={args.workers}")

    with Pool(args.workers) as pool:
        for k, (name, n_frames, n_detected) in enumerate(pool.imap_unordered(extract_one, jobs), 1):
            msg = "skip (exists)" if n_frames < 0 else f"{n_detected}/{n_frames} frames detected"
            print(f"[{k:3d}/{len(jobs)}] {name}: {msg}", flush=True)


if __name__ == "__main__":
    main()
