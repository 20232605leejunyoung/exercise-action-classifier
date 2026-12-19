"""
p0_prepare_ucf101.py
---------------------------------------------------------------
UCF101(Soomro et al., 2012)에서 이 프로젝트의 3개 클래스만 꺼내 data/raw_videos/<class>/ 에 둔다.

    BodyWeightSquats -> squat
    Lunges           -> lunge
    JumpingJack      -> jumping_jack

UCF101 은 클래스마다 25개 그룹(g01~g25)으로 나뉘고, 같은 그룹 클립은 같은 사람·장소·촬영
세션에서 잘라낸 것이다. 그래서 학습/검증 분할은 클립이 아니라 그룹 단위로 한다(p2 참고).
결과로 data/ucf101_manifest.csv (file, class, group, clip) 를 쓴다.

Usage:
    python scripts/p0_download_ucf101_subset.py <폴더> BodyWeightSquats JumpingJack Lunges
    python scripts/p0_prepare_ucf101.py <폴더>/UCF-101
"""
import csv
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASS_MAP = {"BodyWeightSquats": "squat", "Lunges": "lunge", "JumpingJack": "jumping_jack"}


def main():
    src = Path(sys.argv[1]).resolve()
    out = ROOT / "data" / "raw_videos"
    rows = []
    for ucf_name, cls in CLASS_MAP.items():
        (out / cls).mkdir(parents=True, exist_ok=True)
        for f in sorted((src / ucf_name).glob("*.avi")):
            g, c = re.search(r"_g(\d+)_c(\d+)", f.name).groups()
            shutil.copy2(f, out / cls / f.name)
            rows.append({"file": f"{cls}/{f.stem}", "class": cls, "group": int(g), "clip": int(c)})
    with open(ROOT / "data" / "ucf101_manifest.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["file", "class", "group", "clip"])
        w.writeheader()
        w.writerows(rows)
    for cls in CLASS_MAP.values():
        n = sum(r["class"] == cls for r in rows)
        groups = len({r["group"] for r in rows if r["class"] == cls})
        print(f"{cls:13s} {n:4d} clips, {groups} groups")


if __name__ == "__main__":
    main()
