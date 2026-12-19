"""
p0_download_ucf101_subset.py
---------------------------------------------------------------
UCF101.rar(6.9 GB) 전체 대신 필요한 3개 클래스 구간(약 140 MB)만 HTTP Range 요청으로 받는다.

UCF101.rar 은 non-solid RAR4 라서 파일마다 독립적으로 압축되어 있다. 그래서
  1) 1 MB 조각을 이분 탐색으로 내려받아 RAR 파일 헤더(UCF-101\\<Class>\\...)를 찾고
  2) 해당 클래스의 첫 헤더 ~ 다음 클래스 첫 헤더 구간만 받은 뒤
  3) 아카이브 맨 앞 20바이트(marker + main header)를 붙여 tar(bsdtar)로 푼다.
(전체 파일 다운로드는 서버 속도가 약 1 MB/s 라 2시간 이상 걸려서 이 방법을 썼다.)

Usage:
    python scripts/p0_download_ucf101_subset.py <출력 폴더> BodyWeightSquats JumpingJack Lunges
"""
import re, subprocess, sys, struct, os
from pathlib import Path

URL = "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar"
SIZE = 6932971618
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
CLASSES = sys.argv[2:]
PROBE = 1 << 20
NAME_RE = re.compile(rb"UCF-101\\([A-Za-z]+)\\v_[A-Za-z]+_g(\d+)_c(\d+)\.avi")


def get(a, b):
    r = subprocess.run(["curl", "-s", "-L", "--fail", "--retry", "5", "-r", f"{a}-{b}", URL], capture_output=True)
    return r.stdout


def headers_in(buf, base):
    """Return list of (abs_offset_of_header, class, g, c) for valid RAR4 file headers in buf."""
    out = []
    for m in NAME_RE.finditer(buf):
        h = m.start() - 32            # fixed part of FILE_HEAD before name (with HIGH_PACK? no)
        if h < 0:
            continue
        if buf[h + 2] != 0x74:
            continue
        name_size = struct.unpack("<H", buf[h + 26:h + 28])[0]
        if name_size != m.end() - m.start():
            continue
        out.append((base + h, m.group(1).decode(), int(m.group(2)), int(m.group(3))))
    return out


def first_header_at(off):
    buf = get(off, min(SIZE - 1, off + PROBE - 1))
    hs = headers_in(buf, off)
    return hs[0] if hs else None


def find_boundary(pred):
    """smallest offset whose first header satisfies pred (monotone over alphabetical class order)."""
    lo, hi = 0, SIZE - PROBE
    while hi - lo > PROBE:
        mid = (lo + hi) // 2
        h = first_header_at(mid)
        if h is None or pred(h):
            hi = mid
        else:
            lo = mid
    # scan [lo, hi+PROBE] precisely
    buf = get(lo, min(SIZE - 1, hi + 2 * PROBE))
    for h in headers_in(buf, lo):
        if pred(h):
            return h[0]
    raise RuntimeError("boundary not found")


marker = get(0, 19)            # 7-byte marker + 13-byte main header
assert marker[:7] == b"Rar!\x1a\x07\x00"
for cls in CLASSES:
    start = find_boundary(lambda h: h[1].lower() >= cls.lower())
    end = find_boundary(lambda h: h[1].lower() > cls.lower())
    print(cls, start, end, f"{(end - start) / 1e6:.1f} MB", flush=True)
    part = OUT / f"{cls}.rar"
    with open(part, "wb") as f:
        f.write(marker)
    with open(part, "ab") as f:
        subprocess.run(["curl", "-s", "-L", "--fail", "--retry", "5", "-r", f"{start}-{end - 1}", URL], stdout=f, check=True)
    r = subprocess.run(["tar", "-xf", str(part), "-C", str(OUT)], capture_output=True, text=True)
    n = len(list((OUT / "UCF-101" / cls).glob("*.avi")))
    print(cls, "extracted", n, "files", (r.stderr or "").strip()[:200], flush=True)
    os.remove(part)
