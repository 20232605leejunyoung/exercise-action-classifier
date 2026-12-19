"""
utils/action_lib.py
---------------------------------------------------------------
데이터 로딩 · 전처리 · 특징 · 모델 · 학습/평가를 한곳에 모은 모듈.
모든 실험은 scripts/run_experiments.py 의 설정(dict) 한 줄로 재현된다.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["jumping_jack", "lunge", "squat"]          # 폴더 이름 정렬 순서 = 제공 p2 와 동일
FPS = 25.0                                           # UCF101 프레임레이트

# BlazePose 관절 번호
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
MIRROR = list(range(33))
for a, b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
             (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]:
    MIRROR[a], MIRROR[b] = b, a


# ------------------------------------------------------------------ loading
def load_npz(path: Path):
    """제공 형식 npz(data: (T*33, 6) = frame, landmark, x, y, z, vis) -> (T,33,3), (T,33), frame idx."""
    d = np.load(path, allow_pickle=True)["data"]
    if len(d) == 0:
        return np.zeros((0, 33, 3), np.float32), np.zeros((0, 33), np.float32), np.zeros(0, int)
    df = pd.DataFrame(d, columns=["frame", "landmark", "x", "y", "z", "visibility"]).sort_values(["frame", "landmark"])
    frames = df["frame"].unique().astype(int)
    xyz = df[["x", "y", "z"]].to_numpy(np.float32).reshape(len(frames), 33, 3)
    vis = df["visibility"].to_numpy(np.float32).reshape(len(frames), 33)
    return xyz, vis, frames


def load_split(split="train"):
    """split='train'  -> UCF101 (manifest 의 group 포함),  split='test' -> 직접 촬영 영상."""
    base = ROOT / "data" / ("raw_keypoints" if split == "train" else "test_keypoints")
    meta = {}
    if split == "train":
        man = pd.read_csv(ROOT / "data" / "ucf101_manifest.csv")
        meta = {r.file: int(r.group) for r in man.itertuples()}
    videos = []
    for cls in CLASSES:
        for p in sorted((base / cls).glob("*.npz")):
            xyz, vis, frames = load_npz(p)
            if len(xyz) == 0:          # 사람 검출 실패 영상(예: JumpingJack_g13_c01)은 제외
                continue
            z = np.load(p)
            fps = float(z["fps"]) if "fps" in z.files else FPS
            if abs(fps - FPS) > 1:     # 휴대폰 영상(30·60 fps)을 학습과 같은 25 fps 간격으로 다시 뽑음
                keep = np.round(np.arange(0, len(xyz), fps / FPS)).astype(int)
                keep = keep[keep < len(xyz)]
                xyz, vis, frames = xyz[keep], vis[keep], frames[keep]
            videos.append(dict(name=f"{cls}/{p.stem}", label=CLASSES.index(cls), xyz=xyz, vis=vis,
                               frames=frames, group=meta.get(f"{cls}/{p.stem}", -1)))
    return videos


# ------------------------------------------------------------------ preprocessing
def body_frame(xyz: np.ndarray) -> np.ndarray:
    """카메라 방향·체격 정규화.
    1) 골반 중심을 원점으로   2) 좌→우 골반 벡터가 +x 가 되도록 수직축(y) 회전 (영상 전체 중앙값 각도)
    3) 몸통 길이(어깨 중심~골반 중심, 중앙값)로 나눠 크기 정규화."""
    x = xyz - xyz[:, [L_HIP, R_HIP]].mean(1, keepdims=True)
    hip = xyz[:, R_HIP] - xyz[:, L_HIP]
    ang = np.arctan2(hip[:, 2], hip[:, 0])
    a = math.atan2(np.median(np.sin(ang)), np.median(np.cos(ang)))
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)     # y축 회전으로 heading 제거
    x = x @ R.T
    torso = np.linalg.norm(x[:, [L_SH, R_SH]].mean(1) - x[:, [L_HIP, R_HIP]].mean(1), axis=1)
    return (x / max(np.median(torso), 1e-3)).astype(np.float32)


def joint_angles(xyz: np.ndarray) -> np.ndarray:
    """무릎·엉덩이·팔꿈치·어깨 좌우 8개 각도(라디안) -> (T, 8)."""
    def ang(a, b, c):
        u, v = xyz[:, a] - xyz[:, b], xyz[:, c] - xyz[:, b]
        cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
        return np.arccos(np.clip(cos, -1, 1))
    trip = [(L_HIP, L_KN, L_AN), (R_HIP, R_KN, R_AN), (L_SH, L_HIP, L_KN), (R_SH, R_HIP, R_KN),
            (L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR), (L_HIP, L_SH, L_EL), (R_HIP, R_SH, R_EL)]
    return np.stack([ang(*t) for t in trip], 1).astype(np.float32)


@dataclass
class Config:
    name: str = "E0"
    norm: str = "raw"            # raw | body
    features: str = "xyz"        # xyz | xyz_angles | xyz_angles_vel
    model: str = "mlp"           # mlp | cnn | gru
    seq_len: int = 30
    stride: int = 15
    mirror_aug: bool = False     # 학습 시 좌우 반전 영상 추가
    class_weight: bool = False   # 창 개수 불균형 보정 (손실에 클래스별 가중치 N/(K*n_k))
    epochs: int = 30
    batch: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.0
    dropout: float = 0.0
    select: str = "best_val"     # best_val (제공 코드 방식) | last
    smooth_hz: float = 0.0       # >0 이면 좌표에 저역통과 필터(Butterworth 2차, 양방향) 적용 — 과제 2 후처리
    seeds: list = field(default_factory=lambda: [0, 1, 2])


def mirror(xyz):
    m = xyz[:, MIRROR].copy()
    m[..., 0] *= -1
    return m


def lowpass(xyz: np.ndarray, hz: float, fps: float = FPS) -> np.ndarray:
    from scipy.signal import butter, filtfilt
    b, a = butter(2, hz / (fps / 2))
    if len(xyz) <= 3 * max(len(a), len(b)):
        return xyz
    return filtfilt(b, a, xyz, axis=0)


def make_features(xyz: np.ndarray, cfg: Config, vis: np.ndarray | None = None) -> np.ndarray:
    if cfg.smooth_hz > 0:
        xyz = lowpass(xyz, cfg.smooth_hz)
    x = body_frame(xyz) if cfg.norm == "body" else xyz.astype(np.float32)
    feats = [x.reshape(len(x), 99)]
    if "vis" in cfg.features:   # 관절별 visibility(신뢰도) 33개를 입력에 추가
        feats.append((vis if vis is not None else np.ones((len(x), 33))).astype(np.float32))
    if "angles" in cfg.features:
        feats.append(joint_angles(x))
    f = np.concatenate(feats, 1)
    if cfg.features.endswith("vel"):
        f = np.concatenate([f, np.diff(f, axis=0, prepend=f[:1])], 1)
    return f.astype(np.float32)


def windows(f: np.ndarray, L: int, stride: int, pad_short: bool = False) -> np.ndarray:
    if len(f) < L:
        if not pad_short or len(f) < 2:
            return np.zeros((0, L, f.shape[1]), np.float32)
        # 반복 운동이므로 짧은 클립은 앞뒤로 접어(ping-pong) 이어 붙여 한 창을 만든다
        while len(f) < L:
            f = np.concatenate([f, f[::-1][1:]], 0)
        f = f[:L]
    return np.stack([f[s:s + L] for s in range(0, len(f) - L + 1, stride)])


def build_xy(videos, cfg: Config, train=False):
    X, y, vid = [], [], []
    for i, v in enumerate(videos):
        variants = [(v["xyz"], v["vis"])]
        if train and cfg.mirror_aug:
            variants.append((mirror(v["xyz"]), v["vis"][:, MIRROR]))
        for xyz, vis in variants:
            if len(xyz) < 2:
                continue
            w = windows(make_features(xyz, cfg, vis), cfg.seq_len, cfg.stride, pad_short=cfg.seq_len > 30)
            X.append(w); y += [v["label"]] * len(w); vid += [i] * len(w)
    X = np.concatenate([a for a in X if len(a)], 0)
    return X, np.asarray(y, np.int64), np.asarray(vid)


# ------------------------------------------------------------------ models
class ActionMLP(nn.Module):
    """수업 제공 베이스라인과 같은 구조(Flatten-128-64-C). dropout 은 기본 0(= 제공 코드)."""
    def __init__(self, seq_len, n_feat, num_classes=3, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(seq_len * n_feat, 128), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.net(x)


class TemporalCNN(nn.Module):
    """시간축 1D 합성곱: 같은 동작이 창 안 어디에 있든 같은 필터로 잡는다(이동 불변) + 전역 평균 풀링."""
    def __init__(self, seq_len, n_feat, num_classes=3, dropout=0.3, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_feat, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(width, num_classes))

    def forward(self, x):
        return self.net(x.transpose(1, 2))


class ActionGRU(nn.Module):
    def __init__(self, seq_len, n_feat, num_classes=3, dropout=0.3, width=64):
        super().__init__()
        self.gru = nn.GRU(n_feat, width, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, num_classes))

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


MODELS = {"mlp": ActionMLP, "cnn": TemporalCNN, "gru": ActionGRU}


def build_model(cfg: Config, n_feat):
    kw = {"dropout": cfg.dropout} if cfg.model == "mlp" else ({"dropout": cfg.dropout or 0.3})
    return MODELS[cfg.model](cfg.seq_len, n_feat, len(CLASSES), **kw)


# ------------------------------------------------------------------ train / eval
def standardize_fit(X):
    mu = X.reshape(-1, X.shape[-1]).mean(0)
    sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    return mu.astype(np.float32), sd.astype(np.float32)


def predict_proba(model, X, mu=None, sd=None, bs=512):
    model.eval()
    if mu is not None:
        X = (X - mu) / sd
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            out.append(torch.softmax(model(torch.from_numpy(X[s:s + bs])), 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)))


def video_level(prob, vid, n_videos):
    """제공 p4 와 같은 방식: 한 영상의 모든 창 확률 평균 -> argmax."""
    P = np.zeros((n_videos, len(CLASSES)))
    for i in range(n_videos):
        m = vid == i
        if m.any():
            P[i] = prob[m].mean(0)
    return P


def train_one(cfg: Config, train_v, val_v, seed: int, log_curve=False):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, ytr, _ = build_xy(train_v, cfg, train=True)
    Xva, yva, vva = build_xy(val_v, cfg)
    mu = sd = None
    if cfg.model != "mlp" or cfg.norm != "raw":      # 베이스라인(E0)은 제공 코드처럼 표준화 없이
        mu, sd = standardize_fit(Xtr)
    Xtr_n = (Xtr - mu) / sd if mu is not None else Xtr
    model = build_model(cfg, Xtr.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.class_weight:
        cnt = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float32)
        crit = nn.CrossEntropyLoss(weight=torch.from_numpy(len(ytr) / (len(CLASSES) * cnt)))
    else:
        crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr_n), torch.from_numpy(ytr))
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch, shuffle=True, generator=g)
    best, best_state, curve = -1, None, []
    for ep in range(cfg.epochs):
        model.train(); tl, tc = 0.0, 0
        for xb, yb in dl:
            opt.zero_grad(); lo = model(xb); loss = crit(lo, yb); loss.backward(); opt.step()
            tl += loss.item() * len(yb); tc += (lo.argmax(1) == yb).sum().item()
        pva = predict_proba(model, Xva, mu, sd)
        va = (pva.argmax(1) == yva).mean()
        vl = float(-np.log(pva[np.arange(len(yva)), yva] + 1e-9).mean())
        curve.append(dict(epoch=ep + 1, train_loss=tl / len(ytr), train_acc=tc / len(ytr), val_loss=vl, val_acc=va))
        if cfg.select == "last" or va > best:
            best = va; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pva = predict_proba(model, Xva, mu, sd)
    return dict(model=model, mu=mu, sd=sd, prob=pva, y=yva, vid=vva, curve=curve,
                n_train=len(ytr), n_val=len(yva), n_feat=Xtr.shape[-1])


def split_by_group(videos, val_groups=range(1, 8)):
    """UCF101 공식 split-1 과 같은 그룹 분할: g01~g07 검증, g08~g25 학습 (사람·장소가 겹치지 않음)."""
    vg = set(val_groups)
    return [v for v in videos if v["group"] not in vg], [v for v in videos if v["group"] in vg]


def save_bundle(path: Path, res, cfg: Config):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": res["model"].state_dict(), "config": asdict(cfg), "classes": CLASSES,
                "n_feat": res["n_feat"],
                "mu": None if res["mu"] is None else res["mu"].tolist(),
                "sd": None if res["sd"] is None else res["sd"].tolist()}, path)


def load_bundle(path: Path):
    b = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**b["config"])
    model = build_model(cfg, b["n_feat"])
    model.load_state_dict(b["state_dict"]); model.eval()
    mu = None if b["mu"] is None else np.asarray(b["mu"], np.float32)
    sd = None if b["sd"] is None else np.asarray(b["sd"], np.float32)
    return model, cfg, mu, sd
