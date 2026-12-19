"""
p3_train_final.py
---------------------------------------------------------------
실험(run_experiments.py)으로 확정한 최종 설정과 제공 베이스라인을 UCF101 25개 그룹 전체로 학습해 저장한다.
검증 세트가 없으므로 에폭은 30 고정, 마지막 에폭 가중치를 저장한다(select="last").

    checkpoints/final_model.pt   : E4 = 몸 기준 좌표 + 1D 시간 CNN (창 30, stride 15)
    checkpoints/baseline_mlp.pt  : E0 = 제공 베이스라인 MLP (raw xyz)

Usage:
    python scripts/p3_train_final.py
"""
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.action_lib import load_split, save_bundle, train_one  # noqa: E402
from run_experiments import EXPERIMENTS  # noqa: E402

FINAL_ID = "E4"


def main():
    videos = load_split("train")
    for exp_id, out in [(FINAL_ID, "final_model.pt"), ("E0", "baseline_mlp.pt")]:
        cfg = replace(EXPERIMENTS[exp_id][0], name=exp_id, select="last")
        # 검증 자리에 학습 영상 일부를 넣는 것은 곡선 기록용일 뿐, 가중치 선택에는 쓰지 않는다(select=last)
        r = train_one(cfg, videos, videos[:10], seed=0)
        save_bundle(ROOT / "checkpoints" / out, r, cfg)
        print(f"{exp_id} -> checkpoints/{out}  (train windows {r['n_train']}, "
              f"final train acc {r['curve'][-1]['train_acc']:.3f})")


if __name__ == "__main__":
    main()
