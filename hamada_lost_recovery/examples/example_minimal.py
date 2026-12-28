"""最小サンプル: hamada モデルを読み込み、1 回の呼び出しで答えを得る。

使い方:
    python examples/example_minimal.py            # 合成の画像・スキャンで、GPU もサーバーも要らない(mock)
    python examples/example_minimal.py --real     # SigLIP 2 + 起動済みの vLLM(registry の URL)を使う。開発世界の画像だけ

自分のロボットでは、map="自分の map.yaml"、db="自分の場所画像 DB"、image / scan を自分のセンサーのものに替えるだけ。
"""
import argparse
import json
import math

import numpy as np
from PIL import Image

from hamada_lost_recovery import HamadaLostRecovery, Scan


def synthetic(pose, n=360):
    """四角い部屋(6 m x 4 m)の中の姿勢からレイキャストした、合成のスキャン。"""
    ang = -math.pi + 2 * math.pi / n * np.arange(n)
    r = []
    for a in ang:
        d = 20.0
        for k in np.arange(0.05, 12, 0.02):
            x, y = pose[0] + k * math.cos(pose[2] + a), pose[1] + k * math.sin(pose[2] + a)
            if not (0 < x < 6 and 0 < y < 4):
                d = k; break
        r.append(d)
    return Scan(np.array(r), -math.pi, 2 * math.pi / n, 30.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    if a.real:
        m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map="sample", db="sample")       # 開発世界のサンプル
        image = Image.new("RGB", (640, 480), (128, 128, 128))                              # 本当はカメラ画像を渡す
        scan = None
    else:
        from hamada_lost_recovery.retrieval import ColorEmbedder, PlaceDB
        poses = [(1.0, 1.0, 0.0), (3.0, 2.0, 1.5), (5.0, 3.0, 3.0)]
        emb = ColorEmbedder()
        imgs = [Image.new("RGB", (64, 48), (40 * i + 20, 90, 200 - 50 * i)) for i in range(3)]
        db = PlaceDB(emb.embed_images(imgs), poses, {"model": "dummy", "split": "synthetic"})
        m = HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", db=db, embedder=emb, backend="mock")   # mock: VLM の代わりに「候補 1 を選ぶ」偽物
        image, scan = imgs[1], synthetic(poses[1])
    res = m.localize(image=image, scan=scan, prior_pose=None, mode="always_vlm")
    print(json.dumps({"route": res.route, "reason": res.reason, "pose": res.pose, "confidence": res.confidence,
                      "timings_ms": res.timings_ms}, ensure_ascii=False, indent=1))
    print("initialpose:", json.dumps(res.initialpose())[:120], "...")
    print("seeds:", res.particle_seeds(5).round(2).tolist())


if __name__ == "__main__":
    main()
