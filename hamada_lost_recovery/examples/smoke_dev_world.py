"""開発世界(Isaac のデモ世界、開発帯 seed 20000613)だけでの動作確認。性能評価ではない(件数が少なく、設定の選択にも使わない)。
- 問い合わせ: outputs/demo/vlm68/q_dev613(開発世界の画像・同姿勢の実 LiDAR スキャン)から N 件。test / unseen は使わない。
- 正解姿勢は、答えが返ったあとの誤差の表示にだけ使う(モデルには渡さない)。
- 条件: 事前姿勢 = 正解(迷っていないはず)/ 事前姿勢 = 別の場所(誘拐後)。
使い方: PYTHONPATH=src ../.venv-vllm129/bin/python examples/smoke_dev_world.py --model hamada-lost-recovery-4b --n 12 --out ../outputs/hamada_lost_recovery/smoke_dev_4b.json
"""
import argparse, json, math, os, time
from pathlib import Path

import numpy as np

from hamada_lost_recovery import HamadaLostRecovery, Scan

ROOT = Path(os.environ.get("HAMADA_LOST_RECOVERY_HOME", "./vlm_gloc_data"))
Q = ROOT / "outputs/demo/vlm68/q_dev613"


def err(p, g):
    return math.hypot(p[0] - g[0], p[1] - g[1]), abs((p[2] - g[2] + math.pi) % (2 * math.pi) - math.pi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hamada-lost-recovery-4b"); ap.add_argument("--n", type=int, default=12); ap.add_argument("--out")
    ap.add_argument("--backend", default="openai"); ap.add_argument("--vlm-url")
    a = ap.parse_args()
    poses = json.load(open(Q / "poses.json"))
    z = np.load(ROOT / "outputs/demo/vlm68/scans_dev613.npz")
    scans = {str(r): (z["ranges"][i], float(z["angle_min"][i]), float(z["angle_inc"][i])) for i, r in enumerate(z["rel"])}
    rels = [r for r in sorted(poses) if r in scans][::max(1, len(poses) // a.n)][:a.n]
    t0 = time.time()
    m = HamadaLostRecovery.from_pretrained(a.model, map="sample", db="sample", backend=a.backend, vlm_url=a.vlm_url)
    m.map; m.db; m.embedder                                    # 読み込みを先に済ませる(応答時間に含めない)
    print(f"読み込み {time.time() - t0:.1f}s", flush=True)
    rng = np.random.default_rng(0)
    rows = []
    for r in rels:
        gt = tuple(poses[r][:3]); rg, am, ai = scans[r]
        sc = Scan(rg.astype(float), am, ai, 12.0)
        far = [tuple(poses[o][:3]) for o in poses if math.hypot(poses[o][0] - gt[0], poses[o][1] - gt[1]) > 4.0]
        kid = far[rng.integers(len(far))]
        for cond, prior in (("prior_true", gt), ("kidnapped", kid)):
            res = m.localize(image=str(Q / r), scan=sc, prior_pose=prior)
            e = None if res.pose is None else err(res.pose, gt)
            rows.append({"query": r, "cond": cond, "route": res.route, "vlm_called": res.vlm_called, "fallback": res.fallback, "conf": res.confidence,
                         "cause": (res.assessment or {}).get("cause"), "err_m": None if e is None else round(e[0], 3), "err_yaw": None if e is None else round(e[1], 3),
                         "timings_ms": res.timings_ms, "error": res.error})
            print(rows[-1], flush=True)
        for mode in ("lidar_only",):
            res = m.localize(scan=sc, mode=mode)
            e = err(res.pose, gt)
            rows.append({"query": r, "cond": "lidar_global", "route": res.route, "err_m": round(e[0], 3), "err_yaw": round(e[1], 3), "timings_ms": res.timings_ms})
    def summ(c, thr=1.0):
        xs = [x for x in rows if x["cond"] == c and x.get("err_m") is not None]
        return {"n": len(xs), "within_1m": round(float(np.mean([x["err_m"] <= thr for x in xs])), 3) if xs else None,
                "vlm_called": int(sum(bool(x.get("vlm_called")) for x in xs)), "median_total_ms": round(float(np.median([x["timings_ms"]["total_ms"] for x in xs])), 1) if xs else None}
    out = {"model": a.model, "world": "dev613(開発世界)", "note": "動作確認。性能評価ではない。誘拐後 1 m 以内の率は docs/progress.md 2026-12-15 の通り検索が弱く低い", "summary": {c: summ(c) for c in ("prior_true", "kidnapped", "lidar_global")}, "rows": rows}
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
