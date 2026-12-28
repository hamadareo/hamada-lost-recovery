"""LiDAR 距離プロファイル照合による場所候補の生成(numpy だけ)。retrdb 実験(vlm_gloc/retrdb/lidar_place.py)と同じ計算の複製(2026-12-20)。

- 1 周の距離(3600 ビーム、<=0 は無効)を、120 ビン(3 度)の対数距離のプロファイルにする(無効・上限超えは CAP)。
- 照合: 全回転ずらしで最小の「切り詰め L1」(切り詰め TAU)。最小のずらし s から向きの推定 yaw_q = yaw_db - s*3 度。
- 任意の精密化: 上位候補ごとに 2D ICP(点間、粗→細の対応距離)で、DB のスキャンに合わせて位置・向きを補正。
"""
from __future__ import annotations
import math
import numpy as np

CAP = 25.0
NB = 120
TAU = 0.5


def profile(scan) -> np.ndarray:
    a = np.asarray(scan, dtype=np.float32)
    n = len(a)
    a = np.where(a > 0, np.minimum(a, CAP), np.nan).reshape(NB, n // NB)
    with np.errstate(all="ignore"):
        m = np.nanmedian(a, axis=1)
    return np.log(np.where(np.isnan(m), CAP, m)).astype(np.float32)


def points(scan, step=10, fov_offset_rad=0.0) -> np.ndarray:
    """(M, 2) センサー座標の点。ビーム i の角度 = i * 2π / n(反時計回りを仮定)。無効・上限は除く。"""
    a = np.asarray(scan, dtype=np.float32)
    n = len(a)
    idx = np.arange(0, n, step)
    r = a[idx]
    ok = (r > 0) & (r < CAP * 0.98)
    th = idx[ok] * (2 * math.pi / n) + fov_offset_rad
    return np.stack([r[ok] * np.cos(th), r[ok] * np.sin(th)], 1).astype(np.float64)


def profile_dist(q, D) -> tuple:
    """q (NB,), D (N, NB) → (距離 (N,), 最良ずらし (N,))。"""
    shifts = np.stack([np.roll(D, s, axis=1) for s in range(NB)], 0)           # (S, N, NB)
    d = np.minimum(np.abs(shifts - q[None, None, :]), TAU).mean(-1)            # (S, N)
    s = d.argmin(0)
    return d[s, np.arange(D.shape[0])], s


def icp(src, dst, phi0, iters=25, thr0=1.5, thr1=0.3):
    """src (N,2) を dst (M,2) に合わせる。p_dst = R(phi) p_src + t。戻り (phi, t(2,), 内点率 @0.3 m, 平均残差)。"""
    if len(src) < 20 or len(dst) < 20:
        return phi0, np.zeros(2), 0.0, 9.0
    c, s = math.cos(phi0), math.sin(phi0)
    R = np.array([[c, -s], [s, c]]); t = np.zeros(2)
    thrs = np.geomspace(thr0, thr1, iters)
    for thr in thrs:
        P = src @ R.T + t
        d2 = ((P[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1); d = np.sqrt(d2[np.arange(len(P)), j])
        m = d < thr
        if m.sum() < 15:
            break
        A, B = src[m], dst[j[m]]
        ca, cb = A.mean(0), B.mean(0)
        H = (A - ca).T @ (B - cb)
        U, _, Vt = np.linalg.svd(H)
        Rn = Vt.T @ U.T
        if np.linalg.det(Rn) < 0:
            Vt[-1] *= -1; Rn = Vt.T @ U.T
        R = Rn; t = cb - ca @ R.T
    P = src @ R.T + t
    d = np.sqrt(((P[:, None, :] - dst[None, :, :]) ** 2).sum(-1).min(1))
    return math.atan2(R[1, 0], R[0, 0]), t, float((d < thr1).mean()), float(np.minimum(d, 1.0).mean())


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class LidarPlaceDB:
    """場所 DB: 各フレームの姿勢 (N,3)、プロファイル (N,NB)、点(精密化用。リスト)。"""

    def __init__(self, poses, profiles, pts=None, ids=None, scan_offset_rad=0.0):
        # scan_offset_rad: ビーム 0 がロボット前方からずれている角度(既定 0 = 前方 0)。例: ビーム 0 が後方のデータは math.pi。
        # ずれたまま ICP すると補正量 t がロボット座標で符号反転する(位置の補正が逆向きになる)。点を作るときに足して直す。
        self.scan_offset_rad = float(scan_offset_rad)
        self.poses = np.asarray(poses, dtype=np.float64)
        self.prof = np.asarray(profiles, dtype=np.float32)
        self.pts = pts
        self.ids = list(ids) if ids is not None else [str(i) for i in range(len(self.poses))]

    @classmethod
    def from_scans(cls, scans, poses, ids=None, with_points=True, scan_offset_rad=0.0):
        return cls(poses, np.stack([profile(s) for s in scans]),
                   [points(s, fov_offset_rad=scan_offset_rad) for s in scans] if with_points else None, ids, scan_offset_rad)

    def __len__(self):
        return len(self.poses)

    def search(self, scan, k=5, pool=30, merge_dist=1.0, refine="none", n_refine=10, prof_q=None, pts_q=None):
        """refine: none | pose(上位 k 件の位置・向きを ICP で補正。順位は変えない) | rerank(上位 n_refine 件を ICP の内点率で並べ替え、補正) | rerank_keep(並べ替えと向きだけ。位置は DB のまま)。
        戻り: [{x, y, yaw, score, support, frame, icp_inlier}]"""
        q = prof_q if prof_q is not None else profile(scan)
        dist, sh = profile_dist(q, self.prof)
        order = np.argsort(dist)
        cand_idx = []
        rr = refine in ("rerank", "rerank_keep")
        for i in order[:pool]:
            if all(math.hypot(*(self.poses[i, :2] - self.poses[j, :2])) > merge_dist for j in cand_idx):
                cand_idx.append(int(i))
            if len(cand_idx) >= (n_refine if rr else k):
                break
        out = []
        pq = pts_q if pts_q is not None else (points(scan, fov_offset_rad=self.scan_offset_rad) if refine != "none" else None)
        for i in cand_idx:
            x, y, yaw = self.poses[i]
            phi0 = -float(sh[i]) * 2 * math.pi / NB
            c = {"x": float(x), "y": float(y), "yaw": _wrap(yaw + phi0), "score": float(-dist[i]), "support": 1,
                 "frame": self.ids[i], "icp_inlier": None}
            if refine != "none" and self.pts is not None:
                phi, t, inl, res = icp(pq, self.pts[i], phi0)
                cy, sy = math.cos(yaw), math.sin(yaw)
                if refine == "rerank_keep":      # 順位づけと向きだけ ICP。位置は DB のまま
                    c.update(yaw=_wrap(yaw + phi), icp_inlier=inl)
                else:
                    c.update(x=float(x + cy * t[0] - sy * t[1]), y=float(y + sy * t[0] + cy * t[1]), yaw=_wrap(yaw + phi), icp_inlier=inl)
            out.append(c)
        if refine in ("rerank", "rerank_keep"):
            out.sort(key=lambda c: -(c["icp_inlier"] or 0.0))
        return out[:k]


    # ---- 保存・読み込み(DB の形式: lidar_db.npz + lidar_db_meta.json。ビーム列そのものを保存し、読み込み時にプロファイルと点を作り直す)
    @classmethod
    def from_beams(cls, beams, poses, ids=None, scan_offset_rad=0.0):
        return cls.from_scans(beams, poses, ids=ids, with_points=True, scan_offset_rad=scan_offset_rad)

    def save(self, out_dir, beams, meta=None):
        import json
        from pathlib import Path
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "lidar_db.npz", beams=np.asarray(beams, dtype=np.float32), pose=self.poses, ids=np.array(self.ids))
        m = {"kind": "lidar_profile", "n": len(self), "n_beams": int(np.asarray(beams).shape[1]), "split": "user", "scan_offset_rad": self.scan_offset_rad, **(meta or {})}
        (out / "lidar_db_meta.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, db_dir) -> "LidarPlaceDB":
        import json
        from pathlib import Path
        d = Path(db_dir)
        meta = json.loads((d / "lidar_db_meta.json").read_text())
        if str(meta.get("split", "")).lower() in ("test", "unseen", "heldout", "held-out"):
            raise ValueError("LiDAR DB のメタ情報が test / unseen を示しています。評価用データは DB に入れられません")
        z = np.load(d / "lidar_db.npz")
        db = cls.from_scans(z["beams"], z["pose"], ids=[str(x) for x in z["ids"]], scan_offset_rad=float(meta.get("scan_offset_rad", 0.0)))
        db.meta = meta
        return db


def beams_from_scan(scan, n: int = 3600) -> np.ndarray:
    """ROS 風の Scan(ranges, angle_min, angle_increment, range_max)を、この DB の規約(n ビーム、ビーム i の角度 = i * 2π / n、
    前方 0・反時計回り、無効 = 0)に並べ直す。スキャンの範囲外の角度・inf・nan・range_max 超は無効(0)。"""
    r = np.asarray(scan.ranges, dtype=np.float64)
    inc = float(scan.angle_increment)
    a = np.arange(n) * (2 * math.pi / n)
    a = (a + math.pi) % (2 * math.pi) - math.pi
    j = np.rint((a - float(scan.angle_min)) / inc).astype(int)
    if abs(len(r) * inc - 2 * math.pi) < 2 * abs(inc):      # 全周のスキャンは端をつなぐ
        j = j % len(r)
    ok = (j >= 0) & (j < len(r))
    out = np.zeros(n, dtype=np.float32)
    v = np.where(ok, r[np.clip(j, 0, len(r) - 1)], np.nan)
    good = np.isfinite(v) & (v > 0) & (v <= float(getattr(scan, "range_max", 30.0)))
    out[good] = v[good]
    return out
