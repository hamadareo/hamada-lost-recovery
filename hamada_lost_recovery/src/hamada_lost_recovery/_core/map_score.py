# 由来: vlm_gloc/localization/map_score.py (sha256 89440b58c6a045c0d2484452f5a99e30e74ca755276f5994160cc68f98a426e1) のコピー。本文は無改変。
# 凍結ハッシュ対象の原本は改変していない。この複製は tests/test_parity.py で原本と同じ出力になることを確かめる。
"""地図から尤度場を作り、スキャンと地図の一致度で姿勢を採点する。純 numpy。正解位置は使わない。"""
import numpy as np


def load_map(yaml_path):
    """Nav2 の地図(yaml + P5 pgm)を読み、(占有 bool 配列[行0=上], resolution, origin_xy) を返す。"""
    import yaml
    from pathlib import Path
    y = yaml.safe_load(open(yaml_path))
    raw = (Path(yaml_path).parent / y["image"]).read_bytes()
    toks, pos = [], 0
    while len(toks) < 4:  # P5 W H maxval
        while raw[pos:pos + 1].isspace():
            pos += 1
        if raw[pos:pos + 1] == b"#":
            while raw[pos:pos + 1] != b"\n":
                pos += 1
            continue
        s = pos
        while not raw[pos:pos + 1].isspace():
            pos += 1
        toks.append(raw[s:pos])
    pos += 1
    w, h = int(toks[1]), int(toks[2])
    img = np.frombuffer(raw, dtype=np.uint8, count=w * h, offset=pos).reshape(h, w)
    p = img / 255.0 if y.get("negate", 0) else (255 - img) / 255.0
    return p > y.get("occupied_thresh", 0.65), float(y["resolution"]), tuple(y["origin"][:2])


def likelihood_field(occ, resolution, sigma=0.2, max_dist=2.0):
    """各セルから最寄りの占有セルまでの距離(面取り距離、max_dist で打ち切り)→ ガウス尤度 (0..1)。"""
    R = int(np.ceil(max_dist / resolution))
    big = float(R + 1)
    d = np.where(occ, 0.0, big)
    for _ in range(R + 1):
        p = np.pad(d, 1, constant_values=big)
        c = np.minimum.reduce([p[1:-1, :-2] + 1, p[1:-1, 2:] + 1, p[:-2, 1:-1] + 1, p[2:, 1:-1] + 1,
                               p[:-2, :-2] + 1.4142, p[:-2, 2:] + 1.4142, p[2:, :-2] + 1.4142, p[2:, 2:] + 1.4142])
        nd = np.minimum(d, c)
        if np.array_equal(nd, d):
            break
        d = nd
    dist = np.minimum(d * resolution, max_dist)
    return np.exp(-0.5 * (dist / sigma) ** 2)


def score_pose(field, resolution, origin, pose, ranges, angle_min, angle_inc, max_range=30.0, max_beams=120):
    """姿勢 (x,y,yaw)(地図系)でスキャンの端点を地図に当てたときの平均尤度 (0..1)。
    地図外・無効な端点は尤度 0 として数える。有効なビームが無ければ 0。"""
    r = np.asarray(ranges, dtype=float)
    ang = angle_min + angle_inc * np.arange(len(r))
    ok = np.isfinite(r) & (r > 0.05) & (r < max_range)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return 0.0
    if len(idx) > max_beams:
        idx = idx[np.linspace(0, len(idx) - 1, max_beams).astype(int)]
    a = pose[2] + ang[idx]
    px = pose[0] + r[idx] * np.cos(a)
    py = pose[1] + r[idx] * np.sin(a)
    col = np.floor((px - origin[0]) / resolution).astype(int)
    row = field.shape[0] - 1 - np.floor((py - origin[1]) / resolution).astype(int)
    inside = (col >= 0) & (col < field.shape[1]) & (row >= 0) & (row < field.shape[0])
    v = np.zeros(len(idx))
    v[inside] = field[row[inside], col[inside]]
    return float(v.mean())


def choose_candidate(scores):
    """候補ごとのスコア列(数スキャン分のリスト)から、平均が最大の候補の添字と平均を返す。"""
    m = [float(np.mean(s)) if len(s) else 0.0 for s in scores]
    i = int(np.argmax(m))
    return i, m
