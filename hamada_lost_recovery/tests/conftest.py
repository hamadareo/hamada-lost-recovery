"""合成データ(部屋の地図・レイキャストしたスキャン・色で場所が分かる画像)。test / unseen / 実データは一切使わない。"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hamada_lost_recovery import HamadaLostRecovery
from hamada_lost_recovery.retrieval import ColorEmbedder, PlaceDB, build_db_from_dir
from hamada_lost_recovery.types import Scan
from hamada_lost_recovery.vlm import MockBackend

RES, ORG = 0.05, (-1.0, -1.0)


def make_occ():
    """10 m x 8 m の部屋。非対称にするため、柱と仕切り壁を置く(対称だと全域照合が曖昧になる)。"""
    W, H = 200, 160
    occ = np.zeros((H, W), bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    occ[40:120, 100] = True            # 仕切り壁(x = 4 m 付近)
    occ[60:70, 40:60] = True           # 箱
    occ[20:28, 150:158] = True         # 柱
    occ[110:150, 150] = True
    return occ


def write_map(d: Path, occ):
    H, W = occ.shape
    img = np.where(occ, 0, 254).astype(np.uint8)
    (d / "map.pgm").write_bytes(b"P5\n%d %d\n255\n" % (W, H) + img.tobytes())
    (d / "map.yaml").write_text(f"image: map.pgm\nmode: trinary\nresolution: {RES}\norigin: [{ORG[0]}, {ORG[1]}, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return d / "map.yaml"


def raycast(occ, pose, n=360, max_range=12.0):
    H, W = occ.shape
    ang = -math.pi + 2 * math.pi / n * np.arange(n)
    rs = np.arange(0.05, max_range, 0.025)
    out = np.full(n, np.inf)
    for i, a in enumerate(ang):
        px = pose[0] + rs * math.cos(pose[2] + a)
        py = pose[1] + rs * math.sin(pose[2] + a)
        c = np.floor((px - ORG[0]) / RES).astype(int)
        r = H - 1 - np.floor((py - ORG[1]) / RES).astype(int)
        ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
        hit = np.flatnonzero(~ok | occ[np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)])
        if len(hit):
            out[i] = rs[hit[0]]
    return Scan(out, -math.pi, 2 * math.pi / n, 30.0)


def place_image(pose, size=(64, 48)):
    """姿勢ごとに違う色の画像(ColorEmbedder で区別できる)。"""
    x, y, yaw = pose
    rgb = (int(40 + 20 * x) % 256, int(40 + 25 * y) % 256, int(128 + 60 * math.sin(yaw)) % 256)
    return Image.new("RGB", size, rgb)


DB_POSES = [(x, y, yaw) for x in (1.0, 2.5, 5.5, 7.5) for y in (1.0, 3.0, 5.0) for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2)]
TRUE_POSE = (2.5, 3.0, math.pi / 2)


@pytest.fixture(scope="session")
def occ():
    return make_occ()


@pytest.fixture(scope="session")
def map_yaml(tmp_path_factory, occ):
    return write_map(tmp_path_factory.mktemp("map"), occ)


@pytest.fixture(scope="session")
def db_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("db")
    emb = ColorEmbedder()
    db = PlaceDB(emb.embed_images([place_image(p) for p in DB_POSES]), DB_POSES,
                 {"model": "dummy", "split": "synthetic", "n": len(DB_POSES)}, ["syn"] * len(DB_POSES), [str(i) for i in range(len(DB_POSES))])
    db.save(d)
    return d


@pytest.fixture(scope="session")
def map_ctx(map_yaml):
    from hamada_lost_recovery.lidar import MapContext
    return MapContext(map_yaml)


@pytest.fixture
def model(map_ctx, db_dir):
    """合成データ用: ColorEmbedder + MockBackend(GPU・モデル・サーバー不要)。"""
    return HamadaLostRecovery.from_pretrained("hamada-lost-recovery-4b", map=map_ctx, db=str(db_dir), embedder=ColorEmbedder(), vlm_backend=MockBackend())
