"""画像検索(場所画像データベース + 埋め込み)。DB の形式は vlm_gloc の retrieval/build_db.py と同じ(db.npz + db_meta.json)ので、既存の DB をそのまま使える。"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .imageio import to_pil


def _l2(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _angdiff(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


class ColorEmbedder:
    """試験用。色の分布と縮小画像から作る決定的な特徴(GPU 不要)。名前は "dummy"。"""
    name = "dummy"

    def embed_images(self, images, batch_size=32):
        out = []
        for src in images:
            im = to_pil(src)
            a = np.asarray(im.resize((8, 8)), dtype=np.float32) / 255.0
            hist = [np.histogram(np.asarray(im)[..., c], bins=8, range=(0, 256))[0] for c in range(3)]
            h = np.concatenate(hist).astype(np.float32)
            h /= max(h.sum(), 1.0)
            out.append(np.concatenate([a.ravel(), h]))
        return _l2(np.stack(out)) if out else np.zeros((0, 216), np.float32)


class SigLIP2Embedder:
    """SigLIP 2(transformers)。vlm_gloc の retrieval/embed.py の HFEmbedder と同じ計算(get_image_features → L2 正規化)。"""
    name = "siglip2"

    def __init__(self, path, device="cuda", dtype="float16"):
        import torch
        from transformers import AutoModel, AutoProcessor
        if not Path(str(path)).exists() and "/" not in str(path):        # 手元のディレクトリ、または Hugging Face の ID(google/siglip2-so400m-patch14-384)
            raise FileNotFoundError(f"SigLIP 2 のモデルがありません: {path}")
        self.torch, self.device = torch, device
        self.model = AutoModel.from_pretrained(path, dtype=getattr(torch, dtype)).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(path)

    def embed_images(self, images, batch_size=32):
        torch = self.torch
        images = list(images)
        feats = []
        for i in range(0, len(images), batch_size):
            ims = [to_pil(s) for s in images[i:i + batch_size]]
            pv = self.processor(images=ims, return_tensors="pt")["pixel_values"].to(self.device, dtype=self.model.dtype)
            with torch.no_grad():
                f = self.model.get_image_features(pixel_values=pv)
            if not torch.is_tensor(f):
                f = getattr(f, "pooler_output", f[0])
            feats.append(f.float().cpu().numpy())
        return _l2(np.concatenate(feats)) if feats else np.zeros((0, 0), np.float32)


class PlaceDB:
    """場所画像 DB。埋め込み(N, D)と姿勢(N, 3)。"""

    def __init__(self, emb, pose, meta, run_id=None, rel=None):
        self.emb = np.asarray(emb, dtype=np.float32)
        self.pose = np.asarray(pose, dtype=np.float64)
        self.meta = meta
        n = len(self.emb)
        self.run_id = np.asarray(run_id) if run_id is not None else np.array(["db"] * n)
        self.rel = np.asarray(rel) if rel is not None else np.array([str(i) for i in range(n)])
        if self.pose.shape != (n, 3):
            raise ValueError("DB の姿勢は (N, 3)")

    def __len__(self):
        return len(self.emb)

    @classmethod
    def load(cls, db_dir) -> "PlaceDB":
        d = Path(db_dir)
        z = np.load(d / "db.npz")
        meta = json.loads((d / "db_meta.json").read_text())
        return cls(z["emb"], z["pose"], meta, z["run_id"], z["rel"])

    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "db.npz", emb=self.emb, pose=self.pose, run_id=self.run_id, rel=self.rel,
                            sha256=np.array([""] * len(self)))
        (out / "db_meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=1))

    def search(self, q, k=5, pool=50, merge_dist=1.0, merge_yaw=math.radians(45)) -> List[dict]:
        """vlm_gloc の retrieval/query.py Retriever.search_embeddings と同じ(上位 pool 件を貪欲にまとめ、上位 k 件)。"""
        sims = self.emb @ np.asarray(q, dtype=np.float32)
        top = np.argsort(-sims)[:pool]
        cands: List[dict] = []
        for i in top:
            x, y, yaw = self.pose[i]
            for c in cands:
                if math.hypot(c["x"] - x, c["y"] - y) <= merge_dist and _angdiff(c["yaw"], yaw) <= merge_yaw:
                    c["support"] += 1
                    break
            else:
                cands.append({"x": float(x), "y": float(y), "yaw": float(yaw), "score": float(sims[i]), "support": 1,
                              "frame": f"{self.run_id[i]}/{self.rel[i]}"})
        return cands[:k]


def build_db_from_dir(src_dir, embedder, out_dir=None, name="user", batch_size=16) -> PlaceDB:
    """自分のロボットで集めた場所画像から DB を作る。src_dir に画像と poses.json({相対パス: [x, y, yaw]})を置く。
    姿勢は「地図座標系での、その画像を撮ったときのロボット姿勢」(SLAM や AMCL の推定。正解データである必要はない)。
    test / unseen の環境の画像は入れないこと(評価用データを DB に入れるとリークになる)。"""
    src = Path(src_dir)
    poses = json.loads((src / "poses.json").read_text())
    rels = sorted(poses)
    emb = embedder.embed_images([src / r for r in rels], batch_size=batch_size)
    meta = {"model": embedder.name, "split": "user", "purpose": "user_db", "n": len(rels), "dim": int(emb.shape[1]),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "runs": [name]}
    db = PlaceDB(emb, [poses[r] for r in rels], meta, [name] * len(rels), rels)
    if out_dir:
        db.save(out_dir)
    return db
