"""REST サーバー(FastAPI)。Jetson など軽い端末が 画像 + スキャン を送り、結果を受ける。

  GET  /health          生存確認(認証なし)
  GET  /v1/models       使えるモデル名と状態
  POST /v1/localize     本体(下の JSON)

リクエスト(JSON):
  model        モデル名(省略時はサーバー起動時の既定)
  mode         lidar_only / always_vlm / proposed(省略時は起動時の既定)
  image_b64    JPEG/PNG の base64(jpeg_b64 / png_b64 でも可。Jetson の stream_client と同じ名前)
  scan         {"ranges":[...], "angle_min":.., "angle_increment":.., "range_max":..} か、[[角度deg, 距離mm], ...](RPLIDAR の生の並び)
  prior_pose   [x, y, yaw] か null
  k, particles([[x,y,yaw],...]), weights, odom_then, odom_now, session, seeds(返す粒子の数)
レスポンス: LocalizeResult.to_dict()(pose / candidates / confidence / route / reason / timings_ms / initialpose / particle_seeds)

認証: 環境変数 HAMADA_LOST_RECOVERY_TOKEN(または --token-file)があれば、ヘッダー X-Token が一致しないものを 403 にする。
既定の bind は 127.0.0.1(LAN に出すときだけ --host で明示。画像は保存しない)。
"""
from __future__ import annotations

import base64
import os
import threading
from typing import Any, Dict, Optional

import numpy as np

from .model import HamadaLostRecovery
from .registry import Registry


class ModelPool:
    """モデルを名前で遅延読み込みして保持する。GPU を使う推論は 1 本ずつ(lock)。"""

    def __init__(self, default: str = "hamada-lost-recovery-4b", registry=None, map=None, db=None, **model_kw):
        self.registry = Registry(registry)
        self.default, self.map, self.db, self.kw = default, map, db, model_kw
        self.models: Dict[str, HamadaLostRecovery] = {}
        self.lock = threading.Lock()
        self._shared_map = None

    def get(self, name: Optional[str]) -> HamadaLostRecovery:
        name = name or self.default
        with self.lock:
            if name not in self.models:
                m = HamadaLostRecovery.from_pretrained(name, map=self._shared_map or self.map, db=self.db, registry=self.registry, **self.kw)
                if self.map is not None:
                    self._shared_map = m.map          # 地図の尤度場は 1 回だけ作って共有する
                self.models[name] = m
            return self.models[name]


def create_app(pool: ModelPool, token: Optional[str] = None):
    from fastapi import Body, FastAPI, Header, HTTPException

    token = token or os.environ.get("HAMADA_LOST_RECOVERY_TOKEN") or None
    app = FastAPI(title="hamada-lost-recovery", version="0.1.0")
    infer_lock = threading.Lock()

    def auth(x_token):
        if token and x_token != token:
            raise HTTPException(status_code=403, detail="forbidden")

    @app.get("/health")
    def health():
        return {"ok": True, "loaded": sorted(pool.models), "default": pool.default}

    @app.get("/v1/models")
    def models(x_token: Optional[str] = Header(default=None)):
        auth(x_token)
        return {"data": [{"id": n, "loaded": n in pool.models, "description": pool.registry.get(n).description,
                          "status": pool.registry.get(n).status} for n in pool.registry.names()]}

    @app.post("/v1/localize")
    def localize(body: Dict[str, Any] = Body(...), x_token: Optional[str] = Header(default=None)):
        auth(x_token)
        try:
            m = pool.get(body.get("model"))
            b64 = body.get("image_b64") or body.get("jpeg_b64") or body.get("png_b64")
            image = base64.b64decode(b64) if b64 else None
            prior = body.get("prior_pose")
            with infer_lock:
                r = m.localize(image=image, scan=body.get("scan"), prior_pose=None if prior is None else tuple(prior), mode=body.get("mode"),
                               k=int(body.get("k", 5)), particles=body.get("particles"), weights=body.get("weights"),
                               odom_then=body.get("odom_then"), odom_now=body.get("odom_now"), session=str(body.get("session", "default")), lidar_fusion=body.get("lidar_fusion", "default"))
            return r.to_dict(seeds=int(body.get("seeds", 0)))
        except HTTPException:
            raise
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except (ValueError, TypeError) as e:
            raise HTTPException(status_code=400, detail=str(e)[:300])
        except Exception as e:      # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)[:300]}")

    return app


def serve(host="127.0.0.1", port=8830, **kw):
    import uvicorn
    token_file = kw.pop("token_file", None)
    token = open(token_file).read().strip() if token_file else None
    pool = ModelPool(**kw)
    uvicorn.run(create_app(pool, token), host=host, port=port, log_level="warning")
