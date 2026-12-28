"""コマンド: hamada-lost-recovery models | info <name> | serve | localize | build-db | vllm-config"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hamada-lost-recovery")
    ap.add_argument("--registry", help="hamada_models.yaml(省略時は HAMADA_LOST_RECOVERY_MODELS → ./hamada_models.yaml → 同梱)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("models", help="使えるモデルの一覧")
    i = sp.add_parser("info"); i.add_argument("name")
    s = sp.add_parser("serve", help="REST サーバー(/v1/localize)")
    s.add_argument("--model", default="hamada-lost-recovery-4b"); s.add_argument("--map"); s.add_argument("--db")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8830)
    s.add_argument("--backend", default="openai", choices=["openai", "hf", "mock"]); s.add_argument("--vlm-url")
    s.add_argument("--mode", default="proposed"); s.add_argument("--token-file")
    L = sp.add_parser("localize", help="1 回だけ実行して JSON を出す")
    L.add_argument("--model", default="hamada-lost-recovery-4b"); L.add_argument("--map"); L.add_argument("--db")
    L.add_argument("--image"); L.add_argument("--scan", help="scan の JSON ファイル"); L.add_argument("--prior", help="x,y,yaw")
    L.add_argument("--mode", default="proposed"); L.add_argument("--backend", default="openai", choices=["openai", "hf", "mock"]); L.add_argument("--vlm-url")
    b = sp.add_parser("build-db", help="自分の画像 + poses.json から場所画像 DB を作る")
    b.add_argument("src"); b.add_argument("out"); b.add_argument("--model", default="hamada-lost-recovery-4b")
    v = sp.add_parser("vllm-config", help="そのモデル用の vLLM 起動設定(YAML)を出す")
    v.add_argument("name"); v.add_argument("--port", type=int); v.add_argument("--gpu-util", type=float, default=0.2)
    a = ap.parse_args(argv)

    from .registry import Registry
    reg = Registry(a.registry)
    if a.cmd == "models":
        for n in reg.names():
            print(f"{n}\t{reg.get(n).description}")
        return 0
    if a.cmd == "info":
        from .model import HamadaLostRecovery
        sp_ = reg.get(a.name)
        print(json.dumps({"name": sp_.name, "description": sp_.description, "base": sp_.base, "lora": sp_.lora_path, "selected_by": sp_.selected_by,
                          "status": sp_.status, "vllm": sp_.vllm_url, "trigger_sha256": sp_.trigger_sha256}, ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "vllm-config":
        import yaml
        sp_ = reg.get(a.name)
        port = a.port or int(sp_.vllm_url.rsplit(":", 1)[-1].split("/")[0])
        print(yaml.safe_dump({"name": "hamada-base", "model": sp_.base, "host": "127.0.0.1", "port": port, "gpu_memory_utilization": a.gpu_util,
                              "max_model_len": 4096, "kv_cache_memory_bytes": 1073741824, "max_num_seqs": 2, "limit_mm_per_prompt": {"image": 2},
                              "dtype": "bfloat16", "lora": [{"name": sp_.lora_served_name, "path": sp_.lora_path}],
                              "extra_args": ["--max-lora-rank", "16"]}, sort_keys=False, allow_unicode=True))
        return 0
    if a.cmd == "build-db":
        from .retrieval import SigLIP2Embedder, build_db_from_dir
        sp_ = reg.get(a.model)
        db = build_db_from_dir(a.src, SigLIP2Embedder(sp_.retrieval["embedder_path"]), a.out)
        print(f"DB を作りました: {a.out}({len(db)} 枚)")
        return 0
    from .model import HamadaLostRecovery
    kw = dict(map=a.map, db=a.db, mode=a.mode, backend=a.backend, vlm_url=a.vlm_url)
    if a.cmd == "serve":
        from .server import serve
        serve(host=a.host, port=a.port, default=a.model, registry=a.registry, map=a.map, db=a.db, token_file=a.token_file,
              backend=a.backend, vlm_url=a.vlm_url, mode=a.mode)
        return 0
    if a.cmd == "localize":
        m = HamadaLostRecovery.from_pretrained(a.model, registry=reg, **kw)
        scan = json.load(open(a.scan)) if a.scan else None
        prior = tuple(float(v) for v in a.prior.split(",")) if a.prior else None
        print(json.dumps(m.localize(image=a.image, scan=scan, prior_pose=prior).to_dict(), ensure_ascii=False, indent=1))
        return 0


if __name__ == "__main__":
    sys.exit(main())


def main_deprecated(argv=None):
    """旧コマンド hamada-gloc(非推奨)。hamada-lost-recovery と同じ。"""
    from ._compat import warn_deprecated
    warn_deprecated("コマンド hamada-gloc", "hamada-lost-recovery")
    return main(argv)
