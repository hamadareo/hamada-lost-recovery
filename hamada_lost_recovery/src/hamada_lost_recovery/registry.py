"""hamada_models.yaml の読み込み。名前 → ModelSpec。凍結ファイルの sha256 を毎回確かめる。"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Dict, List, Optional

import yaml

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(v, ctx: dict):
    if isinstance(v, str):
        def rep(m):
            name, default = m.group(1), m.group(2)
            if name in ctx:
                return str(ctx[name])
            return os.environ.get(name, default if default is not None else m.group(0))
        prev = None
        while prev != v:           # ${home} の中の ${HAMADA_LOST_RECOVERY_HOME:-...} など入れ子を展開
            prev, v = v, _VAR.sub(rep, v)
        return v
    if isinstance(v, dict):
        return {k: _expand(x, ctx) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x, ctx) for x in v]
    return v


def default_registry_path() -> Path:
    env = os.environ.get("HAMADA_LOST_RECOVERY_MODELS")
    if env:
        return Path(env)
    here = Path.cwd() / "hamada_models.yaml"
    if here.exists():
        return here
    return Path(str(resources.files("hamada_lost_recovery") / "hamada_models.yaml"))


def _data_file(rel: str) -> Path:
    return Path(str(resources.files("hamada_lost_recovery") / rel))


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@dataclass
class ModelSpec:
    name: str
    description: str
    base: str
    lora_path: str
    lora_served_name: str
    selected_by: str
    vllm_url: str
    vllm_model: str
    status: str
    retrieval: dict
    vlm_input: dict
    trigger_file: Path
    trigger_sha256: str
    global_check_file: Path
    global_check_sha256: str
    seed_covariance: dict
    raw: dict = field(default_factory=dict)

    def verify_frozen(self):
        """凍結したしきい値ファイルが変わっていないことを確かめる。変わっていたら止める。"""
        for p, s in ((self.trigger_file, self.trigger_sha256), (self.global_check_file, self.global_check_sha256)):
            got = sha256_file(p)
            if got != s:
                raise RuntimeError(f"凍結した設定が変わっています: {p} sha256={got}(期待 {s})")


class Registry:
    def __init__(self, path: Optional[os.PathLike] = None):
        self.path = Path(path) if path else default_registry_path()
        raw = yaml.safe_load(self.path.read_text())
        if raw.get("version") != 1:
            raise ValueError(f"未対応のレジストリ版: {raw.get('version')}")
        home = _expand(raw["home"], {})
        self._ctx = {"home": home}
        self.raw = _expand(raw, self._ctx)
        self.common = self.raw["common"]

    def names(self) -> List[str]:
        return list(self.raw["models"])

    def samples(self) -> dict:
        return self.raw.get("samples", {})

    def get(self, name: str) -> ModelSpec:
        from ._compat import canonical_model_name
        name = canonical_model_name(name)
        ms = self.raw["models"]
        if name not in ms:
            raise KeyError(f"モデル {name!r} はありません。使えるもの: {', '.join(ms)}")
        m, c = ms[name], self.common
        return ModelSpec(
            name=name, description=m.get("description", ""), base=m["base"], lora_path=m["lora"]["path"],
            lora_served_name=m["lora"].get("served_name", "gloc-lora"), selected_by=m["lora"].get("selected_by", ""),
            vllm_url=m.get("vllm", {}).get("url", ""), vllm_model=m.get("vllm", {}).get("model", m["lora"].get("served_name", "gloc-lora")),
            status=m.get("status", ""), retrieval=c["retrieval"], vlm_input=c["vlm_input"],
            trigger_file=_data_file(c["trigger"]["file"]), trigger_sha256=c["trigger"]["sha256"],
            global_check_file=_data_file(c["global_check"]["file"]), global_check_sha256=c["global_check"]["sha256"],
            seed_covariance=c["seed_covariance"], raw=m)


def list_models(registry: Optional[os.PathLike] = None) -> Dict[str, str]:
    r = Registry(registry)
    return {n: r.get(n).description for n in r.names()}
