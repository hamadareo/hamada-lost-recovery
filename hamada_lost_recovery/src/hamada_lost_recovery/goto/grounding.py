"""接地: カメラ画像 + VLM で物体・標識・人を検出し(文字を読む = OCR 的な読み取りを含む)、LiDAR と外部パラメータで地図座標にする。

- 検出(`detect`): VLM に「見えるものを全部リストする」(P2)または「これを探す」(P1)を JSON で答えさせ、bbox(0..1000 の相対座標)を画素に直す。
- 距離: 壁の標識は LiDAR(bbox の水平範囲のビーム)。床に立つ物体は LiDAR と地面接触法(bbox の下端 + 取り付け高)を併用。
  LiDAR の面(高さ 0.6 m)より低い物体は LiDAR が上を通り過ぎるので、地面接触法を採る。人は LiDAR のクラスタ。
画像はメモリ上でだけ扱う(ディスクに書かない)。
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import vocab as V
from .geometry import CameraModel, wrap
from .types import Detection, GroundedObject

OBJECT_LABELS = ("box", "fire_extinguisher", "trash_bin", "chair", "table", "plant")

PROMPT_LIST = (
    "You are the vision module of a mobile robot. List every object, sign and person that is clearly visible in this image.\n"
    "Object classes: box, fire_extinguisher, trash_bin, chair, table, plant, person. Use label \"sign\" for any wall sign, poster or notice.\n"
    "For each item give: label, color (main color of the object, or the shirt color for a person; null if unclear), "
    "text (the exact text written on a sign, read carefully, including Japanese; null if none), "
    "bbox [x1,y1,x2,y2] with coordinates normalized to 0-1000 (origin top-left). For a person also give bag_color and hat_color (null if none).\n"
    "Do not guess hidden things. Output JSON only: {\"items\":[{\"label\":..., \"color\":..., \"text\":..., \"bbox\":[...]}]}"
)


PROMPT_LIST3 = (
    "You are the vision module of a mobile robot in a lab or warehouse. List every object, sign and person that is clearly visible in this image, including small and distant ones.\n"
    "Object classes: box, fire_extinguisher, trash_bin, chair, table, plant, locker, shelf, pallet, whiteboard, person. Use label \"sign\" for any wall sign, poster or notice.\n"
    "For each item give: label, color (one of red, blue, green, yellow, white, black, orange, brown, purple, gray; for a person the shirt color; null if unclear), "
    "text (the exact text written on a sign or box label, read carefully, including Japanese; null if none), "
    "bbox [x1,y1,x2,y2] with coordinates normalized to 0-1000 (origin top-left). For a person also give bag_color and hat_color (null if none).\n"
    "Do not guess hidden things. Output compact JSON only, no explanation: {\"items\":[{\"label\":..., \"color\":..., \"text\":..., \"bbox\":[...]}]}"
)


def prompt_target(desc: str) -> str:
    return (f"You are the vision module of a mobile robot. Find every instance of: {desc} in this image.\n"
            "For each give label, color, text (exact text if it is a sign, else null), bbox [x1,y1,x2,y2] normalized to 0-1000 (origin top-left). "
            "If there is none, return an empty list. Output JSON only: {\"items\":[{\"label\":..., \"color\":..., \"text\":..., \"bbox\":[...]}]}")


def _json_items(raw: str) -> Optional[list]:
    t = re.sub(r"```(?:json)?", "", raw).strip()
    for cand in (t, t[t.find("["):t.rfind("]") + 1] if "[" in t else "", t[t.find("{"):t.rfind("}") + 1] if "{" in t else ""):
        if not cand:
            continue
        try:
            d = json.loads(cand)
        except ValueError:
            continue
        if isinstance(d, dict):
            d = d.get("items", d.get("detections"))
        if isinstance(d, list):
            return d
    out = []                                   # 壊れた・途中で切れた JSON: 完全な要素だけを拾う
    for it in re.findall(r"\{[^{}]*\"bbox(?:_2d)?\"[^{}]*\}", t):
        try:
            out.append(json.loads(it))
        except ValueError:
            pass
    return out or None


def parse_detections(raw: str, width: int, height: int, sent_w: Optional[int] = None, sent_h: Optional[int] = None) -> Optional[List[Detection]]:
    """VLM の応答 → Detection のリスト(壊れていれば None)。bbox が 1000 を超えるときは画素座標とみなす。"""
    items = _json_items(raw)
    if items is None:
        return None
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        bb = it.get("bbox") or it.get("bbox_2d")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bb)):
            continue
        x1, y1, x2, y2 = [float(v) for v in bb]
        if max(x1, x2, y1, y2) <= 1000.0:
            sx, sy = width / 1000.0, height / 1000.0           # 0..1000 の相対座標 → 元のカメラ画素
        else:
            sx = width / float(sent_w or width); sy = height / float(sent_h or height)   # 送った画像の画素 → 元のカメラ画素
        x1, x2 = sorted((x1 * sx, x2 * sx)); y1, y2 = sorted((y1 * sy, y2 * sy))
        x1, x2 = max(0.0, x1), min(float(width), x2); y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        raw_label = str(it.get("label", ""))
        lab, kind = V.canon_label(raw_label)
        text = it.get("text")
        text = str(text).strip() if isinstance(text, (str, int)) and str(text).strip() and str(text).strip().lower() not in ("null", "none") else None
        if raw_label.lower() in ("sign", "signage", "notice", "poster", "標識", "看板") or (text and lab is None):
            kind = "sign"; lab = None
        if kind == "sign":
            lab = _label_from_text(text) if text else None
            lab = lab or "sign"
        elif lab is None:
            lab, kind = ("other", "object")
        attrs = {}
        for k in ("bag_color", "hat_color"):
            c = V.canon_color(it.get(k))
            if c:
                attrs[k] = c
        if any(abs(o.bbox[0] - x1) + abs(o.bbox[1] - y1) + abs(o.bbox[2] - x2) + abs(o.bbox[3] - y2) < 8 and o.raw_label == raw_label for o in out):
            continue                                   # 同じ枠の繰り返し(出力の暴走)を捨てる
        out.append(Detection(label=lab, kind=kind or "object", bbox=(x1, y1, x2, y2), color=V.canon_color(it.get("color")), text=text,
                             conf=0.6, attrs=attrs, raw_label=raw_label))
    return out


def _label_from_text(text: str) -> Optional[str]:
    if not text:
        return None
    m = V._ROOM_RE.search(V.norm(text))
    if m and re.search(r"room|号室", V.norm(text)):
        return "room"
    for lab, d in V.LEXICON.items():
        if d["kind"] not in ("sign",) and lab != "fire_extinguisher":
            continue
        for tx in d["texts"]:
            if V.text_match(text, tx):
                return lab
    return None


@dataclass
class GroundParams:
    """接地のパラメータ(tune で決める。既定は事前に固定した値)。"""
    center_offset_m: float = 0.2        # 床に立つ物体: LiDAR は正面の面に当たるので、中心まで奥へずらす
    person_offset_m: float = 0.1
    span_shrink: float = 0.2            # bbox の左右をこの割合だけ内側に縮めて LiDAR のビームを選ぶ
    near_cluster_m: float = 0.35        # 最短距離からこの範囲のビームを手前のまとまりとする
    ground_tol_abs: float = 0.7
    ground_tol_rel: float = 0.25
    min_range: float = 0.3
    max_range: float = 12.0
    sign_use_wall_range: bool = True
    size_check: bool = False            # 接地接触法だけのとき、物体の大きさ(クラスごとの目安)から距離を見積もり、大きく食い違えば近い方を採る(机の上の物体は床接地法だと遠く見積もる)
    size_prior_m: dict = None


def lidar_in_span(scan, b_left: float, b_right: float, shrink: float) -> np.ndarray:
    """ロボット前方からの方位 b_right..b_left(左が正)の範囲のビームの距離(有限のものだけ)。"""
    w = b_left - b_right
    lo, hi = b_right + shrink * w, b_left - shrink * w
    n = len(scan["ranges"])
    ang = scan["angle_min"] + scan["angle_increment"] * np.arange(n)
    a = (ang + math.pi) % (2 * math.pi) - math.pi
    m = (a >= lo) & (a <= hi)
    r = np.asarray(scan["ranges"], float)[m]
    return r[np.isfinite(r) & (r > 0.05)]


def ground_detection(det: Detection, pose: Tuple[float, float, float], scan: dict, cam: CameraModel, p: GroundParams = GroundParams(),
                     t: float = 0.0) -> Optional[GroundedObject]:
    """検出 1 件 → 地図座標。scan = {ranges, angle_min, angle_increment}。距離が取れなければ None。"""
    x1, y1, x2, y2 = det.bbox
    uc = (x1 + x2) / 2.0
    b_left = math.atan2(cam.ray(x1, cam.height / 2)[1], cam.ray(x1, cam.height / 2)[0])
    b_right = math.atan2(cam.ray(x2, cam.height / 2)[1], cam.ray(x2, cam.height / 2)[0])
    b_c = cam.bearing(uc)
    rs = lidar_in_span(scan, b_left, b_right, p.span_shrink)
    l_rng = None
    if rs.size:
        rs = np.sort(rs)
        near = rs[rs <= rs[0] + p.near_cluster_m]
        if det.kind == "sign" and p.sign_use_wall_range:
            l_rng = float(np.median(rs))
        else:
            l_rng = float(np.median(near))
    g_rng = None
    if det.kind != "sign" and y2 < cam.height - 3:
        gr = cam.ground_range(uc, y2)
        if gr is not None and p.min_range <= gr[0] <= p.max_range:
            g_rng = float(gr[0])
    method, rng = "", None
    off = p.person_offset_m if det.kind == "person" or det.label == "person" else (0.0 if det.kind == "sign" else p.center_offset_m)
    if det.kind == "sign":
        if l_rng is not None:
            rng, method = l_rng, "lidar"
    elif det.label == "person":
        if l_rng is not None and (g_rng is None or abs(l_rng - g_rng) <= max(p.ground_tol_abs, p.ground_tol_rel * g_rng)):
            rng, method = l_rng, "lidar" if g_rng is None else "lidar+ground"
        elif g_rng is not None:
            rng, method = g_rng, "ground"
    else:
        if l_rng is not None and g_rng is not None:
            tol = max(p.ground_tol_abs, p.ground_tol_rel * g_rng)
            if abs(l_rng - g_rng) <= tol:
                rng, method = l_rng, "lidar+ground"
            else:
                rng, method = g_rng, "ground"        # LiDAR は低い物体の上を通る/別の物を見ている
        elif l_rng is not None:
            rng, method = l_rng, "lidar"
        elif g_rng is not None:
            rng, method = g_rng, "ground"
    if p.size_check and method == "ground" and det.label != "person" and det.kind != "sign":
        pri = {"box": 0.40, "chair": 0.5, "fire_extinguisher": 0.25, "trash_bin": 0.3, "plant": 0.4, "locker": 0.5, "table": 0.9}
        sz = (p.size_prior_m or pri).get(det.label)
        wpx = x2 - x1
        if sz and wpx > 4:
            r_size = cam.f * sz / wpx
            if rng > r_size * 1.45:
                rng, method = r_size, "ground+size"
    if rng is None or not (p.min_range <= rng <= p.max_range):
        return None
    r_c = rng + off
    ang = pose[2] + b_c
    px = pose[0] + r_c * math.cos(ang)
    py = pose[1] + r_c * math.sin(ang)
    sigma = 0.15 + 0.04 * rng + (0.2 if method == "ground" else 0.0)
    return GroundedObject(label=det.label, kind=det.kind, x=px, y=py, conf=det.conf, color=det.color, text=det.text, attrs=dict(det.attrs),
                          range_m=rng, bearing=wrap(ang), method=method, sigma=sigma, t=t, robot_pose=tuple(pose))


def _accepts_max_side(vlm) -> bool:
    import inspect
    try:
        return "max_side" in inspect.signature(vlm.chat).parameters
    except (TypeError, ValueError):
        return False


READ_PROMPT = ("This is a close-up crop of a cardboard box. Read the label text printed on the box exactly as written (for example LOT A-12). "
               "If no label text is clearly readable in the crop, answer null. Do not guess. Output JSON only: {\"text\": \"...\"} or {\"text\": null}")


def reread_box_text(vlm, image, bbox, cam_w, cam_h, margin: float = 0.25, min_side: int = 448):
    """[計画 3 追記: crop 再読] 箱の枠(カメラ画素)の周りを切り出して拡大し、ラベルの文字だけを読み直す。読めなければ None。"""
    from PIL import Image
    im = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image)[:, :, :3].astype("uint8"))
    W, H = im.size
    sx, sy = W / float(cam_w), H / float(cam_h)
    x1, y1, x2, y2 = bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy
    mw, mh = (x2 - x1) * margin, (y2 - y1) * margin
    box = (max(0, int(x1 - mw)), max(0, int(y1 - mh)), min(W, int(x2 + mw)), min(H, int(y2 + mh)))
    if box[2] - box[0] < 6 or box[3] - box[1] < 6:
        return None
    crop = im.crop(box)
    if os.environ.get("GOTO_REREAD_LETTERBOX") == "1":        # 第 4 ラウンド LoRA の学習と同じ形(長辺 448 の正方形、灰色の余白)
        k = 448.0 / float(max(crop.size))
        c2 = crop.resize((max(1, int(crop.size[0] * k)), max(1, int(crop.size[1] * k))), Image.BICUBIC)
        big = Image.new("RGB", (448, 448), (128, 128, 128))
        big.paste(c2, ((448 - c2.size[0]) // 2, (448 - c2.size[1]) // 2))
    else:
        k = max(1.0, min_side / float(max(crop.size)))
        big = crop.resize((int(crop.size[0] * k), int(crop.size[1] * k)), Image.BICUBIC)
    raw = vlm.chat([{"role": "user", "content": READ_PROMPT}], image=big, max_tokens=60, max_side=max(big.size)) if _accepts_max_side(vlm) else vlm.chat([{"role": "user", "content": READ_PROMPT}], image=big)
    m = re.search(r"\"text\"\s*:\s*(null|\"([^\"]*)\")", raw or "")
    if not m or m.group(1) == "null":
        return None
    t = m.group(2).strip()
    return t if t and t.lower() not in ("null", "none") else None


class Grounder:
    """VLM(.chat(messages, image=...))を使う検出 + 接地。"""

    def __init__(self, vlm, cam: CameraModel, params: GroundParams = GroundParams(), prompt: str = "P2"):
        self.vlm, self.cam, self.p, self.prompt = vlm, cam, params, prompt
        self.n_calls = 0
        self.parse_failures = 0
        self.reread = False              # True: 検出した箱を切り出して文字を読み直す(ラベル検査のときだけ)

    def detect(self, image, target_desc: Optional[str] = None) -> List[Detection]:
        """P2: 全部リスト。P1(target_desc を渡す): その対象だけを探す。"""
        text = prompt_target(target_desc) if (self.prompt == "P1" and target_desc) else (PROMPT_LIST3 if self.prompt == "P3" else PROMPT_LIST)
        raw = self.vlm.chat([{"role": "user", "content": text}], image=image)
        self.n_calls += 1
        self.last_raw = raw
        if hasattr(image, "mode") and hasattr(image, "size"):          # PIL
            sh, sw = image.size[1], image.size[0]
        else:
            sh, sw = np.asarray(image).shape[:2]
        dets = parse_detections(raw, self.cam.width, self.cam.height, sw, sh)
        if dets is None:
            self.parse_failures += 1
            dets = []
        if self.tiles and not (self.prompt == "P1" and target_desc):
            dets = self._merge(dets, self._detect_tiles(image, text))
        return dets

    tiles = False                    # True: 画像を左右の重なる 2 枚に切って拡大し、小さい物体を拾う(追加の問い合わせ 2 回)

    def _detect_tiles(self, image, text):
        from PIL import Image
        im = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image)[:, :, :3].astype("uint8"))
        W, H = im.size
        out = []
        for a, b in ((0.0, 0.6), (0.4, 1.0)):
            x0, x1 = int(a * W), int(b * W)
            crop = im.crop((x0, 0, x1, H))
            k = 720.0 / max(crop.size)
            big = crop.resize((int(crop.size[0] * k), int(crop.size[1] * k)))
            raw = self.vlm.chat([{"role": "user", "content": text}], image=big, max_side=720) if _accepts_max_side(self.vlm) else self.vlm.chat([{"role": "user", "content": text}], image=big)
            self.n_calls += 1
            d = parse_detections(raw, self.cam.width * (x1 - x0) / W, self.cam.height, big.size[0], big.size[1])
            if d is None:
                self.parse_failures += 1
                continue
            sx = self.cam.width / W
            for o in d:
                bx = o.bbox
                o.bbox = (bx[0] + x0 * sx, bx[1], bx[2] + x0 * sx, bx[3])
                out.append(o)
        return out

    @staticmethod
    def _merge(base, extra):
        res = list(base)
        for e in extra:
            ex, ey = (e.bbox[0] + e.bbox[2]) / 2, (e.bbox[1] + e.bbox[3]) / 2
            dup = False
            for o in res:
                ox, oy = (o.bbox[0] + o.bbox[2]) / 2, (o.bbox[1] + o.bbox[3]) / 2
                if o.label == e.label and abs(ox - ex) < 0.6 * max(o.bbox[2] - o.bbox[0], e.bbox[2] - e.bbox[0], 12) and abs(oy - ey) < 0.6 * max(o.bbox[3] - o.bbox[1], e.bbox[3] - e.bbox[1], 12):
                    dup = True
                    break
            if not dup:
                res.append(e)
        return res

    def observe(self, image, scan: dict, pose, t: float = 0.0, target_desc: Optional[str] = None) -> List[GroundedObject]:
        out = []
        dets = self.detect(image, target_desc)
        if self.reread:
            for d in dets:
                if d.label == "box":
                    try:
                        d.text = reread_box_text(self.vlm, image, d.bbox, self.cam.width, self.cam.height)
                    except Exception:
                        d.text = None
                    d.attrs["reread"] = "1"
                    self.n_calls += 1
        for d in dets:
            if d.label == "other":
                continue
            g = ground_detection(d, pose, scan, self.cam, self.p, t)
            if g is not None:
                out.append(g)
        return out


def describe(t) -> str:
    """TargetSpec → VLM に渡す英語の説明(P1 用)。"""
    col = (t.color + " ") if t.color else ""
    if t.kind == "sign":
        tx = ", ".join(t.texts[:4]) if t.texts else t.label
        return f"a sign with the text {tx}"
    return f"a {col}{t.label.replace('_', ' ')}"
