"""hamada-goto: parse | serve | demo | query | keepout | send(ロボット側の HTTP 入口へ指示)。"""
from __future__ import annotations

import argparse
import json
import sys


def _read_token(p):
    return open(p).read().strip() if p else None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hamada-goto", description="VLM で物体・標識・人を見つけて Nav2 のゴールにする(駆動は Nav2 側)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("parse", help="指示文 → 構造化(規則。--llm-url があれば LLM も)")
    p.add_argument("text"); p.add_argument("--llm-url"); p.add_argument("--model", default="qwen35-9b"); p.add_argument("--mode", default="rule_then_llm")
    s = sp.add_parser("serve", help="サーバー側 REST(/v1/goto/<op>)")
    s.add_argument("--map", required=True, help="Nav2 の map.yaml"); s.add_argument("--vlm-url", required=True); s.add_argument("--model", default="qwen35-9b")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8840); s.add_argument("--token-file")
    s.add_argument("--certfile"); s.add_argument("--keyfile"); s.add_argument("--semantic-map", default=":memory:", help="SQLite/JSON の置き場(既定はメモリ)")
    s.add_argument("--hfov", type=float, default=90.0); s.add_argument("--cam-pos", default="0.15,0.0,0.9"); s.add_argument("--cam-pitch", type=float, default=10.0)
    s.add_argument("--prompt", default="P2")
    d = sp.add_parser("demo", help="GPU・ROS なしの通し確認(toy 世界 + 正解を知る VLM)")
    d.add_argument("--text", action="append")
    q = sp.add_parser("query", help="意味地図(JSON/SQLite)から探す")
    q.add_argument("path"); q.add_argument("text")
    k = sp.add_parser("keepout", help="意味地図の禁止ゾーン → Nav2 の keepout filter 用 mask(PGM + YAML)")
    k.add_argument("path"); k.add_argument("--map", required=True); k.add_argument("--out", required=True)
    t = sp.add_parser("send", help="ロボット側の HTTP 入口(goto_node の command_http_port)へ指示を送る")
    t.add_argument("--robot-url", required=True); t.add_argument("--token-file"); t.add_argument("text", nargs="?"); t.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "parse":
        from .instruction import parse_instruction
        llm = None
        if a.llm_url:
            from .llm import OpenAIChat
            llm = OpenAIChat(a.llm_url, a.model)
        print(json.dumps(parse_instruction(a.text, llm, a.mode).to_dict(), ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "serve":
        from .geometry import CameraModel, Grid
        from .llm import OpenAIChat
        from .semantic_map import SemanticMap
        from .server import make_server
        from .service import GotoService, ServiceConfig
        pos = tuple(float(v) for v in a.cam_pos.split(","))
        cam = CameraModel(hfov_deg=a.hfov, pos=pos, pitch_deg=a.cam_pitch)
        vlm = OpenAIChat(a.vlm_url, a.model)
        svc = GotoService(vlm, Grid.from_yaml(a.map), cam, cfg=ServiceConfig(prompt=a.prompt), smap=SemanticMap(a.semantic_map))
        srv = make_server(svc, a.host, a.port, _read_token(a.token_file), a.certfile, a.keyfile)
        print(f"hamada-goto サーバー: {a.host}:{a.port}(認証{'あり' if a.token_file else 'なし'}、TLS {'あり' if a.certfile else 'なし'})", file=sys.stderr)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            svc.smap.save()
        return 0
    if a.cmd == "demo":
        return _demo(a.text)
    if a.cmd == "query":
        from .instruction import parse_rules
        from .semantic_map import SemanticMap
        m = SemanticMap(a.path)
        g = parse_rules(a.text)
        out = [m.query(t) for t in g.targets]
        print(json.dumps({"spec": g.to_dict(), "candidates": out}, ensure_ascii=False, indent=1, default=str))
        return 0
    if a.cmd == "keepout":
        from .geometry import Grid
        from .planner import write_keepout_pgm
        from .semantic_map import SemanticMap
        m = SemanticMap(a.path)
        pgm, yml = write_keepout_pgm(Grid.from_yaml(a.map), m.zones(), a.out)
        print(pgm, yml)
        return 0
    if a.cmd == "send":
        import urllib.request
        tok = _read_token(a.token_file)
        h = {"Content-Type": "application/json"}
        if tok:
            h["X-Token"] = tok
        if a.status:
            r = urllib.request.urlopen(urllib.request.Request(a.robot_url.rstrip("/") + "/status", headers=h), timeout=10)
        else:
            r = urllib.request.urlopen(urllib.request.Request(a.robot_url.rstrip("/") + "/command", json.dumps({"text": a.text}).encode(), h), timeout=10)
        print(r.read().decode())
        return 0
    return 2


def _demo(texts):
    from .geometry import CameraModel
    from .robot_agent import AgentConfig, RobotAgent
    from .service import GotoService, ServiceConfig
    from .toy import OracleVLM, ToyEnv, ToyObject, ToyPerson, make_room_grid
    from .transport import InProcessTransport
    grid = make_room_grid()
    objs = [ToyObject("box", "object", 5.0, 2.0, "blue"), ToyObject("box", "object", 9.5, 6.0, "red"),
            ToyObject("fire_extinguisher", "object", 11.0, 2.0, "red", height=0.8, size=0.3), ToyObject("toilet", "sign", 12.8, 4.0, None, "TOILET", z=1.8)]
    env = ToyEnv(grid, objs, [ToyPerson(1, "blue", [(0, 4.5, 3.0), (80, 12.0, 3.0)])], pose=(2.0, 4.0, 0.0))
    svc = GotoService(OracleVLM(env), grid, env.cam, cfg=ServiceConfig(instruction_mode="rule"), anchor_xy=(1.5, 4.0))
    ag = RobotAgent(env, InProcessTransport(svc), grid, env.cam, AgentConfig(follow_max_s=30.0))
    for t in (texts or ["青い箱はどこ?", "赤い消火器のそばへ", "トイレの標識まで行って", "あの青い服の人についてきて"]):
        r = ag.execute(t)
        print(f"> {t}\n  status={r.status} {r.message}  t={r.sim_time_s:.1f}s pose=({env.pose()[0]:.1f},{env.pose()[1]:.1f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
