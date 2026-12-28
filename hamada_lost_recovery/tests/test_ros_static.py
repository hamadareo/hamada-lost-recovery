"""ROS 2 ラッパは実機・ROS 環境が無いので、静的な確認だけ(構文・購読/発行するトピック名・正解位置や駆動系を触らないこと)。"""
import ast
from pathlib import Path

NODE = Path(__file__).resolve().parents[1] / "ros2" / "hamada_lost_recovery_ros" / "hamada_lost_recovery_ros" / "node.py"


def _topics(tree):
    out = {"sub": [], "pub": []}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("create_subscription", "create_publisher"):
            strs = [a.value for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            out["sub" if n.func.attr == "create_subscription" else "pub"] += strs
    return out


def test_node_parses_and_topics():
    tree = ast.parse(NODE.read_text())
    t = _topics(tree)
    assert "/scan" in t["sub"] and "/amcl_pose" in t["sub"]
    assert set(t["pub"]) == {"/initialpose", "/hamada_lost_recovery/result"}      # 出すのは /initialpose と結果の JSON だけ(cmd_vel などは出さない)
    assert not any(s.startswith("/gt") for s in t["sub"])                # 正解位置は購読しない


def test_node_other_packages_exist():
    root = NODE.parents[1]
    assert (root / "package.xml").exists() and (root / "setup.py").exists()
    ast.parse((root / "setup.py").read_text())
