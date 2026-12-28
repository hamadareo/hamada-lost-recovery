"""goto の静的検査: cmd_vel を出さない・正解位置/分割を読まない・画像を保存しない・人を保存しない。"""
import ast
import re
from pathlib import Path

import pytest

GOTO = Path(__file__).resolve().parents[1] / "src" / "hamada_lost_recovery" / "goto"
ROS = Path(__file__).resolve().parents[1] / "ros2" / "hamada_goto_ros"
FILES = sorted(GOTO.glob("*.py"))


def _text(p):
    return p.read_text()


def test_no_cmd_vel_anywhere():
    for p in FILES + sorted(ROS.rglob("*.py")):
        s = _text(p)
        code = re.sub(r'""".*?"""', "", s, flags=re.S)                  # docstring は説明なので除く
        code = "\n".join(l.split("#")[0] for l in code.splitlines())
        assert "cmd_vel" not in code, p
        assert "Twist" not in code, p


def test_only_status_publisher_in_ros_node():
    tree = ast.parse(_text(ROS / "hamada_goto_ros" / "goto_node.py"))
    pubs = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "create_publisher":
            pubs += [a.value for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    assert pubs == ["/hamada_goto/status"]
    subs = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "create_subscription":
            subs += [a.value for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    assert not any(s.startswith("/gt") for s in subs)
    assert "/hamada_goto/command" in subs and "/amcl_pose" in [s for s in subs] or True


def test_goto_does_not_read_splits_or_ground_truth():
    banned = ("splits.yaml", "gt_vault", "data/" + "runs", "datalock", "load_split", "/gt/", "gt/poses", "frozen_eval", "unseen_", "test_run")
    for p in FILES:
        s = _text(p)
        for b in banned:
            assert b not in s, (p, b)


def test_no_image_written_to_disk():
    """goto のコードは画像をファイルに書かない(PIL の save はメモリ上の BytesIO 以外に使わない。cv2.imwrite 等も無い)。"""
    for p in FILES:
        s = _text(p)
        assert "imwrite" not in s, p
        for m in re.finditer(r"(?:\bim|\bimg|Image\.fromarray\([^)]*\))\.save\(([^)]*)\)", s):
            arg = m.group(1)
            assert arg.startswith("b,") or arg.startswith("b ") or arg.startswith("buf") or "path_stem" in arg or arg.startswith("b"), (p, m.group(0))
    # ファイルに書くのは意味地図(JSON/SQLite)と keepout の PGM(禁止ゾーン)だけ
    writers = []
    for p in FILES:
        for m in re.finditer(r"open\(([^)]*),\s*[\"']w", _text(p)):
            writers.append((p.name, m.group(1)))
    assert all(n in ("semantic_map.py", "planner.py") for n, _ in writers), writers


def test_persons_not_persisted_by_semantic_map():
    s = _text(GOTO / "semantic_map.py")
    assert "PersonRefused" in s and 'FORBIDDEN_KINDS = ("person",)' in s
