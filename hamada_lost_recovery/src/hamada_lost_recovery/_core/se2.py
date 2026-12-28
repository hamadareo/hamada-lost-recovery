# 由来: vlm_gloc/localization/se2.py (sha256 0340152207728552c7d11b7903554cbd5dd93cd4e6b4e561f58675b10d9c24ca) のコピー。本文は無改変。
# 凍結ハッシュ対象の原本は改変していない。この複製は tests/test_parity.py で原本と同じ出力になることを確かめる。
"""平面姿勢 (x, y, yaw) の合成。候補が作られた時刻から今までのオドメトリ変化で、候補を今の位置に進めるために使う。"""
import math


def compose(a, b):
    """a の座標系で表した b を、a の親座標系の姿勢にする。"""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], math.atan2(math.sin(a[2] + b[2]), math.cos(a[2] + b[2])))


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-(c * a[0] + s * a[1]), s * a[0] - c * a[1], -a[2])


def relative(a, b):
    """a から見た b。"""
    return compose(inverse(a), b)


def advance(candidate, odom_then, odom_now):
    """時刻 then の地図系姿勢 candidate を、オドメトリの変化 (then → now) で now の地図系姿勢にする。"""
    return compose(candidate, relative(odom_then, odom_now))
