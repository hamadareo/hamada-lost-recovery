"""ROS 2 の薄いラッパ(ノード 1 つ)。/scan・カメラ画像・/amcl_pose を受け、迷っているときだけ hamada モデルに問い合わせて /initialpose を出す。

  購読: /scan (LaserScan)、image_topic (sensor_msgs/Image, rgb8/bgr8)、/amcl_pose (PoseWithCovarianceStamped)、/odom (任意)
  発行: /initialpose (PoseWithCovarianceStamped、共分散は凍結済みデモと同じ)、/hamada_lost_recovery/result (std_msgs/String、結果の JSON)
  動作: assess_period_s ごとに「迷っているか」をローカルで判定(GPU 不要)。迷っていれば別スレッドで localize(画像検索 + VLM)を呼び、
        答えが得られたら /initialpose を 1 回出す。AMCL がそれを粒子の種にして LiDAR で精密化する。
  server_url を指定すると、モデルをこのプロセスで動かさず REST サーバー(/v1/localize)に頼む(Jetson など軽い端末向き。通信断なら何もしない=LiDAR のみで続行)。
  駆動系(cmd_vel など)には何も出さない。正解位置(/gt/*)は購読しない。

パラメータ: model(hamada-lost-recovery-4b)、map_yaml、db、backend(openai|hf)、vlm_url、server_url、token、image_topic、assess_period_s(1.0)、
            min_call_interval_s(20.0。凍結した迷い判定と同じ最小間隔)、use_vlm(true。false なら判定とログだけ=LiDAR のみ)
このファイルは ROS 環境のある機械でだけ動く。vlm_gloc の explore/demo/vlm_recovery.py(凍結ハッシュ対象)は変更していない。
"""
import json
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String


def _yaw(q):
    return 2 * math.atan2(q.z, q.w)


class HamadaLostRecoveryNode(Node):
    def __init__(self):
        super().__init__("hamada_lost_recovery")
        P = self.declare_parameter
        self.model_name = P("model", "hamada-lost-recovery-4b").value
        self.map_yaml = P("map_yaml", "").value
        self.db = P("db", "").value
        self.backend = P("backend", "openai").value
        self.vlm_url = P("vlm_url", "").value
        self.server_url = P("server_url", "").value
        self.token = P("token", "").value
        self.image_topic = P("image_topic", "/camera/image_raw").value
        self.period = float(P("assess_period_s", 1.0).value)
        self.min_interval = float(P("min_call_interval_s", 20.0).value)
        self.use_vlm = bool(P("use_vlm", True).value)
        self.lock = threading.Lock()
        self.scan = self.img = self.pose = self.odom = None
        self.img_odom = None
        self.busy = False
        self.last_call = -1e9
        if self.server_url:
            from hamada_lost_recovery.client import HamadaLostRecoveryClient
            self.client = HamadaLostRecoveryClient(self.server_url, token=self.token or None, model=self.model_name, timeout=20.0)
            self.model = None
        else:
            from hamada_lost_recovery import HamadaLostRecovery
            kw = dict(map=self.map_yaml or None, db=self.db or None, mode="proposed", backend=self.backend, trigger="oneshot")
            if self.vlm_url:
                kw["vlm_url"] = self.vlm_url
            self.model = HamadaLostRecovery.from_pretrained(self.model_name, **kw)
            self.client = None
        self.p_init = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.p_res = self.create_publisher(String, "/hamada_lost_recovery/result", 10)
        self.create_subscription(LaserScan, "/scan", self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Image, self.image_topic, self._on_img, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_pose, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_timer(self.period, self._tick)
        self.get_logger().info(f"hamada_lost_recovery 起動: model={self.model_name} server={self.server_url or '(ローカル)'} use_vlm={self.use_vlm}")

    # ---- 購読
    def _on_scan(self, m):
        with self.lock:
            self.scan = {"ranges": [None if not math.isfinite(r) else float(r) for r in m.ranges], "angle_min": m.angle_min,
                         "angle_increment": m.angle_increment, "range_max": m.range_max or 30.0}

    def _on_img(self, m):
        if m.encoding not in ("rgb8", "bgr8"):
            return
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        with self.lock:
            self.img = (a[:, :, ::-1] if m.encoding == "bgr8" else a).copy()
            self.img_odom = self.odom

    def _on_pose(self, m):
        with self.lock:
            self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, _yaw(m.pose.pose.orientation))

    def _on_odom(self, m):
        with self.lock:
            self.odom = (m.pose.pose.position.x, m.pose.pose.position.y, _yaw(m.pose.pose.orientation))

    # ---- 判定と呼び出し
    def _tick(self):
        now = time.time()
        with self.lock:
            if self.busy or self.scan is None or now - self.last_call < self.min_interval:
                return
            scan, pose = self.scan, self.pose
        if self.model is not None:                     # ローカルモデル: 迷い判定は CPU で毎周期
            try:
                a = self.model.assess(scan, pose)
            except Exception as e:                      # noqa: BLE001
                self.get_logger().warn(f"assess 失敗: {e}")
                return
            if not a["call_vlm"]:
                return
        if not self.use_vlm:
            self.get_logger().info("迷っているが use_vlm=false のため呼ばない(LiDAR のみ)")
            return
        with self.lock:
            if self.img is None:
                return
            img, odom_then, odom_now = self.img.copy(), self.img_odom, self.odom
            self.busy = True
            self.last_call = now
        threading.Thread(target=self._call, args=(img, scan, pose, odom_then, odom_now), daemon=True).start()

    def _call(self, img, scan, pose, odom_then, odom_now):
        try:
            if self.client is not None:
                r = self.client.localize(image=img, scan=scan, prior_pose=pose, odom_then=odom_then, odom_now=odom_now)
                d, p = dict(r), r.pose
            else:
                res = self.model.localize(image=img, scan=scan, prior_pose=pose, odom_then=odom_then, odom_now=odom_now)
                d, p = res.to_dict(), res.pose
            self.p_res.publish(String(data=json.dumps(d, ensure_ascii=False, default=str)))
            if p is not None and d.get("route") == "vlm":   # VLM が答えたときだけ種にする(検索のみの代用は種にしない。凍結デモと同じ)
                c = (d.get("initialpose") or {}).get("pose", {}).get("covariance")
                m = PoseWithCovarianceStamped()
                m.header.frame_id = "map"
                m.header.stamp = self.get_clock().now().to_msg()
                m.pose.pose.position.x, m.pose.pose.position.y = float(p[0]), float(p[1])
                m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(p[2] / 2), math.cos(p[2] / 2)
                m.pose.covariance = c if c else [0.0] * 36
                self.p_init.publish(m)
                self.get_logger().info(f"/initialpose を出した: x={p[0]:.2f} y={p[1]:.2f} yaw={p[2]:.2f} ({d.get('reason', '')})")
            else:
                self.get_logger().info(f"/initialpose は出さない: route={d.get('route')} {d.get('error', '')}")
        except Exception as e:                          # noqa: BLE001
            self.get_logger().warn(f"hamada_lost_recovery の呼び出し失敗(LiDAR のみで続行): {e}")
        finally:
            with self.lock:
                self.busy = False


def main(args=None):
    rclpy.init(args=args)
    node = HamadaLostRecoveryNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
