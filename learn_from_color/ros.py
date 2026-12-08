"""Publish one independent mask image per prompt from a live Ouster stream."""

import threading

import numpy as np
import rclpy
from ouster.sdk import core
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Header, String

from .cloud import OusterGeometry
from .geometry import ouster_native_frame
from .recordings import PacketFrames


class SegmentationNode(Node):
    def __init__(self, predictor, args):
        super().__init__("color_lidar")
        self.predictor = predictor
        self.args = args
        self.info = None
        self.metadata = None
        self.pending = None
        self.condition = threading.Condition()
        self.stopping = False
        self.publishers_by_prompt = []
        for index, prompt in enumerate(predictor.prompts):
            topic = f"~/masks/query_{index}"
            self.publishers_by_prompt.append(self.create_publisher(Image, topic, 1))
            self.get_logger().info(f"{topic}: {prompt}")
        if args.metadata:
            self.configure(args.metadata.read_text())
        else:
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(
                String, args.metadata_topic, lambda msg: self.configure(msg.data), qos
            )
        if args.points:
            self.create_subscription(
                PointCloud2, args.points, self.cloud, qos_profile_sensor_data
            )
        else:
            from ouster_sensor_msgs.msg import PacketMsg

            packet_qos = QoSProfile(
                depth=256, reliability=ReliabilityPolicy.BEST_EFFORT
            )
            self.create_subscription(PacketMsg, args.topic, self.packet, packet_qos)
        self.worker = threading.Thread(target=self.process)
        self.worker.start()

    def configure(self, metadata):
        if metadata != self.metadata:
            self.info = core.SensorInfo(metadata)
            self.geometry = OusterGeometry(metadata)
            self.batcher = PacketFrames(self.info)
            self.metadata = metadata

    def queue(self, header, scan):
        with self.condition:
            self.pending = header, scan
            self.condition.notify()

    def packet(self, msg):
        if self.info is None:
            return
        now = self.get_clock().now()
        frame = self.batcher.add(msg.buf, now.nanoseconds)
        if frame is not None:
            header = Header(frame_id=self.args.sensor_frame, stamp=now.to_msg())
            self.queue(
                header,
                ouster_native_frame(
                    frame, self.info, return_index=self.args.return_index
                ),
            )

    def cloud(self, msg):
        if self.info is None:
            return
        scan = self.geometry.cloud_frame(msg, self.args.sensor_frame, self.args.lidar_frame)
        self.queue(msg.header, scan)

    def process(self):
        while True:
            with self.condition:
                self.condition.wait_for(
                    lambda: self.pending is not None or self.stopping
                )
                if self.stopping:
                    return
                header, scan = self.pending
                self.pending = None
            try:
                _, masks = self.predictor.predict(scan)
                if not rclpy.ok():
                    return
                for publisher, mask in zip(self.publishers_by_prompt, masks):
                    h, w = mask.shape
                    publisher.publish(
                        Image(
                            header=header,
                            height=h,
                            width=w,
                            encoding="mono8",
                            step=w,
                            data=(mask.astype(np.uint8) * 255).tobytes(),
                        )
                    )
            except Exception as exc:
                if rclpy.ok():
                    self.get_logger().error(f"Inference failed: {exc}")
                    rclpy.try_shutdown()
                return

    def close(self):
        with self.condition:
            self.stopping = True
            self.condition.notify()
        self.worker.join()
        self.destroy_node()


def run(predictor, args):
    rclpy.init(args=[])
    node = SegmentationNode(predictor, args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        rclpy.try_shutdown()
