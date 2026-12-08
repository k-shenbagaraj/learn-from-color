"""Stream calibrated Ouster frames from native recordings and ROS 2 packet bags."""

import numpy as np
import yaml
from mcap.reader import make_reader
from ouster.sdk import core, open_source

from .geometry import ouster_native_frame


class PacketFrames:
    def __init__(self, info):
        self.info = info
        self.format = core.PacketFormat(info)
        self.batcher = core.FrameBatcher(info)
        self.frame = core.LidarFrame(info)

    def add(self, data, timestamp):
        size = self.format.lidar_packet_size
        if len(data) not in (size, size + 1):
            raise ValueError("Packet length differs from the sensor metadata")
        packet = core.LidarPacket(self.format)
        packet.buf[:] = np.frombuffer(data, dtype=np.uint8, count=size)
        packet.host_timestamp = timestamp
        failure = packet.validate(self.info)
        # A power cycle changes the initialization ID while preserving per-unit calibration.
        if failure == core.PacketValidationFailure.ID:
            serial = self.format.prod_sn(packet.buf)
            if serial and str(serial) == str(self.info.sn):
                failure = core.PacketValidationFailure.NONE
        if failure != core.PacketValidationFailure.NONE:
            raise ValueError("Packet identity differs from the sensor metadata")
        if self.batcher.batch(packet, self.frame):
            ready = self.frame
            self.frame = core.LidarFrame(self.info)
            return ready
        return None


def bag_segments(path):
    if path.is_file():
        return [path]
    manifest = path / "metadata.yaml"
    if manifest.exists():
        info = yaml.safe_load(manifest.read_text())["rosbag2_bagfile_information"]
        segments = [path / name for name in info["relative_file_paths"]]
    else:

        def order(p):
            stem, _, number = p.stem.rpartition("_")
            return stem, int(number) if number.isdigit() else 0, p.name

        segments = sorted(path.glob("*.mcap"), key=order)
    if not segments or any(not p.is_file() or p.suffix != ".mcap" for p in segments):
        raise ValueError(
            "Expected a complete ROS 2 MCAP recording directory or a single .mcap"
        )
    return segments


def cdr_sequence(message):
    if len(message) < 8 or message[:2] not in (b"\x00\x01", b"\x00\x00"):
        raise ValueError("Expected a ROS 2 CDR packet or string")
    endian = "little" if message[1] else "big"
    size = int.from_bytes(message[4:8], endian)
    if len(message) < 8 + size:
        raise ValueError("Truncated ROS 2 message")
    return memoryview(message)[8 : 8 + size]


def bag_info(segments, topic, metadata):
    if metadata is None:
        with segments[0].open("rb") as f:
            for schema, channel, msg in make_reader(f).iter_messages(topics=[topic]):
                if schema.name == "std_msgs/msg/String":
                    return core.SensorInfo(
                        bytes(cdr_sequence(msg.data)).rstrip(b"\0").decode()
                    )
        metadata = segments[0].parent / "ouster_metadata.json"
    if not metadata.is_file():
        raise ValueError("Supply the Ouster sensor JSON with --metadata")
    return core.SensorInfo(metadata.read_text())


def recording(path, metadata, topic, return_index, *, points=False, sensor_frame="os_sensor", lidar_frame="os_lidar"):
    if path.is_dir() or path.suffix.lower() == ".mcap":
        segments = bag_segments(path)
        info = bag_info(segments, topic.rsplit("/", 1)[0] + "/metadata", metadata)
        if points:
            from rclpy.serialization import deserialize_message
            from sensor_msgs.msg import PointCloud2
            from .cloud import OusterGeometry

            geometry = OusterGeometry(info.to_json_string())
            for segment in segments:
                with segment.open("rb") as f:
                    for schema, channel, msg in make_reader(f).iter_messages(topics=[topic]):
                        if schema.name != "sensor_msgs/msg/PointCloud2" or channel.message_encoding != "cdr":
                            raise ValueError(f"Expected serialized PointCloud2 on {topic}")
                        cloud = deserialize_message(msg.data, PointCloud2)
                        yield geometry.cloud_frame(cloud, sensor_frame, lidar_frame)
            return
        packets = PacketFrames(info)
        for segment in segments:
            with segment.open("rb") as f:
                for schema, channel, msg in make_reader(f).iter_messages(
                    topics=[topic]
                ):
                    if (
                        not schema.name.endswith("/PacketMsg")
                        or channel.message_encoding != "cdr"
                    ):
                        raise ValueError(
                            f"Expected serialized Ouster PacketMsg on {topic}"
                        )
                    frame = packets.add(cdr_sequence(msg.data), msg.log_time)
                    if frame is not None:
                        yield ouster_native_frame(
                            frame, info, return_index=return_index
                        )
        if packets.batcher.batched_packets() and packets.frame.status.any():
            yield ouster_native_frame(packets.frame, info, return_index=return_index)
    elif path.suffix.lower() in (".osf", ".pcap"):
        if points:
            raise ValueError("--points requires a ROS 2 MCAP input")
        options = {"meta": [str(metadata)]} if metadata else {}
        with open_source(str(path), **options) as source:
            if len(source.sensor_info) != 1:
                raise ValueError("Select a single-sensor recording")
            for frames in source:
                if frames[0] is not None:
                    yield ouster_native_frame(
                        frames[0], source.sensor_info[0], return_index=return_index
                    )
    else:
        raise ValueError("Expected .osf, .pcap, .mcap, or a ROS 2 MCAP directory")
