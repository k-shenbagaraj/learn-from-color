import json

import numpy as np


from .geometry import fixed_azimuths, nearest_returns


class OusterGeometry:
    def __init__(self, metadata):
        data = json.loads(metadata) if isinstance(metadata, str) else metadata
        beam = data.get("beam_intrinsics", data)
        lidar = data.get("lidar_intrinsics", data)
        self.theta = np.deg2rad(
            np.asarray(beam["beam_altitude_angles"], dtype=np.float64)
        )
        self.azimuth = -np.deg2rad(
            np.asarray(beam["beam_azimuth_angles"], dtype=np.float64)
        )
        self.transform = np.asarray(
            lidar["lidar_to_sensor_transform"], dtype=np.float64
        ).reshape(4, 4)
        if "beam_to_lidar_transform" in beam:
            origin = np.asarray(
                beam["beam_to_lidar_transform"], dtype=np.float64
            ).reshape(4, 4)
            self.beam_x, self.beam_z = origin[0, 3] * 0.001, origin[2, 3] * 0.001
        else:
            self.beam_x = float(beam["lidar_origin_to_beam_origin_mm"]) * 0.001
            self.beam_z = 0.0
        self.distance = np.hypot(self.beam_x, self.beam_z)
        rotation = self.transform[:3, :3]
        self.yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        expected = np.array(
            [
                [np.cos(self.yaw), -np.sin(self.yaw), 0],
                [np.sin(self.yaw), np.cos(self.yaw), 0],
                [0, 0, 1],
            ]
        )
        if not np.allclose(rotation, expected, atol=1e-6):
            raise ValueError(
                "Only spinning Ouster sensors with yaw-only lidar-to-sensor rotation are supported"
            )
        if (
            self.theta.ndim != 1
            or not 1 <= len(self.theta) <= 128
            or self.azimuth.shape != self.theta.shape
            or len(np.unique(self.theta)) != len(self.theta)
            or not np.isfinite(self.theta).all()
            or not np.isfinite(self.azimuth).all()
            or not np.isfinite(self.transform).all()
            or not np.isfinite([self.beam_x, self.beam_z]).all()
        ):
            raise ValueError("Invalid physical beam calibration")

    def cloud_frame(self, msg, sensor_frame, lidar_frame):
        frame = msg.header.frame_id.lstrip("/")
        if frame not in (sensor_frame, lidar_frame):
            raise ValueError(
                f"Expected a cloud in sensor or lidar coordinates, got {frame}"
            )
        x, theta, phi = self.project(
            pointcloud_array(msg), sensor_frame=frame == sensor_frame
        )
        return dict(measurements=x, elevations=theta, azimuths=phi)

    def project(self, points, *, sensor_frame=True, range_scale=0.001):
        required = {"x", "y", "z", "range", "reflectivity", "ring"}
        if not required <= set(points.dtype.names or ()):
            raise ValueError(
                f"Ouster cloud needs fields {sorted(required)}; use native or original point_type"
            )
        if not np.isfinite(range_scale) or range_scale <= 0:
            raise ValueError("range_scale must be positive")
        points = points.reshape(-1)
        xyz = np.column_stack([points[k] for k in ("x", "y", "z")]).astype(np.float64)
        ranges = points["range"].astype(np.float64) * range_scale
        refl = points["reflectivity"].astype(np.float32)
        rings = points["ring"]
        if (
            not np.isfinite(rings).all()
            or np.any(rings != np.floor(rings))
            or np.any(rings < 0)
            or np.any(rings >= len(self.theta))
        ):
            raise ValueError("Cloud ring IDs do not match metadata")
        rings = rings.astype(np.int64)
        valid = np.isfinite(xyz).all(1) & np.isfinite(ranges) & (ranges > self.distance)
        valid &= np.isfinite(refl) & (refl >= 0)
        xyz_lidar = xyz
        if sensor_frame:
            xyz_lidar = (xyz - self.transform[:3, 3] * 0.001) @ self.transform[:3, :3]
        theta, azimuth = self.theta[rings], self.azimuth[rings]
        radial = (ranges - self.distance) * np.cos(theta)
        real = self.beam_x + radial * np.cos(azimuth)
        imag = radial * np.sin(azimuth)
        encoder = np.arctan2(xyz_lidar[:, 1], xyz_lidar[:, 0]) - np.arctan2(imag, real)
        phi = encoder + azimuth + self.yaw
        if valid.any():
            expected_z = (ranges - self.distance) * np.sin(theta) + self.beam_z
            error = np.hypot(
                np.linalg.norm(xyz_lidar[:, :2], axis=1) - np.hypot(real, imag),
                xyz_lidar[:, 2] - expected_z,
            )
            if np.quantile(error[valid], 0.95) > 0.03:
                raise ValueError(
                    "XYZ/range/calibration disagree; require raw Ouster cloud in os_sensor or os_lidar"
                )
        phi = np.where(valid, phi, 0)
        cols = (
            np.floor((phi + np.pi) % (2 * np.pi) * (1024 / (2 * np.pi))).astype(
                np.int64
            )
            % 1024
        )
        ids = np.flatnonzero(valid)
        winners = nearest_returns(
            rings[ids] * 1024 + cols[ids],
            ranges[ids],
            ids,
            size=len(self.theta) * 1024,
        )
        occupied = winners >= 0
        x = np.zeros((len(winners), 3), np.float32)
        x[occupied, 0] = ranges[winners[occupied]]
        x[occupied, 1] = refl[winners[occupied]]
        x[occupied, 2] = 1
        return (
            x.reshape(len(self.theta), 1024, 3),
            self.theta.astype(np.float32),
            fixed_azimuths(),
        )


def pointcloud_array(msg):
    types = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    fields = [
        f
        for f in msg.fields
        if f.name in {"x", "y", "z", "range", "reflectivity", "ring", "t"}
    ]
    if any(f.count != 1 or f.datatype not in types for f in fields):
        raise ValueError("Expected scalar standard PointCloud2 fields")
    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": [f.name for f in fields],
            "formats": [endian + types[f.datatype] for f in fields],
            "offsets": [f.offset for f in fields],
            "itemsize": msg.point_step,
        }
    )
    return np.ndarray(
        (msg.height, msg.width),
        dtype=dtype,
        buffer=msg.data,
        strides=(msg.row_step, msg.point_step),
    ).reshape(-1)
