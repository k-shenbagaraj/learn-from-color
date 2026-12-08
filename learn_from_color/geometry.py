import numpy as np


def nearest_returns(cells, ranges, ids, size):
    winners = np.full(size, -1, dtype=np.int64)
    if len(ids):
        order = np.lexsort((ids, ranges, cells))
        ordered_cells = cells[order]
        first = np.r_[True, ordered_cells[1:] != ordered_cells[:-1]]
        winners[ordered_cells[first]] = ids[order[first]]
    return winners


def fixed_azimuths():
    return (-np.pi + (np.arange(1024) + 0.5) * (2 * np.pi / 1024)).astype(np.float32)


def align_native_columns(ranges, intensity, validity, elevations, azimuths):
    """Bin only azimuth onto 1024 columns; keep every physical beam row.

    Angles may be [W] or [H,W] to accommodate staggered vendor beams. Within
    a row/bin the nearest valid return wins, as in the existing projector.
    Returns HWC measurements and original flattened measurement indices.
    """
    ranges, intensity = np.asarray(ranges), np.asarray(intensity)
    validity, elevations = np.asarray(validity), np.asarray(elevations)
    if (
        ranges.ndim != 2
        or min(ranges.shape) == 0
        or intensity.shape != ranges.shape
        or validity.shape != ranges.shape
        or elevations.shape != (ranges.shape[0],)
    ):
        raise ValueError("Expected matching native [H,W] fields and [H] elevations")
    if not np.isfinite(elevations).all() or len(np.unique(elevations)) != len(
        elevations
    ):
        raise ValueError("Native elevations must be finite, distinct physical radians")
    phi = np.broadcast_to(azimuths, ranges.shape)
    if not np.isfinite(phi).all():
        raise ValueError("Native azimuths must be finite radians")
    valid = (
        (validity > 0)
        & np.isfinite(validity)
        & np.isfinite(ranges)
        & np.isfinite(intensity)
        & (ranges > 0)
        & (intensity >= 0)
    )
    rows = np.broadcast_to(np.arange(len(elevations))[:, None], ranges.shape)
    cols = (
        np.floor(((phi + np.pi) % (2 * np.pi)) * (1024 / (2 * np.pi))).astype(np.int64)
        % 1024
    )
    ids = np.flatnonzero(valid)
    winners = nearest_returns(
        (rows * 1024 + cols).ravel()[ids],
        ranges.ravel()[ids],
        ids,
        size=len(elevations) * 1024,
    )
    winners = winners.reshape(len(elevations), 1024)
    occupied = winners >= 0
    x = np.zeros((*winners.shape, 3), dtype=np.float32)
    x[..., 0][occupied] = ranges.ravel()[winners[occupied]]
    x[..., 1][occupied] = intensity.ravel()[winners[occupied]]
    x[..., 2] = occupied
    return x, winners


def ouster_native_frame(frame, info, *, return_index=1):
    """Use calibrated beam directions and raw fields, never XYZLut.

    Ouster's encoder angle is 2*pi*(1-column/W), and its per-beam azimuth
    correction has a negative sign (SDK examples/reference.py). Apply the
    lidar-to-sensor yaw so columns share the current target frame. Beam-origin
    translations are deliberately not converted into point-position angles.
    """
    if return_index not in (1, 2):
        raise ValueError("return_index must be 1 or 2")
    rotation = np.asarray(info.lidar_to_sensor_transform)[:3, :3]
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    expected = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    )
    if not np.allclose(rotation, expected, atol=1e-6):
        raise ValueError(
            "Tilted sensor transforms cannot be represented by one elevation per row"
        )
    suffix = "" if return_index == 1 else "2"
    ranges = frame.field("RANGE" + suffix).astype(np.float32) * 0.001
    intensity = frame.field("REFLECTIVITY" + suffix)
    valid = (ranges > 0) & ((frame.status & 1) != 0)[None, :]
    theta = np.deg2rad(np.asarray(info.beam_altitude_angles, dtype=np.float64))
    phi = (
        2
        * np.pi
        * (1 - np.asarray(frame.measurement_id, dtype=np.float64) / frame.w)[None, :]
        - np.deg2rad(np.asarray(info.beam_azimuth_angles))[:, None]
        + yaw
    )
    x, ids = align_native_columns(ranges, intensity, valid, theta, phi)
    return {
        "measurements": x,
        "elevations": theta.astype(np.float32),
        "azimuths": fixed_azimuths(),
        "native_point_indices": ids,
    }
