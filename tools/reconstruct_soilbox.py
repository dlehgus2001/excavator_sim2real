"""Reconstruct calibrated soil-box LiDAR into a portable, simulator-ready height map.

Requires numpy, scipy, pyyaml and matplotlib. Only load trusted capture.npz files:
the calibration recorder stores its cloud list as a NumPy object array.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.interpolate import NearestNDInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from scipy.stats import binned_statistic_2d
import yaml


def reconstruct(source: Path, output: Path, res: float = 0.01):
    calib = yaml.safe_load((source / "calib.yaml").read_text(encoding="utf-8"))
    with np.load(source / "capture.npz", allow_pickle=True) as data:
        clouds = np.concatenate(list(data["clouds"])).astype(float)
        extrinsic = data["T_sensor_lidar"].copy()
    clouds = clouds[np.isfinite(clouds).all(axis=1)]
    sensor = clouds @ Rotation.from_quat(extrinsic[3:]).as_matrix().T + extrinsic[:3]
    pose = calib["T_box_sensor"]
    box = sensor @ Rotation.from_quat(pose["quat_xyzw"]).as_matrix().T + pose["xyz"]
    base = calib["T_box_base"]
    # Transform the terrain, leaving the simulated machine's pose and geometry alone.
    # The measured box floor stays at world z=0, matching the existing track ground.
    yaw = Rotation.from_quat(base["quat_xyzw"]).as_euler("xyz")[2]
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = (box[:, :2] - np.array(base["xyz"][:2])) @ rotation
    size = np.asarray(calib["box_size"], float)
    half = size / 2 - 0.04  # exclude the box walls and their mixed returns
    inside = (np.abs(box[:, :2]) < half).all(axis=1)
    # Mask the stationary machine and the arm's narrow occlusion strip, rather than
    # interpreting its tracks/bucket as soil. Missing soil is explicitly recorded.
    body = (xy[:, 0] > -0.28) & (xy[:, 0] < 0.24) & (np.abs(xy[:, 1]) < 0.18)
    arm = (xy[:, 0] > 0.15) & (xy[:, 0] < 0.78) & (np.abs(xy[:, 1]) < 0.085)
    wall_returns = (np.abs(box[:, :2]) > size / 2 - 0.12).any(axis=1) & (box[:, 2] > 0.08)
    valid = inside & ~body & ~arm & ~wall_returns & (box[:, 2] >= -0.04) & (box[:, 2] <= 0.23)
    corners = np.array([[-half[0], -half[1]], [half[0], -half[1]],
                        [half[0], half[1]], [-half[0], half[1]]])
    corners = (corners - np.array(base["xyz"][:2])) @ rotation
    lo = np.floor(corners.min(axis=0) / res) * res
    hi = np.ceil(corners.max(axis=0) / res) * res
    shape = np.rint((hi - lo) / res).astype(int)
    edges = [lo[k] + np.arange(shape[k] + 1) * res for k in range(2)]
    measured = binned_statistic_2d(xy[valid, 0], xy[valid, 1], box[valid, 2],
                                  statistic="median", bins=edges).statistic
    counts = binned_statistic_2d(xy[valid, 0], xy[valid, 1], box[valid, 2],
                                statistic="count", bins=edges).statistic.astype(np.int32)
    X, Y = np.meshgrid(*(lo[k] + (np.arange(shape[k]) + 0.5) * res for k in range(2)), indexing="ij")
    coords = np.stack([X, Y], axis=-1)
    box_xy = coords @ rotation.T + base["xyz"][:2]
    box_mask = (np.abs(box_xy) <= half).all(axis=-1)
    observed = np.isfinite(measured) & (counts >= 3) & box_mask
    if observed.sum() < 20:
        raise ValueError("Not enough terrain returns after calibration and masking")
    # Reject isolated elevated returns; retain actual ridges and their measured heights.
    nearest = NearestNDInterpolator(coords[observed], measured[observed])(coords)
    local = ndimage.median_filter(nearest, size=5)
    observed &= np.abs(measured - local) < 0.035
    support = (X > -0.28) & (X < 0.24) & (np.abs(Y) < 0.18)
    # Harmonic inpainting avoids long triangular ridges across large scan shadows.
    # Observed medians, the floor outside the box and machine support are fixed.
    unknown = box_mask & ~observed & ~support
    h = np.where(observed, np.maximum(measured, 0), 0.0)
    ids = np.full(h.shape, -1, dtype=int)
    ids[unknown] = np.arange(unknown.sum())
    ij = np.argwhere(unknown)
    rows, cols, values = [np.arange(len(ij))], [np.arange(len(ij))], [np.full(len(ij), 4.0)]
    rhs = np.zeros(len(ij))
    for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        ni = np.clip(ij[:, 0] + di, 0, h.shape[0] - 1)
        nj = np.clip(ij[:, 1] + dj, 0, h.shape[1] - 1)
        nid = ids[ni, nj]
        m = nid >= 0
        rows.append(np.flatnonzero(m)); cols.append(nid[m]); values.append(-np.ones(m.sum()))
        rhs[~m] += h[ni[~m], nj[~m]]
    matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(len(ij), len(ij))).tocsr()
    h[unknown] = spsolve(matrix, rhs)
    # Remove centimetre-scale scan spikes before meshing; keep the raw measured
    # medians in measured_m so reconstruction error remains inspectable.
    h = ndimage.gaussian_filter(ndimage.median_filter(h, size=3), sigma=0.65)
    h[~box_mask] = 0.0
    h[support] = 0.0  # unobserved support under the unchanged machine, not a measured hill
    state = np.where(observed, 0, 1).astype(np.uint8)
    state[~box_mask] = 2
    state[support] = 3
    metadata = dict(source=str(source.resolve()), resolution_m=res, shape=shape.tolist(),
                    material="default", frame="machine heading/xy; calibrated box floor z=0",
                    base_calibration=base, box_size_m=size.tolist(), wall_margin_m=0.04,
                    cloud_points=len(clouds), accepted_points=int(valid.sum()),
                    measured_cells=int(observed.sum()), soil_cells=int(box_mask.sum()),
                    observed_fraction=float(observed.sum() / box_mask.sum()),
                    height_range_m=[float(h.min()), float(h.max())], volume_m3=float(h.sum()*res**2),
                    denoise_median_cells=3, denoise_gaussian_sigma_cells=0.65,
                    measured_rmse_m=float(np.sqrt(np.mean((h[observed]-np.maximum(measured[observed], 0))**2))),
                    state_codes={"0": "measured median", "1": "interpolated/occluded",
                                 "2": "outside box", "3": "unobserved machine support at z=0"},
                    masks_m=dict(body_x=[-0.28, 0.24], body_half_width=0.18,
                                 arm_x=[0.15, 0.78], arm_half_width=0.085),
                    notes="No measured stick angle; conservative arm strip masked. Hidden terrain uses harmonic interpolation.")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, height_m=h.astype(np.float64), x0_m=lo[0], y0_m=lo[1],
                        resolution_m=res, floor_z_m=0.0, state=state, counts=counts,
                        measured_m=np.where(observed, measured, np.nan),
                        material="default", metadata_json=json.dumps(metadata, ensure_ascii=False))
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    plot(output, h, state, measured, observed, lo, hi)
    print(json.dumps(metadata, indent=2, ensure_ascii=True))


def plot(output, h, state, measured, observed, lo, hi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    extent = [lo[0], hi[0], lo[1], hi[1]]
    for ax, data, title in zip(axes[:2], [np.where(observed, measured, np.nan), h],
                               ["Measured soil (robot removed)", "Reconstructed terrain / default soil"]):
        im = ax.imshow(data.T, origin="lower", extent=extent, vmin=0, vmax=0.2, cmap="terrain")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="Height above box floor [m]", shrink=0.75)
    axes[2].imshow(state.T, origin="lower", extent=extent, vmin=0, vmax=3,
                   cmap=ListedColormap(["#207f81", "#f3cf55", "#eeeeee", "#555555"]))
    axes[2].set_title("Teal measured / yellow interpolated\ngrey machine support / white outside")
    for ax in axes:
        ax.plot(0, 0, "r+")
        ax.arrow(0, 0, 0.22, 0, color="red", head_width=0.04)
        ax.set_xlabel("Machine forward x [m]")
        ax.set_ylabel("Machine left y [m]")
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("assets/terrain/soilbox_20261120.npz"))
    parser.add_argument("--res", type=float, default=0.01)
    args = parser.parse_args()
    if not 0.002 <= args.res <= 0.05:
        parser.error("--res must be between 0.002 and 0.05 m")
    reconstruct(args.source, args.out, args.res)
