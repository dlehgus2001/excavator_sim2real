"""Time terrain, bucket and track contact on independent, staggered worksites.

Run from the repository root with Isaac Sim's python.bat. No simulator app,
rendering or rigid-body integration. One batch step advances every worksite.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from excavator_core import guidance, interface as I, real_shape  # noqa: E402
from soil_grid import kernels as k  # noqa: E402
from soil_grid.solver import SoilBatch  # noqa: E402
from soil_grid.tracks import TrackContact, Tracks  # noqa: E402

wp.set_module_options({"enable_backward": False})


@wp.kernel
def replay(age: wp.array(dtype=int), p: wp.array2d(dtype=wp.vec3), R: wp.array2d(dtype=wp.mat33),
           velocity: wp.array(dtype=wp.vec3), tr: Tracks, pin: wp.array(dtype=wp.vec3),
           basis: wp.array(dtype=wp.mat33), intent: wp.array(dtype=wp.vec3)):
    e = wp.tid()
    t = wp.clamp(age[e] - e % 31, 0, p.shape[0] - 1)
    for i in range(5):
        tr.p[e, i] = p[t, i]
        tr.R[e, i] = R[t, i]
    pin[e] = p[t, 4]
    basis[e] = R[t, 4]
    intent[e] = velocity[t]


def trajectory(site, device):
    """Fixed FK sweep through the bank, lift, slew and open above the bed."""
    start, depth = (-.60, -.26) if site == "cut" else (-.41, -.12)
    q = np.array([start, .94, .90, 0.])
    points, rotations = [], []
    for goal, n in (([depth, .94, .90, 0.], 60), ([depth, 1.18, 2.07, 0.], 68),
                    ([-.61, 1.18, 2.07, 0.], 85), ([-.61, 1.18, 2.07, np.pi / 4], 70),
                    ([-.61, 1.18, -.35, np.pi / 4], 132)):
        for sample in np.linspace(q, goal, n, endpoint=False):
            links = guidance.link_frames(sample)
            links["base_link"] = np.eye(3), np.zeros(3)
            points.append([links[name][1] for name in real_shape.LINKS])
            rotations.append([links[name][0] for name in real_shape.LINKS])
        q = goal
    p = np.asarray(points) - [0., 0., .00125]
    R = np.asarray(rotations)
    tip = p[:, 4] + R[:, 4, :, 0] * I.REAL_TIP_LEN_M
    v = np.diff(tip, axis=0, prepend=tip[:1]) * I.PHYSICS_HZ
    return (wp.array(p, dtype=wp.vec3, device=device), wp.array(R, dtype=wp.mat33, device=device),
            wp.array(v, dtype=wp.vec3, device=device))


def buffer_bytes(batch, tracks):
    """Live Warp buffers, excluding the common replay clip, code and allocator cache."""
    s = batch.s
    owners = (batch, s, s.ground, s.truck, s.truck.bed, tracks.tr)
    arrays = {a.ptr: a.capacity for obj in owners for a in vars(obj).values() if isinstance(a, wp.array)}
    return sum(arrays.values())


def benchmark(device, site, n, repeats):
    materials = ["default", "moist", "dry"]
    b = SoilBatch(n, device=device, site=site, material=[materials[i % 3] for i in range(n)])
    tracks = TrackContact(b)
    clip = trajectory(site, device)
    frames = len(clip[0]) + 30
    inputs = [b.s.age, *clip, tracks.tr, b.pin, b.rotation, b.intent]

    def step():
        wp.launch(replay, n, inputs=inputs, device=device)
        b.step()

    step()  # compile and allocate before capture
    tick = step
    if b.device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            step()

        def tick():
            wp.capture_launch(capture.graph)

    times = []
    for _ in range(repeats + 1):
        b.reset()
        wp.synchronize_device(device)
        start = time.perf_counter()
        for _ in range(frames):
            tick()
        wp.synchronize_device(device)
        times.append((time.perf_counter() - start) * 1000 / frames)
        ledger = b.s.ledger.numpy()
        if (not np.all(b.s.age.numpy() == frames) or not np.isfinite(ledger).all()
                or not np.all(ledger[:, [k.TAKEN, k.SPILLED]] > 0.)
                or not np.all(tracks.tr.support.numpy() > 0.)):
            raise RuntimeError("Incomplete dig, dump or ground contact")
    ms = np.median(times[1:])
    mib = buffer_bytes(b, tracks) / 2 ** 20
    print(f"{site:6}  {device}  {n:4} sites  {frames} frames  {ms:.3f} ms/batch step  "
          f"{n * 1000 / ms:,.0f} site steps/s  {mib:.1f} MiB buffers  "
          f"median of {np.round(times[1:], 3)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", nargs="+", type=int, default=[512, 1024])
    parser.add_argument("--site", choices=["trench", "cut", "both"], default="both")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.count) < 1:
        parser.error("count and repeats must be positive")
    for site in ("trench", "cut") if args.site == "both" else (args.site,):
        for n in args.count:
            benchmark(args.device, site, n, args.repeats)


if __name__ == "__main__":
    main()
