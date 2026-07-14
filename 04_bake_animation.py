"""
04_bake_animation.py
--------------------
ETL Step 4 — Bake per-frame positions

For every frame in [frame_start, frame_end], computes the world position
of every point, interpolating from restP (assembled brain) to disperseP
(exploded cloud) with:
  - per-point stagger (delay + duration from step 03)
  - smooth ease-in/out timing (cubic smoothstep)
  - curl noise path perturbation (swirling drift, not straight lines)

Output is a (F, N, 3) float32 array — F frames, N points, XYZ.
This array maps 1:1 to USD time-sampled positions on the PointInstancer.

IMPORTANT: we bake every frame, not just frame 0 and frame 200.
USD linearly interpolates between time samples — if you only give it two
samples the motion will be perfectly linear and look mechanical.
Baking real per-frame data gives the easing and curl a chance to show up.

Input:  output/03_dispersed.npz
Output: output/04_baked.npz

Usage:
    python 04_bake_animation.py [--start 0] [--end 200] [--curl-amp 3.0]
"""

import os
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "output")
INPUT_NPZ   = os.path.join(OUTPUT_DIR, "03_dispersed.npz")
OUTPUT_NPZ  = os.path.join(OUTPUT_DIR, "04_baked.npz")

# ---------------------------------------------------------------------------
# Curl noise parameters
# ---------------------------------------------------------------------------
CURL_GRID_SIZE = 32    # resolution of the 3D noise grid
                       # higher = more detail, slower to build


# ---------------------------------------------------------------------------
# Easing
# ---------------------------------------------------------------------------
def smoothstep(t):
    """
    Cubic ease-in/out: slow at start and end, fastest in the middle.

    Formula: 3t² - 2t³
    This is the same curve used in most DCC tools for "ease in/out" keyframes.
    Without it, motion starts and stops abruptly (linear interpolation).

    Input t must be in [0, 1]. Output is also in [0, 1].
    """
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def local_t(global_t, delay, duration):
    """
    Map a global normalized time (0-1) to a per-point local time (0-1).

    Each point has its own window [delay, delay+duration] within the
    global range. Outside this window the point is stationary.

        global_t: 0 ──────────────────────────────── 1
        point A:        [====== moving ======]
        point B:  [=== moving ===]
        point C:                      [== moving ==]

    Returns 0.0 if the point hasn't started yet.
    Returns 1.0 if the point has finished.
    Returns a value in (0,1) while the point is moving.
    """
    t = (global_t - delay) / np.maximum(duration, 1e-6)
    return np.clip(t, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Curl noise
# ---------------------------------------------------------------------------
def build_curl_field(grid_size, bounds, seed=0):
    """
    Build a divergence-free curl noise vector field over a 3D bounding box.

    WHY CURL NOISE?
    A random vector field makes particles jitter chaotically — some drift
    together, some apart, some spiral. The "curl" of a field is mathematically
    guaranteed to be divergence-free, meaning no sources or sinks. Particles
    flowing through it swirl and drift but don't bunch up or disappear.
    This is why curl noise is used for smoke, fire, and fluid simulations.

    HOW IT WORKS:
    1. Generate 3 independent 3D scalar fields (the "potential field" F).
    2. Smooth them so the resulting motion is continuous, not jittery.
    3. Compute the curl:
          curl(F)_x = dFz/dy - dFy/dz
          curl(F)_y = dFx/dz - dFz/dx
          curl(F)_z = dFy/dx - dFx/dy
       Finite differences (np.gradient) approximate these derivatives
       on our discrete grid.

    Returns a RegularGridInterpolator that maps (x,y,z) → (dx,dy,dz).
    """
    rng = np.random.default_rng(seed)

    # Build 3 independent scalar potential fields: shape (G, G, G) each
    G = grid_size
    Fx = rng.standard_normal((G, G, G))
    Fy = rng.standard_normal((G, G, G))
    Fz = rng.standard_normal((G, G, G))

    # Smooth: without this the curl field is high-frequency noise (jitter).
    # sigma controls the scale of the swirls — larger = bigger vortices.
    sigma = G / 6.0
    Fx = gaussian_filter(Fx, sigma=sigma)
    Fy = gaussian_filter(Fy, sigma=sigma)
    Fz = gaussian_filter(Fz, sigma=sigma)

    # Curl via finite differences on the grid
    # np.gradient returns the derivative along each axis
    curl_x = np.gradient(Fz, axis=1) - np.gradient(Fy, axis=2)
    curl_y = np.gradient(Fx, axis=2) - np.gradient(Fz, axis=0)
    curl_z = np.gradient(Fy, axis=0) - np.gradient(Fx, axis=1)

    # Grid coordinates in world space (maps grid indices → world units)
    lo, hi = bounds
    coords = [np.linspace(lo[i], hi[i], G) for i in range(3)]

    # Build one interpolator per axis
    # RegularGridInterpolator does trilinear interpolation at arbitrary points
    # 'nearest' extrapolation keeps things stable for points near the boundary
    opts = dict(bounds_error=False, fill_value=None, method="linear")
    interp_x = RegularGridInterpolator(coords, curl_x, **opts)
    interp_y = RegularGridInterpolator(coords, curl_y, **opts)
    interp_z = RegularGridInterpolator(coords, curl_z, **opts)

    return interp_x, interp_y, interp_z


def sample_curl(interp_x, interp_y, interp_z, points):
    """
    Sample the curl field at world-space positions.
    Returns a (N, 3) array of curl vectors.
    """
    cx = interp_x(points)
    cy = interp_y(points)
    cz = interp_z(points)
    return np.stack([cx, cy, cz], axis=1)   # (N, 3)


# ---------------------------------------------------------------------------
# Per-frame bake
# ---------------------------------------------------------------------------
def bake_frame(global_t, positions, disperseP, delay, duration,
               interp_x, interp_y, interp_z, max_amplitude):
    """
    Compute all point positions for a single normalized time value.

    Steps per point:
      1. Compute local_t in [0,1] based on delay/duration.
      2. Apply smoothstep easing.
      3. Linear interpolation: base = restP + eased_t * (disperseP - restP)
      4. Sample curl offset at base position.
      5. Scale curl by sin(π·eased_t): zero at endpoints, max at midpoint.
         This way the perturbation doesn't displace the start or end poses.
      6. Final position = base + curl_offset.
    """
    # Step 1-2: per-point eased time
    lt     = local_t(global_t, delay, duration)   # (N,) in [0, 1]
    eased  = smoothstep(lt)                        # (N,) cubic eased

    # Step 3: base interpolated position
    e = eased[:, np.newaxis]                       # (N, 1) for broadcast
    base = positions + e * (disperseP - positions) # (N, 3)

    # Step 4-5: curl noise offset
    # Amplitude envelope: zero at t=0 and t=1, peak at t=0.5
    # sin(π·t) achieves this shape naturally
    amplitude = np.sin(np.pi * eased) * max_amplitude   # (N,)
    amplitude = amplitude[:, np.newaxis]                  # (N, 1)

    curl_vec = sample_curl(interp_x, interp_y, interp_z, base)  # (N, 3)
    offset   = curl_vec * amplitude

    return (base + offset).astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(frame_start, frame_end, max_amplitude):
    # -----------------------------------------------------------------------
    # Load
    # -----------------------------------------------------------------------
    print(f"Loading: {INPUT_NPZ}")
    data = np.load(INPUT_NPZ)

    positions    = data["positions"]     # (N, 3) restP
    disperseP    = data["disperseP"]     # (N, 3)
    delay        = data["delay"]         # (N,)
    duration     = data["duration"]      # (N,)
    regions      = data["regions"]       # (N,)
    size_variant = data["size_variant"]  # (N,)
    seeds        = data["seeds"]         # (N,)

    N = len(positions)
    F = frame_end - frame_start + 1
    print(f"  {N:,} points, {F} frames  ({frame_start}–{frame_end})")

    # -----------------------------------------------------------------------
    # Build curl noise field
    # Bounds must cover both restP and disperseP — use disperseP max + margin
    # -----------------------------------------------------------------------
    margin = 5.0
    lo = disperseP.min(axis=0) - margin
    hi = disperseP.max(axis=0) + margin
    bounds = (lo, hi)

    print(f"\nBuilding curl noise field  (grid: {CURL_GRID_SIZE}³)...")
    interp_x, interp_y, interp_z = build_curl_field(CURL_GRID_SIZE, bounds, seed=7)
    print(f"  Field covers  X: {lo[0]:.1f}→{hi[0]:.1f}  "
          f"Y: {lo[1]:.1f}→{hi[1]:.1f}  Z: {lo[2]:.1f}→{hi[2]:.1f}")

    # -----------------------------------------------------------------------
    # Bake every frame
    # -----------------------------------------------------------------------
    print(f"\nBaking {F} frames...")
    baked = np.zeros((F, N, 3), dtype=np.float32)

    for i, frame in enumerate(range(frame_start, frame_end + 1)):
        global_t = (frame - frame_start) / (frame_end - frame_start)
        baked[i] = bake_frame(
            global_t, positions, disperseP,
            delay, duration,
            interp_x, interp_y, interp_z,
            max_amplitude
        )
        if i % 20 == 0 or i == F - 1:
            print(f"  frame {frame:>4}  (global_t={global_t:.3f})")

    # -----------------------------------------------------------------------
    # Sanity checks
    # -----------------------------------------------------------------------
    print(f"\n{'='*50}")
    print(f"  BAKE SUMMARY")
    print(f"{'='*50}")
    print(f"  Shape           : {baked.shape}  (frames, points, xyz)")

    size_mb = baked.nbytes / 1024 / 1024
    print(f"  Memory          : {size_mb:.1f} MB")

    # At frame 0 all points should be at restP (no movement yet)
    drift_at_start = np.linalg.norm(baked[0] - positions, axis=1).max()
    print(f"  Max drift at f0 : {drift_at_start:.4f}  (should be ~0)")

    # At frame_end all points should be near disperseP
    drift_at_end = np.linalg.norm(baked[-1] - disperseP, axis=1).max()
    print(f"  Max drift at fN : {drift_at_end:.4f}  (curl offset at end, ~0)")

    # Mid-frame: check some points are actually moving
    mid = F // 2
    displacement = np.linalg.norm(baked[mid] - baked[0], axis=1)
    print(f"  Mean displacement at mid-frame: {displacement.mean():.2f} units")

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    np.savez(
        OUTPUT_NPZ,
        baked        = baked,          # (F, N, 3) — the main payload
        frame_start  = frame_start,
        frame_end    = frame_end,
        regions      = regions,        # pass through for step 05
        size_variant = size_variant,
        seeds        = seeds,
        positions    = positions,      # restP — for reference/verify
        disperseP    = disperseP,
    )

    size_kb = os.path.getsize(OUTPUT_NPZ) / 1024
    print(f"\nSaved: {OUTPUT_NPZ}  ({size_kb/1024:.1f} MB)")
    print("Ready for 05_build_usd.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start",    type=int,   default=0,
                        help="First frame (default: 0)")
    parser.add_argument("--end",      type=int,   default=200,
                        help="Last frame (default: 200)")
    parser.add_argument("--curl-amp", type=float, default=3.0,
                        help="Max curl noise offset in units (default: 3.0)")
    args = parser.parse_args()
    main(args.start, args.end, args.curl_amp)
