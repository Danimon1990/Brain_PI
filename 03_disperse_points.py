"""
03_disperse_points.py
---------------------
ETL Step 3 — Compute dispersed positions and per-point animation metadata

For each point we compute:
  - disperseP   : the "exploded" position (far from origin, direction preserved)
  - delay       : normalized frame offset for when this point starts moving (0-1)
  - duration    : normalized travel time for this point (0-1)
  - size_variant: which sphere prototype to use (0=small, 1=medium, 2=large)
  - seed        : per-point random seed (for future noise use)

The dispersed position is computed as:
    disperseP = direction * (base_distance + random_extra)

Where direction = normalize(restP - centroid).
This preserves the brain's shape in the cloud — points that were on the left
stay left, points on top stay on top. It reads as an "explosion" not as noise.

Input:  output/02_points.npz
Output: output/03_dispersed.npz

Usage:
    python 03_disperse_points.py [--min-dist 15] [--max-dist 35]
"""

import os
import argparse
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
OUTPUT_DIR    = os.path.join(os.path.dirname(__file__), "output")
INPUT_NPZ     = os.path.join(OUTPUT_DIR, "02_points.npz")
OUTPUT_NPZ    = os.path.join(OUTPUT_DIR, "03_dispersed.npz")


def compute_disperse_positions(positions, normals, rng, min_dist, max_dist):
    """
    Push each point outward from the origin along its own direction vector.

    The direction is a blend of two vectors:
      - centroid-outward : pushes the point away from the brain center
      - surface normal   : tilts the direction along the local surface

    Blending these (70% outward / 30% normal) gives variety — points don't
    all radiate perfectly from center, which would look too mechanical.
    Points then travel a randomized distance in [min_dist, max_dist].

    Why preserve direction?
    A pure random scatter would lose all trace of the brain shape.
    By keeping direction and only varying distance, the dispersed cloud
    still reads as "this came from a brain" — like shrapnel from an explosion
    that you can mentally reassemble. This is a deliberate aesthetic choice.
    """
    centroid = np.zeros(3)   # mesh was re-centered to origin in step 01

    # Centroid-outward direction for every point
    outward = positions - centroid                          # (N, 3)
    out_len = np.linalg.norm(outward, axis=1, keepdims=True)
    out_len = np.maximum(out_len, 1e-8)
    outward_norm = outward / out_len                        # unit vectors

    # Blend: mostly outward, slightly along surface normal
    blend = 0.70 * outward_norm + 0.30 * normals
    blend_len = np.linalg.norm(blend, axis=1, keepdims=True)
    blend_len = np.maximum(blend_len, 1e-8)
    direction = blend / blend_len                           # re-normalize

    # Random travel distance per point
    distances = rng.uniform(min_dist, max_dist, size=len(positions))  # (N,)
    distances = distances[:, np.newaxis]                    # (N, 1) for broadcast

    disperseP = direction * distances                       # (N, 3)
    return disperseP


def compute_animation_metadata(n_points, rng):
    """
    Generate per-point timing and size metadata for the animation step.

    delay    : when does this point start moving?
                0.0 = starts at frame 0, 1.0 = starts at the last possible
                moment. Stored as normalized (0-1); step 05 maps to frames.
    duration : how long does the point take to travel?
                shorter duration = snappier motion, longer = lazier.
                Clamped so delay + duration <= 1.0 (point always finishes).
    size_variant : which sphere prototype (0=small, 1=medium, 2=large).
                   Weighted so most points are medium.

    Why stagger?
    If all 5000 points move simultaneously the animation reads as a single
    rigid object splitting apart. Staggering makes it look alive — like
    individual particles responding at different times, which is much more
    interesting to watch and suggests biology rather than mechanics.
    """
    # Delay: most points start in the first half of the range
    # Using a beta distribution skewed toward 0 so the main burst
    # happens early and stragglers arrive late.
    # Beta(2, 5): peak around 0.25, long tail toward 1.0
    delay = rng.beta(2, 5, size=n_points)                  # (N,) in [0, 1]

    # Duration: each point gets 20-60% of the total frame range to travel
    # Clamped so delay + duration never exceeds 1.0
    raw_duration = rng.uniform(0.20, 0.60, size=n_points)
    duration = np.minimum(raw_duration, 1.0 - delay)
    duration = np.maximum(duration, 0.05)                  # at least 5% range

    # Size variant: weighted random — 20% small, 60% medium, 20% large
    size_variant = rng.choice(
        [0, 1, 2],
        size=n_points,
        p=[0.20, 0.60, 0.20]
    ).astype(np.int32)

    # Per-point random seed for curl noise in step 05
    seeds = rng.integers(0, 99999, size=n_points).astype(np.int32)

    return delay, duration, size_variant, seeds


def main(min_dist, max_dist):
    # -----------------------------------------------------------------------
    # Load
    # -----------------------------------------------------------------------
    print(f"Loading: {INPUT_NPZ}")
    data = np.load(INPUT_NPZ)

    positions  = data["positions"]    # (N, 3) restP
    normals    = data["normals"]      # (N, 3)
    regions    = data["regions"]      # (N,)
    point_type = data["point_type"]   # (N,)

    N = len(positions)
    print(f"  {N:,} points loaded")

    rng = np.random.default_rng(seed=42)   # same seed = reproducible

    # -----------------------------------------------------------------------
    # Dispersed positions
    # -----------------------------------------------------------------------
    print(f"\nComputing dispersed positions  (distance range: {min_dist}–{max_dist} units)...")
    disperseP = compute_disperse_positions(positions, normals, rng, min_dist, max_dist)

    # -----------------------------------------------------------------------
    # Animation metadata
    # -----------------------------------------------------------------------
    print("Computing animation metadata (delay, duration, size, seed)...")
    delay, duration, size_variant, seeds = compute_animation_metadata(N, rng)

    # -----------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------
    print(f"\n{'='*50}")
    print(f"  DISPERSE SUMMARY")
    print(f"{'='*50}")

    # How far did each point travel?
    travel = np.linalg.norm(disperseP - positions, axis=1)
    print(f"  Travel distance  min : {travel.min():.2f}")
    print(f"  Travel distance  mean: {travel.mean():.2f}")
    print(f"  Travel distance  max : {travel.max():.2f}")
    print()

    # Dispersed cloud bounds
    print(f"  Dispersed bounds X : {disperseP[:,0].min():.2f} → {disperseP[:,0].max():.2f}")
    print(f"  Dispersed bounds Y : {disperseP[:,1].min():.2f} → {disperseP[:,1].max():.2f}")
    print(f"  Dispersed bounds Z : {disperseP[:,2].min():.2f} → {disperseP[:,2].max():.2f}")
    print()

    # Timing stats
    print(f"  Delay    mean : {delay.mean():.3f}  (0=immediate, 1=last)")
    print(f"  Duration mean : {duration.mean():.3f}  (fraction of frame range)")
    print()

    # Size distribution
    for i, label in enumerate(["small", "medium", "large"]):
        count = (size_variant == i).sum()
        print(f"  Sphere {label:<6} : {count:>5,}  ({100*count/N:.1f}%)")

    # -----------------------------------------------------------------------
    # Save — combine with original point data into one archive
    # -----------------------------------------------------------------------
    np.savez(
        OUTPUT_NPZ,
        positions    = positions,    # restP — assembled brain
        disperseP    = disperseP,    # dispersed cloud
        normals      = normals,
        regions      = regions,
        point_type   = point_type,
        delay        = delay,
        duration     = duration,
        size_variant = size_variant,
        seeds        = seeds,
    )

    size_kb = os.path.getsize(OUTPUT_NPZ) / 1024
    print(f"\nSaved: {OUTPUT_NPZ}  ({size_kb:.1f} KB)")
    print("Ready for 04_bake_animation.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-dist", type=float, default=15.0,
                        help="Minimum disperse distance from origin (default: 15)")
    parser.add_argument("--max-dist", type=float, default=35.0,
                        help="Maximum disperse distance from origin (default: 35)")
    args = parser.parse_args()
    main(args.min_dist, args.max_dist)
