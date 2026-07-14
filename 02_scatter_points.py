"""
02_scatter_points.py
--------------------
ETL Step 2 — Generate the point cloud

Scatters N points on/inside the decimated brain mesh.
Each point gets:
  - a position (restP) — the "assembled brain" position
  - a surface normal
  - a region tag (0-4 = frontal/parietal/temporal/occipital/cerebellum)
  - a type flag (0=surface, 1=interior)

Output:
  output/02_points.npz

Usage:
    python 02_scatter_points.py [--count 2000]
"""

import os
import argparse
import numpy as np
import trimesh

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ASSET_DIR    = os.path.join(os.path.dirname(__file__), "Assets", "Brain model")
DECIMATED    = os.path.join(ASSET_DIR, "human_brain_decimated.obj")
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), "output")
OUTPUT_NPZ   = os.path.join(OUTPUT_DIR, "02_points.npz")

# ---------------------------------------------------------------------------
# Region definitions
# Spatial bucketing based on normalized mesh coords (longest axis = Z = 10).
# Not anatomically perfect — good enough for distinct coloring.
#
#   Y+ = top of brain
#   Z+ = front (frontal lobe)
#   Z- = back  (occipital / cerebellum)
# ---------------------------------------------------------------------------
REGION_NAMES = ["frontal", "parietal", "temporal", "occipital", "cerebellum"]
REGION_COLORS = [
    (0.85, 0.37, 0.37),   # 0 frontal    — warm red
    (0.37, 0.65, 0.85),   # 1 parietal   — sky blue
    (0.55, 0.85, 0.37),   # 2 temporal   — green
    (0.85, 0.75, 0.37),   # 3 occipital  — amber
    (0.70, 0.37, 0.85),   # 4 cerebellum — purple
]


def classify_region(points):
    """
    Assign a region index to each point based on its (x, y, z) position.
    Returns an int array of shape (N,) with values 0-4.

    Zones are defined on the normalized mesh where Z axis spans -5 to +5
    and Y axis spans roughly -3.6 to +3.6.
    """
    N = len(points)
    regions = np.zeros(N, dtype=np.int32)   # default: frontal

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    # Work from most specific to least specific so earlier assignments
    # can be overwritten by more specific rules below.

    # Parietal: middle Z band, upper Y
    mask = (z > -1.5) & (z < 1.5) & (y > 0.5)
    regions[mask] = 1

    # Temporal: middle Z band, lower Y
    mask = (z > -2.0) & (z < 2.0) & (y < -0.5)
    regions[mask] = 2

    # Occipital: back of brain
    mask = z < -1.5
    regions[mask] = 3

    # Cerebellum: back + low — more specific than occipital, so applied last
    mask = (z < -1.0) & (y < -1.5)
    regions[mask] = 4

    # Frontal: front of brain (leaves default=0 for front Z)
    mask = z > 1.5
    regions[mask] = 0

    return regions


def scatter_surface(mesh, n_points, rng):
    """
    Area-weighted random scatter across the mesh surface.

    Steps:
    1. Compute area of each triangle.
    2. Build a probability distribution: P(face i) = area_i / total_area
    3. Sample face indices from this distribution.
    4. For each sampled face, pick a random point using barycentric coords.
    5. Interpolate the vertex normals at that barycentric position.

    Returns positions (N,3) and normals (N,3).
    """
    # --- Step 1-2: area-weighted face probabilities ---
    areas = mesh.area_faces                         # shape (F,)
    probs = areas / areas.sum()                     # normalize to sum=1

    # --- Step 3: sample face indices ---
    face_indices = rng.choice(len(mesh.faces), size=n_points, p=probs)

    # --- Step 4: random point inside each selected triangle ---
    # Barycentric sampling: for a triangle (A, B, C), a random interior
    # point P = A + r1*(B-A) + r2*(C-A) where r1+r2 <= 1.
    # The "fold" trick maps a unit square sample to a triangle uniformly.
    r1 = rng.random(n_points)
    r2 = rng.random(n_points)

    # Fold: if r1+r2 > 1 the sample lands outside the triangle — mirror it
    fold = (r1 + r2) > 1
    r1[fold] = 1.0 - r1[fold]
    r2[fold] = 1.0 - r2[fold]

    # Vertices of each selected face: shape (N, 3, 3)
    tris = mesh.vertices[mesh.faces[face_indices]]  # (N, 3, 3)
    A = tris[:, 0, :]   # (N, 3)
    B = tris[:, 1, :]
    C = tris[:, 2, :]

    r1 = r1[:, np.newaxis]   # (N, 1) for broadcasting
    r2 = r2[:, np.newaxis]

    positions = A + r1 * (B - A) + r2 * (C - A)  # (N, 3)

    # --- Step 5: interpolate vertex normals ---
    # Barycentric weights: (1-r1-r2, r1, r2) at vertices A, B, C
    vertex_normals = mesh.vertex_normals            # (V, 3)
    nA = vertex_normals[mesh.faces[face_indices, 0]]
    nB = vertex_normals[mesh.faces[face_indices, 1]]
    nC = vertex_normals[mesh.faces[face_indices, 2]]

    w0 = 1.0 - r1 - r2
    normals = w0 * nA + r1 * nB + r2 * nC

    # Normalize (interpolated normals aren't unit length)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.maximum(lengths, 1e-8)             # avoid division by zero
    normals /= lengths

    return positions, normals


def scatter_interior(mesh, n_points, rng, max_attempts_multiplier=20):
    """
    Interior point sampling via rejection sampling + ray casting.

    Steps:
    1. Generate random points inside the bounding box (slightly shrunk).
    2. Use trimesh's contains() to test each point against the mesh.
       contains() fires a ray and counts surface crossings (even-odd rule).
    3. Keep interior points, discard exterior ones.
    4. Repeat until we have n_points or exhaust attempts.

    Because the mesh is not watertight (Euler=12), contains() may misclassify
    points near the holes. Shrinking the bounding box by 15% keeps candidates
    safely away from those problem regions.
    """
    bb     = mesh.bounding_box.bounds               # (2, 3)
    shrink = 0.15
    lo     = bb[0] + (bb[1] - bb[0]) * shrink
    hi     = bb[1] - (bb[1] - bb[0]) * shrink

    collected_pts  = []
    collected_nrms = []
    total_attempts = 0
    max_attempts   = n_points * max_attempts_multiplier

    batch = max(n_points * 4, 500)   # generate in batches for efficiency

    while len(collected_pts) < n_points and total_attempts < max_attempts:
        # Random points inside the shrunk bounding box
        candidates = rng.uniform(lo, hi, size=(batch, 3))
        inside     = mesh.contains(candidates)
        hits       = candidates[inside]

        if len(hits) > 0:
            collected_pts.append(hits)
            # Interior points: use centroid-outward direction as "normal"
            centroid = mesh.centroid
            dirs     = hits - centroid
            lengths  = np.linalg.norm(dirs, axis=1, keepdims=True)
            lengths  = np.maximum(lengths, 1e-8)
            collected_nrms.append(dirs / lengths)

        total_attempts += batch

    if not collected_pts:
        print("  WARNING: no interior points found — mesh may be too open.")
        print("  Falling back to surface scatter for interior quota.")
        return scatter_surface(mesh, n_points, rng)

    pts  = np.vstack(collected_pts)[:n_points]
    nrms = np.vstack(collected_nrms)[:n_points]

    if len(pts) < n_points:
        shortage = n_points - len(pts)
        print(f"  WARNING: only found {len(pts)} interior points "
              f"(needed {n_points}). Filling {shortage} with surface points.")
        fill_pts, fill_nrms = scatter_surface(mesh, shortage, rng)
        pts  = np.vstack([pts,  fill_pts])
        nrms = np.vstack([nrms, fill_nrms])

    return pts, nrms


def main(total_points):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -----------------------------------------------------------------------
    # Load decimated mesh
    # -----------------------------------------------------------------------
    print(f"Loading decimated mesh: {DECIMATED}")
    mesh = trimesh.load(DECIMATED, force="mesh")
    print(f"  {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces")

    rng = np.random.default_rng(seed=42)   # fixed seed = reproducible results

    # -----------------------------------------------------------------------
    # Split quota: 80% surface, 20% interior
    # -----------------------------------------------------------------------
    n_surface  = int(total_points * 0.80)
    n_interior = total_points - n_surface
    print(f"\nScattering {total_points} points total:")
    print(f"  Surface  : {n_surface}")
    print(f"  Interior : {n_interior}")

    # -----------------------------------------------------------------------
    # Surface scatter
    # -----------------------------------------------------------------------
    print("\n[1/3] Surface scatter (area-weighted barycentric)...")
    surf_pos, surf_nrm = scatter_surface(mesh, n_surface, rng)
    surf_type = np.zeros(n_surface, dtype=np.int32)   # 0 = surface

    # -----------------------------------------------------------------------
    # Interior scatter
    # -----------------------------------------------------------------------
    print("[2/3] Interior scatter (rejection + ray casting)...")
    int_pos, int_nrm = scatter_interior(mesh, n_interior, rng)
    int_type = np.ones(n_interior, dtype=np.int32)    # 1 = interior

    # -----------------------------------------------------------------------
    # Combine
    # -----------------------------------------------------------------------
    positions  = np.vstack([surf_pos, int_pos])     # (N, 3)
    normals    = np.vstack([surf_nrm, int_nrm])     # (N, 3)
    point_type = np.concatenate([surf_type, int_type])  # (N,)

    # -----------------------------------------------------------------------
    # Region classification
    # -----------------------------------------------------------------------
    print("[3/3] Classifying regions...")
    regions = classify_region(positions)

    # -----------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------
    print(f"\n{'='*50}")
    print(f"  POINT CLOUD SUMMARY")
    print(f"{'='*50}")
    print(f"  Total points : {len(positions):,}")
    print(f"  Surface      : {(point_type == 0).sum():,}")
    print(f"  Interior     : {(point_type == 1).sum():,}")
    print()
    for i, name in enumerate(REGION_NAMES):
        count = (regions == i).sum()
        pct   = 100 * count / len(regions)
        print(f"  {name:<12} : {count:>5,}  ({pct:.1f}%)")
    print()
    print(f"  Bounds X : {positions[:,0].min():.3f} → {positions[:,0].max():.3f}")
    print(f"  Bounds Y : {positions[:,1].min():.3f} → {positions[:,1].max():.3f}")
    print(f"  Bounds Z : {positions[:,2].min():.3f} → {positions[:,2].max():.3f}")

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    np.savez(
        OUTPUT_NPZ,
        positions  = positions,
        normals    = normals,
        regions    = regions,
        point_type = point_type,
    )
    size_kb = os.path.getsize(OUTPUT_NPZ) / 1024
    print(f"\nSaved: {OUTPUT_NPZ}  ({size_kb:.1f} KB)")
    print("Ready for 03_disperse_points.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=2000,
                        help="Total number of points to scatter (default: 2000)")
    args = parser.parse_args()
    main(args.count)
