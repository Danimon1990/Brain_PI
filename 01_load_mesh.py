"""
01_load_mesh.py
---------------
ETL Step 1 — Extract & Transform

Loads the brain OBJ, reports what's inside, re-centers it,
normalizes its scale, and decimates it for use in scatter steps.

The original file is never modified. Output:
  Assets/Brain model/human_brain_decimated.obj

Usage:
    python 01_load_mesh.py
"""

import os
import numpy as np
import trimesh

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ASSET_DIR   = os.path.join(os.path.dirname(__file__), "Assets", "Brain model")
INPUT_OBJ   = os.path.join(ASSET_DIR, "human_brain.obj")
OUTPUT_OBJ  = os.path.join(ASSET_DIR, "human_brain_decimated.obj")

TARGET_FACES  = 10_000   # decimation target (QEM will get close, not exact)
NORMALIZE_TO  = 10.0     # longest axis will be scaled to this many units


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def report_mesh(mesh, label):
    """Print a readable summary of a trimesh.Trimesh."""
    bb     = mesh.bounding_box.bounds          # shape (2, 3): [min, max]
    ranges = bb[1] - bb[0]                     # per-axis extents
    center = (bb[0] + bb[1]) / 2.0            # bounding box center

    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")
    print(f"  Vertices   : {len(mesh.vertices):>10,}")
    print(f"  Faces      : {len(mesh.faces):>10,}")
    print()
    print(f"  Bounds X   : {bb[0][0]:>10.4f}  →  {bb[1][0]:>10.4f}   (range: {ranges[0]:.4f})")
    print(f"  Bounds Y   : {bb[0][1]:>10.4f}  →  {bb[1][1]:>10.4f}   (range: {ranges[1]:.4f})")
    print(f"  Bounds Z   : {bb[0][2]:>10.4f}  →  {bb[1][2]:>10.4f}   (range: {ranges[2]:.4f})")
    print()
    print(f"  BBox center: ({center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f})")
    print(f"  Longest axis: {ranges.max():.4f}")
    print()
    # Watertight = closed volume, required for interior sampling later
    print(f"  Watertight  : {mesh.is_watertight}")
    print(f"  Euler number: {mesh.euler_number}  (2 = sphere-like, closed)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():

    # -----------------------------------------------------------------------
    # EXTRACT — load the OBJ
    # -----------------------------------------------------------------------
    # force='mesh' merges all groups (g default, g human_brain_1123) into one
    # Trimesh also triangulates quads automatically on load
    print(f"\nLoading: {INPUT_OBJ}")
    mesh = trimesh.load(INPUT_OBJ, force="mesh")

    # Confirm we got a single mesh, not a scene
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh, got {type(mesh)}. Try force='mesh'.")

    report_mesh(mesh, "ORIGINAL  (as loaded)")

    # -----------------------------------------------------------------------
    # TRANSFORM — re-center
    # -----------------------------------------------------------------------
    # Move the bounding box center to the world origin (0, 0, 0).
    # We use the bounding box center rather than the mass centroid because:
    #   - mass centroid can be pulled toward dense regions of geometry
    #   - bounding box center gives a visually centered result in usdview
    bb_center = (mesh.bounding_box.bounds[0] + mesh.bounding_box.bounds[1]) / 2.0
    mesh.vertices -= bb_center

    # -----------------------------------------------------------------------
    # TRANSFORM — normalize scale
    # -----------------------------------------------------------------------
    # Scale so the longest axis = NORMALIZE_TO units.
    # USD has no enforced unit, but 10 units is comfortable in usdview
    # and matches common DCC expectations (1 unit ≈ 1 cm at this brain size).
    longest = mesh.bounding_box.extents.max()
    scale   = NORMALIZE_TO / longest
    mesh.vertices *= scale

    report_mesh(mesh, f"AFTER RE-CENTER + NORMALIZE  (longest axis = {NORMALIZE_TO})")

    # -----------------------------------------------------------------------
    # TRANSFORM — decimate
    # -----------------------------------------------------------------------
    # Quadric Error Metrics: collapses edges where the surface is flat,
    # preserving edges where curvature is high (sulci, gyri).
    # face_count is a target — actual result may be slightly above or below.
    # fast_simplification expects a reduction ratio (0.0–1.0), not a face count.
    # ratio = fraction of faces to REMOVE, so 0.95 removes 95% → keeps 5%.
    reduction = 1.0 - (TARGET_FACES / len(mesh.faces))
    print(f"\nDecimating  {len(mesh.faces):,} → ~{TARGET_FACES:,} faces  (QEM, reduction={reduction:.3f})...")
    decimated = mesh.simplify_quadric_decimation(reduction)

    report_mesh(decimated, f"DECIMATED  (target: {TARGET_FACES:,})")

    # -----------------------------------------------------------------------
    # LOAD — export
    # -----------------------------------------------------------------------
    decimated.export(OUTPUT_OBJ)

    size_mb = os.path.getsize(OUTPUT_OBJ) / 1024 / 1024
    print(f"\nSaved : {OUTPUT_OBJ}")
    print(f"Size  : {size_mb:.2f} MB")
    print(f"\nOriginal untouched at:\n  {INPUT_OBJ}")
    print("\nDone. Ready for 02_mesh_to_usd.py")


if __name__ == "__main__":
    main()
