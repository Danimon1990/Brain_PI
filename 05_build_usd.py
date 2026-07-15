"""
05_build_usd.py
---------------
ETL Step 5 — Author the USD stage

Creates three files:

  output/usd/assets/brain_mesh.usda    — the brain geometry asset (USDA, readable)
  output/usd/anim/instancer_anim.usdc  — time-sampled positions   (USDC, binary/fast)
  output/usd/brain_scene.usda          — root scene, sublayers + references both

USD CONCEPTS DEMONSTRATED:
  - Stage creation and metadata (defaultPrim, timeCode range, upAxis, metersPerUnit)
  - UsdGeom.Mesh authoring (points, faceVertexCounts, faceVertexIndices, normals, extent)
  - UsdGeom.PointInstancer (prototypes relationship, protoIndices, ids, scales, positions)
  - Primvars (displayColor per instance, interpolation=varying)
  - Time samples (Set(value, time) for animated attributes)
  - Sublayers (anim layer stacked on top of scene layer)
  - References (brain mesh asset pulled into the scene)
  - OverridePrim (opinions in a sublayer without re-defining prims)
  - Visibility override (mesh visible=off by default)

Input:  output/04_baked.npz
        Assets/Brain model/human_brain.obj  (original, for the mesh asset)
Output: output/usd/  (three files described above)

Usage:
    python 05_build_usd.py
"""

import os
import numpy as np
import trimesh

from pxr import Usd, UsdGeom, Vt, Gf, Sdf

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(SCRIPT_DIR, "output")
INPUT_NPZ   = os.path.join(OUTPUT_DIR, "04_baked.npz")
ORIG_OBJ    = os.path.join(SCRIPT_DIR, "Assets", "Brain model", "human_brain.obj")

USD_DIR     = os.path.join(OUTPUT_DIR, "usd")
ASSETS_DIR  = os.path.join(USD_DIR, "assets")
ANIM_DIR    = os.path.join(USD_DIR, "anim")

BRAIN_MESH_USDA     = os.path.join(ASSETS_DIR, "brain_mesh.usda")
INSTANCER_ANIM_USDC = os.path.join(ANIM_DIR,   "instancer_anim.usdc")  # binary
BRAIN_SCENE_USDA    = os.path.join(USD_DIR,     "brain_scene.usda")

# Normalization constants — must match 01_load_mesh.py exactly
NORMALIZE_TO  = 10.0
BB_CENTER_Y   = 5.7035   # from the original mesh (Y was not centered)

# Sphere radii for each prototype (index matches size_variant 0,1,2)
SPHERE_RADII = [0.15, 0.25, 0.40]   # small, medium, large

# Per-region display colors (same order as 02_scatter_points.py)
# frontal, parietal, temporal, occipital, cerebellum
REGION_COLORS = [
    Gf.Vec3f(0.85, 0.37, 0.37),   # warm red
    Gf.Vec3f(0.37, 0.65, 0.85),   # sky blue
    Gf.Vec3f(0.55, 0.85, 0.37),   # green
    Gf.Vec3f(0.85, 0.75, 0.37),   # amber
    Gf.Vec3f(0.70, 0.37, 0.85),   # purple
]


# ---------------------------------------------------------------------------
# Helper — fast numpy → Vt.Vec3fArray conversion
# ---------------------------------------------------------------------------
def to_vec3f_array(arr):
    """
    Convert a (N, 3) float32 numpy array to a pxr Vt.Vec3fArray.
    arr.tolist() produces [[x,y,z], ...] which Vec3fArray accepts directly.
    """
    return Vt.Vec3fArray(arr.astype(np.float32).tolist())


# ---------------------------------------------------------------------------
# PART A — Brain mesh asset
# ---------------------------------------------------------------------------
def build_brain_mesh_asset():
    """
    Convert the original brain OBJ to a USD mesh asset.

    USD CONCEPTS:
      UsdGeom.Mesh requires:
        - points            : float3[] vertex positions
        - faceVertexCounts  : int[]    corners per face (3 for all-triangle mesh)
        - faceVertexIndices : int[]    position indices, one per face-corner
        - normals primvar   : float3[] with interpolation="vertex" (one per vertex)
        - extent            : float3[2] bounding box (required for culling)

    We load with trimesh (handles OBJ parsing) then manually set each
    USD attribute so you can see exactly what the schema expects.
    The OBJ→USD index mapping was discussed in detail before this script.
    """
    print("Building brain mesh asset...")
    print(f"  Loading: {ORIG_OBJ}")

    # Load and normalize — same transform as 01_load_mesh.py
    mesh = trimesh.load(ORIG_OBJ, force="mesh")

    bb_center = (mesh.bounding_box.bounds[0] + mesh.bounding_box.bounds[1]) / 2.0
    mesh.vertices -= bb_center
    longest = mesh.bounding_box.extents.max()
    mesh.vertices *= (NORMALIZE_TO / longest)

    print(f"  {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces  (triangulated)")

    # -----------------------------------------------------------------------
    # Create the USD stage for this asset
    # -----------------------------------------------------------------------
    # Usd.Stage.CreateNew() creates a new empty stage backed by this file.
    # The file format is determined by the extension:
    #   .usda → human-readable ASCII
    #   .usdc → binary crate (smaller, faster to load)
    #   .usd  → USD decides (usually binary if extension is .usd)
    stage = Usd.Stage.CreateNew(BRAIN_MESH_USDA)

    # Stage-level metadata — applies to the whole file
    # upAxis: Y is the conventional default for most DCCs
    # metersPerUnit: 0.01 means 1 unit = 1 cm, so our 10-unit brain = 10 cm
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    stage.SetMetadata("metersPerUnit", 0.01)

    # -----------------------------------------------------------------------
    # Define the mesh prim
    # -----------------------------------------------------------------------
    # UsdGeom.Mesh.Define() creates a prim of type "Mesh" at the given path.
    # "Define" means this is the authoritative definition (not an override).
    brain_mesh = UsdGeom.Mesh.Define(stage, "/BrainMesh")

    # Set this prim as the default — when another stage references this file
    # without specifying a prim path, it will use /BrainMesh automatically.
    stage.SetDefaultPrim(brain_mesh.GetPrim())

    # -----------------------------------------------------------------------
    # Geometry attributes
    # -----------------------------------------------------------------------
    # POINTS — the vertex position array
    # USD calls these "points", OBJ calls them "v" lines
    vertices = mesh.vertices.astype(np.float32)
    brain_mesh.GetPointsAttr().Set(to_vec3f_array(vertices))

    # FACE VERTEX COUNTS — how many corners does each face have?
    # Our mesh is all triangles after trimesh load, so every face = 3.
    # USD needs this because it supports mixed poly meshes (tris + quads).
    face_counts = np.full(len(mesh.faces), 3, dtype=np.int32)
    brain_mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(face_counts.tolist()))

    # FACE VERTEX INDICES — which vertex does each face corner use?
    # mesh.faces is (F, 3) — flatten to (F*3,) for USD.
    # This is already 0-indexed (trimesh normalizes OBJ's 1-indexed values).
    face_indices = mesh.faces.flatten().astype(np.int32)
    brain_mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(face_indices.tolist()))

    # -----------------------------------------------------------------------
    # Normals primvar
    # -----------------------------------------------------------------------
    # Normals in USD are a primvar (parametric variable), not a plain attribute.
    # interpolation="vertex" means: one normal per vertex in the points array.
    # The alternative is "faceVarying" (one per face-corner) — as discussed,
    # that would require re-indexing. Vertex interpolation is simpler here
    # since trimesh already computed smooth per-vertex normals.
    normals = mesh.vertex_normals.astype(np.float32)

    normals_primvar = UsdGeom.PrimvarsAPI(brain_mesh).CreatePrimvar(
        "normals",
        Sdf.ValueTypeNames.Normal3fArray,
        UsdGeom.Tokens.vertex          # interpolation
    )
    normals_primvar.Set(to_vec3f_array(normals))

    # -----------------------------------------------------------------------
    # Extent — bounding box
    # -----------------------------------------------------------------------
    # USD requires extent for efficient viewport culling.
    # It's a float3[2]: [min_corner, max_corner].
    bb_min = Gf.Vec3f(*vertices.min(axis=0).tolist())
    bb_max = Gf.Vec3f(*vertices.max(axis=0).tolist())
    brain_mesh.GetExtentAttr().Set(Vt.Vec3fArray([bb_min, bb_max]))

    # Optional: mark double-sided so the mesh renders from both sides
    brain_mesh.GetDoubleSidedAttr().Set(True)

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    stage.Save()
    size_kb = os.path.getsize(BRAIN_MESH_USDA) / 1024
    print(f"  Saved: {BRAIN_MESH_USDA}  ({size_kb:.0f} KB)")


# ---------------------------------------------------------------------------
# PART B — Instancer animation layer
# ---------------------------------------------------------------------------
def build_instancer_anim(baked, frame_start, frame_end):
    """
    Write time-sampled positions to a separate animation sublayer.

    USD CONCEPTS:
      Time samples: attr.Set(value, time) stores the value at a specific frame.
        USD interpolates LINEARLY between samples by default.
        Because we baked real per-frame positions (not just 2 samples), the
        easing and curl motion will be fully preserved.

      OverridePrim: used to create "over" opinions in a sublayer without
        re-defining the prim. The prim is defined in brain_scene.usda;
        here we only override the positions attribute.

      Sublayer wins on time samples: when brain_scene.usda stacks this layer
        on top, the positions from this file take precedence over any
        positions that might be set in the scene layer (there are none, but
        this is how the composition works — LIVRPS order).

    NOTE: This file is saved as .usdc (binary crate) because it contains
    201 × 5000 × 3 float32 values — too large and slow to write as text USDA.
    The scene file (brain_scene.usda) sublayers it by path, mixing formats
    is perfectly valid in USD.
    """
    print(f"\nBuilding instancer animation layer  ({frame_end - frame_start + 1} frames)...")

    # Binary crate stage — much faster to write for large time-sampled data
    stage = Usd.Stage.CreateNew(INSTANCER_ANIM_USDC)

    # OverridePrim creates "over" prims — opinions, not definitions.
    # The path must match what brain_scene.usda will define.
    stage.OverridePrim("/World")
    instancer_prim = stage.OverridePrim("/World/BrainInstancer")

    # USD LESSON: OverridePrim creates a typeless prim ("over" with no schema).
    # When we then call UsdGeom.PointInstancer(instancer_prim), it wraps the prim
    # but GetPositionsAttr() returns an attribute with no type — USD can't store
    # values into an untyped attribute. Fix: declare the schema type explicitly.
    # SetTypeName() stamps the type without changing "over" to "def" — this prim
    # is still an opinion layer, not an authoritative definition.
    instancer_prim.SetTypeName("PointInstancer")
    instancer = UsdGeom.PointInstancer(instancer_prim)

    # Get the positions attribute — we'll write one time sample per frame
    positions_attr = instancer.GetPositionsAttr()

    F = frame_end - frame_start + 1
    for i, frame in enumerate(range(frame_start, frame_end + 1)):
        # baked[i] is shape (N, 3) float32
        positions_attr.Set(to_vec3f_array(baked[i]), frame)

        if i % 40 == 0 or i == F - 1:
            print(f"  frame {frame:>4} / {frame_end}")

    stage.Save()
    size_mb = os.path.getsize(INSTANCER_ANIM_USDC) / 1024 / 1024
    print(f"  Saved: {INSTANCER_ANIM_USDC}  ({size_mb:.1f} MB)")


# ---------------------------------------------------------------------------
# PART C — Root scene
# ---------------------------------------------------------------------------
def build_scene(data, frame_start, frame_end):
    """
    Author the root scene USDA — the 'director' that assembles everything.

    USD CONCEPTS:
      SubLayers: layers stacked like Photoshop layers. Opinions in higher
        layers (earlier in the list) win over lower layers.
        Here the anim layer sits above the scene layer, so its time-sampled
        positions override any static positions defined in the scene.

      References: pull in an asset prim from another file.
        "/World/BrainMesh" references the brain_mesh.usda asset.
        The reference brings in the mesh geometry without duplicating it.

      Visibility override: after referencing the mesh, we override its
        'visibility' attribute to 'invisible'. The geometry is still there
        and can be toggled on in usdview — we just hide it by default.

      PointInstancer prototypes relationship: the 'prototypes' rel is a
        list of prim paths. protoIndices[i] indexes into this list to
        determine which prototype instance i uses.
    """
    print("\nBuilding root scene...")

    regions      = data["regions"]       # (N,)
    size_variant = data["size_variant"]  # (N,)
    N = len(regions)

    stage = Usd.Stage.CreateNew(BRAIN_SCENE_USDA)

    # -------------------------------------------------------------------
    # Stage metadata
    # -------------------------------------------------------------------
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    stage.SetMetadata("metersPerUnit", 0.01)
    stage.SetStartTimeCode(frame_start)
    stage.SetEndTimeCode(frame_end)

    # SubLayers — the anim layer is stacked on top of this scene.
    # Path is relative to brain_scene.usda's location.
    # IMPORTANT: earlier in the list = higher priority in composition.
    root_layer = stage.GetRootLayer()
    root_layer.subLayerPaths.append("./anim/instancer_anim.usdc")

    # -------------------------------------------------------------------
    # /World — the default prim, an Xform (transform node)
    # -------------------------------------------------------------------
    # Everything in the scene lives under /World.
    # Having a single top-level Xform as defaultPrim is a USD convention —
    # it gives a clean place to hang scene-level transforms or metadata.
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    # -------------------------------------------------------------------
    # /World/BrainMesh — the reference to the mesh asset
    # -------------------------------------------------------------------
    # We define a plain Xform here and then add a reference to it.
    # The reference pulls in brain_mesh.usda's default prim (/BrainMesh)
    # and grafts it onto /World/BrainMesh.
    mesh_prim = stage.DefinePrim("/World/BrainMesh")
    mesh_prim.GetReferences().AddReference("./assets/brain_mesh.usda")

    # Visibility override: the mesh is present but hidden.
    # Change to "inherited" (or delete this opinion) in usdview to see it.
    UsdGeom.Imageable(mesh_prim).GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)

    # -------------------------------------------------------------------
    # /World/BrainInstancer — the PointInstancer
    # -------------------------------------------------------------------
    instancer = UsdGeom.PointInstancer.Define(stage, "/World/BrainInstancer")

    # PROTOTYPES — define child sphere prims and point to them
    # The Prototypes scope is a USD convention: child prims of the instancer
    # that serve as the template geometry for instances.
    # Each prototype is invisible by itself — the instancer places copies.
    proto_paths = []
    for i, (name, radius) in enumerate(zip(
        ["Sphere_Small", "Sphere_Medium", "Sphere_Large"], SPHERE_RADII
    )):
        path   = f"/World/BrainInstancer/Prototypes/{name}"
        sphere = UsdGeom.Sphere.Define(stage, path)
        sphere.GetRadiusAttr().Set(radius)

        # Mark prototype prims as instanceable for Hydra performance
        sphere.GetPrim().SetInstanceable(True)
        proto_paths.append(Sdf.Path(path))

    # The 'prototypes' relationship: list of prim paths in index order.
    # protoIndices[i] = 0 → uses proto_paths[0] (Sphere_Small), etc.
    instancer.GetPrototypesRel().SetTargets(proto_paths)

    # -------------------------------------------------------------------
    # Static per-instance attributes (not time-sampled)
    # -------------------------------------------------------------------

    # IDS — unique integer ID per instance (int64)
    # Used to track instances across frames. Required when using time samples.
    ids = list(range(N))
    instancer.GetIdsAttr().Set(Vt.Int64Array(ids))

    # PROTO INDICES — which prototype does each instance use?
    # Directly maps size_variant (0/1/2) → (Small/Medium/Large)
    instancer.GetProtoIndicesAttr().Set(
        Vt.IntArray(size_variant.tolist())
    )

    # SCALES — uniform scale per instance (Vec3h = half-precision float3)
    # Sphere radius handles size, but scale gives additional per-instance variety.
    # All set to 1.0 — the sphere radii already encode size difference.
    scales = [Gf.Vec3h(1.0, 1.0, 1.0)] * N
    instancer.GetScalesAttr().Set(Vt.Vec3hArray(scales))

    # -------------------------------------------------------------------
    # Display color primvar — per-instance region color
    # -------------------------------------------------------------------
    # Primvars are "parametric variables" — they attach to geometry and
    # support different interpolation modes.
    # interpolation="varying" on a PointInstancer means: one value per instance.
    # This is the key distinction from "constant" (one for all) or
    # "uniform" (one per prototype).
    colors = [REGION_COLORS[int(r)] for r in regions]

    color_primvar = UsdGeom.PrimvarsAPI(instancer).CreatePrimvar(
        "displayColor",
        Sdf.ValueTypeNames.Color3fArray,
        UsdGeom.Tokens.varying    # one color per instance
    )
    color_primvar.Set(Vt.Vec3fArray(colors))

    # -------------------------------------------------------------------
    # Positions default value (NOT a time sample)
    # -------------------------------------------------------------------
    # USD LESSON — default vs time sample:
    #   attr.Set(value)        → default value  (no time code, fallback only)
    #   attr.Set(value, frame) → time sample    (stored at a specific frame)
    #
    # If an attribute has ANY time samples in the root layer, USD uses ONLY
    # that layer's time samples for the whole attribute — sublayer time samples
    # are completely ignored for that attribute.
    #
    # By setting a default (no time code), we give the instancer a valid
    # fallback if the anim layer is removed, but we don't block the anim
    # sublayer's 201 time samples from driving the animation.
    restP = data["positions"].astype(np.float32)
    instancer.GetPositionsAttr().Set(to_vec3f_array(restP))   # no frame = default

    # -------------------------------------------------------------------
    # Extent for the instancer (covers full dispersed range)
    # -------------------------------------------------------------------
    disperseP = data["disperseP"].astype(np.float32)
    all_pos   = np.vstack([restP, disperseP])
    bb_min    = Gf.Vec3f(*all_pos.min(axis=0).tolist())
    bb_max    = Gf.Vec3f(*all_pos.max(axis=0).tolist())
    instancer.GetExtentAttr().Set(Vt.Vec3fArray([bb_min, bb_max]))

    # -------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------
    stage.Save()
    size_kb = os.path.getsize(BRAIN_SCENE_USDA) / 1024
    print(f"  Saved: {BRAIN_SCENE_USDA}  ({size_kb:.0f} KB)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(ASSETS_DIR, exist_ok=True)
    os.makedirs(ANIM_DIR,   exist_ok=True)

    # Load baked animation data
    print(f"Loading: {INPUT_NPZ}")
    data = np.load(INPUT_NPZ)
    baked       = data["baked"]        # (F, N, 3)
    frame_start = int(data["frame_start"])
    frame_end   = int(data["frame_end"])
    F, N, _     = baked.shape
    print(f"  {F} frames, {N:,} points\n")

    # Three builds — order matters: mesh first, then anim, then scene
    build_brain_mesh_asset()
    build_instancer_anim(baked, frame_start, frame_end)
    build_scene(data, frame_start, frame_end)

    print(f"\n{'='*50}")
    print("  USD OUTPUT SUMMARY")
    print(f"{'='*50}")
    for path in [BRAIN_MESH_USDA, INSTANCER_ANIM_USDC, BRAIN_SCENE_USDA]:
        size_kb = os.path.getsize(path) / 1024
        print(f"  {os.path.basename(path):<30} {size_kb:>8.0f} KB")

    print(f"\nTo open in usdview:")
    print(f'  usdview "{BRAIN_SCENE_USDA}"')
    print("\nReady for 06_verify.py")


if __name__ == "__main__":
    main()
