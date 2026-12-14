#!/usr/bin/env python3
"""
Reduce STL mesh resolution by decimation and save a new STL.

Examples:
    python reduce_stl_mesh.py \
      /Volumes/sandisk1/data_cache/mountain_mesh_data/big-sky/terrain_mesh_20260224_183343.stl

    python reduce_stl_mesh.py input.stl --reduction 0.85
    python reduce_stl_mesh.py input.stl --target-faces 150000 --output low_res.stl
    python reduce_stl_mesh.py input.stl --target-faces 200000 --repair
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import pyvista as pv
except ModuleNotFoundError as exc:
    if exc.name == "pyvista":
        raise SystemExit(
            "Missing dependency: pyvista\n"
            f"Current interpreter: {sys.executable}\n"
            "Tip: if you use conda, run this script with `python` (not `python3`) "
            "from your activated env, or install pyvista in this interpreter:\n"
            "  python -m pip install pyvista"
        ) from exc
    raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load an STL, reduce mesh resolution, and write a new STL."
    )
    parser.add_argument(
        "input_stl",
        type=Path,
        help="Path to input STL file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output STL path. Defaults to '<input_stem>_lowres.stl' next to input.",
    )
    parser.add_argument(
        "--reduction",
        type=float,
        default=0.8,
        help=(
            "Fraction of faces to remove, from 0.0 to 0.9999. "
            "Default: 0.8 (remove 80 percent of faces)."
        ),
    )
    parser.add_argument(
        "--target-faces",
        type=int,
        default=None,
        help=(
            "Target number of faces in output mesh. "
            "If set, overrides --reduction."
        ),
    )
    parser.add_argument(
        "--allow-boundary-deletion",
        action="store_true",
        help=(
            "Allow decimation to delete boundary vertices. "
            "Off by default to reduce chances of creating open edges."
        ),
    )
    parser.add_argument(
        "--repair",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run cleanup and hole-filling after decimation. "
            "Default: enabled."
        ),
    )
    parser.add_argument(
        "--hole-size",
        type=float,
        default=None,
        help=(
            "Maximum hole size to fill during repair. "
            "Defaults to 2x mesh diagonal when omitted."
        ),
    )
    parser.add_argument(
        "--keep-largest-component",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Keep only the largest connected mesh component after repair. "
            "Default: enabled."
        ),
    )
    parser.add_argument(
        "--make-solid",
        action="store_true",
        help=(
            "Force a closed solid output using voxel remeshing. "
            "Useful when CAD tools reject open terrain surfaces."
        ),
    )
    parser.add_argument(
        "--solid-voxel-size",
        type=float,
        default=None,
        help=(
            "Voxel size for --make-solid. Smaller preserves more detail but uses "
            "more memory/time. Defaults to mesh_diagonal / --solid-voxel-divisions."
        ),
    )
    parser.add_argument(
        "--solid-voxel-divisions",
        type=float,
        default=400.0,
        help=(
            "Controls default voxel size when --solid-voxel-size is omitted. "
            "Default: 400."
        ),
    )
    return parser.parse_args()


def count_open_edges(mesh: pv.PolyData) -> int:
    """Return number of open boundary edges."""
    return int(mesh.n_open_edges)


def repair_mesh(
    mesh: pv.PolyData,
    hole_size: float | None = None,
    keep_largest_component: bool = True,
) -> pv.PolyData:
    """
    Attempt to produce a cleaner, more watertight mesh.

    This is not guaranteed to fix every pathological STL, but it resolves many
    common issues from terrain meshes (open boundaries, tiny disconnected bits,
    inconsistent normals).
    """
    mesh = mesh.extract_surface().triangulate().clean()

    if keep_largest_component:
        conn = mesh.connectivity()
        if "RegionId" in conn.array_names:
            region_ids = conn["RegionId"]
            if region_ids.size > 0:
                counts = {}
                for rid in region_ids:
                    rid_int = int(rid)
                    counts[rid_int] = counts.get(rid_int, 0) + 1
                largest_region = max(counts, key=counts.get)
                mesh = conn.threshold(
                    [largest_region, largest_region], scalars="RegionId"
                )
                mesh = mesh.extract_surface().triangulate().clean()

    if hole_size is None:
        bounds = mesh.bounds
        dx = bounds[1] - bounds[0]
        dy = bounds[3] - bounds[2]
        dz = bounds[5] - bounds[4]
        diagonal = float((dx * dx + dy * dy + dz * dz) ** 0.5)
        hole_size = diagonal * 2.0

    open_before = count_open_edges(mesh)
    if open_before > 0:
        mesh = mesh.fill_holes(hole_size=hole_size)
        mesh = mesh.extract_surface().triangulate().clean()

    mesh = mesh.compute_normals(
        auto_orient_normals=True,
        consistent_normals=True,
        split_vertices=False,
    )
    return mesh


def make_closed_solid(
    mesh: pv.PolyData, voxel_size: float | None, voxel_divisions: float
) -> pv.PolyData:
    """
    Convert a surface mesh into a closed shell using voxel remeshing.

    This sacrifices some geometric fidelity in exchange for CAD-friendly
    watertight output.
    """
    mesh = mesh.extract_surface().triangulate().clean()
    bounds = mesh.bounds
    dx = bounds[1] - bounds[0]
    dy = bounds[3] - bounds[2]
    dz = bounds[5] - bounds[4]
    diagonal = float((dx * dx + dy * dy + dz * dz) ** 0.5)

    if voxel_size is None:
        safe_div = max(float(voxel_divisions), 10.0)
        voxel_size = diagonal / safe_div
    voxel_size = max(float(voxel_size), diagonal / 5000.0)

    vox = pv.voxelize(mesh, density=voxel_size, check_surface=False, enclosed=True)
    solid = vox.extract_surface().triangulate().clean()

    if solid.n_open_edges > 0:
        solid = solid.fill_holes(hole_size=diagonal * 4.0)
        solid = solid.extract_surface().triangulate().clean()

    solid = solid.compute_normals(
        auto_orient_normals=True,
        consistent_normals=True,
        split_vertices=False,
    )
    return solid


def main() -> int:
    args = parse_args()

    input_path = args.input_stl.expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input STL not found: {input_path}")

    output_path = args.output
    if output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_lowres.stl")
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mesh = pv.read(str(input_path))
    mesh = mesh.extract_surface().triangulate()

    original_faces = mesh.n_cells
    if original_faces <= 0:
        raise ValueError(f"Input mesh has no faces: {input_path}")

    if args.target_faces is not None:
        if args.target_faces <= 0:
            raise ValueError("--target-faces must be > 0")
        if args.target_faces >= original_faces:
            reduction = 0.0
        else:
            reduction = 1.0 - (args.target_faces / float(original_faces))
    else:
        reduction = args.reduction

    # Allow very aggressive reductions when target-faces is low.
    reduction = max(0.0, min(float(reduction), 0.9999))

    reduced = mesh.decimate_pro(
        reduction=reduction,
        preserve_topology=True,
        boundary_vertex_deletion=args.allow_boundary_deletion,
    )
    reduced = reduced.extract_surface().triangulate()

    open_edges_before_repair = count_open_edges(reduced)

    if args.repair:
        reduced = repair_mesh(
            reduced,
            hole_size=args.hole_size,
            keep_largest_component=args.keep_largest_component,
        )

    open_edges_after_repair = count_open_edges(reduced)

    if args.make_solid:
        reduced = make_closed_solid(
            reduced,
            voxel_size=args.solid_voxel_size,
            voxel_divisions=args.solid_voxel_divisions,
        )

    open_edges_final = count_open_edges(reduced)

    reduced.save(str(output_path))

    print(f"Input STL:  {input_path}")
    print(f"Output STL: {output_path}")
    print(f"Faces:      {original_faces} -> {reduced.n_cells}")
    print(f"Reduction:  {reduction:.4f}")
    print(f"Open edges: {open_edges_before_repair} -> {open_edges_after_repair} -> {open_edges_final}")
    if open_edges_final > 0:
        print(
            "Warning: mesh still has open boundaries. "
            "Try lower reduction, disable boundary deletion, or increase --hole-size."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
