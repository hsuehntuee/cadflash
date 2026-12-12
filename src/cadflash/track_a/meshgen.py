"""Exact target meshes for the mesh benchmark ``a_mesh_v1`` (decision 0013).

``make_mesh_sample(seed, family, variant)`` takes the generator's ground-truth program and builds
its exact kernel mesh, then applies the variant:

- ``clean``: the kernel mesh as is (axis-aligned, in the program's frame);
- ``rotated``: a seeded uniformly random proper rotation ``R`` about the origin;
  ``mesh.vertices = clean.vertices @ R.T`` (that is, ``p = R @ p_clean``);
- ``noisy``: two midpoint subdivisions (each triangle into four), then Gaussian noise on every
  vertex coordinate with sigma = 0.1% of the bounding-box diagonal.

Tessellation variants of ``a_mesh_v2`` (decision 0020); the three above are unchanged:

- ``coarse``: the kernel mesh with 16-segment circles (and 4-segment corner arcs) instead of 96;
- ``dense``: the clean mesh after ``k`` midpoint subdivisions, ``k`` chosen so the triangle count
  is closest to 200,000 (in ratio); the surface is unchanged;
- ``holes``: the clean mesh with 2% of its faces deleted at random (not watertight: the input a
  front end has to repair);
- ``multi``: two bodies in one file: the part and a copy of it moved along +x by its width plus
  a gap of ``max(5 mm, 20% of the width)``. ``program`` is the two-body ground truth (through-all
  holes are written with explicit ends so that each copy only cuts its own body).

Deterministic for a given (seed, family, variant): the random stream is seeded with all three.

M4 adds the variant ``revolve`` (contract K22), accepted by :func:`make_mesh_sample` but not in
``VARIANTS`` (so a run of the seven variants is unchanged): the part of
``generator.generate_revolve`` (the family with exactly one revolve), as clean as ``clean``.
``VARIANTS_M4`` lists the eight.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .generator import FAMILIES, generate

__all__ = ["VARIANTS", "VARIANTS_V1", "VARIANTS_M4", "REVOLVE_VARIANT", "NOISE_FRAC", "translate_program",
           "explicit_holes", "MeshSample", "make_mesh_sample", "random_rotation"]

VARIANTS_V1 = ("clean", "rotated", "noisy")  # a_mesh_v1, frozen (decision 0020)
VARIANTS = VARIANTS_V1 + ("coarse", "dense", "holes", "multi")  # a_mesh_v2
REVOLVE_VARIANT = "revolve"  # M4: one revolve per part (generator.generate_revolve)
VARIANTS_M4 = VARIANTS + (REVOLVE_VARIANT,)
NOISE_FRAC = 0.001
COARSE_SEGMENTS = 16
DENSE_TARGET = 200_000
HOLES_FRAC = 0.02


@dataclass
class MeshSample:
    mesh: object  # trimesh.Trimesh
    program: list
    family: str
    seed: int
    variant: str
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))  # applied to the clean mesh
    noise_sigma: float = 0.0  # mm, 0 unless variant == "noisy"


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniformly random proper rotation (det +1) from a unit quaternion."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return R


def explicit_holes(program, margin: float = 1.0) -> list:
    """The same program with every through-all hole given explicit ends (the extent of the add
    extrudes plus ``margin``), so the solid does not depend on what else is in the scene."""
    from ..core.dsl import Action
    from .generator import program_bounds
    from .ops import PLANE_AXES

    lo, hi = program_bounds(program)
    out = []
    for a in program:
        if a.op == "hole" and (a.params.get("z0") is None or a.params.get("z1") is None):
            na = PLANE_AXES[a.params["plane"]][2]
            a = Action("hole", {**a.params, "z0": float(lo[na] - margin), "z1": float(hi[na] + margin)})
        out.append(a)
    return out


def translate_program(program, offset, step_offset: int = 0) -> list:
    """The program moved by ``offset`` (x, y, z) in mm; fillet step references are shifted by
    ``step_offset`` (for a copy appended after ``step_offset`` steps)."""
    import copy

    from ..core.dsl import Action
    from .ops import PLANE_AXES

    off = np.asarray(offset, dtype=np.float64)
    out = []
    for a in program:
        if a.op == "fillet":
            out.append(Action("fillet", {**a.params, "step": int(a.params["step"]) + int(step_offset)}))
            continue
        if a.op == "revolve":
            from .ops import REVOLVE_PLANE

            p = copy.deepcopy(a.params)
            ua, va, na = PLANE_AXES[REVOLVE_PLANE[p["axis"]]]
            p["cx"], p["cy"] = float(p["cx"]) + float(off[ua]), float(p["cy"]) + float(off[va])
            p["profile"] = [[float(r), float(h) + float(off[na])] for r, h in p["profile"]]
            out.append(Action("revolve", p))
            continue
        if a.op not in ("extrude", "hole"):
            out.append(a)
            continue
        p = copy.deepcopy(a.params)
        ua, va, na = PLANE_AXES[p["plane"]]
        du, dv, dn = float(off[ua]), float(off[va]), float(off[na])
        if a.op == "hole":
            p["cx"], p["cy"] = float(p["cx"]) + du, float(p["cy"]) + dv
        else:
            pr = p["profile"]
            if pr["type"] == "polygon":
                pr["points"] = [[float(u) + du, float(v) + dv] for u, v in pr["points"]]
            else:
                pr["cx"], pr["cy"] = float(pr["cx"]) + du, float(pr["cy"]) + dv
        if p.get("z0") is not None:
            p["z0"] = float(p["z0"]) + dn
        if p.get("z1") is not None:
            p["z1"] = float(p["z1"]) + dn
        out.append(Action(a.op, p))
    return out


def make_mesh_sample(seed: int, family: str | None = None, variant: str = "clean") -> MeshSample:
    import trimesh

    from .mesh_kernel import program_to_trimesh

    if variant not in VARIANTS_M4:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS_M4}")
    if variant == REVOLVE_VARIANT:
        from .generator import generate_revolve

        smp = generate_revolve(seed, family)
        return MeshSample(mesh=program_to_trimesh(smp.program), program=list(smp.program), family=smp.family,
                          seed=int(seed), variant=variant)
    smp = generate(seed, family)
    family = smp.family
    program = list(smp.program)
    rng = np.random.default_rng([int(seed), FAMILIES.index(family), VARIANTS.index(variant), 1300])
    R = np.eye(3)
    sigma = 0.0
    if variant == "coarse":
        mesh = program_to_trimesh(smp.program, segments=COARSE_SEGMENTS)
    else:
        mesh = program_to_trimesh(smp.program)
    if variant == "rotated":
        R = random_rotation(rng)
        mesh = trimesh.Trimesh(vertices=mesh.vertices @ R.T, faces=mesh.faces.copy(), process=False)
    elif variant == "noisy":
        v, f = mesh.vertices, mesh.faces
        for _ in range(2):
            v, f = trimesh.remesh.subdivide(v, f)
        sigma = NOISE_FRAC * float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
        v = v + rng.normal(scale=sigma, size=v.shape)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    elif variant == "dense":
        n = len(mesh.faces)
        k = int(np.argmin([abs(np.log(n * 4.0 ** j / DENSE_TARGET)) for j in range(10)]))
        v, f = mesh.vertices, mesh.faces
        for _ in range(k):
            v, f = trimesh.remesh.subdivide(v, f)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    elif variant == "holes":
        n = len(mesh.faces)
        drop = rng.choice(n, size=max(1, int(round(HOLES_FRAC * n))), replace=False)
        keep = np.ones(n, dtype=bool)
        keep[drop] = False
        mesh = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces[keep], process=False)
    elif variant == "multi":
        lo, hi = mesh.bounds
        width = float(hi[0] - lo[0])
        offset = np.array([width + max(5.0, 0.2 * width), 0.0, 0.0])
        base = explicit_holes(program)
        program = base + translate_program(base, offset, step_offset=len(base))
        v = np.concatenate([mesh.vertices, mesh.vertices + offset])
        f = np.concatenate([mesh.faces, mesh.faces + len(mesh.vertices)])
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    return MeshSample(mesh=mesh, program=program, family=family, seed=int(seed), variant=variant,
                      rotation=R, noise_sigma=sigma)
