"""Exact target meshes for the mesh benchmark ``a_mesh_v1`` (decision 0013).

``make_mesh_sample(seed, family, variant)`` takes the generator's ground-truth program and builds
its exact kernel mesh, then applies the variant:

- ``clean``: the kernel mesh as is (axis-aligned, in the program's frame);
- ``rotated``: a seeded uniformly random proper rotation ``R`` about the origin;
  ``mesh.vertices = clean.vertices @ R.T`` (that is, ``p = R @ p_clean``);
- ``noisy``: two midpoint subdivisions (each triangle into four), then Gaussian noise on every
  vertex coordinate with sigma = 0.1% of the bounding-box diagonal.

Deterministic for a given (seed, family, variant): the random stream is seeded with all three.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .generator import FAMILIES, generate

__all__ = ["VARIANTS", "NOISE_FRAC", "MeshSample", "make_mesh_sample", "random_rotation"]

VARIANTS = ("clean", "rotated", "noisy")
NOISE_FRAC = 0.001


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


def make_mesh_sample(seed: int, family: str | None = None, variant: str = "clean") -> MeshSample:
    import trimesh

    from .mesh_kernel import program_to_trimesh

    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    smp = generate(seed, family)
    family = smp.family
    mesh = program_to_trimesh(smp.program)
    rng = np.random.default_rng([int(seed), FAMILIES.index(family), VARIANTS.index(variant), 1300])
    R = np.eye(3)
    sigma = 0.0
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
    return MeshSample(mesh=mesh, program=list(smp.program), family=family, seed=int(seed), variant=variant,
                      rotation=R, noise_sigma=sigma)
