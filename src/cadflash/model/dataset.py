"""Ranker data: decisions with their candidates, features and verified gains.

Sources (decision 0028):

- generated parts (``track_a.generator``, seeds 1000 and above for training; seeds 0-7 are only
  ever used for reporting);
- accepted user programs and their **augmentations**: :func:`jitter_program` changes sizes by up
  to +/-20%, moves features by a fraction of their own size and drops a feature now and then; the
  result is rebuilt as an exact mesh with ``mesh_kernel.program_to_trimesh`` and run through the
  search again, so a handful of parts gives many decisions;
- any mesh (a real dev file, a user's STL).

A decision is stored as the feature matrix of its add/cut candidates
(:func:`cadflash.model.ranker.candidate_features`), their verified gains (NaN for a candidate the
search did not verify), their priors and the index of the candidate the search chose (``-1`` when
it chose none, e.g. a stop). Decisions are recorded through the ranker hook of contract K7 (see
``cadflash.model.record``), so a decision holds every candidate a ranker scores at run time.
:class:`DecisionSet` keeps them as flat arrays with offsets and saves to ``.npz``.
numpy/stdlib (+ Track A) only.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ranker import N_FEATURES, candidate_features

__all__ = ["DecisionSet", "jitter_program", "check_program_mesh", "augment_program", "generated_programs",
           "decisions_from_episode", "collect", "noisy_mesh"]

SIZE_JITTER = 0.2
POS_JITTER = 0.1  # of the feature's own size
DROP_P = 0.3


# ---------------------------------------------------------------- augmentation

def _q(x: float, step: float = 0.01) -> float:
    return round(round(float(x) / step) * step, 4)


def _scale(rng, frac=SIZE_JITTER) -> float:
    return float(rng.uniform(1.0 - frac, 1.0 + frac))


def _jitter_profile(prof: dict, rng) -> dict:
    p = copy.deepcopy(prof)
    t = p.get("type")
    if t == "rect":
        w, h = float(p["w"]) * _scale(rng), float(p["h"]) * _scale(rng)
        p["cx"] = _q(float(p["cx"]) + rng.uniform(-POS_JITTER, POS_JITTER) * w)
        p["cy"] = _q(float(p["cy"]) + rng.uniform(-POS_JITTER, POS_JITTER) * h)
        p["w"], p["h"] = max(_q(w), 0.1), max(_q(h), 0.1)
        if p.get("corner_r"):
            p["corner_r"] = _q(float(p["corner_r"]) * _scale(rng))
    elif t == "circle":
        r = float(p["r"]) * _scale(rng)
        p["cx"] = _q(float(p["cx"]) + rng.uniform(-POS_JITTER, POS_JITTER) * r)
        p["cy"] = _q(float(p["cy"]) + rng.uniform(-POS_JITTER, POS_JITTER) * r)
        p["r"] = max(_q(r), 0.05)
    elif t == "polygon":
        pts = np.asarray(p["points"], float)
        c = pts.mean(axis=0)
        sx, sy = _scale(rng), _scale(rng)  # an axis scaling keeps a simple polygon simple
        size = pts.max(axis=0) - pts.min(axis=0)
        d = rng.uniform(-POS_JITTER, POS_JITTER, 2) * size
        new = (pts - c) * [sx, sy] + c + d
        p["points"] = [[_q(x), _q(y)] for x, y in new]
        if p.get("corner_r"):
            p["corner_r"] = _q(float(p["corner_r"]) * _scale(rng))
    return p


def _normal_maps(program, rng) -> dict:
    """Per normal axis, a monotone map of the slab ends: the sorted distinct ``z0``/``z1`` values
    of all extrudes (and blind holes) on that axis keep their order and their coincidences (a
    boss that sits on a plate still sits on it) while each gap between them is scaled by
    U(0.8, 1.2)."""
    from ..track_a.ops import PLANE_AXES

    vals: dict = {}
    for a in program:
        p = a.params
        if a.op in ("extrude", "hole") and "z0" in p and "z1" in p:
            na = PLANE_AXES[p["plane"]][2]
            vals.setdefault(na, set()).update((float(p["z0"]), float(p["z1"])))
    maps = {}
    for na, vs in vals.items():
        xs = sorted(vs)
        ys = [xs[0]]
        for lo, hi in zip(xs, xs[1:]):
            ys.append(ys[-1] + (hi - lo) * _scale(rng))
        maps[na] = dict(zip(xs, ys))
    return maps


def _jitter_action(a, rng, maps: dict):
    from ..core.dsl import Action
    from ..track_a.ops import PLANE_AXES

    p = copy.deepcopy(a.params)
    if a.op in ("extrude", "hole") and "z0" in p and "z1" in p:
        m = maps.get(PLANE_AXES[p["plane"]][2], {})
        z0, z1 = m.get(float(p["z0"]), float(p["z0"])), m.get(float(p["z1"]), float(p["z1"]))
        p["z0"], p["z1"] = _q(z0), _q(max(z1, z0 + 0.1))
    if a.op == "extrude":
        p["profile"] = _jitter_profile(p["profile"], rng)
    elif a.op == "hole":
        r = float(p["r"]) * _scale(rng)
        p["cx"] = _q(float(p["cx"]) + rng.uniform(-POS_JITTER, POS_JITTER) * r)
        p["cy"] = _q(float(p["cy"]) + rng.uniform(-POS_JITTER, POS_JITTER) * r)
        p["r"] = max(_q(r), 0.05)
    elif a.op == "fillet":
        p["r"] = max(_q(float(p["r"]) * _scale(rng)), 0.05)
    return Action(a.op, p)


def _drop(program: list, i: int) -> list:
    """Program without step ``i`` (and without fillets of it); fillet steps renumbered."""
    from ..core.dsl import Action

    gone = {i} | {j for j, a in enumerate(program) if a.op == "fillet" and int(a.params["step"]) == i}
    new_index = {}
    out = []
    for j, a in enumerate(program):
        if j in gone:
            continue
        new_index[j] = len(out)
        out.append(a)
    fixed = []
    for a in out:
        if a.op == "fillet":
            s = int(a.params["step"])
            if s not in new_index:
                continue
            a = Action("fillet", dict(a.params, step=new_index[s]))
        fixed.append(a)
    return fixed


def jitter_program(program, rng, drop_p: float = DROP_P) -> list:
    """One random variant of a program (one attempt; it may be invalid: see
    :func:`check_program_mesh`). Sizes x U(0.8, 1.2) (slab ends through :func:`_normal_maps`),
    positions +/-10% of the feature's size, and with probability ``drop_p`` one feature other than the first is dropped."""
    from ..core.dsl import Action

    prog = [a if isinstance(a, Action) else Action.from_dict(a) for a in program]
    maps = _normal_maps(prog, rng)
    prog = [_jitter_action(a, rng, maps) for a in prog]
    droppable = [i for i, a in enumerate(prog) if i > 0 and a.op != "stop"]
    if droppable and rng.uniform() < drop_p:
        prog = _drop(prog, int(rng.choice(droppable)))
    return prog


def check_program_mesh(program):
    """``(mesh, reason)``: the exact kernel mesh when the program is valid and its solid is one
    non-empty watertight body, else ``(None, reason)``."""
    from ..track_a.mesh_kernel import manifold_to_trimesh, program_to_manifold
    from ..track_a.ops import REGISTRY

    try:
        for a in program:
            REGISTRY.validate(a)
        solid = program_to_manifold(program)
    except Exception as e:  # invalid parameters, a fillet on the wrong step, kernel errors
        return None, f"invalid: {type(e).__name__}: {e}"
    if solid.is_empty() or solid.volume() <= 0:
        return None, "empty solid"
    try:
        n_bodies = len(solid.decompose())
    except Exception:
        n_bodies = 1
    if n_bodies != 1:
        return None, f"{n_bodies} bodies"
    mesh = manifold_to_trimesh(solid)
    if len(mesh.faces) == 0 or not mesh.is_watertight:
        return None, "mesh not watertight"
    return mesh, None


def augment_program(program, rng, tries: int = 8):
    """A valid jittered variant ``(program, mesh)`` or ``None`` after ``tries`` attempts."""
    for _ in range(tries):
        p = jitter_program(program, rng)
        mesh, _ = check_program_mesh(p)
        if mesh is not None:
            return p, mesh
    return None


def noisy_mesh(mesh, rng, frac: float = 0.001):
    """Two midpoint subdivisions and Gaussian vertex noise (sigma = ``frac`` x diagonal), as the
    benchmark's ``noisy`` variant."""
    import trimesh

    v, f = mesh.vertices, mesh.faces
    for _ in range(2):
        v, f = trimesh.remesh.subdivide(v, f)
    sigma = frac * float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    v = v + rng.normal(scale=sigma, size=v.shape)
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def generated_programs(seeds):
    """``(name, program)`` of generator parts (family = seed mod 6)."""
    from ..track_a.generator import generate

    for s in seeds:
        smp = generate(int(s))
        yield f"{smp.family}_s{s}", list(smp.program)


# ---------------------------------------------------------------- decisions

@dataclass
class DecisionSet:
    X: np.ndarray = field(default_factory=lambda: np.zeros((0, N_FEATURES), np.float32))
    gain: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    prior: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    offsets: np.ndarray = field(default_factory=lambda: np.zeros(1, np.int64))  # decision d: rows offsets[d]:offsets[d+1]
    chosen: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # index within the decision, -1 none
    group: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # part index per decision
    parts: list = field(default_factory=list)  # part names

    @property
    def n_decisions(self) -> int:
        return len(self.chosen)

    @property
    def n_candidates(self) -> int:
        return int(self.X.shape[0])

    def decision(self, d: int):
        a, b = int(self.offsets[d]), int(self.offsets[d + 1])
        return self.X[a:b], self.gain[a:b], self.prior[a:b], int(self.chosen[d])

    def subset(self, decisions) -> "DecisionSet":
        out = _Builder()
        for d in decisions:
            X, g, p, c = self.decision(int(d))
            out.add(self.parts[int(self.group[d])], X, g, p, c)
        return out.build()

    def extend(self, other: "DecisionSet") -> "DecisionSet":
        b = _Builder()
        for ds in (self, other):
            for d in range(ds.n_decisions):
                X, g, p, c = ds.decision(d)
                b.add(ds.parts[int(ds.group[d])], X, g, p, c)
        return b.build()

    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as fh:
            np.savez_compressed(fh, X=self.X, gain=self.gain, prior=self.prior, offsets=self.offsets,
                                chosen=self.chosen, group=self.group, parts=np.array(self.parts, dtype=str))
        return p

    @staticmethod
    def load(path) -> "DecisionSet":
        with np.load(Path(path), allow_pickle=False) as z:
            return DecisionSet(z["X"], z["gain"], z["prior"], z["offsets"], z["chosen"], z["group"],
                               [str(s) for s in z["parts"]])


class _Builder:
    def __init__(self):
        self.X, self.g, self.p, self.off, self.c, self.grp, self.parts = [], [], [], [0], [], [], []
        self._pi: dict = {}

    def add(self, part: str, X, g, p, c):
        if part not in self._pi:
            self._pi[part] = len(self.parts)
            self.parts.append(part)
        self.X.append(np.asarray(X, np.float32))
        self.g.append(np.asarray(g, np.float32))
        self.p.append(np.asarray(p, np.float32))
        self.off.append(self.off[-1] + len(X))
        self.c.append(int(c))
        self.grp.append(self._pi[part])

    def build(self) -> DecisionSet:
        if not self.X:
            return DecisionSet()
        return DecisionSet(np.concatenate(self.X), np.concatenate(self.g), np.concatenate(self.p),
                           np.asarray(self.off, np.int64), np.asarray(self.c, np.int64),
                           np.asarray(self.grp, np.int64), list(self.parts))


def decisions_from_episode(ep, min_candidates: int = 2):
    """``[(X, gains, priors, chosen)]`` of an EpisodeRecord's decisions with enough candidates.

    A decision recorded through the ranker hook (``pool``) gives every candidate the ranker sees
    at run time; its unverified candidates have the gain NaN. Otherwise the verified candidates."""
    out = []
    for d in ep.decisions:
        if d.pool is not None:
            cands, chosen = d.pool, d.pool_chosen
        else:
            cands, chosen = d.candidates, d.chosen
        if len(cands) < min_candidates:
            continue
        X = candidate_features(d.obs, [{"action": c["action"], "meta": c["meta"]} for c in cands])
        g = np.array([c["gain"] for c in cands], np.float32)
        p = np.array([float(c["meta"].get("prior", 0.0)) for c in cands], np.float32)
        out.append((X, g, p, -1 if chosen is None else int(chosen)))
    return out


def collect(items, *, res: int = 64, max_steps: int = 32, pool: bool = True, log=None) -> DecisionSet:
    """Run the recording search on ``(name, mesh_or_path)`` items and gather their decisions
    (``pool``: through the ranker hook, so unverified candidates are included)."""
    from .record import run_episode

    b = _Builder()
    for name, mesh in items:
        try:
            ep = run_episode(mesh, res=res, max_steps=max_steps, pool=pool)
        except Exception as e:
            if log:
                log(f"  {name}: run failed ({type(e).__name__}: {e})")
            continue
        for X, g, p, c in decisions_from_episode(ep):
            b.add(name, X, g, p, c)
    return b.build()


def augmented_items(programs, n_aug: int, rng, noisy_frac: float = 0.3):
    """``(name, mesh)`` of each program's own exact mesh and ``n_aug`` valid jitters; a share
    ``noisy_frac`` of the jitters get the benchmark's noise."""
    for name, prog in programs:
        mesh, why = check_program_mesh(prog)
        if mesh is not None:
            yield name, mesh
        for j in range(n_aug):
            r = augment_program(prog, rng)
            if r is None:
                continue
            _, m = r
            if rng.uniform() < noisy_frac:
                m = noisy_mesh(m, rng)
            yield f"{name}_aug{j}", m


def _isfinite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)
