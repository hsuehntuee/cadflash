"""What the flush-cut change of the exact kernel does to finished programs (decision 0054 item 5,
checked in M4 phase 0, decision 0055).

    python tools/check_flush_cut.py RUNS_FOLDER [RUNS_FOLDER ...] [--json OUT.json]

Each RUNS_FOLDER holds one sub-folder per part with a ``program.json`` (the output folders of
``bench_real.py`` and of ``bench_mesh.py --keep``). Every program is built twice with
``mesh_kernel.program_to_manifold``: as the kernel is now, and with ``_flush_cut_tool`` replaced
by the plain prism it was before the change. Reported per program: cut extrudes, cuts the change
touches (the grown tool differs from the plain prism), volume both ways, the volume of the
symmetric difference, and surface area and triangle count both ways (a zero-thickness lid shows
as extra area with no volume). Reads programs only; runs no search and opens no input mesh.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _plain(mk):
    def tool(a, extent, segments, margin: float = 1.0):
        return mk.action_to_manifold(a, None, segments, extent=extent)

    return tool


def check(program, mk) -> dict:
    from cadflash.core.dsl import Action

    acts = [a if isinstance(a, Action) else Action.from_dict(a) for a in program]
    new_tool = mk._flush_cut_tool
    touched = 0
    cuts = 0
    state = (mk._require().Manifold(), None)
    for a in mk.resolve_fillets(acts):
        if a is None:
            continue
        if a.op == "extrude" and a.params["mode"] != "add" and state[1] is not None:
            cuts += 1
            grown = new_tool(a, state[1], mk.DEFAULT_SEGMENTS)
            plain = mk.action_to_manifold(a, None, mk.DEFAULT_SEGMENTS, extent=state[1])
            if grown is not None and plain is not None and abs(grown.volume() - plain.volume()) > 1e-9:
                touched += 1
        state = mk._apply_action(state, a, mk.DEFAULT_SEGMENTS)
    s_new = state[0]
    try:
        mk._flush_cut_tool = _plain(mk)
        s_old = mk.program_to_manifold(acts)
    finally:
        mk._flush_cut_tool = new_tool
    v_new, v_old = float(s_new.volume()), float(s_old.volume())
    sym = float((s_new - s_old).volume()) + float((s_old - s_new).volume())
    return {"ops": len(acts), "cut_extrudes": cuts, "cuts_touched": touched,
            "volume_new": v_new, "volume_old": v_old, "volume_diff": v_new - v_old, "sym_diff_volume": sym,
            "area_new": float(s_new.surface_area()), "area_old": float(s_old.surface_area()),
            "triangles_new": int(s_new.num_tri()), "triangles_old": int(s_old.num_tri()),
            "bodies_new": len(s_new.decompose()), "bodies_old": len(s_old.decompose())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    from cadflash.track_a import mesh_kernel as mk

    rows = {}
    for folder in args.folders:
        for prog in sorted(Path(folder).glob("*/program.json")):
            name = f"{Path(folder).name}/{prog.parent.name}"
            try:
                rows[name] = check(json.loads(prog.read_text(encoding="utf-8")), mk)
            except Exception as e:  # a program the kernel cannot build is reported, not hidden
                rows[name] = {"error": f"{type(e).__name__}: {e}"[:200]}
    ok = [r for r in rows.values() if "error" not in r]
    touched = [n for n, r in rows.items() if r.get("cuts_touched")]
    lids = [n for n, r in rows.items() if "error" not in r and r["area_old"] - r["area_new"] > 1e-6 * max(1.0, r["area_new"])]
    vol = max((abs(r["volume_diff"]) / max(r["volume_old"], 1e-12) for r in ok), default=0.0)
    sym = max((r["sym_diff_volume"] / max(r["volume_old"], 1e-12) for r in ok), default=0.0)
    bodies = [n for n, r in rows.items() if "error" not in r and r["bodies_new"] != r["bodies_old"]]
    print(f"programs: {len(rows)} ({len(rows) - len(ok)} could not be built)")
    print(f"programs with a cut the change touches: {len(touched)}; cuts touched: "
          f"{sum(r['cuts_touched'] for r in ok)} of {sum(r['cut_extrudes'] for r in ok)} cut extrudes")
    print(f"largest relative volume difference: {vol:.3e}; largest symmetric difference / volume: {sym:.3e}")
    print(f"programs that lose surface area with no volume (a lid removed): {len(lids)}")
    for n in lids:
        r = rows[n]
        print(f"  {n}: area {r['area_old']:.3f} -> {r['area_new']:.3f} mm2, triangles {r['triangles_old']} -> "
              f"{r['triangles_new']}, bodies {r['bodies_old']} -> {r['bodies_new']}")
    print(f"programs whose body count changes: {len(bodies)} {bodies if bodies else ''}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
