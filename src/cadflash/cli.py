"""cadflash command line: ``cadflash demo|gen|ui|share|reel|showcase|validate`` plus the commands each track registers
(Track A: converting a mesh, editing a result's parameters, learning a profile; Track B: sketches)."""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

TRACKS = ("track_a", "track_b")


def available_tracks() -> dict:
    """Map track letter -> imported cli module, for tracks that import cleanly."""
    found = {}
    for name in TRACKS:
        try:
            mod = importlib.import_module(f"cadflash.{name}.cli")
        except ImportError:
            continue
        except Exception as e:  # a broken track must not take the whole CLI down
            print(f"warning: cadflash.{name} failed to load: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        found[name[-1]] = mod
    return found


def _primary_value(metrics: dict):
    for k in ("iou", "coverage", "f1"):
        if k in metrics:
            return k, metrics[k]
    for k, v in metrics.items():
        if isinstance(v, (int, float)):
            return k, v
    return "-", None


def step_rows(events: list[dict]) -> list[dict]:
    rows: dict[int, dict] = {}
    for ev in events:
        s = ev["step"]
        if s < 0:
            continue
        d = ev["data"]
        r = rows.setdefault(s, {"step": s, "label": "", "conf": None, "metric": None, "metric_name": "-",
                                "decide_ms": None, "exec_ms": None, "reverted": False, "fallback": False})
        if ev["type"] == "decision.chosen":
            r["label"] = d.get("label", "")
            r["conf"] = d.get("confidence")
            r["decide_ms"] = d.get("ms")
            r["fallback"] = bool((d.get("meta") or {}).get("fallback"))
        elif ev["type"] == "exec.applied":
            r["exec_ms"] = d.get("ms")
        elif ev["type"] == "verify.metrics":
            r["metric_name"], r["metric"] = _primary_value(d.get("metrics", {}))
        elif ev["type"] == "exec.reverted":
            r["reverted"] = True
    return [rows[k] for k in sorted(rows)]


def _f(x, fmt):
    return format(x, fmt) if isinstance(x, (int, float)) else "-"


def print_run(res: dict, out=None) -> None:
    from .core.events import read_trace

    out = out or sys.stdout
    trace = res.get("trace")
    events = read_trace(trace) if trace and Path(trace).exists() else []
    rows = step_rows(events)
    mname = next((r["metric_name"] for r in rows if r["metric_name"] != "-"), "metric")
    print(f"{'step':>4}  {'action':<46} {'conf':>5} {mname:>8} {'decide ms':>10} {'exec ms':>8}", file=out)
    for r in rows:
        label = r["label"] + (" [reverted]" if r["reverted"] else "") + (" [fallback]" if r["fallback"] else "")
        print(f"{r['step']:>4}  {label[:46]:<46} {_f(r['conf'], '5.2f'):>5} {_f(r['metric'], '8.4f'):>8} "
              f"{_f(r['decide_ms'], '10.2f'):>10} {_f(r['exec_ms'], '8.2f'):>8}", file=out)
    t = res.get("timing", {})

    def s(k):
        return t.get(k, {}).get("sum", 0.0)

    _, final = _primary_value(res.get("metrics", {}))
    print(f"status={res.get('status')} steps={res.get('steps')} {mname}={_f(final, '.4f')} | "
          f"observe {s('observe_ms'):.1f} ms, decide {s('decide_ms'):.1f} ms, exec {s('exec_ms'):.1f} ms, "
          f"verify {s('verify_ms'):.1f} ms, loop total {s('total_ms'):.1f} ms", file=out)
    if res.get("outputs"):
        print("outputs: " + ", ".join(f"{k}={v}" for k, v in res["outputs"].items()), file=out)
    if trace:
        print(f"trace: {trace}", file=out)


# ---------------------------------------------------------------- commands

def cmd_demo(args) -> int:
    tracks = available_tracks()
    which = list(tracks) if args.track == "all" else [args.track]
    rc = 0
    for t in which:
        if t not in tracks:
            print(f"track {t} is not available (its module failed to import)", file=sys.stderr)
            rc = 1
            continue
        out_dir = Path(args.out) / f"{t}-{args.seed}"
        print(f"== demo {t}  seed {args.seed}  policy {args.policy}  -> {out_dir}")
        kw = {}
        if args.family is not None:
            kw["family"] = args.family
        if args.level is not None:
            if t != "b":
                print("--level applies to track b only (sketch degradation level)", file=sys.stderr)
                rc = 2
                continue
            kw["level"] = args.level
        try:
            res = tracks[t].run_demo(args.seed, out_dir, args.policy, **kw)
        except ValueError as e:  # e.g. a policy name the track does not know
            print(f"demo {t}: {e}", file=sys.stderr)
            rc = 2
            continue
        res = dict(res)
        res.setdefault("trace", str(out_dir / "trace.jsonl"))
        print_run(res)
        if res.get("status") == "failed":
            rc = 1
    return rc


def cmd_gen(args) -> int:
    if args.track == "b":
        tracks = available_tracks()
        mod = tracks.get("b")
        fn = getattr(mod, "gen", None) if mod else None
        if fn is None:
            print("track b does not provide a generator command", file=sys.stderr)
            return 1
        fn(args.n, args.out)
        return 0
    import json

    import numpy as np

    from .core.dsl import program_to_json
    from .track_a.codegen_cq import program_to_cadquery
    from .track_a.generator import generate
    from .track_a.voxelize import grid_to_blocky_mesh

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for i in range(args.n):
        seed = args.seed + i
        smp = generate(seed, args.family)
        d = out / f"{smp.family}-{seed:05d}"
        d.mkdir(exist_ok=True)
        (d / "program.json").write_text(program_to_json(smp.program), encoding="utf-8")
        (d / "model.py").write_text(program_to_cadquery(smp.program), encoding="utf-8")
        np.savez_compressed(d / "target.npz", grid=np.packbits(smp.target_grid), shape=smp.target_grid.shape,
                            origin=smp.origin, pitch=smp.pitch)
        grid_to_blocky_mesh(smp.target_grid, smp.origin, smp.pitch).export(str(d / "target.stl"))
        index.append({"dir": d.name, "family": smp.family, "seed": seed, "ops": len(smp.program)})
        print(f"{d}  {smp.family}  {len(smp.program)} ops")
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return 0


def cmd_ui(args) -> int:
    from .ui.server import serve

    if args.trace and not Path(args.trace).is_file():
        print(f"no such trace: {args.trace}", file=sys.stderr)
        return 1
    serve(args.trace, port=args.port, open_browser=not args.no_browser, out_dir=args.out)
    return 0


def cmd_share(args) -> int:
    from .ui.share import write_share_html

    if not Path(args.trace).is_file():
        print(f"no such trace: {args.trace}", file=sys.stderr)
        return 1
    out = args.out or str(Path(args.trace).with_name("replay.html"))
    size = write_share_html(args.trace, out, compress=not args.no_compress)
    print(f"wrote {out} ({size / 1024:.0f} KB); open it in a browser, no server needed")
    return 0


def cmd_reel(args) -> int:
    from .ui.reel import MAX_EMBEDDED, build_reel, embedded_size, write_reel

    try:
        reel = build_reel(args.run_dir, name=args.name, title=args.title, credit=args.credit, license=args.license,
                          url=args.url, sweeps=False if args.no_sweep else (args.sweep or "auto"))
    except (ValueError, RuntimeError, OSError) as e:
        print(f"reel: {e}", file=sys.stderr)
        return 1
    emb = embedded_size(reel)
    what = (f"{len(reel['steps'])} steps, {len(reel['edit']['sweeps'])} sweeps" if reel["kind"] == "mesh"
            else f"{len(reel['events'])} events")
    if emb > MAX_EMBEDDED and not args.allow_large:
        print(f"reel: {emb:,} bytes embedded (gzip + base64) is over the {MAX_EMBEDDED:,} byte limit; "
              "nothing written (pass --allow-large to write it anyway, or --no-sweep)", file=sys.stderr)
        return 1
    n = write_reel(reel, args.out)
    print(f"wrote {Path(args.out).name}: {reel['kind']} reel {reel['name']!r}, {what}; "
          f"{n:,} bytes plain, {emb:,} bytes embedded")
    return 0


def cmd_showcase(args) -> int:
    from .ui.reel import build_reel, read_reel
    from .ui.showcase import write_showcase_html

    reels = []
    try:
        for item in args.inputs:
            p = Path(item)
            if p.is_file() and p.name.endswith(".json"):
                reels.append(read_reel(p))
            elif p.exists():
                reels.append(build_reel(p))
            else:
                raise ValueError(f"no such run folder or reel: {item}")
        size = write_showcase_html(reels, args.out, title=args.title)
    except (ValueError, RuntimeError, OSError) as e:
        print(f"showcase: {e}", file=sys.stderr)
        return 1
    print(f"wrote {args.out} ({size:,} bytes, {len(reels)} reel{'s' if len(reels) != 1 else ''}); "
          "open it in a browser, no server needed")
    return 0


def cmd_validate(args) -> int:
    from .core.events import read_trace, validate_trace

    try:
        events = read_trace(args.trace)
        validate_trace(events)
    except (ValueError, OSError) as e:
        print(f"INVALID: {e}")
        return 1
    print(f"OK: {len(events)} events, run {events[0]['run_id']}, status {events[-1]['data']['status']}")
    return 0


def _track_commands(module: str, depth: int = 0):
    """``[(command, help)]`` that ``<module>.register`` adds (``help`` None: hidden with
    ``argparse.SUPPRESS``), read from the module's source without importing it, in the order the
    commands are added; ``[]`` when the module's file does not exist (an import error, which the
    command line skips too); None when the commands are not plain literals (M4: ``cadflash --help``
    imports nothing heavier than the standard library). Followed: helpers called with the
    subparsers object, and a loop over literal module names whose ``register`` is called."""
    import ast

    parts = module.split(".")
    if parts[0] != "cadflash" or depth > 3:
        return None
    base = Path(__file__).resolve().parent.joinpath(*parts[1:])
    path = base.with_suffix(".py") if base.with_suffix(".py").exists() else base / "__init__.py"
    if not path.exists():
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return None
    funcs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    reg = funcs.get("register")
    if reg is None or not reg.args.args:
        return []
    out = []

    def call(node, param, level) -> bool:
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "add_parser" and isinstance(f.value, ast.Name) \
                and f.value.id == param:
            if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
                return False
            text = ""
            for kw in node.keywords:
                if kw.arg == "help":
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        text = kw.value.value
                    elif isinstance(kw.value, ast.Attribute) and kw.value.attr == "SUPPRESS":
                        text = None
                    else:
                        return False
                elif kw.arg == "aliases":
                    return False
            out.append((node.args[0].value, text))
        elif isinstance(f, ast.Name) and f.id in funcs and level < 3:
            pos = [i for i, a in enumerate(node.args) if isinstance(a, ast.Name) and a.id == param]
            callee = funcs[f.id]
            if pos and pos[0] < len(callee.args.args):
                return visit(callee, callee.args.args[pos[0]].arg, level + 1)
        elif isinstance(f, ast.Name) and f.id == "reg" and any(isinstance(a, ast.Name) and a.id == param for a in node.args):
            return False  # a register call this reader did not follow
        return True

    def visit(node, param, level) -> bool:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.For) and isinstance(child.iter, (ast.Tuple, ast.List)) \
                    and isinstance(child.target, ast.Name) and "import_module" in ast.dump(child) \
                    and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in child.iter.elts):
                for e in child.iter.elts:  # for mod in ("pkg.a", "pkg.b"): import_module(mod).register(...)
                    sub = _track_commands(e.value, depth + 1)
                    if sub is None:
                        return False
                    out.extend(sub)
                continue
            if isinstance(child, ast.Call) and not call(child, param, level):
                return False
            if not visit(child, param, level):
                return False
        return True

    return out if visit(reg, reg.args.args[0].arg, 0) else None


def build_parser(light: bool = False) -> argparse.ArgumentParser:
    """The command line parser. ``light`` (M4, for ``--help``, ``--version`` and no arguments): the
    tracks' commands are listed from their source (``_track_commands``) instead of importing the
    tracks, so nothing heavier than the standard library is imported; a track whose commands cannot
    be read that way is imported as usual."""
    from . import __version__

    ap = argparse.ArgumentParser(
        prog="cadflash", description="Rebuild editable CAD step by step and watch every decision.",
        epilog="The tracks add their own commands (converting a mesh to CAD, editing the named parameters of a "
               "result, learning a profile from your parts, tracing a sketch); each one is listed above when its "
               "track is installed. 'cadflash ui trace.jsonl' opens a run in the viewer, where the parameters can be "
               "edited with an exact preview and the edited part exported.")
    ap.add_argument("--version", action="version", version=f"cadflash {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="generate a target, run the loop, write outputs and trace.jsonl")
    p.add_argument("track", nargs="?", default="a", choices=["a", "b", "all"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="cadflash_out")
    p.add_argument("--policy", default="search", help="decision policy passed to the track (search, neural-stub, ...)")
    p.add_argument("--family", default=None, help="generator family (default: chosen by the seed)")
    p.add_argument("--level", type=int, default=None, help="track b only: degradation level of the sketch (default 1)")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("gen", help="write generated samples for inspection")
    p.add_argument("track", choices=["a", "b"])
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--out", default="cadflash_out/gen")
    p.add_argument("--seed", type=int, default=0, help="first seed")
    p.add_argument("--family", default=None, help="Track A family (default: cycle through all)")
    p.set_defaults(func=cmd_gen)

    p = sub.add_parser("ui", help="serve the viewer on 127.0.0.1; replays a trace or runs a dropped mesh/image")
    p.add_argument("trace", nargs="?", default=None)
    p.add_argument("--port", type=int, default=8642)
    p.add_argument("--out", default="cadflash_out", help="where runs started from the page are written (DIR/ui-runs)")
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(func=cmd_ui)

    p = sub.add_parser("share", help="write one self-contained replay.html for a trace (opens from file://)")
    p.add_argument("trace")
    p.add_argument("-o", "--out", default=None, help="output file (default: replay.html next to the trace)")
    p.add_argument("--no-compress", action="store_true", help="embed the trace as plain text instead of gzip+base64")
    p.set_defaults(func=cmd_share)

    p = sub.add_parser("reel", help="write the showcase reel (.reel.json) of a run folder")
    p.add_argument("run_dir", help="run folder written by cadflash convert, demo or sketch2dxf")
    p.add_argument("-o", "--out", required=True, help="output file, e.g. part.reel.json")
    p.add_argument("--name", default=None, help="short id, [a-z0-9_]+ (default: from the input file name)")
    p.add_argument("--title", default=None, help="title shown in the part picker")
    p.add_argument("--credit", default=None, help="credit line shown on screen (author, licence, source)")
    p.add_argument("--license", default=None, help="licence of the input file")
    p.add_argument("--url", default=None, help="source page of the input file")
    p.add_argument("--sweep", action="append", default=None, metavar="NAME[=LO:HI]",
                   help="parameter to sweep in the edit segment (at most two; default: a hole diameter and a "
                        "thickness or depth that give one watertight body at every stop)")
    p.add_argument("--no-sweep", action="store_true", help="no edit sweeps")
    p.add_argument("--allow-large", action="store_true", help="write the reel even when it is over 1.5 MB embedded")
    p.set_defaults(func=cmd_reel)

    p = sub.add_parser("showcase", help="write one self-contained showcase.html from run folders or reels")
    p.add_argument("inputs", nargs="+", metavar="INPUT", help="run folder or .reel.json, in picker order")
    p.add_argument("-o", "--out", required=True, help="output file, e.g. showcase.html")
    p.add_argument("--title", default="cadflash", help="page title")
    p.set_defaults(func=cmd_showcase)

    p = sub.add_parser("validate", help="check a trace.jsonl against the event schema")
    p.add_argument("trace")
    p.set_defaults(func=cmd_validate)

    if light:
        for name in TRACKS:
            cmds = _track_commands(f"cadflash.{name}.cli")
            if cmds is None:
                try:
                    mod = importlib.import_module(f"cadflash.{name}.cli")
                except Exception:
                    continue
                reg = getattr(mod, "register", None)
                if reg is not None:
                    reg(sub)
                continue
            for cmd, text in cmds:
                sub.add_parser(cmd, help=argparse.SUPPRESS if text is None else text)
    else:
        for mod in available_tracks().values():
            reg = getattr(mod, "register", None)
            if reg is not None:
                reg(sub)
    _hide_suppressed(sub)
    return ap


def _hide_suppressed(sub) -> None:
    """Keep aliases registered with ``help=argparse.SUPPRESS`` out of the command list of ``--help``."""
    hidden = {a.dest for a in getattr(sub, "_choices_actions", []) if a.help == argparse.SUPPRESS}
    if not hidden:
        return
    sub._choices_actions = [a for a in sub._choices_actions if a.dest not in hidden]
    sub.metavar = "{" + ",".join(n for n in sub.choices if n not in hidden) + "}"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help", "--version"):
        build_parser(light=True).parse_args(argv)  # prints and exits (help, version, the usage error)
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
