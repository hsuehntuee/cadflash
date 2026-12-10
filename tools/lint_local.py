"""Local stand-in for the CI lint job when ruff is not installed (decision 0036).

Standard library only; runs on Python 3.10 and later.

    python tools/lint_local.py src                    # syntax + pyflakes-like checks (exit 1 on findings)
    python tools/lint_local.py --syntax-only src tests bench tools
    python tools/lint_local.py --select F401,E7 src   # choose checks (prefix match)
    python tools/lint_local.py --no-per-file-ignores src

Checks, each an approximation of the ruff rule of the same code (pyproject.toml selects
E4, E7, E9 and F):

- E999  the file does not parse. Under a Python 3.10 interpreter this is exactly "parses on
        3.10"; under a newer one ``feature_version=(3, 10)`` is used as well, which catches most
        but not all newer syntax.
- F401  an imported name that is never used in the module (any scope), not listed in
        ``__all__`` and not re-exported with ``import x as x``.
- F841  a local variable of a function that is assigned (plain ``x = ...``, ``x: T = ...``,
        ``with ... as x``, ``except ... as x``) and never read anywhere in the function,
        nested functions included. Tuple unpacking and names matching ruff's dummy-variable
        pattern (leading underscore) are not reported, as in ruff.
- F541  an f-string without any placeholder.
- F632  ``is`` / ``is not`` against a str, bytes or number literal.
- E401  several modules imported in one ``import`` statement.
- E402  a module-level import after other code (docstrings, ``__future__``, dunder
        assignments, ``if``/``try`` blocks and ``sys.path`` / ``os.environ`` calls are allowed
        before it, as in ruff).
- E701/E702/E703  a compound statement's body on its header line; several statements on one
        line; a trailing semicolon.
- E711/E712  ``== None``, ``!= None``, ``== True``, ``== False`` and their negations.
- E713/E714  ``not x in y``, ``not x is y``.
- E721  ``type(a) == type(b)``.
- E722  bare ``except:``.
- E731  a lambda assigned to a name.
- E741/E742/E743  the names ``l``, ``O``, ``I`` for variables, classes, functions.

The codes checked are ``[tool.ruff.lint] select`` of pyproject.toml (or ``--select``), less
``[tool.ruff.lint.per-file-ignores]`` (``--no-per-file-ignores`` shows what those hide). A
finding is silenced by ``# noqa`` or ``# noqa: <code>`` on its line (a multi-line statement: on
its first line). Where the approximation differs from ruff it errs towards silence, so a clean
run here is necessary, not sufficient, for a clean ``ruff check``.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import io
import re
import sys
import tokenize
from pathlib import Path

ALL_CODES = ("E999", "F401", "F841", "F541", "F632", "E401", "E402", "E701", "E702", "E703", "E711", "E712",
             "E713", "E714", "E721", "E722", "E731", "E741", "E742", "E743")
DEFAULT_SELECT = ("E4", "E7", "E9", "F")  # as pyproject.toml
DUMMY = re.compile(r"^(_+|(_+[a-zA-Z0-9_]*[a-zA-Z0-9]+?))$")  # ruff's default dummy-variable-rgx
NOQA = re.compile(r"#\s*noqa(?::\s*(?P<codes>[A-Z]+[0-9]+(?:[\s,]+[A-Z]+[0-9]+)*))?", re.I)
AMBIGUOUS = {"l", "O", "I"}
ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", "build", "dist", "node_modules", "cadflash_out"}


class Finding:
    __slots__ = ("path", "line", "col", "code", "msg")

    def __init__(self, path, line, col, code, msg):
        self.path, self.line, self.col, self.code, self.msg = path, line, col, code, msg

    def __str__(self):
        return f"{self.path}:{self.line}:{self.col + 1}: {self.code} {self.msg}"


def _noqa_map(source: str) -> dict[int, set[str] | None]:
    """line -> None (bare noqa: everything) or the set of codes named."""
    out: dict[int, set[str] | None] = {}
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return out
    for tok in tokens:
        if tok.type != tokenize.COMMENT:
            continue
        m = NOQA.search(tok.string)
        if not m:
            continue
        codes = m.group("codes")
        out[tok.start[0]] = None if codes is None else {c.upper() for c in re.split(r"[\s,]+", codes) if c}
    return out


def _parse(source: str, filename: str):
    """(tree, error). On Python > 3.10 also checks with feature_version=(3, 10)."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as e:
        return None, e
    if sys.version_info[:2] > (3, 10):
        try:
            ast.parse(source, filename=filename, feature_version=(3, 10))
        except SyntaxError as e:
            return tree, e
    return tree, None


# ---------------------------------------------------------------------------------------------
# name use


def _string_annotation_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            try:
                expr = ast.parse(sub.value.strip(), mode="eval")
            except SyntaxError:
                continue
            names |= {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}
    return names


def _annotation_of(node: ast.AST):
    """The annotation a node carries (argument, return or annotated assignment), else None."""
    if isinstance(node, ast.arg):
        return node.annotation
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return node.returns
    if isinstance(node, ast.AnnAssign):
        return node.annotation
    return None


def _loaded_names(tree: ast.AST) -> set[str]:
    """Names read anywhere in ``tree``, including names inside string annotations and the
    string first argument of ``cast("T", x)``. One pass over the tree."""
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Store):
                used.add(node.id)
            continue
        ann = _annotation_of(node)
        if ann is not None:
            used |= _string_annotation_names(ann)
        elif isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)) and node.args:
            fname = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            if fname == "cast":
                used |= _string_annotation_names(node.args[0])
    return used


def _dunder_all(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets) and isinstance(
                value, (ast.List, ast.Tuple)):
            names |= {e.value for e in value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    return names


# ---------------------------------------------------------------------------------------------
# checks


def check_unused_imports(tree: ast.Module, path: str):
    used = _loaded_names(tree) | _dunder_all(tree)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        for alias in node.names:
            if alias.name == "*":
                continue
            if alias.asname is not None and alias.asname == alias.name.split(".")[-1] and (
                    isinstance(node, ast.ImportFrom) or alias.asname == alias.name):
                continue  # explicit re-export: `import x as x`, `from m import x as x`
            bound = alias.asname or alias.name.split(".")[0]
            if bound not in used:
                line = getattr(alias, "lineno", node.lineno)
                col = getattr(alias, "col_offset", node.col_offset)
                shown = alias.name
                if isinstance(node, ast.ImportFrom):
                    shown = "." * node.level + (f"{node.module}." if node.module else "") + alias.name
                yield Finding(path, line, col, "F401", f"`{shown}` imported but unused"), node.lineno


class _FunctionLocals(ast.NodeVisitor):
    """Assigned-but-never-read locals of one function (F841)."""

    def __init__(self, func):
        self.func = func
        self.stores: list[tuple[str, ast.AST]] = []
        self.declared: set[str] = set()
        self.loads: set[str] = set()
        self.uses_locals = False

    def run(self):
        for stmt in self.func.body:
            self._visit_own(stmt)
        # reads anywhere in the function, nested scopes included (closures read outer locals)
        for sub in ast.walk(self.func):
            if isinstance(sub, ast.Name):
                if not isinstance(sub.ctx, ast.Store):
                    self.loads.add(sub.id)
                continue
            if isinstance(sub, (ast.Global, ast.Nonlocal)):
                self.declared |= set(sub.names)
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in ("locals", "vars"):
                self.uses_locals = True
            ann = _annotation_of(sub)
            if ann is not None:
                self.loads |= _string_annotation_names(ann)
        if self.uses_locals:
            return
        seen = set()
        for name, node in self.stores:
            if name in self.loads or name in self.declared or DUMMY.match(name) or name in seen:
                continue
            seen.add(name)
            yield node, name

    def _visit_own(self, node):
        """Statements of this function, not of nested functions or classes."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    self.stores.append((t.id, t))
        elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
            self.stores.append((node.target.id, node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if isinstance(item.optional_vars, ast.Name):
                    self.stores.append((item.optional_vars.id, item.optional_vars))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            self.stores.append((node.name, node))
        for child in ast.iter_child_nodes(node):
            self._visit_own(child)


def check_unused_locals(tree: ast.Module, path: str):
    for func in ast.walk(tree):
        if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node, name in _FunctionLocals(func).run():
                yield Finding(path, node.lineno, node.col_offset, "F841",
                              f"Local variable `{name}` is assigned to but never used"), node.lineno


def check_misc(tree: ast.Module, path: str, source: str):
    # F541 f-string without placeholders (nested format specs are JoinedStr too: skip those)
    nodes = list(ast.walk(tree))  # one walk, shared by the checks below
    spec_ids = {id(n.format_spec) for n in nodes if isinstance(n, ast.FormattedValue) and n.format_spec}
    for node in nodes:
        if isinstance(node, ast.JoinedStr) and id(node) not in spec_ids and not any(
                isinstance(v, ast.FormattedValue) for v in node.values):
            yield Finding(path, node.lineno, node.col_offset, "F541", "f-string without any placeholders"), node.lineno
    for node in nodes:
        if isinstance(node, ast.Compare):
            left = node.left
            for op, right in zip(node.ops, node.comparators):
                pair = (left, right)
                if isinstance(op, (ast.Is, ast.IsNot)) and any(
                        isinstance(x, ast.Constant) and isinstance(x.value, (str, bytes, int, float, complex))
                        and not isinstance(x.value, bool) for x in pair):
                    yield Finding(path, node.lineno, node.col_offset, "F632",
                                  "use ==/!= to compare constant literals"), node.lineno
                if isinstance(op, (ast.Eq, ast.NotEq)):
                    for x in pair:
                        if isinstance(x, ast.Constant) and x.value is None:
                            yield Finding(path, node.lineno, node.col_offset, "E711", "comparison to None"), node.lineno
                        elif isinstance(x, ast.Constant) and isinstance(x.value, bool):
                            yield Finding(path, node.lineno, node.col_offset, "E712",
                                          f"comparison to {x.value}"), node.lineno
                    if all(isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "type"
                           for x in pair):
                        yield Finding(path, node.lineno, node.col_offset, "E721", "type comparison"), node.lineno
                left = right
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Compare) \
                and len(node.operand.ops) == 1:
            op = node.operand.ops[0]
            if isinstance(op, ast.In):
                yield Finding(path, node.lineno, node.col_offset, "E713", "use `not in`"), node.lineno
            elif isinstance(op, ast.Is):
                yield Finding(path, node.lineno, node.col_offset, "E714", "use `is not`"), node.lineno
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            yield Finding(path, node.lineno, node.col_offset, "E722", "bare `except`"), node.lineno
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Lambda):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Name):
                yield Finding(path, node.lineno, node.col_offset, "E731", "lambda assigned to a name"), node.lineno
        elif isinstance(node, ast.Import) and len(node.names) > 1:
            yield Finding(path, node.lineno, node.col_offset, "E401", "multiple imports on one line"), node.lineno
        # E741/E742/E743
        if isinstance(node, ast.ClassDef) and node.name in AMBIGUOUS:
            yield Finding(path, node.lineno, node.col_offset, "E742", f"ambiguous class name `{node.name}`"), node.lineno
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in AMBIGUOUS:
            yield Finding(path, node.lineno, node.col_offset, "E743",
                          f"ambiguous function name `{node.name}`"), node.lineno
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in AMBIGUOUS:
            yield Finding(path, node.lineno, node.col_offset, "E741", f"ambiguous variable name `{node.id}`"), node.lineno
        elif isinstance(node, ast.arg) and node.arg in AMBIGUOUS:
            yield Finding(path, node.lineno, node.col_offset, "E741", f"ambiguous variable name `{node.arg}`"), node.lineno
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for n in node.names:
                if n in AMBIGUOUS:
                    yield Finding(path, node.lineno, node.col_offset, "E741", f"ambiguous variable name `{n}`"), \
                        node.lineno
    yield from _check_statement_layout(nodes, path, source)
    yield from _check_import_position(tree, path)


_COMPOUND = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.FunctionDef,
             ast.AsyncFunctionDef, ast.ClassDef, ast.Try)


def _bodies(node):
    for field in ("body", "orelse", "finalbody"):
        b = getattr(node, field, None)
        if isinstance(b, list) and b and isinstance(b[0], ast.stmt):
            yield b
    for h in getattr(node, "handlers", []) or []:
        yield h.body


def _check_statement_layout(nodes, path, source):
    for node in nodes:
        if isinstance(node, _COMPOUND) and node.body:
            first = node.body[0]  # node.lineno is the header line (the `def` line, after decorators)
            if first.lineno == node.lineno and not _is_single_line_stub(node):
                yield Finding(path, first.lineno, first.col_offset, "E701",
                              "multiple statements on one line (colon)"), first.lineno
        for body in _bodies(node) if hasattr(node, "body") else ():
            for a, b in zip(body, body[1:]):
                if b.lineno == a.end_lineno:
                    yield Finding(path, b.lineno, b.col_offset, "E702",
                                  "multiple statements on one line (semicolon)"), b.lineno
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return
    for i, tok in enumerate(tokens):
        if tok.type == tokenize.OP and tok.string == ";":
            nxt = next((t for t in tokens[i + 1:] if t.type not in (tokenize.COMMENT, tokenize.NL)), None)
            if nxt is None or nxt.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
                yield Finding(path, tok.start[0], tok.start[1], "E703", "statement ends with a semicolon"), tok.start[0]


def _is_single_line_stub(node):
    """ruff (like pycodestyle) allows `class C: ...` / `def f(): ...` stubs with an ellipsis body."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and len(node.body) == 1:
        b = node.body[0]
        return isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and b.value.value is Ellipsis
    return False


def _allowed_before_imports(stmt) -> bool:
    if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.If, ast.Try)):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
        return True  # docstring
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        return all(isinstance(t, ast.Name) and t.id.startswith("__") and t.id.endswith("__") for t in targets)
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        text = ast.unparse(stmt.value.func) if hasattr(ast, "unparse") else ""
        return text.startswith(("sys.path.", "os.environ", "site.addsitedir", "warnings.", "pytest.importorskip"))
    return False


def _check_import_position(tree, path):
    code_seen = False
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            if code_seen:
                yield Finding(path, stmt.lineno, stmt.col_offset, "E402",
                              "module level import not at top of file"), stmt.lineno
        elif not _allowed_before_imports(stmt):
            code_seen = True


# ---------------------------------------------------------------------------------------------
# configuration: [tool.ruff.lint] select and per-file-ignores from pyproject.toml


def _toml_string_list(text: str) -> list[str]:
    return re.findall(r'"([^"]*)"', text)


def read_ruff_config(pyproject: Path) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """(select, per_file_ignores). tomllib where it exists (3.11+); on 3.10 a reader for the two
    keys this tool needs (a quoted-string list on one line each, as pyproject.toml writes them)."""
    if not pyproject.is_file():
        return DEFAULT_SELECT, {}
    text = pyproject.read_text(encoding="utf-8")
    try:
        import tomllib
    except ImportError:  # Python 3.10
        tomllib = None
    if tomllib is not None:
        lint = tomllib.loads(text).get("tool", {}).get("ruff", {}).get("lint", {})
        select = tuple(lint.get("select", DEFAULT_SELECT))
        pfi = {k: tuple(v) for k, v in lint.get("per-file-ignores", {}).items()}
        return select, pfi
    select, pfi, table = DEFAULT_SELECT, {}, None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip() if not raw.strip().startswith('"') else raw.strip()
        if line.startswith("["):
            table = line.strip("[] ")
            continue
        if table == "tool.ruff.lint" and line.startswith("select"):
            select = tuple(_toml_string_list(line.split("=", 1)[1]))
        elif table == "tool.ruff.lint.per-file-ignores" and "=" in line:
            key, val = line.split("=", 1)
            pfi[key.strip().strip('"')] = tuple(_toml_string_list(val.split("#", 1)[0]))
    return select, pfi


def ignored_for(path: Path, root: Path, per_file_ignores: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()
    out: list[str] = []
    for pattern, codes in per_file_ignores.items():
        if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(path.name, pattern):
            out += codes
    return tuple(out)


# ---------------------------------------------------------------------------------------------
# driver


def _selected(code: str, select) -> bool:
    return any(code.startswith(s) for s in select)


def lint_source(source: str, path: str, select=DEFAULT_SELECT, syntax_only: bool = False,
                ignore=()) -> list[Finding]:
    tree, err = _parse(source, path)
    if err is not None:
        line = err.lineno or 1
        what = "does not parse" if tree is None else "does not parse as Python 3.10"
        return [Finding(path, line, max((err.offset or 1) - 1, 0), "E999", f"{what}: {err.msg}")]
    if syntax_only:
        return []
    noqa = _noqa_map(source)
    out = []
    for gen in (check_unused_imports(tree, path), check_unused_locals(tree, path), check_misc(tree, path, source)):
        for finding, stmt_line in gen:
            if not _selected(finding.code, select) or _selected(finding.code, ignore):
                continue
            silenced = False
            for ln in {finding.line, stmt_line}:
                if ln in noqa and (noqa[ln] is None or finding.code in noqa[ln]):
                    silenced = True
            if not silenced:
                out.append(finding)
    out.sort(key=lambda f: (f.line, f.col, f.code))
    return out


def iter_files(paths):
    for p in paths:
        p = Path(p)
        if p.is_file() and p.suffix == ".py":
            yield p
        elif p.is_dir():
            for f in sorted(p.rglob("*.py")):
                if not SKIP_DIRS.intersection(f.parts):
                    yield f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="*", default=["src"], help="files or folders (default: src)")
    ap.add_argument("--syntax-only", action="store_true", help="only check that every file parses (E999)")
    ap.add_argument("--select", default=None,
                    help="comma-separated code prefixes (default: [tool.ruff.lint] select of pyproject.toml)")
    ap.add_argument("--config", default=str(ROOT / "pyproject.toml"), help="pyproject.toml to read")
    ap.add_argument("--no-per-file-ignores", action="store_true", help="report findings per-file-ignores hide")
    args = ap.parse_args(argv)
    config = Path(args.config)
    select, per_file_ignores = read_ruff_config(config)
    if args.select:
        select = tuple(s.strip().upper() for s in args.select.split(",") if s.strip())
    if args.no_per_file_ignores:
        per_file_ignores = {}
    n_files, findings = 0, []
    for f in iter_files(args.paths):
        n_files += 1
        try:
            source = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            findings.append(Finding(f.as_posix(), 1, 0, "E902", str(e)))
            continue
        findings += lint_source(source, f.as_posix(), select=select, syntax_only=args.syntax_only,
                                ignore=ignored_for(f, config.parent, per_file_ignores))
    for x in findings:
        print(x)
    mode = "syntax" if args.syntax_only else "lint"
    py = ".".join(map(str, sys.version_info[:3]))
    print(f"{mode}: {n_files} files, {len(findings)} findings (Python {py})", file=sys.stderr)
    if n_files == 0:
        print("no Python files found", file=sys.stderr)
        return 2
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
