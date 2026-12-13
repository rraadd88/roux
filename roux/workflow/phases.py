"""
Run the notebook workflow laid out in `workflow.yaml`.

Usage (from the repository root):

    roux run-workflow                         # check only: reads files, runs nothing
    roux run-workflow --only nbs_01_pre
    roux run-workflow --skip nbs_02_ana
    roux run-workflow --from nbs_02_ana --to nbs_03_out
    roux run-workflow --panels 2B,3C          # the phases that made these panels (the version's plots.yaml)
    roux run-workflow --go [selection]        # check, then run the selected phases, then the review files
    roux run-workflow --results [--test] [--run-label X]  # only the review files of the panels of that version
    roux run-workflow --go --only nbs_02_ana --variants method_random   # + a step run variant
    roux run-workflow --figs [1,S2] [--validate] [--force-layout]   # only the figures (all those of the layout config)
    roux run-workflow --go --figs [selection]             # as --go, then the figures
    roux run-workflow --backup [FOLDER] [--test] [--run-label X]   # only processed/<version> -> processed/<yyyymmdd>_<version>.tar.gz
    roux run-workflow --index [--test] [--run-label X]    # only the indices of the version's folders -> .trees/<root>.txt

The checks and the tools (each runs alone):

    roux run-workflow --check-params [--out F]             # the parameter gaps between the callers and their steps
    roux run-workflow --check-panels <version> [--missing] # the panels' plots and review copies of a version
    roux run-workflow --test-phase P <label> [-p k=v] [--params-file F] [--run NB] [--bak] [--results] [--no-test]
    roux run-workflow --save-stats <plot> ... [--replot] [--no-png-check] [--from-data F]   # a saved plot's stats
    roux run-workflow --figs-editor [--layout F] [--html F]   # the figs layout editor (an html page)
    roux run-workflow --assets [<pdf> <dir>] [--force]     # the assets (svgs) from the pages of the assets pdf

The review files (`figs_path`, e.g. `to_pub.cfg`, a params file of roux's `to_review` whose `${tag}` is
interpolated with the version): roux `to_review`, flat into `results/<version>/plots/` (as `processed/<version>/`).
The copies of plots changed since (other stats; without stats, another png) and those of plots no longer in
`figs_path`: warned about, archived in
`results/<version>/.bak/plots_<datetime>.tar.gz` and remade. `--figs` first checks its figures' review copies (a
stale one: an error, run `--results`). The routine: the check, `--go` (the plots; then the review), `--figs`, `--stats`.

The figures (`--figs`, of the version of the git tag only): composed from their panels' plots (`roux.workflow.figs`):
the layouts from the figs layout config (`figs_layout_path`, e.g. `to_docs/figs_layout.yaml`, edited with its html
page: `roux run-workflow --figs-editor`), the panels' plots from the `figs` of `figs_path`, into `figs_output_path`
(e.g. `to_docs/figs/fig<n>.{png,svg}`: the latest only, no versioned folders; results/ keeps the raw panels and
plots). A plot not drawn: its area left blank (listed), or with `--validate` an error. The figure-level edits of
the raw plots (`figs_edits_path`, e.g. `to_docs/figs_edits.yaml`, hand-written): an overlay applied at each
composition (labels, limits, moved texts; the raw plots untouched); an edited raw plot changed since its edit: a
warning (`--validate`: an error). The layout's boxes are the "desired" layout: each plot is fitted to its box (the
outer limit of everything it draws: tick labels, legends, texts), the "adjusted" layout (printed); `--force-layout`:
the desired one as is. Assets (`figs_assets_path`, e.g. `to_docs/assets/<name>.svg`: drawings made outside the
workflow, the pages of `figs_assets_source`, re-extracted when it is newer; `roux.workflow.figs_assets`): plots of panels in
`figs_path`, composed as vectors (pdf, svg); counted as made in the figure report, not in the review files. A figure of
one file and no layout entry (e.g. S2): its plot as is, not composed (the response letter's, R<n>:
`figs_revision_output_path`, as `<id><panel>1`).

The plots of a version (`plots_path`, e.g. `processed/${tag}/plots.yaml`): each phase run records the plots (`.pdf`,
`.png` under `plots_roots`) that it made or remade, `{plot path without suffix, with ${tag}: {phase, formats}}`
(merged: the other phases' entries kept). `figs_path` (hand-written) is the allow-list and the layout of the panels;
the figure report and `--panels` join the two (`--panels` needs the version's plots.yaml: run the phases first).
`external_figs` (in `figs_path`): the panels made outside the workflow.

Step run variants (`variants` of a phase: a list of params, e.g. `[{method: random}]`): the phase run again with them,
after the phase, only when named with `--variants` (never in the default run). Each gets `run_variant_label`
(`_<param>_<value>`..., e.g. `_method_random`; `get_variant_label`) as a param: the notebook writes the outputs of the
steps that vary into folders parallel to the default ones, suffixed with it (e.g. `priors_method_random/`; a
variant must not replace the default's outputs).

The check aborts (exit 1) if a notebook named in `workflow.yaml`, or a `run_tasks` target that the notebooks call
inside this repository, is missing or doesn't parse. Targets outside the repository are only listed (external);
they aren't opened.

The paths are relative to the repository root, the current directory (`ROOT`): run from it. The keys of
`workflow.yaml` (besides `phases`), with their defaults: `figs_path` (to_pub.cfg), `plots_path`, `plots_roots`,
`logs_dir`, `kernel`, `kernels`, `runs_log_path`, `runs_log_packages` ([roux]: the packages whose git state is logged),
`steps_cmds` ([]: the names of the commands that a cell runs with `run_com`, shown as its step, e.g. `tool_cmd` ->
`tool`), `extra_edges` ([]: [caller, step] notebook pairs called through a helper, not `run_tasks`; for
`--check-params`), `plots_cwd` (None: the root; the folder, relative to the root, that the saved plots are redrawn
from, e.g. the helper package's `modules`, as the step notebooks run), `index_path`, `index_roots`, `backup_path`,
`stats_path`, `stats_docs` (both needed by `--stats`), `figs_layout_path`, `figs_output_path`,
`figs_revision_output_path` (None: the figures with ids starting with R are ordinary ones), `figs_edits_path`,
`figs_assets_path`, `figs_assets_source`, `figs_editor_template` (no default: the editor's html template, needed
by `--figs-editor`), `test_logs_dir` (test/runs), `test_outputs`
([processed/test_{label}, processed/test_{label}_procd.yaml]: the outputs of a `--test-phase` run moved by `--bak`),
`test_bak_dir` (processed/.bak). Without the `figs_path` file: the phases only (the check, `--go` and the selection
without panels); `--results`, `--figs`, `--stats` and the review after `--go`: skipped (a warning); `--panels`,
`--check-panels`: an error.
"""

import argparse
import ast
import json
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import yaml

from roux.workflow.pub import is_asset, read_review_cfg, review

## the repository root: the current directory (`run_workflow` sets it again when it starts)
ROOT = Path.cwd().resolve()
## the cell tag of the cells that papermill's engine (nbclient) does not run
SKIP_TAG = "skip-execution"
## the plot files (the formats of roux's `to_plot`)
PLOT_EXTS = (".pdf", ".png")


## the plots of a version (plots.yaml)
def with_tag(s: str, tag: str) -> str:
    return s.replace("${tag}", tag)


def snapshot_plots(roots: list) -> dict:
    """{plot path without suffix (relative to the repository root): {format: mtime}} of the plot files under `roots`
    (not in `*_logs` or hidden folders)."""
    out = {}
    for r in roots:
        r = ROOT / r
        if not r.exists():
            continue
        for p in r.rglob("*"):
            rel = p.relative_to(ROOT)
            if p.suffix not in PLOT_EXTS or any(
                s.endswith("_logs") or s.startswith(".") for s in rel.parts[:-1]
            ):
                continue
            out.setdefault(rel.with_suffix("").as_posix(), {})[p.suffix[1:]] = (
                p.stat().st_mtime
            )
    return out


def update_plots(path: Path, before: dict, after: dict, phase: str, tag: str) -> int:
    """Merge the plots made or remade between the snapshots into the plots.yaml at `path` (the version in the paths
    as `${tag}`); the other entries are kept. Returns the number of plots recorded."""
    plots = (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}
    n = 0
    for k, fmts in after.items():
        if any(before.get(k, {}).get(f) != t for f, t in fmts.items()):
            plots[k.replace(f"/{tag}/", "/${tag}/")] = {
                "phase": phase,
                "formats": sorted(fmts),
            }
            n += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(sorted(plots.items())), sort_keys=False))
    return n


def read_plots(cfg: dict, tag: str, required: bool = False) -> dict:
    """The plots.yaml of the version (`plots_path` of `workflow.yaml`); None if missing (`required`: an error)."""
    p = ROOT / with_tag(cfg.get("plots_path", "processed/${tag}/plots.yaml"), tag)
    if not p.exists():
        if required:
            sys.exit(
                f"error: {p.relative_to(ROOT)} not found: run the phases of the version {tag} first"
            )
        return None
    return yaml.safe_load(p.read_text()) or {}


## workflow.yaml
def get_phase_id(phase: dict) -> str:
    """`dir`, or `dir/<notebook stem>` when the phase runs a notebook other than `run.ipynb`."""
    run = phase.get("run", "run.ipynb")
    return phase["dir"] if run == "run.ipynb" else f"{phase['dir']}/{Path(run).stem}"


## a commented-out phase line, e.g. `  # - dir: ...` or `  #   figs: [...]` (but not a `## note`)
COMMENTED = re.compile(
    r"^(\s*)# (\s*(- )?(dir|run|needs|figs|skip|params|parallel|kernel):.*)$"
)


def read_workflow(path: Path) -> dict:
    """Read the phases, including the commented-out ones (`commented: True`), which are never run."""
    lines = path.read_text().split("\n")
    cfg = yaml.safe_load("\n".join(lines)) or {}
    active = len(cfg.get("phases") or [])
    ## uncomment the phase lines, keeping the order of the phases
    uncommented = [COMMENTED.sub(r"\1\2", line) for line in lines]
    phases = (yaml.safe_load("\n".join(uncommented)) or {}).get("phases") or []
    commented = [COMMENTED.match(line) is not None for line in lines]
    starts = [i for i, line in enumerate(uncommented) if re.match(r"^\s*- dir:", line)]
    assert len(starts) == len(phases), "could not read the commented-out phases"
    for p, i in zip(phases, starts):
        p["commented"] = commented[i]
    assert sum(not p["commented"] for p in phases) == active, (
        "mixed commented and active lines in a phase"
    )
    for p in phases:
        assert "dir" in p, f"phase without `dir`: {p}"
        p.setdefault("run", "run.ipynb")
        p["id"] = get_phase_id(p)
    ids = [p["id"] for p in phases]
    dups = {i for i in ids if ids.count(i) > 1}
    assert not dups, f"duplicate phases: {sorted(dups)}"
    cfg["phases"] = phases
    return cfg


def read_panels(path: Path) -> dict:
    """The panels of the `figs` of `to_pub.cfg` and their plots: {`<figure><panel>` (e.g. `2B`), or `<figure>` if it
    has no panels (`{script, plots}` directly): [plot path without suffix (as in plots.yaml, `${tag}` kept)]}."""
    figs = (yaml.safe_load(path.read_text()) or {}).get("figs") or {}
    has_panels = lambda v: isinstance(v, dict) and "plots" not in v  # noqa: E731
    strip = lambda s: s[: -len(Path(s).suffix)] if Path(s).suffix in PLOT_EXTS else s  # noqa: E731
    return {
        f"{k}{p}" if has_panels(v) else f"{k}": [
            strip(s) for s in ((v[p] if has_panels(v) else v).get("plots") or [])
        ]
        for k, v in figs.items()
        for p in (v if has_panels(v) else [None])
        if p is None or isinstance(v[p], dict)  ## not a figure's `label`
    }


## notebooks (static)
def code_cells(nb_path: Path):
    nb = json.loads(nb_path.read_text())
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            yield i, c


def to_python(src: str) -> str:
    """Replace IPython magics and shell lines with `pass`, so that `ast` can parse the cell."""
    lines = []
    for line in src.split("\n"):
        s = line.lstrip()
        lines.append(
            line[: len(line) - len(s)] + "pass" if s[:1] in ("%", "!") else line
        )
    return "\n".join(lines)


def string_constants(trees: list) -> dict:
    """`name = "text"` assignments, to resolve targets like `f'{source_path}/step.ipynb'`."""
    out = {}
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(
                getattr(node.value, "value", None), str
            ):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        out.setdefault(t.id, node.value.value)
    return out


def to_str(node, consts: dict):
    """A string literal, or an f-string made of literals and names in `consts`; else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                parts.append(v.value)
            elif (
                isinstance(v, ast.FormattedValue)
                and isinstance(v.value, ast.Name)
                and v.value.id in consts
            ):
                parts.append(consts[v.value.id])
            else:
                return None
        return "".join(parts)
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    return None


def run_tasks_targets(tree, consts: dict) -> list:
    """First arguments of the `run_tasks(...)` calls: (path or None, source text)."""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = (
            f.id
            if isinstance(f, ast.Name)
            else (f.attr if isinstance(f, ast.Attribute) else None)
        )
        if name != "run_tasks":
            continue
        arg = (
            node.args[0]
            if node.args
            else next((k.value for k in node.keywords if k.arg == "script_path"), None)
        )
        out.append((to_str(arg, consts), ast.unparse(arg) if arg is not None else ""))
    return out


def check_notebook(
    nb_path: Path,
    cwd: Path,
    report: dict,
    seen: set,
    depth: int = 1,
    is_step: bool = False,
):
    """Check a notebook and, recursively, the notebooks it runs with `run_tasks` (resolved from `cwd`)."""
    rel = nb_path.relative_to(ROOT).as_posix()
    pad = "  " * depth
    if rel in seen:
        report["lines"].append(f"{pad}{rel} (see above)")
        return
    seen.add(rel)
    cells = list(code_cells(nb_path))
    notes = []
    if is_step and not any(
        "parameters" in c.get("metadata", {}).get("tags", []) for _, c in cells
    ):
        notes.append("no `parameters` cell")
        report["warnings"].append(
            f"{rel}: no `parameters` cell, so papermill can't override its defaults"
        )
    trees = []
    for i, c in cells:
        src = "".join(c["source"])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore", SyntaxWarning
                )  # e.g. '\\l' in plot labels
                trees.append((i, ast.parse(to_python(src))))
        except SyntaxError as e:
            notes.append(f"syntax error c{i}")
            report["errors"].append(
                f"{rel} c{i}: syntax error, line {e.lineno}: {e.msg}"
            )
    consts = string_constants([t for _, t in trees])
    targets = [
        (i, t, src) for i, tree in trees for t, src in run_tasks_targets(tree, consts)
    ]
    ## cells tagged `skip-execution` are not run (nbclient, papermill's engine): their targets are only listed
    skipped = {i for i, c in cells if SKIP_TAG in c.get("metadata", {}).get("tags", [])}
    report["lines"].append(f"{pad}{rel}" + (f"  [{'; '.join(notes)}]" if notes else ""))
    for i, t, src in targets:
        if i in skipped:
            report["lines"].append(f"{pad}  {t or src}  [{SKIP_TAG}: not run]")
            continue
        if t is None:
            report["warnings"].append(
                f"{rel} c{i}: run_tasks target `{src}` is not resolvable (not checked)"
            )
            report["lines"].append(f"{pad}  {src}  [not resolvable]")
            continue
        p = (cwd / t).resolve()
        if not p.is_relative_to(ROOT):
            report["external"].append(f"{rel} c{i}: {t}")
            report["lines"].append(f"{pad}  {t}  [external, not checked]")
        elif not p.exists():
            report["errors"].append(f"{rel} c{i}: run_tasks target missing: {t}")
            report["lines"].append(f"{pad}  {t}  [MISSING]")
        elif p.suffix == ".ipynb":
            check_notebook(p, cwd, report, seen, depth + 1, is_step=True)
        else:
            report["lines"].append(f"{pad}  {t}")


## selection
def split(values) -> list:
    return [
        s.strip().rstrip("/") for v in (values or []) for s in v.split(",") if s.strip()
    ]


def panel_phases(panels: dict, plots: dict) -> dict:
    """{panel: the phases that made its plots (plots.yaml)}."""
    return {
        k: {plots[s]["phase"] for s in ps if s in plots} for k, ps in panels.items()
    }


def select(phases: list, args, phases_by_panel: dict = None) -> list:
    """The selected phases. `--panels`: those that made the panels' plots (`phases_by_panel`, from plots.yaml)."""
    commented = [p["id"] for p in phases if p["commented"]]
    phases = [p for p in phases if not p["commented"]]
    ids = [p["id"] for p in phases]
    for i in (
        split(args.only)
        + split(args.skip)
        + split([args.start or ""])
        + split([args.stop or ""])
    ):
        if i not in ids:
            why = (
                "commented out in workflow.yaml"
                if i in commented
                else "not in workflow.yaml"
            )
            sys.exit(f"error: phase '{i}' is {why}. Phases: {ids}")
    sel = [p for p in phases if not p.get("skip")]
    if args.start:
        sel = [
            p for p in sel if ids.index(p["id"]) >= ids.index(args.start.rstrip("/"))
        ]
    if args.stop:
        sel = [p for p in sel if ids.index(p["id"]) <= ids.index(args.stop.rstrip("/"))]
    if args.only:
        sel = [p for p in sel if p["id"] in split(args.only)]
    if args.panels:
        panels = split(args.panels)
        unknown = [f for f in panels if f not in phases_by_panel]
        if unknown:
            sys.exit(
                f"error: panel(s) {unknown} not in the figs of the figs_path. Panels: {list(phases_by_panel)}"
            )
        not_made = [f for f in panels if not phases_by_panel[f]]
        if not_made:
            sys.exit(
                f"error: panel(s) {not_made}: no plot made by a phase of this version (plots.yaml)"
            )
        ids_panels = set().union(*[phases_by_panel[f] for f in panels])
        sel = [p for p in sel if p["id"] in ids_panels]
    return [p for p in sel if p["id"] not in split(args.skip)]


def get_variant_label(params: dict) -> str:
    """The label of a step run variant from its params, e.g. `{method: random}` -> `_method_random`."""
    return "".join(f"_{k}_{v}" for k, v in params.items())


def add_variants(selected: list, labels: list) -> list:
    """The selected phases, each followed by its step run variants named in `labels` (`get_variant_label`)."""
    labels = ["_" + s.lstrip("_") for s in labels]
    out, found = [], set()
    for p in selected:
        out.append(p)
        for v in p.get("variants") or []:
            label = get_variant_label(v)
            if label in labels:
                found.add(label)
                params = {**(p.get("params") or {}), **v, "run_variant_label": label}
                out.append(
                    {**p, "id": p["id"] + label, "variant": label, "params": params}
                )
    if set(labels) - found:
        sys.exit(
            f"error: variant(s) {sorted(set(labels) - found)} not among the `variants` of the selected phases"
        )
    return out


## main
def check(
    cfg: dict, selected: list, panels: dict, plots: dict, external: list, tag: str
) -> dict:
    """The static check of the selected phases, and the figure report: the panels of the figs_path (`panels`) by
    the plots that the phases of the version made (`plots`, its plots.yaml; None: not made yet)."""
    report = {"errors": [], "warnings": [], "external": [], "lines": []}
    by_panel = panel_phases(panels, plots or {})
    figs_by_phase = {
        i: [k for k, ps in by_panel.items() if i in ps]
        for i in {i for ps in by_panel.values() for i in ps}
    }
    ids = [p["id"] for p in cfg["phases"]]
    sel_ids = [p["id"] for p in selected]
    commented = {p["id"] for p in cfg["phases"] if p["commented"]}
    for p in cfg["phases"]:
        if p["id"] in commented:
            report["lines"].append(f"- {p['id']}  [commented out: not ready]")
            continue
        if p["id"] not in sel_ids:
            report["lines"].append(f"- {p['id']}  [skipped]")
            continue
        d = ROOT / p["dir"]
        nb = d / p["run"]
        report["lines"].append(
            f"- {p['id']}  figs: {', '.join(figs_by_phase.get(p['id'], [])) or '-'}"
        )
        if not nb.exists():
            report["errors"].append(f"{p['id']}: missing {nb.relative_to(ROOT)}")
            continue
        for n in p.get("needs") or []:
            if n not in ids:
                report["errors"].append(
                    f"{p['id']}: needs '{n}', which isn't a phase (commented out?)"
                )
            elif ids.index(n) > ids.index(p["id"]):
                report["errors"].append(
                    f"{p['id']}: needs '{n}', which comes later in workflow.yaml"
                )
            elif n in commented:
                report["warnings"].append(
                    f"{p['id']}: needs '{n}' (commented out), so its outputs must exist"
                )
            elif n not in sel_ids:
                report["warnings"].append(
                    f"{p['id']}: needs '{n}' (not selected), so its outputs must exist"
                )
        check_notebook(nb, d, report, seen=set())
    ## figures: the figs_path's panels by the plots of the version (plots.yaml)
    external = [str(f) for f in external]
    for f in sorted(set(external) - set(panels)):
        report["errors"].append(
            f"external panel '{f}' is not in the figs of the figs_path"
        )
    report["tag"] = tag
    if plots is None:
        report["figs"] = None
        return report
    ## an asset (an svg drawing made outside the workflow, `figs_assets_path`): made if its file exists
    found = {
        k: [s in plots or (is_asset(s) and (ROOT / s).exists()) for s in ps]
        for k, ps in panels.items()
        if k not in external
    }
    listed = {s for ps in panels.values() for s in ps}
    report["figs"] = {
        "made": [k for k, f in found.items() if f and all(f)],
        "partly made": [
            f"{k} ({sum(f)}/{len(f)})"
            for k, f in found.items()
            if any(f) and not all(f)
        ],
        "not made": [k for k, f in found.items() if not any(f)],
        "external": external,
        ## the candidates: plots made but not in the figs_path
        "plots not in the figs_path": sorted(s for s in plots if s not in listed),
    }
    return report


def print_report(report: dict):
    print("Plan:")
    print("\n".join(report["lines"]))
    print(
        "\nFigures: none (no figs_path file)"
        if report["figs"] is False
        else f"\nFigures (the figs of the figs_path; the plots of {report['tag']}: plots.yaml):"
    )
    if report["figs"] is None:
        print(f"  plots.yaml of {report['tag']} not found: run the phases first")
    elif report["figs"]:
        for k, v in report["figs"].items():
            if k == "plots not in the figs_path":
                print(
                    f"  {k}: {len(v)}"
                    + "".join(f"\n    {s}" for s in v[:10])
                    + ("\n    ..." if len(v) > 10 else "")
                )
            else:
                print(f"  {k}: {', '.join(v) or '-'}")
    for k in ["external", "warnings", "errors"]:
        report[k] = list(
            dict.fromkeys(report[k])
        )  # a step shared by two phases is reported once
        print(f"\n{k.capitalize()} ({len(report[k])}):")
        print("\n".join(f"  {s}" for s in report[k]) or "  -")


def parse(src: str):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.parse(to_python(src))
    except SyntaxError:
        return None


def notebook_consts(nb_path: Path) -> dict:
    trees = [parse("".join(c["source"])) for _, c in code_cells(nb_path)]
    return string_constants([t for t in trees if t is not None])


def cell_steps(src: str, consts: dict, steps_cmds: list = ()) -> str:
    """The steps a code cell runs: its `run_tasks` targets (notebook names), and e.g. `tool` if it calls `tool_cmd`
    with `run_com` (`steps_cmds`: the names of such commands, e.g. `[tool_cmd]`)."""
    tree = parse(src)
    steps = (
        [Path(t).name if t else s for t, s in run_tasks_targets(tree, consts)]
        if tree is not None
        else []
    )
    for cmd in steps_cmds or []:
        if cmd in src and "run_com(" in src:
            steps.append(cmd.removesuffix("_cmd"))
    return ", ".join(dict.fromkeys(steps))


def status(text: str, end: str = ""):
    """One status line on stderr, overwritten in place."""
    sys.stderr.write(f"\r\033[K{text}{end}")
    sys.stderr.flush()


def tagged_failures(path: Path) -> list:
    """
    The failed cells of an executed notebook if all of them are tagged `raises-exception` (allowed to fail: the
    run went on after them; papermill still raises at the end): [(cell index, the markdown heading above, error
    name)]. None if a cell without the tag failed (a genuine error: the run stopped there) or none failed.
    """
    import json

    cells = json.loads(Path(path).read_text())["cells"]
    failed, head = [], ""
    for i, c in enumerate(cells):
        src = "".join(c.get("source", []))
        if c["cell_type"] == "markdown" and src.lstrip().startswith("#"):
            head = src.strip().splitlines()[0]
        errors = [o for o in c.get("outputs", []) if o.get("output_type") == "error"]
        if c["cell_type"] == "code" and errors:
            if "raises-exception" not in c.get("metadata", {}).get("tags", []):
                return None
            failed.append((i, head, errors[0].get("ename")))
    return failed or None


## the share of the machine for the tasks of a phase: the rest for the orchestrator (`run_workflow`, the run notebook)
## and the system
CPUS_RESERVED = 1
MEM_FRACTION = 0.9


def get_resources() -> tuple:
    """The CPUs (of this process's affinity) and the memory (GB) available to the tasks, after the reserve."""
    import os

    import psutil

    cpus = max(1, len(os.sched_getaffinity(0)) - CPUS_RESERVED)
    return cpus, psutil.virtual_memory().total / 2**30 * MEM_FRACTION


def set_parallel(selected: list) -> list:
    """
    The tasks at a time of the phases with `parallel` (workflow.yaml: `params`, the names of the run notebook's
    params to set; `mem_gb`, the memory peak of one task), from the machine's resources: as many as the CPUs and the
    memory allow (at least 1). Set into the phases' `params`; returns a line per phase for the log.
    """
    cpus, mem_gb = get_resources()
    lines = []
    for p in selected:
        par = p.get("parallel")
        if not par:
            continue
        ## papermill would add an unknown param silently: it must be in the parameters cell
        names = {
            t.id
            for _, c in code_cells(ROOT / p["dir"] / p["run"])
            if "parameters" in c.get("metadata", {}).get("tags", [])
            for t in ast.walk(ast.parse(to_python("".join(c["source"]))))
            if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)
        }
        missing = set(par["params"]) - names
        if missing:
            sys.exit(
                f"error: {p['id']}: `parallel` params not in the parameters cell of {p['run']}: {sorted(missing)}"
            )
        n = max(1, min(cpus, int(mem_gb // par["mem_gb"])))
        p["params"] = {**(p.get("params") or {}), **{k: n for k in par["params"]}}
        lines.append(
            f"parallel: {p['id']}: {', '.join(par['params'])} = {n} ({cpus} CPUs, {mem_gb:.0f} GB / "
            f"{par['mem_gb']} GB per task)"
        )
    return lines


def get_kernel_problem(name: str) -> str | None:
    """Why the kernel `name` can't run from this venv (None: it can): not registered in this venv, its python gone (an
    env rebuilt), or another folder's spec found first (e.g. a user-wide one, shared by the worktrees)."""
    from jupyter_client.kernelspec import KernelSpecManager, NoSuchKernel

    path = Path(sys.prefix) / "share/jupyter/kernels" / name / "kernel.json"
    if not path.exists():
        return f"not in this venv ({path.parent})"
    argv0 = json.loads(path.read_text())["argv"][0]
    if "/" in argv0 and not Path(argv0).exists():
        return f"its python {argv0} is gone"
    try:
        found = Path(KernelSpecManager().get_kernel_spec(name).resource_dir).resolve()
    except NoSuchKernel:
        return "not found by jupyter"
    if found != path.parent.resolve():
        return f"another spec found first: {found}"
    return None


def set_kernels(cfg: dict) -> None:
    """The kernels of `cfg['kernels']` ready in this venv, before anything runs: a missing or stale one (re)installed by
    its command, in this venv only (`--prefix`), so a checkout never uses another's kernel. The venv's kernels first
    (`JUPYTER_PREFER_ENV_PATH`: also for the kernels and the commands that the runs start). Stops if one stays broken.
    No `kernels`: no check."""
    import os
    import shlex
    import subprocess

    if cfg.get("kernels") and sys.prefix == sys.base_prefix:
        sys.exit(
            f"error: {sys.executable} is not a venv's python: run with this repo's (.venv/bin/python)"
        )
    os.environ["JUPYTER_PREFER_ENV_PATH"] = "1"
    for name, cmd in (cfg.get("kernels") or {}).items():
        problem = get_kernel_problem(name)
        if problem is None:
            continue
        cmd = cmd.format(
            python=shlex.quote(sys.executable), prefix=shlex.quote(sys.prefix)
        )
        status(f"kernel {name}: {problem}; installing: {cmd}", end="\n")
        p = subprocess.run(
            cmd, shell=True, cwd=ROOT, capture_output=True, text=True, check=False
        )
        problem = get_kernel_problem(name)
        if p.returncode or problem:
            sys.exit(
                f"error: kernel {name}: {problem or 'its install failed'}\n{p.stdout}{p.stderr}"
            )


def run(cfg: dict, selected: list, tag: str):
    """
    Run the selected phases. stderr shows only the current status (phase, cell, step); the cell outputs are kept
    in the executed notebooks in `logs_dir`. The plots that each phase makes or remakes are recorded in the
    version's plots.yaml (`plots_path`; also when the phase fails).

    A failing cell stops the run (exit 1), including a failed command run (`steps_cmds`): roux `run_com` raises on a non-zero exit,
    and `run_tasks` re-raises a failed step. Only cells tagged `raises-exception` are allowed to fail: if all the
    failed cells are such (`tagged_failures`), the phase is done and they are listed.
    """
    import papermill as pm
    from papermill.engines import NotebookExecutionManager
    from papermill.exceptions import PapermillExecutionError

    logs = ROOT / cfg.get("logs_dir", "processed/workflow_logs")
    logs.mkdir(parents=True, exist_ok=True)
    plots_path = ROOT / with_tag(
        cfg.get("plots_path", "processed/${tag}/plots.yaml"), tag
    )
    plots_roots = [
        with_tag(r, tag) for r in cfg.get("plots_roots", ["processed/${tag}"])
    ]
    current = {}

    ## status at the start of each cell
    cell_start = NotebookExecutionManager.cell_start

    def cell_start_status(self, cell, cell_index=None, **kws):
        step = (
            cell_steps(cell.source, current["consts"], cfg.get("steps_cmds"))
            if cell.cell_type == "code"
            else ""
        )
        current["step"] = step
        status(
            f"{current['head']}  cell {cell_index}/{len(self.nb.cells) - 1}"
            + (f"  step: {step}" if step else "")
        )
        return cell_start(self, cell, cell_index, **kws)

    NotebookExecutionManager.cell_start = cell_start_status

    for n, p in enumerate(selected, 1):
        nb = ROOT / p["dir"] / p["run"]
        out = (
            logs
            / f"{datetime.now().strftime('%Y%m%dT%H%M%S')}_{p['id'].replace('/', '_')}.ipynb"
        )
        current.update(
            head=f"[{n}/{len(selected)}] {p['dir']}/{p['run']}"
            + (f" {p['variant']}" if "variant" in p else ""),
            consts=notebook_consts(nb),
            step="",
        )
        status(current["head"])
        started = datetime.now()
        before = snapshot_plots(plots_roots)
        try:
            pm.execute_notebook(
                str(nb),
                str(out),
                parameters=p.get("params") or {},
                kernel_name=p.get("kernel", cfg.get("kernel")),
                cwd=str(ROOT / p["dir"]),
                log_output=False,
                progress_bar=False,
            )
        except PapermillExecutionError as e:
            update_plots(plots_path, before, snapshot_plots(plots_roots), p["id"], tag)
            tagged = tagged_failures(out)
            if tagged:
                status(
                    f"done   {current['head']}  ({str(datetime.now() - started).split('.')[0]})"
                    f"  failed only in raises-exception cells: "
                    + "; ".join(
                        f"cell {i} ({h or 'no heading'}) {n}" for i, h, n in tagged
                    )
                    + f"  log: {out.relative_to(ROOT)}",
                    end="\n",
                )
                continue
            step = current["step"]
            msg = str(e.evalue)
            status(
                f"FAILED {current['head']}  cell {e.cell_index}"
                + (f"  step: {step}" if step else "")
                + f"\n  {e.ename}: {msg[:1000]}{' ...' if len(msg) > 1000 else ''}"
                + f"\n  log: {out.relative_to(ROOT)}",
                end="\n",
            )
            sys.exit(1)
        n_plots = update_plots(
            plots_path, before, snapshot_plots(plots_roots), p["id"], tag
        )
        status(
            f"done   {current['head']}  ({str(datetime.now() - started).split('.')[0]})  {n_plots} plot(s)"
            f"  log: {out.relative_to(ROOT)}",
            end="\n",
        )
    status(f"All {len(selected)} phase(s) done.", end="\n")


def set_version_override(args) -> None:
    """
    `--version`: a temporary override of the git tag for this invocation (roux `get_tag` returns the env var
    `ROUX_TAG`; the phases inherit it). Safe: not an existing git tag (no writing into a tagged version), not with
    --test/--run-label (another version) or --figs/--stats (the docs' facts: the tag's only); a `ROUX_TAG` set
    outside (e.g. a leftover export) stops the run, so that only `--version` sets it.
    """
    import os
    import re
    import subprocess

    if os.environ.get("ROUX_TAG", "") != "":
        sys.exit(
            f"error: ROUX_TAG={os.environ['ROUX_TAG']} is set in the environment: unset it (use --version)."
        )
    if not args.version:
        return
    if args.test or args.run_label or args.figs or args.stats:
        sys.exit("error: --version is not for --test/--run-label/--figs/--stats.")
    if not re.fullmatch(r"v\d+[A-Za-z0-9_.-]*", args.version):
        sys.exit(
            f"error: --version {args.version}: expected e.g. v011_fair (a folder name, starting with v<number>)."
        )
    tags = subprocess.run(
        ["git", "tag"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    if args.version in tags:
        sys.exit(
            f"error: --version {args.version} is a git tag: no override needed (check it out instead)."
        )
    os.environ["ROUX_TAG"] = args.version
    status(
        f"Version override (not a git tag; this invocation only): {args.version}",
        end="\n",
    )


def get_git_state(path: Path) -> dict:
    """The git state of the repository at `path`: its root, commit and uncommitted changes (`git status --porcelain`,
    untracked files included); None if `path` is not in a git repository."""
    import subprocess

    def git(*a) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *a], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "root": git("rev-parse", "--show-toplevel"),
            "commit": git("rev-parse", "--short", "HEAD"),
            "changes": git("status", "--porcelain").splitlines(),
        }
    except subprocess.CalledProcessError:
        return None


def to_runs_log(cfg: dict, tag: str) -> Path:
    """
    One entry per `--go` appended to the version's hidden run log (`runs_log_path`, default
    `processed/${tag}/.runs.yaml`): the time, the command and the git state (`get_git_state`) of this repository and
    of the packages it runs (`runs_log_packages`, default roux; editable: their source repositories), so
    that the outputs are tied to the code that made them, also for a version without a git tag (`--version`).
    """
    import importlib.util

    repos = {"repo": get_git_state(ROOT)}
    for name in cfg.get("runs_log_packages", ["roux"]):
        spec = importlib.util.find_spec(name)
        repos[name] = (
            get_git_state(Path(spec.origin).parent) if spec and spec.origin else None
        )
    p = ROOT / with_tag(cfg.get("runs_log_path", "processed/${tag}/.runs.yaml"), tag)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(
            yaml.safe_dump(
                [
                    {
                        "time": f"{datetime.now():%Y-%m-%dT%H:%M:%S}",
                        "version": tag,
                        "command": " ".join(["roux", "run-workflow"] + sys.argv[2:]),
                        **repos,
                    }
                ],
                sort_keys=False,
            )
        )
    return p


## the review files of the panels
def get_version(test: bool = False, run_label: str = None) -> str:
    """The version of the outputs, as the phases make it: the git tag (`get_tag()`) or `test`, `_<run_label>` appended."""
    from roux.workflow.version import get_tag

    return (get_tag() if not test else "test") + (f"_{run_label}" if run_label else "")


## the indices of a version's folders
## the files of a saved plot's folder (roux `to_plot`), next to its `<plot>.{pdf,png}`
PLOT_FILES = {"__init__.py", "config.yaml", "data.pqt", "plot.py", "stats.yaml"}
## not indexed: the folders of the agent's sandbox
INDEX_SKIP = {".claude"}
## the folders of the logs (the executed notebooks, their params): one line each, their files counted
LOGS_SUFFIX = "_logs"


def get_index(path: Path) -> list:
    """The index of a folder: a path per line (relative to `path`, sorted; a folder `<dir>/` only if empty; a link
    `<path> -> <target>`). A saved plot is one line, `<plot>  [plot: pdf, png, data]`: its files `<plot>.{pdf,png}`
    and, if it holds only the plot files (`PLOT_FILES`), its folder `<plot>/`. A folder of logs (`*_logs`) is one
    line, `<dir>/  [logs: <n> files]`."""
    import os

    ## {folder (relative): (its subfolders, its files and links)}; os.walk doesn't follow the links to folders
    tree, lines = {}, {}
    for d, ds, fs in os.walk(path):
        ds[:] = [s for s in ds if s not in INDEX_SKIP]
        links = [s for s in ds if os.path.islink(os.path.join(d, s))]
        rel = Path(d).relative_to(path).as_posix()
        for s in [s for s in ds if s.endswith(LOGS_SUFFIX) and s not in links]:
            ds.remove(s)  ## not walked: one line
            n = 0
            for _, sub, f in os.walk(os.path.join(d, s)):
                sub[:] = [x for x in sub if x not in INDEX_SKIP]
                n += len(f)
            p = s if rel == "." else f"{rel}/{s}"
            lines[p] = f"{p}/  [logs: {n} files]"
        tree[rel] = ([s for s in ds if s not in links], fs + links)
    join = lambda d, s: s if d == "." else f"{d}/{s}"
    collapsed = set()
    for d, (
        ds,
        fs,
    ) in tree.items():  ## a folder before its subfolders (os.walk, top-down)
        if d in collapsed:
            continue
        plots = {}
        for s in fs:
            stem, ext = os.path.splitext(s)
            if ext in PLOT_EXTS:
                plots.setdefault(stem, [])
                plots[stem].append(ext[1:])
        for stem, fmts in plots.items():
            p = join(d, stem)
            if stem in ds and not tree[p][0] and set(tree[p][1]) <= PLOT_FILES:
                ds.remove(stem)  ## the plot's folder: on the plot's line
                collapsed.add(p)
                fmts.append("data")
            lines[p] = (
                f"{p}  [plot: {', '.join(sorted(fmts, key=lambda f: (f == 'data', f)))}]"
            )
        for s in fs:
            p = join(d, s)
            if os.path.splitext(s)[1] not in PLOT_EXTS:
                lines[p] = p + (
                    f" -> {os.readlink(path / p)}" if os.path.islink(path / p) else ""
                )
        if d != "." and not tree[d][0] and not fs:
            lines[d] = d + "/"
    return [v for _, v in sorted(lines.items())]


def to_indices(cfg: dict, tag: str) -> list:
    """The indices of the version's folders (`index_roots`, `${tag}`: the version; those missing: skipped) into
    `index_path` (`<first part of the root>.txt`, e.g. `.trees/processed.txt`; the latest only: overwritten, git
    keeps the earlier ones), each `get_index` under a header `# <root> <commit> <date>`. Returns the paths."""
    import subprocess

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    out = ROOT / cfg.get("index_path", ".trees")
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in cfg.get(
        "index_roots", ["pre_processed/${tag}", "processed/${tag}", "results/${tag}"]
    ):
        r = with_tag(r, tag)
        if not (ROOT / r).is_dir():
            print(f"warning: --index: {r} not found (skipped)")
            continue
        p = out / f"{Path(r).parts[0]}.txt"
        lines = [f"# {r} {commit} {datetime.now():%Y-%m-%d}"] + get_index(ROOT / r)
        p.write_text("\n".join(lines) + "\n")
        paths.append(p.relative_to(ROOT))
    return paths


## the backup of a version's outputs
def to_backup(path: Path) -> Path:
    """A tar.gz copy of a folder (e.g. `processed/<version>`), next to it: `<yyyymmdd>_<folder name>.tar.gz` (written
    to a `.part` file first, then renamed: an interrupted backup leaves no truncated archive; one of the same day is
    overwritten). Symlinks are kept as links. Returns the archive's path."""
    import tarfile

    if not path.is_dir():
        sys.exit(f"error: --backup: {path} is not a folder.")
    out = path.parent / f"{datetime.now():%Y%m%d}_{path.name}.tar.gz"
    part = out.with_name(out.name + ".part")
    with tarfile.open(part, "w:gz") as tar:
        tar.add(path, arcname=path.name)
    part.replace(out)
    return out


## the parameter gaps between the callers and their steps (`--check-params`; was tests/check_params.py)
def get_edges(workflow_path: str = "workflow.yaml", extra_edges: list = ()) -> set:
    """(caller, step) from the plan printed by `roux run-workflow` (indent = depth), and the `extra_edges` (steps
    called through a helper, not `run_tasks`: [caller, step]; those of existing notebooks)."""
    import subprocess

    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "roux.run",
            "run-workflow",
            "--workflow",
            str(workflow_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    edges, stack, active = set(), [], False
    for line in out.splitlines():
        m = re.match(r"^- (\S+)\s+(.*)$", line)
        if m:
            active, stack = m.group(2).startswith("figs:"), []
            continue
        m = re.match(r"^(\s+)(\S+\.ipynb)", line)
        if m and active and "[skip-execution" not in line:  ## not run
            depth = len(m.group(1)) // 2
            stack = stack[: depth - 1] + [m.group(2)]
            if len(stack) > 1:
                edges.add((stack[-2], stack[-1]))
    return edges | {
        tuple(e)
        for e in extra_edges or []
        if (ROOT / e[0]).exists() and (ROOT / e[1]).exists()
    }


def code(nb: str) -> str:
    cells = json.loads((ROOT / nb).read_text())["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


STOP = re.compile(r"^(sys\.exit\(|raise SystemExit\b)", re.MULTILINE)


def until_stop(nb: str) -> str:
    """The notebook (json) without the cells after its first deliberate stop (top-level `sys.exit(`/`raise SystemExit`)."""
    d = json.loads((ROOT / nb).read_text())
    for i, c in enumerate(d["cells"]):
        if c["cell_type"] == "code" and STOP.search("".join(c["source"])):
            d["cells"] = d["cells"][: i + 1]
            break
    return json.dumps(d)


def undefined(nb: str, known: set) -> list:
    """The names that the notebook `nb` uses but doesn't define (ruff F405/F821; the ruff next to this interpreter, e.g.
    the venv's), minus `known`."""
    import subprocess

    r = subprocess.run(
        [
            str(Path(sys.executable).parent / "ruff"),
            "check",
            "--select",
            "F405,F821",
            "--output-format",
            "json",
            "--no-cache",
            "--stdin-filename",
            str(ROOT / nb),
            "-",
        ],
        input=until_stop(nb),
        capture_output=True,
        text=True,
        check=False,
    )
    names = {
        m.group(1)
        for d in json.loads(r.stdout or "[]")
        if (m := re.search(r"`([^`]+)`", d["message"]))
    }
    return sorted(names - known)


def check_params(
    cfg: dict, workflow_path: str = "workflow.yaml", out: str | None = None
) -> int:
    """
    The parameter gaps between the callers and their step notebooks, statically (no data needed).

    A name that a step uses but neither assigns/imports nor has in its `parameters` cell (ruff F405/F821, minus
    `roux.global_imports` and the builtins) must be passed by every caller (papermill injects the params after the
    `parameters` cell); else a NameError at run time. The call edges: the tree of `roux run-workflow` (the active
    phases). For each such name and caller: whether the caller's code passes it (`name=`, a dict key `'name':`, or a
    `**dict`; a heuristic, so a `True` can still be wrong). A step's code ends at its first deliberate stop (a code
    cell with a top-level `sys.exit(...)` or `raise SystemExit`): the cells after it never run.

    Usage (from the repository root):

        roux run-workflow --check-params              # the steps with gaps, and the names not passed by a caller
        roux run-workflow --check-params --out test/params_gaps.tsv
    Parameters:
        cfg (dict): the workflow (`read_workflow`): its `extra_edges` ([caller, step] notebook pairs).
        workflow_path (str): its path (for the plan of `roux run-workflow`).
        out (str): a tsv of all the (step, name, caller, passed) rows.

    Returns:
        int: the exit code: 1 if a name is not passed by a caller.
    """
    import builtins

    import roux.global_imports as gi

    known = (
        {n for n in dir(gi) if not n.startswith("_")}
        | set(dir(builtins))
        | {"display", "get_ipython"}
    )
    edges = get_edges(workflow_path, cfg.get("extra_edges"))
    und = {t: undefined(t, known) for t in sorted({t for _, t in edges})}
    rows = []
    for c, t in sorted(edges):
        src = code(c)
        for n in und[t]:
            passed = bool(
                re.search(
                    rf"(\b{re.escape(n)}\s*=|['\"]{re.escape(n)}['\"]\s*:|\*\*\w+)", src
                )
            )
            rows.append({"step": t, "name": n, "caller": c, "passed_by_caller": passed})
    print(f"steps: {len(und)} | edges: {len(edges)}")
    for t, names in und.items():
        if names:
            print(f"{t}: undefined {names}")
    gaps = [r for r in rows if not r["passed_by_caller"]]
    print("\nnot passed by a caller:")
    print(
        "\n".join(f"  {r['step']}: {r['name']} (caller {r['caller']})" for r in gaps)
        or "  none"
    )
    if out:
        import pandas as pd

        Path(out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    return 1 if gaps else 0


## the panels of a version (`--check-panels`; was tests/check_panels.py)
def check_panels(cfg: dict, version: str, missing: bool = False) -> int:
    """
    The panels of `figs_path` (e.g. `to_pub.cfg`; `figs`) for a version: whether each panel's plots exist
    (`processed/<version>/...`) and its review file is made (`<review dir>/plots/fig<panel>*.png`, by `roux run-workflow
    --results`), and whose review copies differ from their sources. The panels made outside the workflow
    (`external_figs`) are listed, not counted.

    Usage:
        roux run-workflow --check-panels v010             # exit 1 if a panel's plot is missing
        roux run-workflow --check-panels v010 --missing   # only the panels with something missing

    Returns:
        int: the exit code: 1 if a panel's plot is missing or a review copy is stale.
    """
    import glob

    from omegaconf import OmegaConf

    from roux.workflow.pub import get_panels, get_review_stale

    figs_path = ROOT / cfg.get("figs_path", "to_pub.cfg")
    kws, review_path = read_review_cfg(figs_path, version)
    external = [str(x) for x in OmegaConf.load(figs_path).get("external_figs", [])]
    bad = []
    for pid, plots in get_panels(version, figs_path).items():
        ## a plot: a file, or a saved plot's folder (+ .pdf/.png next to it)
        made = [p for p in plots if glob.glob(glob.escape(p) + "*")]
        review = glob.glob(f"{review_path}/plots/fig{pid}.png") + glob.glob(
            f"{review_path}/plots/fig{pid}[0-9]*.png"
        )
        ok = len(made) == len(plots)
        if not ok and pid not in external:
            bad.append(pid)
        if missing and ok and review:
            continue
        tag = "ext " if pid in external else ("ok  " if ok else "FAIL")
        print(
            f"{tag} {pid:4} plots {len(made)}/{len(plots)}  review {'yes' if review else 'no '}  {plots[0][:90]}"
        )
    print(
        f"\n{len(bad)} panel(s) with missing plots: {' '.join(bad)}"
        if bad
        else "\nall panels' plots made"
    )
    ## the review copies vs their sources (roux `get_review_stale`, also checked before `--figs`)
    stale = get_review_stale(str(review_path), kws["figs"], input_path=str(ROOT))
    print(
        f"{len(stale)} review cop(ies) stale (run `roux run-workflow --results`):"
        + "".join(f"\n  - {k}: {', '.join(v)}" for k, v in stale.items())
        if stale
        else "the review copies as their sources"
    )
    return 1 if bad or stale else 0


## a phase as a test run (`--test-phase`; was tests/run_phase.py)
def to_bak(label: str, cfg: dict | None = None) -> list:
    """Move the outputs of a test run (`test_outputs` of `cfg`, path templates with `{label}`; default
    `processed/test_<label>/` and its `_procd.yaml`) to `<test_bak_dir>/<date>_test_<label>/` (default `processed/.bak`)."""
    import shutil

    cfg = cfg or {}
    src = [
        ROOT / t.format(label=label)
        for t in cfg.get(
            "test_outputs",
            ["processed/test_{label}", "processed/test_{label}_procd.yaml"],
        )
    ]
    dst = (
        ROOT
        / cfg.get("test_bak_dir", "processed/.bak")
        / f"{datetime.now().strftime('%Y%m%d')}_test_{label}"
    )
    moved = []
    for p in src:
        if p.exists():
            dst.mkdir(parents=True, exist_ok=True)
            assert not (dst / p.name).exists(), dst / p.name
            shutil.move(str(p), str(dst / p.name))
            moved.append(f"{p.relative_to(ROOT)} -> {(dst / p.name).relative_to(ROOT)}")
    return moved


def run_phase(cfg: dict, args) -> None:
    """
    A phase's `run.ipynb` as a test run: `test=True`, `run_label=<label>` -> the outputs in `processed/test_<label>/` (the
    version that the metadata makes of them). Replaces the per-run scripts of `.tmp`.

    Usage (from the repository root):

        roux run-workflow --test-phase nbs_01_pre small -p 'samples=[a,b]'
        roux run-workflow --test-phase nbs_01_pre small --params-file my_params.yaml
        roux run-workflow --test-phase nbs_02_ana small -p metadata_path=../processed/test_small/metadata.yaml --run 01_x.ipynb
        roux run-workflow --test-phase nbs_01_pre small --bak      # an existing processed/test_small/ to .bak first
        roux run-workflow --test-phase nbs_02_ana small --results  # then the review files of the panels

    - `-p key=value` (repeatable; the value is read as yaml) and `--params-file` (yaml) override the notebook's params;
      `test` and `run_label` are set unless given (`--no-test`: neither, e.g. for a step notebook).
    - Logs: `<test_logs_dir>/<phase>_<label>.log` and the executed notebook `.ipynb` (default `test/runs`).
    - `--bak`: before the run, its outputs (`test_outputs`; default `processed/test_<label>/` and
      `processed/test_<label>_procd.yaml`) are moved to `<test_bak_dir>/<date>_test_<label>/` (default `processed/.bak`;
      a run skips the existing outputs, so this remakes them; `to_bak`).
    - `--results`: after the run, the review files of the panels of `processed/test_<label>/` in
      `results/test_<label>/plots/` (`review`: roux `to_review` of `to_pub.cfg`, `${tag}` = `test_<label>`; not all
      the panels expected: the missing ones listed).
    - The folder of this interpreter (e.g. `.venv/bin`) goes first on the PATH of the kernel, as in an activated venv
      (the tools that the steps run by name, e.g. ruff for `to_plot(validate=True)`).
    - Exit 1 on a failed cell (its index, error and the log are printed); exit 0 if all the failed cells are tagged
      `raises-exception` (`tagged_failures`: allowed to fail; they are listed).
    Parameters:
        cfg (dict): the workflow (`read_workflow`).
        args: the arguments of `roux run-workflow` (`test_phase`: [phase, label], `param`, `params_file`, `run`,
            `kernel`, `no_test`, `bak`, `results`).
    """
    import os

    args.phase, args.label = args.test_phase

    params = {} if args.no_test else {"test": True, "run_label": args.label}
    if args.params_file:
        params.update(yaml.safe_load(Path(args.params_file).read_text()) or {})
    for kv in args.param:
        k, v = kv.split("=", 1)
        params[k] = yaml.safe_load(v)
    if args.bak:
        for line in to_bak(args.label, cfg):
            print("moved:", line)

    import papermill as pm
    from papermill.exceptions import PapermillExecutionError

    nb = ROOT / args.phase / args.run
    assert nb.exists(), nb
    logs = ROOT / cfg.get("test_logs_dir", "test/runs")
    logs.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{args.phase.strip('/').replace('/', '_')}_{Path(args.run).stem}_{args.label}"
    )
    out, log = logs / f"{stem}.ipynb", logs / f"{stem}.log"
    ## as an activated venv: the tools next to this interpreter (e.g. ruff, which roux's `to_plot(validate=True)` runs)
    ## on the PATH of the kernel and its commands
    bin_dir = str(Path(sys.executable).parent)
    if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    print(f"{nb.relative_to(ROOT)} {params}\nlog: {log.relative_to(ROOT)}")
    ## the plots that the phase makes: recorded in the version's plots.yaml (as `roux run-workflow --go`)
    sys.path.insert(0, str(ROOT))
    set_kernels(cfg)  ## the kernels ready in this venv (as `roux run-workflow --go`)
    ## the version the phase writes to: the test's, else (`--no-test`, e.g. a scan's run variants) the git tag's
    from roux.workflow.version import get_tag

    tag = get_tag() if args.no_test else f"test_{args.label}"
    phase = get_phase_id({"dir": args.phase.strip("/"), "run": args.run})
    plots_path = ROOT / with_tag(
        cfg.get("plots_path", "processed/${tag}/plots.yaml"), tag
    )
    plots_roots = [
        with_tag(r, tag) for r in cfg.get("plots_roots", ["processed/${tag}"])
    ]
    before = snapshot_plots(plots_roots)
    started = datetime.now()
    try:
        ## the cell outputs (stdout, stderr) in the log
        with open(log, "w") as f:
            pm.execute_notebook(
                str(nb),
                str(out),
                parameters=params,
                kernel_name=args.kernel,
                cwd=str(nb.parent),
                progress_bar=False,
                stdout_file=f,
                stderr_file=f,
            )
    except PapermillExecutionError as e:
        n_plots = update_plots(
            plots_path, before, snapshot_plots(plots_roots), phase, tag
        )
        tagged = tagged_failures(out)
        if not tagged:
            sys.exit(
                f"FAILED cell {e.cell_index}: {e.ename}: {str(e.evalue)[:1000]}\n  notebook: {out.relative_to(ROOT)}"
            )
        print("failed only in raises-exception cells (allowed):")
        for i, h, n in tagged:
            print(f"  cell {i} ({h or 'no heading'}): {n}")
    else:
        n_plots = update_plots(
            plots_path, before, snapshot_plots(plots_roots), phase, tag
        )
    print(
        f"done ({str(datetime.now() - started).split('.')[0]}): {n_plots} plot(s); {out.relative_to(ROOT)}"
    )

    if args.results:
        ## as `roux run-workflow --results --test --run-label <label>`: results/test_<label>/plots/
        out = review(ROOT / cfg.get("figs_path", "to_pub.cfg"), tag=tag)
        print(f"review: {out.relative_to(ROOT)}/plots/")


def exit_figs_failed(failed: list) -> None:
    """After all the figures (`--figs`): exit 1 if a plot was not drawn or an edit failed (`failed`, from
    `compose_figs`; the figures saved with those areas blank or unedited); the warnings stay warnings."""
    if failed:
        sys.exit(
            f"error: --figs: {len(failed)} plot(s) not drawn or edit(s) failed (the figures saved with those areas "
            "blank or unedited):" + "".join(f"\n  - {s}" for s in failed)
        )


def run_workflow(argv: list | None = None):
    """
    Run the notebook workflow laid out in `workflow.yaml` (from the repository root; `roux run-workflow --help`).

    Parameters:
        argv (list): the arguments (default: those of the command line).
    """
    global ROOT
    ROOT = Path.cwd().resolve()
    ap = argparse.ArgumentParser(
        prog="roux run-workflow",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--workflow", default=str(ROOT / "workflow.yaml"))
    ap.add_argument(
        "--only", action="append", help="phases to run (comma-separated, repeatable)"
    )
    ap.add_argument(
        "--skip", action="append", help="phases to skip (comma-separated, repeatable)"
    )
    ap.add_argument("--from", dest="start", help="first phase to run")
    ap.add_argument("--to", dest="stop", help="last phase to run")
    ap.add_argument(
        "--panels",
        action="append",
        help="the phases that made these panels, e.g. 2B,3C (the version's plots.yaml)",
    )
    ap.add_argument(
        "--go",
        action="store_true",
        help="run the selected phases (default: check only), then the review files of the panels",
    )
    ap.add_argument(
        "--results",
        action="store_true",
        help="only the review files of the panels (`figs_path`'s to_review; results/<version>/plots/) of the version "
        "(see --test, --run-label); with --go: the run, then the review files",
    )
    ap.add_argument(
        "--no-results", action="store_true", help="--go without the review files"
    )
    ap.add_argument(
        "--figs",
        nargs="?",
        const="all",
        help="only the figures (comma-separated ids, e.g. 1,S2; none: all those of `figs_layout_path`) of the version "
        "of the git tag, composed from their panels' plots into `figs_output_path` (the latest only); with --go: the run, "
        "then the figures",
    )
    ap.add_argument(
        "--validate",
        action="store_true",
        help="with --figs: a plot not drawn or a box too small for its plot stops its figure (else: a warning)",
    )
    ap.add_argument(
        "--force-layout",
        action="store_true",
        help="with --figs: the layout as set (desired), the plots' own margins in their boxes; default: each plot "
        "fitted to its box, the outer limit of everything it draws (adjusted)",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="with --figs: also the plots' own output (prints, info logs) and the adjusted layout; default: only the "
        "warnings and errors",
    )
    ap.add_argument(
        "--stats",
        action="store_true",
        help="only the stats of the panels for the manuscript (of the version of the git tag): the stats saved with "
        "each plot of `figs_path`, as they are (no replot), into `stats_path` (one file, the latest only; the placeholders of `stats_docs` without a stat "
        "listed); with --go: the run, the review files, then the stats",
    )
    ap.add_argument(
        "--variants",
        action="append",
        help="the step run variants to run too, after their phase (labels, e.g. method_random; `variants` in workflow.yaml)",
    )
    ap.add_argument(
        "--test",
        action="store_true",
        help="the version `test[_<run label>]` (the review, the figure report, --panels; not --figs)",
    )
    ap.add_argument(
        "--run-label", help="the version `<git tag or test>_<run label>` (as --test)"
    )
    ap.add_argument(
        "--version",
        help="a temporary override of the git tag, for this invocation only (e.g. v011_fair, before it is tagged): "
        "the phases (`get_tag`, roux: the env var ROUX_TAG) write to `processed/<version>/`; not an existing git tag; "
        "not with --test/--run-label/--figs/--stats",
    )
    ap.add_argument(
        "--backup",
        nargs="?",
        const="",
        metavar="FOLDER",
        help="only a tar.gz copy of a folder, next to it: `<yyyymmdd>_<folder>.tar.gz`; default: the version's outputs "
        "(`backup_path` of the workflow file, else `processed/${tag}`; see --test, --run-label); with --go: after the run",
    )
    ap.add_argument(
        "--index",
        action="store_true",
        help="only the indices of the version's folders (`index_roots`) into `index_path` (`<root>.txt`, a path per "
        "line; see --test, --run-label); a separate execution (not with --go, --results, ...)",
    )
    ## the checks and the tools (each runs alone; were tests/*.py and `python -m modules.viz.*`)
    ap.add_argument(
        "--check-params",
        action="store_true",
        help="only the parameter gaps between the callers and "
        "their step notebooks, statically (`check_params`); exit 1 if a name is not passed",
    )
    ap.add_argument(
        "--out",
        help="with --check-params: a tsv of all the (step, name, caller, passed) rows",
    )
    ap.add_argument(
        "--check-panels",
        metavar="VERSION",
        help="only the panels' plots and review copies of the "
        "version (`check_panels`); exit 1 if a plot is missing or a review copy stale",
    )
    ap.add_argument(
        "--missing",
        action="store_true",
        help="with --check-panels: only the panels with something missing",
    )
    ap.add_argument(
        "--test-phase",
        nargs=2,
        metavar=("PHASE", "LABEL"),
        help="only a phase's run notebook as a test "
        "run, outputs in processed/test_<label>/ (`run_phase`); with --results: then its review files",
    )
    ap.add_argument(
        "-p",
        "--param",
        action="append",
        default=[],
        help="with --test-phase: key=value (yaml value), repeatable",
    )
    ap.add_argument("--params-file", help="with --test-phase: a yaml of params")
    ap.add_argument(
        "--run",
        default="run.ipynb",
        help="with --test-phase: the notebook of the phase folder",
    )
    ap.add_argument(
        "--kernel",
        default=None,
        help="with --test-phase: the kernel (default: the notebook's)",
    )
    ap.add_argument(
        "--no-test",
        action="store_true",
        help="with --test-phase: don't set test/run_label",
    )
    ap.add_argument(
        "--bak",
        action="store_true",
        help="with --test-phase: move the outputs of an earlier test run (`test_outputs` of the workflow file, "
        "default processed/test_<label>/) to `test_bak_dir` (processed/.bak) first",
    )
    ap.add_argument(
        "--save-stats",
        nargs="+",
        metavar="PLOT",
        help="only saved plots (paths without suffix) re-saved "
        "with their stats (`roux.workflow.stats.save_stats`; redrawn from `plots_cwd`)",
    )
    ap.add_argument(
        "--replot",
        action="store_true",
        help="with --save-stats: the plots saved again (pdf, png)",
    )
    ap.add_argument(
        "--no-png-check",
        action="store_true",
        help="with --save-stats: no check of the redrawn png",
    )
    ap.add_argument(
        "--from-data",
        metavar="FUNC",
        help="with --save-stats: the stats from the saved data by "
        "<module>.<function> (rewire-only: no replot)",
    )
    ap.add_argument(
        "--figs-editor",
        action="store_true",
        help="only the figs layout editor (an html page) from the "
        "figs layout config (`roux.workflow.figs_layout`)",
    )
    ap.add_argument(
        "--layout",
        help="with --figs-editor: the figs layout config (default `figs_layout_path`)",
    )
    ap.add_argument(
        "--html",
        help="with --figs-editor: the editor (default to_docs/figs_layout.html)",
    )
    ap.add_argument(
        "--assets",
        nargs="*",
        metavar="PDF DIR",
        help="only the assets (svgs) from the pages of the "
        "assets pdf, if newer (default `figs_assets_source` and `figs_assets_path`; `roux.workflow.figs_assets`)",
    )
    ap.add_argument(
        "--force", action="store_true", help="with --assets: all the pages again"
    )
    args = ap.parse_args(argv)

    cfg = read_workflow(Path(args.workflow))
    ## without the figs_path file: the phases only (no panels); the figure parts skipped
    figs_path = ROOT / cfg.get("figs_path", "to_pub.cfg")
    figs_rel = figs_path.relative_to(ROOT)
    has_figs = figs_path.exists()
    ## the checks and the tools: each runs alone
    if args.check_params:
        sys.exit(check_params(cfg, args.workflow, out=args.out))
    if args.check_panels and not has_figs:
        sys.exit(f"error: --check-panels needs {figs_rel} (figs_path), absent")
    if args.check_panels:
        sys.exit(check_panels(cfg, args.check_panels, missing=args.missing))
    if args.test_phase:
        return run_phase(cfg, args)
    if args.save_stats:
        from roux.workflow.stats import save_stats

        sys.path.insert(
            0, str(ROOT)
        )  ## the saved plot scripts import the repository's packages
        save_stats(
            args.save_stats,
            check_png=not args.no_png_check,
            replot=args.replot,
            from_data=args.from_data,
            cwd=ROOT / cfg["plots_cwd"] if cfg.get("plots_cwd") else None,
        )
        return
    if args.figs_editor:
        from roux.workflow.figs_layout import HTML_PATH, to_layout_html_file
        from roux.workflow.pub import read_pub_cfg

        if not cfg.get("figs_editor_template"):
            sys.exit(
                "error: --figs-editor needs `figs_editor_template` in workflow.yaml"
            )

        ## the default titles: the labels of the figs_path (its `${tag}`: the version of the git tag); the previews:
        ## the review pngs of that version (as `review` makes them)
        figs_path = ROOT / cfg.get("figs_path", "to_pub.cfg")
        tag = get_version()
        figs, plots_dir = (
            (
                read_pub_cfg(figs_path, tag=tag).get("figs"),
                read_review_cfg(figs_path, tag)[1] / "plots",
            )
            if figs_path.exists()
            else (None, None)
        )

        print(
            to_layout_html_file(
                ROOT / cfg["figs_editor_template"],
                args.layout or cfg.get("figs_layout_path", "to_docs/figs_layout.yaml"),
                args.html or HTML_PATH,
                figs=figs,
                plots_dir=plots_dir,
            )
        )
        return
    if args.assets is not None:
        from roux.workflow.figs_assets import to_assets

        if len(args.assets) not in (0, 2):
            sys.exit(
                "error: --assets takes the pdf and the folder of the svgs, or nothing (the defaults)."
            )
        pdf, out = args.assets or [
            cfg.get("figs_assets_source", "to_docs/assets.pdf"),
            cfg.get("figs_assets_path", "to_docs/assets"),
        ]
        for p in to_assets(pdf, out, force=args.force):
            print(p)
        return

    def check_figs_review(tag: str) -> None:
        """Before the figures (`figs`, ids; empty: all): their panels' review copies as their sources (roux
        `check_review`; also `--check-panels`); a stale one: an error (run `--results`)."""
        from roux.workflow import pub

        kws, review_path = read_review_cfg(
            ROOT / cfg.get("figs_path", "to_pub.cfg"), tag
        )
        try:
            pub.check_review(
                str(review_path), kws["figs"], ids=figs, input_path=str(ROOT)
            )
        except ValueError as e:
            sys.exit(f"error: {e}. Run `roux run-workflow --results` first.")

    figs = [] if args.figs in (None, "all") else [f for f in args.figs.split(",") if f]
    if (args.validate or args.force_layout or args.verbose) and not args.figs:
        sys.exit("error: --validate/--force-layout/--verbose are for --figs.")
    if (args.figs or args.stats) and (args.test or args.run_label):
        ## figs_output_path and stats_path keep the latest only: not those of a test version
        sys.exit(
            "error: --figs/--stats make the figures/stats of the version of the git tag (the latest); "
            "not with --test/--run-label."
        )
    if args.go and (args.test or args.run_label):
        ## the phases run with the params of workflow.yaml: the review would not be of the version that they make
        sys.exit(
            "error: --test/--run-label name the version of --results/--figs only; --go doesn't pass them to the phases."
        )
    set_version_override(args)
    if args.index:
        ## a separate execution: nothing else runs with it
        others = [
            k
            for k in (
                "go",
                "results",
                "figs",
                "stats",
                "backup",
                "only",
                "skip",
                "start",
                "stop",
                "panels",
                "variants",
            )
            if getattr(args, k) not in (None, False)
        ]
        if others:
            sys.exit(
                f"error: --index runs alone (with --test/--run-label at most), not with: {', '.join('--' + k for k in others)}."
            )
        tag = get_version(args.test, args.run_label)
        for p in to_indices(cfg, tag):
            print(f"index ({tag}): {p}")
        return
    if not has_figs:
        if args.panels:
            sys.exit(f"error: --panels needs {figs_rel} (figs_path), absent")
        skipped = [f"--{k}" for k in ("results", "figs", "stats") if getattr(args, k)]
        skipped += ["the review"] * bool(args.go and not args.no_results)
        if skipped:
            print(
                f"warning: {figs_rel} (figs_path) is absent: {', '.join(skipped)} skipped"
            )
        if skipped and not args.go and args.backup is None:
            return  ## only figure commands: nothing else to do
        args.results = args.figs = args.stats = None
        args.no_results = True

    def get_backup_path(tag: str) -> Path:
        """The folder of --backup: the one given, else the version's outputs (`backup_path`, `processed/${tag}`)."""
        return ROOT / (
            args.backup or with_tag(cfg.get("backup_path", "processed/${tag}"), tag)
        )

    if (
        args.results or args.figs or args.stats or args.backup is not None
    ) and not args.go:
        tag = get_version(args.test, args.run_label)
        if args.backup is not None:
            print(f"backup: {to_backup(get_backup_path(tag)).relative_to(ROOT)}")
        if args.results:
            out = review(ROOT / cfg.get("figs_path", "to_pub.cfg"), tag=tag)
            print(f"review ({tag}): {out.relative_to(ROOT)}/plots/")
        if args.stats:
            from roux.workflow.stats import compose_stats, print_stats_missing

            print_stats_missing(compose_stats(cfg, tag), tag)
        if args.figs:
            from roux.workflow.figs import compose_figs

            check_figs_review(tag)
            failed = []
            for p in compose_figs(
                cfg,
                figs,
                tag,
                validate=args.validate,
                force_layout=args.force_layout,
                verbose=args.verbose,
                failed=failed,
            ):
                print(f"figure ({tag}): {p}")
            exit_figs_failed(failed)
        return
    ## the version: its plots (plots.yaml) for the figure report and `--panels`
    tag = get_version(args.test, args.run_label)
    panels = read_panels(figs_path) if has_figs else {}
    plots = read_plots(cfg, tag, required=bool(args.panels))
    external = (
        (yaml.safe_load(figs_path.read_text()) or {}).get("external_figs") or []
        if has_figs
        else []
    )
    selected = select(cfg["phases"], args, panel_phases(panels, plots or {}))
    for line in set_parallel(selected):
        print(line)
    report = check(cfg, selected, panels, plots, external, tag)
    if not has_figs:
        report["figs"] = False  ## no figure report
    if not args.go or report["errors"]:
        print_report(report)
    else:
        status(
            f"Check passed: {len(selected)} phase(s) to run ({len(report['warnings'])} warning(s), "
            f"{len(report['external'])} external link(s); see `roux run-workflow`).",
            end="\n",
        )
    if report["errors"]:
        sys.exit(f"\nAborted: {len(report['errors'])} error(s).")
    if not selected:
        sys.exit("\nNothing selected.")
    if args.go:
        set_kernels(cfg)
        status(f"run log: {to_runs_log(cfg, tag).relative_to(ROOT)}", end="\n")
        run(cfg, add_variants(selected, split(args.variants)), tag)
        if not args.no_results:
            out = review(figs_path, tag=tag)
            status(f"review ({tag}): {out.relative_to(ROOT)}/plots/", end="\n")
        if args.stats:
            from roux.workflow.stats import compose_stats, print_stats_missing

            print_stats_missing(compose_stats(cfg, tag), tag)
        if args.figs:
            from roux.workflow.figs import compose_figs

            check_figs_review(tag)
            failed = []
            for p in compose_figs(
                cfg,
                figs,
                tag,
                validate=args.validate,
                force_layout=args.force_layout,
                verbose=args.verbose,
                failed=failed,
            ):
                status(f"figure ({tag}): {p}", end="\n")
        if args.backup is not None:
            status(
                f"backup: {to_backup(get_backup_path(tag)).relative_to(ROOT)}", end="\n"
            )
        if args.figs:
            exit_figs_failed(failed)
    else:
        print("\nCheck passed. Add --go to run the selected phases.")


if __name__ == "__main__":
    run_workflow()
