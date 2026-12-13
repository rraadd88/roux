"""`roux run-workflow` (roux/workflow/phases.py): the static check of the phases on a toy repository."""

import json

import pytest
import yaml


def _nb(path, *sources, tags=None):
    """A notebook of code cells (`tags`: those of the first cell)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cells = [
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {"tags": tags} if tags and i == 0 else {},
            "outputs": [],
            "source": s,
        }
        for i, s in enumerate(sources)
    ]
    path.write_text(
        json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5})
    )


def test_run_workflow_check(tmp_path, monkeypatch, capsys):
    from roux.workflow.phases import run_workflow

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ROUX_TAG", raising=False)
    (tmp_path / "workflow.yaml").write_text(
        "phases:\n- dir: nbs_01\n  needs: [nbs_00]\n- dir: nbs_00\n# - dir: nbs_02\n"
    )
    (tmp_path / "to_pub.cfg").write_text(yaml.safe_dump({"figs": {}}))
    _nb(tmp_path / "nbs_00/run.ipynb", "x = 1")
    _nb(
        tmp_path / "nbs_01/run.ipynb",
        "source_path = '.'",
        "run_tasks(f'{source_path}/010_step.ipynb', input_paths=[])\nrun_tasks('../../ext/x.ipynb')",
    )
    _nb(tmp_path / "nbs_01/010_step.ipynb", "## params\na = 1", tags=["parameters"])
    ## an error: a phase needs a later one; the step's run_tasks target and the external one listed
    with pytest.raises(SystemExit, match="Aborted: 1 error"):
        run_workflow([])
    out = capsys.readouterr().out
    assert "- nbs_02  [commented out: not ready]" in out
    assert "  nbs_01/010_step.ipynb" in out
    assert "../../ext/x.ipynb  [external, not checked]" in out
    assert "nbs_01: needs 'nbs_00', which comes later in workflow.yaml" in out
    ## fixed: the check passes; a missing step: an error
    (tmp_path / "workflow.yaml").write_text(
        "phases:\n- dir: nbs_00\n- dir: nbs_01\n  needs: [nbs_00]\n"
    )
    run_workflow([])
    assert "Check passed. Add --go" in capsys.readouterr().out
    (tmp_path / "nbs_01/010_step.ipynb").unlink()
    with pytest.raises(SystemExit):
        run_workflow(["--only", "nbs_01"])
    assert "run_tasks target missing: ./010_step.ipynb" in capsys.readouterr().out


def test_run_workflow_other_repo(tmp_path, monkeypatch, capsys):
    """A repository of the same layout: no figs_path file, no stats keys, no kernels; the test run's paths from
    workflow.yaml."""
    from roux.workflow import phases
    from roux.workflow.stats import compose_stats

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ROUX_TAG", raising=False)
    (tmp_path / "workflow.yaml").write_text("phases:\n- dir: nbs_00\n")
    _nb(tmp_path / "nbs_00/run.ipynb", "x = 1")
    ## G1, P29: no to_pub.cfg: the phases only (the check passes, no figure report); the figure parts skipped
    phases.run_workflow([])
    out = capsys.readouterr().out
    assert "- nbs_00  figs: -" in out and "Figures: none (no figs_path file)" in out
    assert "Check passed. Add --go" in out
    phases.run_workflow(["--results"])
    assert (
        "to_pub.cfg (figs_path) is absent: --results skipped" in capsys.readouterr().out
    )
    with pytest.raises(SystemExit, match="--panels needs to_pub.cfg"):
        phases.run_workflow(["--panels", "1A"])
    with pytest.raises(SystemExit, match="--check-panels needs to_pub.cfg"):
        phases.run_workflow(["--check-panels", "v1"])
    ## G2: --stats without its keys
    with pytest.raises(SystemExit, match="needs `stats_path`"):
        compose_stats({}, "v1")
    ## G4: no kernels: no venv check
    monkeypatch.setattr(phases.sys, "base_prefix", phases.sys.prefix)
    phases.set_kernels({})
    with pytest.raises(SystemExit, match="not a venv's python"):
        phases.set_kernels({"kernels": {"k": "true"}})
    ## G3: the outputs of a test run moved by --bak
    (tmp_path / "out/t_a").mkdir(parents=True)
    moved = phases.to_bak(
        "a", {"test_outputs": ["out/t_{label}", "out/missing"], "test_bak_dir": "bak"}
    )
    assert len(moved) == 1 and moved[0].startswith("out/t_a -> bak/")
    assert not (tmp_path / "out/t_a").exists()
