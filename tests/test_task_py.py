"""`run_tasks` with `runner='py'` and a `.py` script: in-process, its `run(**params)` per params (no kernel)."""

from pathlib import Path


def test_run_tasks_py_in_process(tmp_path, monkeypatch):
    from roux.workflow.task import run_tasks

    monkeypatch.delenv("VIRTUAL_ENV", raising=False)  ## no kernel inferred
    monkeypatch.setenv("ROUX_CACHE_DIR", str(tmp_path / "cache"))
    script = tmp_path / "step.py"
    script.write_text(
        "from pathlib import Path\n\n\n"
        "def run(input_path, output_path):\n"
        "    Path(output_path).write_text(Path(input_path).read_text().upper())\n"
    )
    (tmp_path / "in.txt").write_text("a")
    (tmp_path / "done.txt").write_text("kept")  ## an existing output: skipped
    params = [
        {
            "input_path": str(tmp_path / "in.txt"),
            "output_path": str(tmp_path / f"{k}.txt"),
        }
        for k in ["out", "done"]
    ]
    res = run_tasks(str(script), params=params, runner="py")
    assert (tmp_path / "out.txt").read_text() == "A"
    assert (tmp_path / "done.txt").read_text() == "kept"
    assert list(res) == params[:1]
