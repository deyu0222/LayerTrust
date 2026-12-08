"""Execute the Colab notebook end to end in dry-run mode (mock server, synthetic data).
Skipped when nbclient is not installed."""

import os
import shutil
import subprocess

import pytest

nbclient = pytest.importorskip("nbclient")
import nbformat  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_colab_notebook_dry_run(tmp_path, monkeypatch):
    code = tmp_path / "code"
    shutil.copytree(ROOT, code, ignore=shutil.ignore_patterns(".git", "cache", "results", "data", "__pycache__"))
    subprocess.run(["python3", "notebooks/build_colab_notebook.py"], cwd=code, check=True)
    for k, v in {"LT_MOCK": "1", "LT_CODE_DIR": str(code), "LT_DRIVE": str(tmp_path / "drive")}.items():
        monkeypatch.setenv(k, v)
    for run in (1, 2):  # the second run is a new session that must resume from "Drive"
        nb = nbformat.read(code / "notebooks" / "layertrust_rq1_colab.ipynb", as_version=4)
        nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                                resources={"metadata": {"path": str(tmp_path)}}).execute()
        out = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code"
                      for o in c.get("outputs", []) if o.get("output_type") == "stream")
        assert "done" in out
        if run == 1:
            shutil.rmtree(code / "results")
            shutil.rmtree(code / "cache")
        else:
            assert "0 jobs to run" in out
    assert (tmp_path / "drive" / "layertrust_rq1_outputs.zip").exists()
    assert (tmp_path / "drive" / "results" / "rq1_test.jsonl").exists()
