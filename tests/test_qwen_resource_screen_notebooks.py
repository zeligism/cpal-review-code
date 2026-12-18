"""Execute notebook report code as regression fixtures, without launching Jupyter/training."""

import contextlib
import io
import json
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from test_qwen_resource_screen import CONFIGS, METHODS, _write_case, settings_by_case


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("notebook", ["plot_qwen_resource_screen.ipynb", "audit_qwen_resource_screen.ipynb"])
@pytest.mark.parametrize("scenario", ["missing", "mixed"])
def test_report_notebook_code_handles_missing_and_mixed_outcomes(
    tmp_path, monkeypatch, notebook, scenario, settings_by_case,
):
    source = json.loads((REPO_ROOT / "notebooks" / notebook).read_text())
    before = json.dumps(source, sort_keys=True)
    output = tmp_path / "reports"
    monkeypatch.setenv("QWEN_RESOURCE_SCREEN_OUTPUT_BASE", str(tmp_path))
    monkeypatch.setenv("QWEN_RESOURCE_SCREEN_REPORT_DIR", str(output))
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr("IPython.display.display", lambda *args, **kwargs: None)
    # Inherited settings, finite results and descriptor-aware metrics are fixture
    # data only. Do not serialize fabricated results into repository output roots.
    if scenario == "mixed":
        for config in CONFIGS:
            _write_case(tmp_path, config, METHODS[0], settings_by_case)
            _write_case(tmp_path, config, METHODS[1], settings_by_case, status="oom", measured=17)
            _write_case(tmp_path, config, METHODS[2], settings_by_case, status="failed", measured=18)
    namespace = {}
    original_path = sys.path[:]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for cell in source["cells"]:
                if cell["cell_type"] == "code":
                    # Handle both VS Code virtual-document lines and .ipynb JSON lines.
                    lines = cell["source"]
                    code = lines if isinstance(lines, str) else (
                        "".join(lines) if any(line.endswith("\n") for line in lines) else "\n".join(lines)
                    )
                    exec(compile(code, notebook, "exec"), namespace)
        assert len(namespace["rows"]) == 12
        assert {row["status"] for row in namespace["rows"]} == (
            {"completed", "failed", "oom"} if scenario == "mixed" else {"missing"}
        )
        expected = "results.json" if notebook.startswith("plot_") else "settings_and_measurement_audit.json"
        exported = json.loads((output / expected).read_text())
        assert len(exported if isinstance(exported, list) else exported["runs"]) == 12
        if notebook.startswith("plot_"):
            assert len(list(output.glob("*.pdf"))) == 6
        assert before == json.dumps(json.loads((REPO_ROOT / "notebooks" / notebook).read_text()), sort_keys=True)
    finally:
        sys.path[:] = original_path
        plt.close("all")