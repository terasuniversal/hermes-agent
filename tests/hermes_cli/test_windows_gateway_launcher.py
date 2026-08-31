"""Regression tests for hidden Windows gateway startup diagnostics."""

import os
import subprocess
import sys


def test_child_startup_failure_leaves_diagnostic_output(tmp_path):
    env = os.environ.copy()
    env.update(
        {
            "HERMES_GATEWAY_LOG_DIR": str(tmp_path / "logs"),
            "HERMES_GATEWAY_SOURCE_ROOT": r"C:\service\repo",
            "HERMES_GATEWAY_SOURCE_BRANCH": "release/v2.2",
            "HERMES_GATEWAY_SOURCE_COMMIT": "a" * 40,
            "HERMES_GATEWAY_WORKING_DIR": str(tmp_path),
        }
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "hermes_cli.windows_gateway_launcher",
            "--",
            "-m",
            "hermes_module_that_does_not_exist",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    launcher_log = (tmp_path / "logs" / "launcher.log").read_text(encoding="utf-8")
    stderr_log = (tmp_path / "logs" / "child.stderr.log").read_text(encoding="utf-8")
    assert "source_root=C:\\service\\repo" in launcher_log
    assert "child_pid=" in launcher_log
    assert "child_exit_code=" in launcher_log
    assert "No module named" in stderr_log
