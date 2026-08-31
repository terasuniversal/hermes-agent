"""Hidden Windows gateway child launcher with durable startup diagnostics."""

from __future__ import annotations

import datetime as _datetime
import os
from pathlib import Path
import subprocess
import sys


_MAX_LOG_BYTES = 5 * 1024 * 1024


def _rotate(path: Path) -> None:
    if not path.is_file() or path.stat().st_size <= _MAX_LOG_BYTES:
        return
    backup = path.with_name(path.name + ".1")
    try:
        backup.unlink(missing_ok=True)
        path.replace(backup)
    except OSError:
        pass


def _append(path: Path, text: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _rotate(path)
        with path.open("a", encoding="utf-8", newline="") as handle:
            handle.write(text)
    except OSError:
        pass


def _timestamp() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat()


def main() -> int:
    log_dir = Path(
        os.environ.get("HERMES_GATEWAY_LOG_DIR")
        or (Path(os.environ.get("HERMES_HOME", ".")) / "gateway-service" / "logs")
    )
    launcher_log = log_dir / "launcher.log"
    stdout_log = log_dir / "child.stdout.log"
    stderr_log = log_dir / "child.stderr.log"
    target_args = sys.argv[1:]
    if target_args and target_args[0] == "--":
        target_args = target_args[1:]
    command = [sys.executable, *target_args]
    fields = {
        "timestamp": _timestamp(),
        "source_root": os.environ.get("HERMES_GATEWAY_SOURCE_ROOT", ""),
        "branch": os.environ.get("HERMES_GATEWAY_SOURCE_BRANCH", ""),
        "commit": os.environ.get("HERMES_GATEWAY_SOURCE_COMMIT", ""),
        "python": sys.executable,
        "pid": str(os.getpid()),
        "parent_pid": str(os.getppid()),
        "command": subprocess.list2cmdline(command),
    }
    _append(launcher_log, "\n".join(f"{key}={value}" for key, value in fields.items()) + "\n")
    try:
        _rotate(stdout_log)
        _rotate(stderr_log)
        with stdout_log.open("ab") as stdout, stderr_log.open("ab") as stderr:
            child = subprocess.Popen(
                command,
                cwd=os.environ.get("HERMES_GATEWAY_WORKING_DIR") or None,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                env=os.environ.copy(),
            )
            _append(launcher_log, f"child_pid={child.pid}\n")
            exit_code = child.wait()
    except Exception as exc:  # pragma: no cover - defensive live diagnostics
        _append(launcher_log, f"launcher_error={type(exc).__name__}: {exc}\n")
        return 1
    _append(launcher_log, f"child_exit_code={exit_code}\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
