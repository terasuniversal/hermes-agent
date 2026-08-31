"""End-to-end safety checks for the Windows service-checkout provisioner."""

import subprocess
from pathlib import Path

import pytest


@pytest.mark.windows_only
def test_failed_provision_after_clone_leaves_no_approved_runtime(tmp_path):
    """A checkout failure after clone cannot leave an empty approved tree."""
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / "README.md").write_text("fixture\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(source), "add", "README.md"], check=True)
    subprocess.run(
        ["git", "-C", str(source), "-c", "user.name=Hermes Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture"],
        check=True,
    )
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    service = tmp_path / "gateway-service" / "repo"
    script = Path(__file__).parents[2] / "scripts" / "hermes-gateway-service.ps1"
    result = subprocess.run(
        [
            "powershell", "-NoProfile", "-File", str(script), "-Action", "provision",
            "-SourceCheckout", str(source), "-ApprovedBranch", "missing-branch",
            "-ApprovedCommit", commit, "-ServiceRoot", str(service), "-Apply",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert not service.exists()
    assert not (service.parent / "approved-runtime.json").exists()
    assert not list(service.parent.glob(".repo-provisioning-*"))
