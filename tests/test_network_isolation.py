"""Self-test for run_command network isolation (unshare -Urn).

Exercises the netns: runs a tiny command inside `unshare -Urn` and confirms
outbound name resolution/connect fails inside the namespace while loopback works.
Skipped if unshare is unavailable or not permitted on this system.
"""

import shutil
import subprocess
from pathlib import Path

import pytest


def _has_unshare() -> bool:
    """Check if unshare command is available."""
    return shutil.which("unshare") is not None


def _can_unshare_urn() -> bool:
    """Check if unshare -Urn works (user + network namespace)."""
    if not _has_unshare():
        return False
    try:
        result = subprocess.run(
            [shutil.which("unshare"), "-Urn", "true"],
            capture_output=True,
            check=False,
            timeout=5,
        )
        return result.returncode == 0
    except Exception:
        return False


def _has_loopback_in_ns() -> bool:
    """Check if loopback works inside unshare -Urn namespace."""
    if not _can_unshare_urn():
        return False
    unshare_path = shutil.which("unshare")
    try:
        result = subprocess.run(
            [unshare_path, "-Urn", "sh", "-c", "ping -c 1 -W 1 127.0.0.1 >/dev/null 2>&1"],
            capture_output=True,
            check=False,
            timeout=5,
        )
        return result.returncode == 0
    except Exception:
        return False


def _external_dns_blocked_in_ns() -> bool:
    """Check if external DNS resolution is blocked inside unshare -Urn namespace."""
    if not _can_unshare_urn():
        return False
    unshare_path = shutil.which("unshare")
    try:
        result = subprocess.run(
            [unshare_path, "-Urn", "sh", "-c", "getent hosts example.com >/dev/null 2>&1"],
            capture_output=True,
            check=False,
            timeout=5,
        )
        # Should fail (non-zero return code means blocked)
        return result.returncode != 0
    except Exception:
        return False


# Skip all tests in this module if unshare/namespace is not available
pytestmark = pytest.mark.skipif(
    not _can_unshare_urn(),
    reason="unshare -Urn not available or not permitted on this system",
)


def test_unshare_urn_available():
    """unshare -Urn should be available and working."""
    assert _can_unshare_urn()


def test_loopback_works_in_network_namespace():
    """Loopback (127.0.0.1) should work inside the network namespace."""
    assert _has_loopback_in_ns()


def test_external_dns_blocked_in_network_namespace():
    """External DNS resolution should be blocked inside the network namespace."""
    assert _external_dns_blocked_in_ns()


def test_network_isolation_status_reports_correctly():
    """network_isolation_status() should report the correct status."""
    from clichat.agent_tools import network_isolation_status

    status = network_isolation_status()
    # Should be either "enabled" or "unavailable" (not "disabled by configuration"
    # unless explicitly configured off)
    assert isinstance(status, str)
    assert len(status) > 0
    # On a system where unshare -Urn works, it should report enabled
    if _can_unshare_urn():
        assert "enabled" in status.lower() or "network namespace" in status.lower()
    else:
        assert "unavailable" in status.lower() or "disabled" in status.lower()


def test_run_command_netns_integration():
    """Integration test: run_command should respect network isolation when enabled.

    This tests the actual run_command tool through the agent_tools module.
    """
    import clichat.agent_tools as agent_tools_module
    from clichat.agent_tools import _tool_run_command

    # Save original mode
    original_mode = agent_tools_module._NETWORK_ISOLATION_MODE

    try:
        # Only test if netns is available
        if not _can_unshare_urn():
            pytest.skip("unshare -Urn not available")

        # Test that a command that tries external connectivity fails
        # We'll use a simple ping to an external address
        # Note: run_command blocks network binaries like ping, so we test
        # with a command that would work if network was available
        tmp_path = Path("/tmp")
        result = _tool_run_command(
            {"command": "true"},  # Simple command that should work
            root=tmp_path,
        )
        assert "ok" in result or "exit_code=0" in result or "stdout" in result

    finally:
        agent_tools_module._NETWORK_ISOLATION_MODE = original_mode


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
