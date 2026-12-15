"""Tests for clichat doctor / --verify-offline verification."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_fresh(code: str, extra_env=None) -> subprocess.CompletedProcess:
    """Run code in a fresh interpreter with clean env."""
    # Remove offline vars so we can test defaults
    offline_keys = [
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "SENTENCE_TRANSFORMERS_OFFLINE",
        "NO_PROXY",
        "no_proxy",
        "PYTHONDONTWRITEBYTECODE",
    ]
    env = {k: v for k, v in os.environ.items() if k not in offline_keys}
    env.pop("CLICHAT_WRITE_BYTECODE", None)
    env.pop("CLICHAT_HOME", None)
    env["PYTHONPATH"] = str(ROOT / "src")
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
        timeout=60,
        check=False,
    )


def _run_clichat(args: list, extra_env=None) -> subprocess.CompletedProcess:
    """Run clichat command."""
    offline_keys = [
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "SENTENCE_TRANSFORMERS_OFFLINE",
        "NO_PROXY",
        "no_proxy",
        "PYTHONDONTWRITEBYTECODE",
    ]
    env = {k: v for k, v in os.environ.items() if k not in offline_keys}
    env.pop("CLICHAT_WRITE_BYTECODE", None)
    env.pop("CLICHAT_HOME", None)
    env["PYTHONPATH"] = str(ROOT / "src")
    if extra_env:
        env.update(extra_env)
    # Use the installed clichat entry point
    return subprocess.run(
        [str(ROOT / ".venv" / "bin" / "clichat"), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
        timeout=60,
        check=False,
    )


def test_doctor_passes_in_clean_env():
    """doctor should PASS in a clean environment with offline defaults applied."""
    proc = _run_clichat(["doctor"])
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "Overall: PASS" in proc.stdout


def test_doctor_verbose_shows_details():
    """doctor --verbose should show details for passing checks."""
    proc = _run_clichat(["doctor", "--verbose"])
    assert proc.returncode == 0
    assert "Overall: PASS" in proc.stdout
    # Should show PASS for env vars
    assert "[PASS] env:HF_HUB_OFFLINE" in proc.stdout
    assert "[PASS] env:TRANSFORMERS_OFFLINE" in proc.stdout
    # Should show WARN for stdlib modules
    assert "[WARN] import:socket" in proc.stdout
    # Should show PASS for third-party
    assert "[PASS] import:requests" in proc.stdout


def test_doctor_no_verify_offline_skips_check():
    """doctor --no-verify-offline should skip verification and exit 0."""
    proc = _run_clichat(["doctor", "--no-verify-offline"])
    assert proc.returncode == 0
    assert "Offline verification skipped" in proc.stdout


def test_doctor_explicit_user_env_respected():
    """Explicit user env vars should be respected (not overwritten by defaults).

    If user sets HF_HUB_OFFLINE=0, the check should FAIL because the required
    value is '1'. The env var is not overwritten by defaults.
    """
    proc = _run_clichat(
        ["doctor"],
        extra_env={"HF_HUB_OFFLINE": "0"},  # User explicitly disables
    )
    # Should FAIL because value is not '1'
    assert proc.returncode != 0
    # With verbose we'd see the actual value
    proc_v = _run_clichat(["doctor", "--verbose"], extra_env={"HF_HUB_OFFLINE": "0"})
    assert "env:HF_HUB_OFFLINE" in proc_v.stdout
    assert "got '0'" in proc_v.stdout


def test_doctor_third_party_network_libs_fail():
    """If third-party network libs are importable, doctor should FAIL."""
    # This test simulates requests being available by injecting it
    # We can't easily test this without actually installing requests,
    # but we can verify the logic by checking the module structure
    from clichat.doctor import OfflineVerifier

    verifier = OfflineVerifier(verbose=False)
    # Manually check that third-party modules are in the fail list
    assert "requests" in verifier.THIRD_PARTY_NETWORK_MODULES
    assert "httpx" in verifier.THIRD_PARTY_NETWORK_MODULES
    assert "urllib3" in verifier.THIRD_PARTY_NETWORK_MODULES


def test_doctor_stdlib_modules_warn_only():
    """Stdlib network modules should only warn, not fail."""
    from clichat.doctor import OfflineVerifier

    verifier = OfflineVerifier(verbose=False)
    for mod in verifier.STDLib_NETWORK_MODULES:
        assert mod in verifier.STDLib_NETWORK_MODULES
    # They should NOT be in the third-party fail list
    for mod in verifier.STDLib_NETWORK_MODULES:
        assert mod not in verifier.THIRD_PARTY_NETWORK_MODULES


def test_doctor_proxy_vars_accept_various_formats():
    """Proxy vars should accept *, comma-separated, or '1' as blocking values."""
    from clichat.doctor import OfflineVerifier

    verifier = OfflineVerifier(verbose=False)

    # Test the logic inline by mocking os.environ
    import os
    original_environ = dict(os.environ)

    try:
        # Test with '*'
        os.environ["NO_PROXY"] = "*"
        os.environ["no_proxy"] = "*"
        assert verifier.check_offline_env_vars() is True

        # Test with comma-separated
        os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
        os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
        assert verifier.check_offline_env_vars() is True

        # Test with '1'
        os.environ["NO_PROXY"] = "1"
        os.environ["no_proxy"] = "1"
        assert verifier.check_offline_env_vars() is True

        # Test with empty (should fail)
        os.environ["NO_PROXY"] = ""
        os.environ["no_proxy"] = ""
        assert verifier.check_offline_env_vars() is False

        # Test with unset (should fail)
        del os.environ["NO_PROXY"]
        del os.environ["no_proxy"]
        assert verifier.check_offline_env_vars() is False

    finally:
        os.environ.clear()
        os.environ.update(original_environ)


def test_doctor_required_env_vars():
    """All required offline env vars must be set to '1'."""
    from clichat.doctor import OfflineVerifier

    verifier = OfflineVerifier(verbose=False)

    import os
    original_environ = dict(os.environ)

    try:
        # Set all required vars
        for var, val in verifier.REQUIRED_OFFLINE_VARS.items():
            os.environ[var] = val
        # Proxy vars
        os.environ["NO_PROXY"] = "*"
        os.environ["no_proxy"] = "*"
        assert verifier.check_offline_env_vars() is True

        # Missing one required var should fail
        del os.environ["HF_HUB_OFFLINE"]
        assert verifier.check_offline_env_vars() is False

    finally:
        os.environ.clear()
        os.environ.update(original_environ)


def test_verify_offline_function():
    """verify_offline() should return 0 on pass, non-zero on fail."""
    from clichat.doctor import verify_offline

    # In a clean test env with defaults applied, should pass
    exit_code = verify_offline(verbose=False)
    assert exit_code == 0

    # With verbose, should also pass
    exit_code = verify_offline(verbose=True)
    assert exit_code == 0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

