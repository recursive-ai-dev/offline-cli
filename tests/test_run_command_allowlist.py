"""Tests for run_command allowlist and minimal PATH features."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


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
    env.pop("CLICHAT_RUN_COMMAND_ALLOWLIST", None)
    env.pop("CLICHAT_RUN_COMMAND_MINIMAL_PATH", None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).resolve().parents[1]),
        timeout=60,
        check=False,
    )


def test_allowlist_env_var_blocks_unlisted():
    """CLICHAT_RUN_COMMAND_ALLOWLIST should block unlisted executables."""

    # Fresh import with env var set
    code = """
import os
os.environ['CLICHAT_RUN_COMMAND_ALLOWLIST'] = 'python3,git'
from clichat.agent_tools import _validate_command_stage
from pathlib import Path

root = Path('/tmp')
# Allowed
argv, env = _validate_command_stage(['python3', 'script.py'], resolved_root=root)
print('ALLOWED: python3 script.py')
# Blocked
try:
    _validate_command_stage(['ls', '-la'], resolved_root=root)
    print('UNEXPECTEDLY ALLOWED: ls')
except PermissionError as e:
    print(f'BLOCKED: {e}')
"""
    proc = _run_fresh(code)
    assert proc.returncode == 0
    assert "ALLOWED: python3 script.py" in proc.stdout
    assert "BLOCKED: Executable 'ls' is not in the allowlist" in proc.stdout


def test_allowlist_allows_listed():
    """CLICHAT_RUN_COMMAND_ALLOWLIST should allow listed executables."""
    code = """
import os
os.environ['CLICHAT_RUN_COMMAND_ALLOWLIST'] = 'python3,git,echo,make'
from clichat.agent_tools import _validate_command_stage
from pathlib import Path

root = Path('/tmp')
for cmd in [['python3', 'script.py'], ['git', 'status'], ['echo', 'hello'], ['make', 'test']]:
    argv, env = _validate_command_stage(cmd, resolved_root=root)
    print(f'ALLOWED: {cmd[0]}')
"""
    proc = _run_fresh(code)
    assert proc.returncode == 0
    assert "ALLOWED: python3" in proc.stdout
    assert "ALLOWED: git" in proc.stdout
    assert "ALLOWED: echo" in proc.stdout
    assert "ALLOWED: make" in proc.stdout


def test_allowlist_blocklist_still_applies():
    """Blocklist should still apply even when allowlist is set."""
    code = """
import os
os.environ['CLICHAT_RUN_COMMAND_ALLOWLIST'] = 'python3,sh'
from clichat.agent_tools import _validate_command_stage
from pathlib import Path

root = Path('/tmp')
# sh is in allowlist but also in blocklist
try:
    _validate_command_stage(['sh', '-c', 'echo hi'], resolved_root=root)
    print('UNEXPECTEDLY ALLOWED: sh')
except PermissionError as e:
    print(f'BLOCKED by blocklist: {e}')
"""
    proc = _run_fresh(code)
    assert proc.returncode == 0
    assert "BLOCKED by blocklist" in proc.stdout


def test_minimal_path_env_var():
    """CLICHAT_RUN_COMMAND_MINIMAL_PATH=1 should enable minimal PATH mode."""
    code = """
import os
os.environ['CLICHAT_RUN_COMMAND_MINIMAL_PATH'] = '1'
from clichat.agent_tools import _RUN_COMMAND_MINIMAL_PATH
print(f'MINIMAL_PATH: {_RUN_COMMAND_MINIMAL_PATH}')
assert _RUN_COMMAND_MINIMAL_PATH == True
"""
    proc = _run_fresh(code)
    assert proc.returncode == 0
    assert "MINIMAL_PATH: True" in proc.stdout


def test_minimal_path_disabled_by_default():
    """Minimal PATH should be disabled by default."""
    code = """
from clichat.agent_tools import _RUN_COMMAND_MINIMAL_PATH
print(f'MINIMAL_PATH: {_RUN_COMMAND_MINIMAL_PATH}')
assert _RUN_COMMAND_MINIMAL_PATH == False
"""
    proc = _run_fresh(code)
    assert proc.returncode == 0
    assert "MINIMAL_PATH: False" in proc.stdout


def test_config_allowlist():
    """Config file run_command.allowlist should work."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.toml"
        config_path.write_text("""
[run_command]
allowlist = ["python3", "git", "echo"]
""")

        code = f"""
import os
os.environ['CLICHAT_CONFIG'] = '{config_path}'
from clichat.config import load_config
import clichat.agent_tools as at

config = load_config()
allowlist = config.get('defaults', {{}}).get('run_command_allowlist')
print(f'Config allowlist: {{allowlist}}')
if allowlist:
    at.set_run_command_allowlist(allowlist)
print(f'Loaded allowlist: {{at._RUN_COMMAND_ALLOWLIST}}')
assert 'python3' in at._RUN_COMMAND_ALLOWLIST
assert 'git' in at._RUN_COMMAND_ALLOWLIST
assert 'echo' in at._RUN_COMMAND_ALLOWLIST
"""
        proc = _run_fresh(code)
        assert proc.returncode == 0
        assert "Loaded allowlist: frozenset" in proc.stdout
        assert "python3" in proc.stdout
        assert "git" in proc.stdout
        assert "echo" in proc.stdout


def test_set_run_command_allowlist_function():
    """set_run_command_allowlist should update the global allowlist."""
    code = """
import clichat.agent_tools as at

# Set allowlist
at.set_run_command_allowlist(['python3', 'git', 'make'])
print(f'After set: {at._RUN_COMMAND_ALLOWLIST}')
assert 'python3' in at._RUN_COMMAND_ALLOWLIST
assert 'git' in at._RUN_COMMAND_ALLOWLIST
assert 'make' in at._RUN_COMMAND_ALLOWLIST

# Clear allowlist
at.set_run_command_allowlist([])
print(f'After clear: {at._RUN_COMMAND_ALLOWLIST}')
assert at._RUN_COMMAND_ALLOWLIST == frozenset()
"""
    proc = _run_fresh(code)
    assert proc.returncode == 0
    assert "After set: frozenset" in proc.stdout
    assert "python3" in proc.stdout
    assert "git" in proc.stdout
    assert "make" in proc.stdout
    assert "After clear: frozenset()" in proc.stdout


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
