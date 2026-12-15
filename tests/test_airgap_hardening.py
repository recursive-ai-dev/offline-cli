"""Air-gapped target hardening (TODO.md sections 1-3): no sockets, offline env lock,
relocatable paths, lazy native imports, and capability-gated tool schemas."""

import ast
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "clichat"

_OFFLINE_KEYS = [
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "SENTENCE_TRANSFORMERS_OFFLINE",
    "NO_PROXY",
    "no_proxy",
    "PYTHONDONTWRITEBYTECODE",
]


def _run_fresh(code: str, extra_env=None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in _OFFLINE_KEYS}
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


def _last_json_line(proc: subprocess.CompletedProcess):
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


# --------------------------------------------------------------------------- #
# §1: no networking primitives anywhere in the runtime source
# --------------------------------------------------------------------------- #


def test_no_socket_or_multiprocessing_imports_in_src():
    banned_roots = {"socket", "multiprocessing", "requests", "httpx", "urllib3"}
    banned_modules = {"http.client", "urllib.request", "ftplib", "smtplib", "telnetlib"}
    offenders = []
    for path in sorted(SRC.glob("*.py")):
        # doctor.py is a diagnostic tool that tests network isolation;
        # it contains string literals like "127.0.0.1" in subprocess commands.
        # Skip string-literal checks for it (import checks still apply).
        skip_string_checks = path.name == "doctor.py"

        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            module = None
            if isinstance(node, ast.Import):
                module = node.names[0].name if node.names else None
            elif isinstance(node, ast.ImportFrom) and node.module:
                module = node.module
            if not module:
                continue
            root = module.split(".")[0]
            if root in banned_roots or module in banned_modules:
                offenders.append(f"{path.name}: imports {module}")
        if not skip_string_checks:
            text = path.read_text(encoding="utf-8")
            for needle in ("127.0.0.1", "gethostname", "getfqdn", "AF_UNIX", "socketpair"):
                if needle in text:
                    offenders.append(f"{path.name}: contains {needle!r}")
    assert offenders == []


def test_offline_env_defaults_applied_in_fresh_interpreter():
    proc = _run_fresh(
        "import os, sys, json\n"
        "import clichat\n"
        "print(json.dumps({k: os.environ.get(k) for k in "
        "['HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','NO_PROXY','PYTHONDONTWRITEBYTECODE']}"
        " | {'dont_write_bytecode': sys.dont_write_bytecode}))\n"
    )
    out = _last_json_line(proc)
    assert out["HF_HUB_OFFLINE"] == "1"
    assert out["TRANSFORMERS_OFFLINE"] == "1"
    assert out["NO_PROXY"] == "*"
    assert out["PYTHONDONTWRITEBYTECODE"] == "1"
    assert out["dont_write_bytecode"] is True


def test_offline_env_respects_explicit_user_setting():
    proc = _run_fresh(
        "import os, json, clichat\nprint(json.dumps({'v': os.environ.get('HF_HUB_OFFLINE')}))\n",
        extra_env={"HF_HUB_OFFLINE": "0"},
    )
    assert _last_json_line(proc)["v"] == "0"


# --------------------------------------------------------------------------- #
# §1/§2: graceful degradation without native libs or /proc
# --------------------------------------------------------------------------- #


def test_gguf_header_probe_and_inspect_without_llama_cpp(tmp_path):
    model = tmp_path / "tiny-Q4_K_M.gguf"
    model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
    code = (
        "import sys, json\n"
        "sys.modules['llama_cpp'] = None  # simulate missing native library\n"
        "from pathlib import Path\n"
        "from clichat.info import inspect_gguf, probe_gguf_kind\n"
        f"p = Path({str(model)!r})\n"
        "kind = probe_gguf_kind(p)['model_kind']\n"
        "info = inspect_gguf(p)\n"
        "print(json.dumps({'kind': kind, 'model_kind': info['model_kind'], "
        "'quantization': info['quantization'], 'llama_loaded': 'llama_cpp' in sys.modules "
        "and sys.modules['llama_cpp'] is not None}))\n"
    )
    out = _last_json_line(_run_fresh(code))
    assert out["kind"] == "text"
    assert out["model_kind"] == "text"
    assert out["quantization"] == "Q4_K_M"
    assert out["llama_loaded"] is False


def test_bench_memory_metrics_survive_missing_resource_module():
    from clichat import bench as bench_mod

    monkey_resource = bench_mod.resource
    try:
        bench_mod.resource = None
        metrics = bench_mod.read_memory_metrics()
    finally:
        bench_mod.resource = monkey_resource
    assert set(metrics) == {"current_rss_bytes", "peak_rss_bytes"}
    assert all(isinstance(v, int) and v >= 0 for v in metrics.values())


def test_available_cpu_count_fallback_and_memory_release_smoke(monkeypatch):
    from clichat._platform import available_cpu_count, release_unused_memory

    def _raise_oserror(*args, **kwargs):
        raise OSError("sched_getaffinity unavailable")

    monkeypatch.setattr(os, "sched_getaffinity", _raise_oserror, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert available_cpu_count() == 1
    release_unused_memory()  # must never raise (glibc/musl/non-Linux alike)


# --------------------------------------------------------------------------- #
# §2: strict lazy loading behind the CLI entry point
# --------------------------------------------------------------------------- #


def test_main_import_loads_no_native_libraries():
    proc = _run_fresh(
        "import sys, json\n"
        "import clichat.main\n"
        "mods = ['llama_cpp', 'stable_diffusion_cpp', 'textual', 'clichat.chat', "
        "'clichat.bench', 'clichat.tui', 'clichat.image_gen', 'clichat.terminal', 'numpy']\n"
        "print(json.dumps({'loaded': [m for m in mods if m in sys.modules]}))\n"
    )
    assert _last_json_line(proc)["loaded"] == []


def test_main_lazy_attributes_resolve_to_real_objects():
    import clichat.chat as chat_mod
    import clichat.info as info_mod
    import clichat.main as main_mod

    assert main_mod.ChatSession is chat_mod.ChatSession
    assert main_mod.probe_gguf_kind is info_mod.probe_gguf_kind
    assert main_mod.inspect_gguf is info_mod.inspect_gguf


# --------------------------------------------------------------------------- #
# §1/§4: tool capability registry — no network tools are ever advertised
# --------------------------------------------------------------------------- #


def test_tool_capabilities_cover_every_schema_without_network():
    from clichat.agent_tools import AGENT_TOOL_CAPABILITIES, AGENT_TOOL_SCHEMAS
    from clichat.tools import TOOL_CAPABILITIES, TOOL_SCHEMAS, filter_tool_schemas

    for schemas, caps in ((TOOL_SCHEMAS, TOOL_CAPABILITIES), (AGENT_TOOL_SCHEMAS, AGENT_TOOL_CAPABILITIES)):
        for schema in schemas:
            name = schema["function"]["name"]
            assert name in caps, name
            assert "offline" in caps[name], name
            assert "network" not in caps[name], name
            lowered = name.lower()
            assert not any(bad in lowered for bad in ("http", "web", "fetch", "url", "download", "curl", "wget"))

    def names(schemas):
        return {s["function"]["name"] for s in schemas}
    assert names(filter_tool_schemas(AGENT_TOOL_SCHEMAS, exclude_capabilities={"exec"})) == (
        names(AGENT_TOOL_SCHEMAS) - {"run_command"}
    )
    assert names(filter_tool_schemas(AGENT_TOOL_SCHEMAS, exclude_capabilities={"write"})) == (
        names(AGENT_TOOL_SCHEMAS) - {"write_file", "edit_file"}
    )
    assert names(filter_tool_schemas(AGENT_TOOL_SCHEMAS)) == names(AGENT_TOOL_SCHEMAS)


def test_run_command_env_strips_proxy_and_loader_vars(tmp_path, monkeypatch):
    from clichat import agent_tools

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("LD_PRELOAD", "/tmp/evil.so")
    captured = {}

    def _fake_run_stage(argv, env, root, deadline, cancel_event=None):
        captured["argv"] = argv
        captured["env"] = env
        return 0, "ok", "", ""

    monkeypatch.setattr(agent_tools, "_run_stage", _fake_run_stage)
    out = agent_tools._tool_run_command({"command": "true"}, root=tmp_path)
    assert "ok" in out
    env = captured["env"]
    assert "HTTP_PROXY" not in env
    assert "LD_PRELOAD" not in env
    assert env.get("HF_HUB_OFFLINE") == "1"
    assert "PATH" in env  # inherited PATH intentionally preserved


# --------------------------------------------------------------------------- #
# §3: relocatable paths (CLICHAT_HOME / XDG) with historical defaults
# --------------------------------------------------------------------------- #


def test_paths_honor_clichat_home_and_xdg(monkeypatch, tmp_path):
    from clichat import _paths

    for var in ("CLICHAT_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "CLICHAT_MODEL_DIR"):
        monkeypatch.delenv(var, raising=False)

    # Defaults are byte-identical to the historical hardcoded paths.
    assert _paths.session_dir() == Path.home() / ".local" / "share" / "clichat" / "sessions"
    assert _paths.config_file() == Path.home() / ".config" / "clichat" / "config.toml"
    assert _paths.default_model_dir() == Path.home() / "Downloads"

    data_home = tmp_path / "xdg-data"
    config_home = tmp_path / "xdg-config"
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    assert _paths.session_dir() == data_home / "clichat" / "sessions"
    assert _paths.prompts_dir() == data_home / "clichat" / "prompts"
    assert _paths.indexes_dir() == data_home / "clichat" / "indexes"
    assert _paths.config_file() == config_home / "clichat" / "config.toml"

    clichat_home = tmp_path / "home"
    monkeypatch.setenv("CLICHAT_HOME", str(clichat_home))
    assert _paths.session_dir() == clichat_home / "sessions"
    assert _paths.tui_session_dir() == clichat_home / "tui"
    assert _paths.config_file() == clichat_home / "config.toml"

    models = clichat_home / "models"
    models.mkdir(parents=True)
    assert _paths.default_model_dir() == models
    monkeypatch.setenv("CLICHAT_MODEL_DIR", str(tmp_path / "elsewhere"))
    assert _paths.default_model_dir() == tmp_path / "elsewhere"


def test_tui_session_dir_follows_clichat_home(monkeypatch, tmp_path):
    from clichat.tui import default_tui_session_dir

    monkeypatch.delenv("CLICHAT_TUI_SESSION_DIR", raising=False)
    monkeypatch.setenv("CLICHAT_HOME", str(tmp_path))
    assert default_tui_session_dir() == tmp_path / "tui"
    monkeypatch.setenv("CLICHAT_TUI_SESSION_DIR", str(tmp_path / "explicit"))
    assert default_tui_session_dir() == tmp_path / "explicit"
