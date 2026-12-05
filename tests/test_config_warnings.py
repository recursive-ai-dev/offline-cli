"""Config warnings and RAG/tools section parsing."""

import io
from pathlib import Path

from rich.console import Console

from clichat import config as cfg_mod


def test_rag_and_tools_sections_are_parsed(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        "[rag]\n"
        'index = "project"\n'
        "top_k = 6\n"
        'embed_model = "embed.gguf"\n'
        "[tools]\n"
        "enabled = true\n"
        'root = "~/workspace"\n',
        encoding="utf-8",
    )
    loaded = cfg_mod.load_config(cfg)
    defaults = loaded["defaults"]
    assert defaults["rag_index"] == "project"
    assert defaults["rag_top_k"] == 6
    assert defaults["rag_embed_model"] == "embed.gguf"
    assert defaults["tools"] is True
    assert defaults["tools_root"] == Path("~/workspace").expanduser()
    assert loaded["warnings"] == []


def test_unknown_config_keys_are_reported(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        "temperatures = 0.7\n"
        "[sampling]\n"
        "tp = 0.9\n"
        "[rag]\n"
        "topk = 3\n"
        "[presets.fast]\n"
        "temperature = 0.2\n"
        "topq = 5\n",
        encoding="utf-8",
    )
    loaded = cfg_mod.load_config(cfg)
    assert loaded["warnings"] == [
        "presets.fast.topq",
        "rag.topk",
        "sampling.tp",
        "temperatures",
    ]
    # Valid preset values still load despite the sibling typo.
    assert loaded["presets"]["fast"]["temperature"] == 0.2


def test_default_template_documents_rag_and_tools() -> None:
    template = cfg_mod.render_default_config_toml()
    assert "[rag]" in template
    assert "[tools]" in template


def test_cli_settings_maps_rag_option_names(monkeypatch) -> None:
    from clichat import main as main_mod

    config = {
        "path": Path("config.toml"),
        "exists": True,
        "defaults": {
            "rag_index": "config-index",
            "rag_top_k": 2,
            "rag_embed_model": "config.gguf",
        },
        "presets": {},
        "warnings": [],
    }
    monkeypatch.setattr(main_mod, "_load_user_config_or_exit", lambda diag: config)

    class _Source:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Ctx:
        def __init__(self, explicit: set[str]) -> None:
            self.explicit = explicit

        def get_parameter_source(self, name: str) -> _Source:
            return _Source("COMMANDLINE" if name in self.explicit else "DEFAULT")

    ctx = _Ctx({"index", "rag_top_k", "embed_model"})
    resolved, _, _ = main_mod._resolve_cli_settings(
        ctx,
        raw_values={
            "rag_index": "cli-index",
            "rag_top_k": 9,
            "rag_embed_model": "cli.gguf",
        },
        diag=Console(file=io.StringIO()),
    )

    assert resolved["rag_index"] == "cli-index"
    assert resolved["rag_top_k"] == 9
    assert resolved["rag_embed_model"] == "cli.gguf"
