"""Chat template/format handling (ChatTemplateMixin).

Extracted from ``chat.py``: Jinja2 / ``llama_chat_format`` resolution,
system/tool role support probes, untrusted tool-output folding, and
outbound message preparation.
"""

import secrets
from typing import List, Optional, Tuple

from llama_cpp import llama_chat_format
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

from .tools import format_nonce_tool_envelope, model_supports_native_tools

_SYS_PROBE_SENTINEL = "__CLICHAT_SYSTEM_SENTINEL_7F3A__"
_USR_PROBE_SENTINEL = "__CLICHAT_USER_SENTINEL_9C2E__"
_TOOL_PROBE_ID = "probe_call"
_TOOL_PROBE_SENTINEL = "__CLICHAT_TOOL_PROBE_5E7B1C__"
_SYSTEM_DROPPING_FORMATS = {
    "gemma",
    "mistral-instruct",
    "vicuna",
    "intel",
    "openbuddy",
    "phind",
    "open-orca",
}

class _FormatProbeDone(Exception):
    """Internal control-flow signal raised after capturing formatted prompt."""


class _FormatProbeLlama:
    """Minimal Llama stub to capture formatted prompt strings from llama_chat_format handlers."""

    def __init__(self) -> None:
        self.verbose = False
        self.captured_prompt: Optional[str] = None

    def tokenize(self, text: bytes, add_bos: bool = True, special: bool = False) -> List[int]:
        self.captured_prompt = text.decode("utf-8", errors="replace")
        raise _FormatProbeDone()

class ChatTemplateMixin:
    """Mixin with chat template/format resolution and message preparation."""

    def _resolve_chat_template(self, metadata: dict) -> Optional[str]:
        """Look up the active Jinja2 chat template in GGUF metadata when applicable."""
        chat_format = self._effective_chat_format()
        candidates: List[str] = []
        if isinstance(chat_format, str) and chat_format:
            if chat_format == "chat_template.default":
                candidates.append("tokenizer.chat_template")
            elif chat_format.startswith("chat_template."):
                candidates.append(f"tokenizer.{chat_format}")
            else:
                # If a registered built-in handler (like mistral-instruct/chatml) is active
                # and no explicit tokenizer.chat_template.<name> variant exists, prefer it
                # over generic tokenizer.chat_template only when metadata lacks that variant.
                variant_key = f"tokenizer.chat_template.{chat_format}"
                if variant_key in metadata:
                    candidates.append(variant_key)
                else:
                    registry = llama_chat_format.LlamaChatCompletionHandlerRegistry()
                    if chat_format in getattr(registry, "_chat_handlers", {}):
                        return None
                    candidates.append("tokenizer.chat_template")
        else:
            candidates.append("tokenizer.chat_template")

        for key in candidates:
            template = metadata.get(key)
            if isinstance(template, str) and template:
                return template
        return None

    def _format_messages_with_active_template(
        self, messages: List[dict]
    ) -> Tuple[Optional[str], bool, Optional[Exception]]:
        """
        Format ``messages`` with the active Jinja2 or built-in llama_chat_format handler.

        Returns ``(prompt_text, added_special, format_error)``.
        """
        if self.llm is None:
            return None, False, None

        metadata = getattr(self.llm, "metadata", None)
        if isinstance(metadata, dict):
            template = self._resolve_chat_template(metadata)
            if template:
                bos_token, eos_token = self._get_special_tokens()
                fmt_cache = getattr(self, "_jinja_formatter_cache", None)
                if fmt_cache is None:
                    fmt_cache = {}
                    self._jinja_formatter_cache = fmt_cache
                elif len(fmt_cache) > 16:
                    fmt_cache.clear()
                fmt_key = (template, bos_token, eos_token)
                try:
                    formatter = fmt_cache.get(fmt_key)
                    if formatter is None:
                        formatter = Jinja2ChatFormatter(
                            template=template,
                            eos_token=eos_token,
                            bos_token=bos_token,
                            add_generation_prompt=True,
                        )
                        fmt_cache[fmt_key] = formatter
                    res = formatter(messages=messages)
                    return res.prompt, True, None
                except Exception as exc:
                    return None, True, exc

        eff_fmt = self._effective_chat_format()
        if isinstance(eff_fmt, str) and eff_fmt:
            registry = llama_chat_format.LlamaChatCompletionHandlerRegistry()
            handler = getattr(registry, "_chat_handlers", {}).get(eff_fmt)
            if callable(handler):
                probe = _FormatProbeLlama()
                try:
                    handler(llama=probe, messages=messages)
                except _FormatProbeDone:
                    return probe.captured_prompt, True, None
                except AttributeError:
                    # Function-calling handlers may require full Llama attributes not on probe.
                    return None, False, None
                except Exception as exc:
                    return None, False, exc

        return None, False, None

    def _supports_system_role(self) -> Tuple[bool, Optional[str]]:
        """
        Detect whether the active template/chat_format preserves ``role='system'``.

        Detects both built-in llama-cpp-python formatters that silently drop
        system prompts (gemma, mistral-instruct, vicuna, intel, openbuddy, phind,
        open-orca) and Jinja2 templates that omit or reject system messages.
        """
        if self.llm is None:
            return True, None
        eff_fmt = self._effective_chat_format()
        cache_key = (id(self.llm), eff_fmt)
        if cache_key in self._sys_support_cache:
            return self._sys_support_cache[cache_key]

        probe_msgs = [
            {"role": "system", "content": _SYS_PROBE_SENTINEL},
            {"role": "user", "content": _USR_PROBE_SENTINEL},
        ]
        formatted, _, err = self._format_messages_with_active_template(probe_msgs)
        if err is not None:
            result = (False, eff_fmt or "chat template")
        elif formatted is not None:
            preserved = _SYS_PROBE_SENTINEL in formatted
            result = (preserved, None if preserved else (eff_fmt or "chat template"))
        elif eff_fmt and eff_fmt.lower() in _SYSTEM_DROPPING_FORMATS:
            result = (False, eff_fmt)
        else:
            result = (True, None)

        self._sys_support_cache[cache_key] = result
        return result

    def _supports_tool_role(self) -> Tuple[bool, Optional[str]]:
        """
        Detect whether the active template/chat_format preserves ``role='tool'``
        messages (OpenAI-style tool results that reference ``tool_call_id``).

        Detects built-in llama-cpp-python formatters that silently drop
        ``role='tool'`` messages, analogous to ``_supports_system_role``.
        """
        if self.llm is None:
            return True, None
        eff_fmt = self._effective_chat_format()
        cache_key = (id(self.llm), eff_fmt)
        cache = getattr(self, "_tool_support_cache", None)
        if cache is None:
            cache = {}
            self._tool_support_cache = cache
        if cache_key in cache:
            return cache[cache_key]

        probe_msgs = [
            {
                "role": "tool",
                "tool_call_id": _TOOL_PROBE_ID,
                "name": "probe",
                "content": _TOOL_PROBE_SENTINEL,
            }
        ]
        formatted, _, err = self._format_messages_with_active_template(probe_msgs)
        if err is not None:
            result = (False, eff_fmt or "chat template")
        elif formatted is not None:
            preserved = _TOOL_PROBE_ID in formatted or _TOOL_PROBE_SENTINEL in formatted
            result = (preserved, None if preserved else (eff_fmt or "chat template"))
        elif eff_fmt and eff_fmt.lower() in _SYSTEM_DROPPING_FORMATS:
            result = (False, eff_fmt)
        else:
            result = (True, None)

        cache[cache_key] = result
        return result

    def _tool_role_supported(self) -> bool:
        """Return True when the active format can carry native ``role='tool'`` messages."""
        if model_supports_native_tools(self.llm):
            return True
        supported, _ = self._supports_tool_role()
        return bool(supported)

    def _fold_tool_messages(self, messages: List[dict]) -> List[dict]:
        """Fold unsupported ``role='tool'`` entries into a nonce-delimited envelope.

        Adjacent ``role='tool'`` entries are coalesced into a single user message
        so multi-tool rounds never produce consecutive tool messages.
        """
        nonce = getattr(self, "_tool_nonce", None) or secrets.token_hex(6)
        out: List[dict] = []
        i = 0
        total = len(messages)
        while i < total:
            if messages[i].get("role") == "tool":
                run: List[dict] = []
                while i < total and messages[i].get("role") == "tool":
                    run.append(messages[i])
                    i += 1
                pairs = [
                    (str(m.get("name") or "tool"), str(m.get("content", "")))
                    for m in run
                ]
                envelope = format_nonce_tool_envelope(pairs, nonce)
                out.append({"role": "user", "content": envelope})
            else:
                out.append(dict(messages[i]))
                i += 1
        return out

    def _prepare_outbound_messages(
        self,
        messages: List[dict],
        *,
        for_counting: bool = False,
        record_notice: bool = False,
    ) -> List[dict]:
        """
        Prepare outbound messages for llama.cpp, preventing silent system-prompt loss.

        If the active chat template/format drops or rejects ``role='system'``, folds
        system prompt text into the first user message in the outbound copy while
        leaving ``self.messages`` untouched.

        If the active format does not support ``role='tool'`` messages, folds them
        into a nonce-delimited untrusted envelope and coalesces adjacent
        ``role='tool'`` entries into a single message.
        """
        # Private loop scaffolding markers never reach the model formatter.
        if any(
            isinstance(m, dict) and any(str(k).startswith("_clichat_") for k in m)
            for m in messages
        ):
            messages = [
                {k: v for k, v in m.items() if not str(k).startswith("_clichat_")}
                if isinstance(m, dict)
                else m
                for m in messages
            ]
        has_system = any(m.get("role") == "system" and str(m.get("content", "")).strip() for m in messages)
        if has_system:
            supported, fmt_label = self._supports_system_role()
            if not supported:
                sys_parts = [
                    str(m.get("content", "")).strip()
                    for m in messages
                    if m.get("role") == "system" and str(m.get("content", "")).strip()
                ]
                sys_block = "\n\n".join(sys_parts)
                non_sys = [dict(m) for m in messages if m.get("role") != "system"]

                folded = False
                for idx, msg in enumerate(non_sys):
                    if msg.get("role") == "user":
                        usr_text = str(msg.get("content", ""))
                        combined = (
                            f"[System Instructions]\n{sys_block}\n\n{usr_text}"
                            if usr_text
                            else f"[System Instructions]\n{sys_block}"
                        )
                        non_sys[idx] = {**msg, "content": combined}
                        folded = True
                        break

                if not folded and not for_counting:
                    pass
                else:
                    if not folded:
                        non_sys.insert(0, {"role": "user", "content": f"[System Instructions]\n{sys_block}"})
                    if record_notice:
                        self.last_prompt_notice = (
                            f"System prompt folded into first user message "
                            f"(format '{fmt_label}' does not support system role)"
                        )
                    messages = non_sys

        if any(m.get("role") == "tool" for m in messages):
            if not self._tool_role_supported():
                messages = self._fold_tool_messages(messages)
        return messages
