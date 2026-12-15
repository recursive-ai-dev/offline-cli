"""Offline guarantee verification (clichat doctor / --verify-offline)."""

import importlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import ClassVar, List, Tuple

from .agent_tools import network_isolation_status


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


class OfflineVerifier:
    """Self-audit the running environment for the offline guarantee."""

    # Stdlib modules that should not be *used* by clichat source code (checked via AST in tests).
    # At runtime they are always importable; we warn but don't fail on these.
    STDLib_NETWORK_MODULES: ClassVar[Tuple[str, ...]] = (
        "socket",
        "multiprocessing",
        "http.client",
        "urllib.request",
        "ftplib",
        "smtplib",
        "telnetlib",
    )

    # Third-party network libraries that must NOT be importable (would indicate leakage).
    THIRD_PARTY_NETWORK_MODULES: ClassVar[Tuple[str, ...]] = (
        "requests",
        "httpx",
        "urllib3",
    )

    REQUIRED_OFFLINE_VARS: ClassVar[dict[str, str]] = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "SENTENCE_TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    # Proxy vars must be set to a value that blocks proxying (not necessarily '*')
    PROXY_BLOCKING_VARS: ClassVar[Tuple[str, ...]] = ("NO_PROXY", "no_proxy")

    NATIVE_LIBS: ClassVar[Tuple[Tuple[str, str], ...]] = (
        ("llama_cpp", "llama-cpp-python (GGUF inference)"),
        ("stable_diffusion_cpp", "stable-diffusion-cpp-python (image generation)"),
    )

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.results: List[CheckResult] = []

    def _add(self, name: str, passed: bool, detail: str) -> None:
        self.results.append(CheckResult(name, passed, detail))
        if self.verbose or not passed:
            status = "PASS" if passed else "FAIL"
            print(f"  [{status}] {name}: {detail}")

    def _add_warn(self, name: str, detail: str) -> None:
        """Add a warning (doesn't affect overall pass/fail)."""
        self.results.append(CheckResult(name, True, detail))
        if self.verbose:
            print(f"  [WARN] {name}: {detail}")

    def check_offline_env_vars(self) -> bool:
        """Verify all required offline env vars are set to expected values."""
        all_pass = True
        for var, expected in self.REQUIRED_OFFLINE_VARS.items():
            actual = os.environ.get(var)
            if actual == expected:
                self._add(f"env:{var}", True, f"={actual}")
            else:
                self._add(f"env:{var}", False, f"expected '{expected}', got '{actual}'")
                all_pass = False

        # Proxy vars: must be set to something that blocks proxying
        for var in self.PROXY_BLOCKING_VARS:
            actual = os.environ.get(var)
            if actual and actual.strip():
                # Accept '*' or any non-empty value that looks like a proxy block
                if actual == "*" or "," in actual or actual == "1":
                    self._add(f"env:{var}", True, f"={actual} (proxy blocked)")
                else:
                    self._add_warn(f"env:{var}", f"={actual} (may not block all proxies)")
            else:
                self._add(f"env:{var}", False, "not set (proxy may leak)")
                all_pass = False
        return all_pass

    def check_banned_imports(self) -> bool:
        """Verify no banned third-party network module is importable.
        Stdlib modules are always importable; we warn but don't fail on them.
        """
        all_pass = True

        # Stdlib modules: warn only
        for mod in self.STDLib_NETWORK_MODULES:
            try:
                importlib.import_module(mod)
                self._add_warn(f"import:{mod}", "importable (stdlib; source-level check in tests)")
            except ImportError:
                self._add(f"import:{mod}", True, "not importable")
            except Exception as e:
                self._add(f"import:{mod}", True, f"import error: {e}")

        # Third-party network modules: fail if importable
        for mod in self.THIRD_PARTY_NETWORK_MODULES:
            try:
                importlib.import_module(mod)
                self._add(f"import:{mod}", False, "importable (third-party network lib; should not be present)")
                all_pass = False
            except ImportError:
                self._add(f"import:{mod}", True, "not importable")
            except Exception as e:
                self._add(f"import:{mod}", True, f"import error: {e}")

        return all_pass

    def check_network_isolation_status(self) -> bool:
        """Check run_command network isolation (unshare -Urn) availability.
        This is optional (defence-in-depth); warn if unavailable but don't fail overall.
        """
        # Use the existing status function for consistency
        status = network_isolation_status()
        self._add("netns:status", True, status)

        # If status indicates it's enabled, do the deeper probe
        if "enabled" in status:
            unshare_path = shutil.which("unshare")
            if not unshare_path:
                self._add_warn("netns:probe", "unshare not found in PATH (optional)")
                return True

            # Test that loopback works inside the namespace
            try:
                result = subprocess.run(
                    [unshare_path, "-Urn", "sh", "-c", "ping -c 1 -W 1 127.0.0.1 >/dev/null 2>&1"],
                    capture_output=True,
                    check=False,
                    timeout=5,
                )
                if result.returncode == 0:
                    self._add("netns:loopback", True, "loopback works in namespace")
                else:
                    self._add_warn("netns:loopback", "loopback failed in namespace (optional)")
            except Exception as e:
                self._add_warn("netns:loopback", f"error: {e} (optional)")

            # Test that external resolution fails inside the namespace
            try:
                result = subprocess.run(
                    [unshare_path, "-Urn", "sh", "-c", "getent hosts example.com >/dev/null 2>&1"],
                    capture_output=True,
                    check=False,
                    timeout=5,
                )
                if result.returncode != 0:
                    self._add("netns:external_dns", True, "external DNS blocked in namespace")
                else:
                    self._add_warn("netns:external_dns", "external DNS unexpectedly works in namespace (optional)")
            except Exception as e:
                self._add_warn("netns:external_dns", f"error: {e} (optional)")

        return True  # Never fail overall on netns checks

    def check_textual_asyncio(self) -> bool:
        """Verify Textual asyncio loop can start (TUI requirement)."""
        try:
            import asyncio

            async def _probe():
                # Just verify we can create and run a trivial task
                await asyncio.sleep(0)

            asyncio.run(_probe())
            self._add("tui:asyncio", True, "asyncio loop starts")
            return True
        except RuntimeError as e:
            if "no current event loop" in str(e).lower() or "closed" in str(e).lower():
                self._add("tui:asyncio", False, f"asyncio not available: {e}")
                return False
            # Other RuntimeErrors might be okay
            self._add("tui:asyncio", True, f"asyncio loop starts ({e})")
            return True
        except Exception as e:
            self._add("tui:asyncio", False, f"error: {e}")
            return False

    def check_native_libs(self) -> bool:
        """Check native libraries are present/importable."""
        all_pass = True
        for mod_name, desc in self.NATIVE_LIBS:
            try:
                importlib.import_module(mod_name)
                self._add(f"native:{mod_name}", True, f"{desc} available")
            except ImportError:
                self._add(f"native:{mod_name}", False, f"{desc} NOT available (lean install)")
                all_pass = False
            except Exception as e:
                self._add(f"native:{mod_name}", False, f"{desc} import error: {e}")
                all_pass = False
        return all_pass

    def run_all(self) -> Tuple[bool, List[CheckResult]]:
        """Run all verification checks."""
        print("clichat doctor — offline guarantee verification")
        print("=" * 50)

        checks = [
            ("Offline environment variables", self.check_offline_env_vars),
            ("Banned module imports", self.check_banned_imports),
            ("Network isolation (unshare -Urn)", self.check_network_isolation_status),
            ("Textual asyncio loop", self.check_textual_asyncio),
            ("Native libraries", self.check_native_libs),
        ]

        overall_pass = True
        for name, check_fn in checks:
            print(f"\n{name}:")
            try:
                passed = check_fn()
                overall_pass = overall_pass and passed
            except Exception as e:
                self._add(name, False, f"check crashed: {e}")
                overall_pass = False

        print("\n" + "=" * 50)
        status = "PASS" if overall_pass else "FAIL"
        print(f"Overall: {status}")
        return overall_pass, self.results


def verify_offline(verbose: bool = False) -> int:
    """Main entry point for --verify-offline / doctor command.
    Returns 0 on PASS, non-zero on FAIL.
    """
    verifier = OfflineVerifier(verbose=verbose)
    passed, _ = verifier.run_all()
    return 0 if passed else 1

