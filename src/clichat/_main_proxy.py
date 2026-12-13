"""Lazy proxy for :mod:`clichat.main`.

Helper modules (``cli_helpers``, ``session``, ``cli_slash_*``) need to look up
patchable globals on ``clichat.main`` (``console``, ``Prompt``, ``MODEL_DIR``,
...) at *call time*, because tests reassign them there.  Importing
``clichat.main`` eagerly from those modules creates a circular import that
breaks when a helper module is the first entry point:
``cli_slash_chat -> cli_helpers -> clichat.main -> cli_slash_chat`` (partially
initialized).  This proxy resolves the module via ``sys.modules`` on each
attribute access, so importing a helper never triggers loading ``main``.
"""

import importlib
import sys


class _MainProxy:
    """Forward attribute access to ``clichat.main``, importing it on demand."""

    def _load(self):
        mod = sys.modules.get("clichat.main")
        if mod is None:
            mod = importlib.import_module("clichat.main")
        return mod

    def __getattr__(self, name):
        return getattr(self._load(), name)

    def __setattr__(self, name, value):
        setattr(self._load(), name, value)


main_proxy = _MainProxy()
