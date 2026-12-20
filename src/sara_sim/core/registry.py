"""Extensible plugin registry for vehicles, hydrodynamic models, sensors, and GNC modules.

Allows users to register built-in or external Python classes either programmatically
or via ``package.module:ClassName`` import specifications in YAML/JSON configs.
"""

from __future__ import annotations

import importlib
from typing import Any


class PluginRegistry:
    """Categorized registry supporting name lookup and dynamic ``module:symbol`` imports."""

    CATEGORIES = ("hydrodynamics", "sensors", "estimators", "guidance", "controllers")

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {cat: {} for cat in self.CATEGORIES}

    def register(self, category: str, name: str, factory: Any) -> None:
        """Register a class or factory under ``category`` and ``name``."""
        if category not in self._store:
            self._store[category] = {}
        self._store[category][name] = factory

    def resolve(self, category: str, identifier: str) -> Any:
        """Resolve a registered plugin name or dynamically import ``module.path:Symbol``."""
        cat_map = self._store.get(category, {})
        if identifier in cat_map:
            return cat_map[identifier]

        if ":" in identifier:
            module_name, symbol_name = identifier.split(":", 1)
            module = importlib.import_module(module_name)
            if not hasattr(module, symbol_name):
                raise ImportError(
                    f"Plugin symbol '{symbol_name}' not found in module '{module_name}'."
                )
            return getattr(module, symbol_name)

        available = sorted(cat_map.keys())
        raise KeyError(
            f"Unknown plugin '{identifier}' in category '{category}'. "
            f"Registered: {available} (or pass 'module.path:Symbol')."
        )

    def list_plugins(self, category: str) -> list[str]:
        """Return sorted list of registered plugin names in a category."""
        return sorted(self._store.get(category, {}).keys())


registry = PluginRegistry()
