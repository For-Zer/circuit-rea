"""Shared test fixtures: scratch-project cleanup for the editor-driving tests.

The schematic builder creates a **real** project inside the user's editor project root, because that
is where the editor persists projects.  Tests must therefore clean up after themselves, and the
cleanup must be unable to touch anything a user cares about.

Two independent guards, deliberate belt-and-braces:

1. the folder name must start with :data:`SCRATCH_PROJECT_PREFIXES`;
2. the folder must be a **direct child** of the configured project root.

A delivered sample (``crea-demo-quickstart``) is additionally protected by name, so a future test
that reuses that name cannot delete the demo the repository ships.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Iterable

import pytest

#: Prefixes the tests use for throwaway projects.  Only a folder starting with one of these may ever
#: be removed by :func:`remove_scratch_project`.
SCRATCH_PROJECT_PREFIXES: tuple[str, ...] = ("crea-test-",)

#: Projects that must never be removed even if a test name collided with them.
PROTECTED_PROJECT_NAMES: frozenset[str] = frozenset({"crea-demo-quickstart"})

#: The editor's project root on this machine.
PROJECT_ROOT = Path("C:/Users/Admin/Documents/LCEDA-Pro/projects")


def _path_of(project: Any) -> Path | None:
    """The ``Path`` to a project, from a ``Path``, a build result, or a report dict."""
    if project is None:
        return None
    if isinstance(project, (str, Path)):
        return Path(project)
    direct = getattr(project, "project_path", None)
    if isinstance(direct, (str, Path)):
        return Path(direct)
    if isinstance(project, dict):
        nested = project.get("project") or {}
        if isinstance(nested, dict) and nested.get("project_path"):
            return Path(nested["project_path"])
        if project.get("project_path"):
            return Path(project["project_path"])
    return None


def remove_scratch_project(project: Any, *, project_root: str | Path = PROJECT_ROOT) -> None:
    """Delete the throwaway project a test created — and nothing else.

    A miss is a no-op rather than an error: teardown must never mask a test failure, and must never
    delete something it did not create.
    """
    path = _path_of(project)
    if path is None:
        return
    root = Path(project_root).resolve()
    try:
        resolved = path.resolve()
    except OSError:  # pragma: no cover - a vanished path is already clean
        return
    if resolved.parent != root:
        return
    name = resolved.name
    if name in PROTECTED_PROJECT_NAMES:
        return
    if not any(name.startswith(prefix) for prefix in SCRATCH_PROJECT_PREFIXES):
        return
    if resolved.exists():
        shutil.rmtree(resolved, ignore_errors=True)


@pytest.fixture
def scratch_project_root() -> Path:
    """The project root the editor-driving tests create scratch projects in."""
    return PROJECT_ROOT


def remove_all(projects: Iterable[Any], *, project_root: str | Path = PROJECT_ROOT) -> None:
    for project in projects:
        remove_scratch_project(project, project_root=project_root)