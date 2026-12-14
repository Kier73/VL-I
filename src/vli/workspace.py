"""Local cross-repository workspace adapter manifest loader for VL-I.

Resolves pinned sibling repository import roots relative to VL-I's parent
workspace (or ``VLI_WORKSPACE_ROOT``) without mutating any sibling folder or
introducing mandatory third-party dependencies.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA = "vl-i.workspace-adapter-manifest.v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "workspace_manifest.json"


def load_workspace_manifest(manifest_path: Path | str = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load and validate the machine-readable sibling adapter manifest."""
    path = Path(manifest_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"Unsupported workspace manifest schema in {path}")
    siblings = data.get("siblings")
    if not isinstance(siblings, dict) or not siblings:
        raise ValueError("Workspace manifest has no sibling entries")
    return data


def resolve_workspace_root(
    manifest: dict[str, Any] | None = None,
    workspace_root: Path | str | None = None,
) -> Path:
    """Resolve the parent directory containing sibling Virtual Layer repos."""
    if workspace_root is not None:
        return Path(workspace_root).resolve()
    env_root = os.environ.get("VLI_WORKSPACE_ROOT")
    if env_root:
        return Path(env_root).resolve()
    rel = (manifest or {}).get("workspace_root_relative", "..")
    return (REPO_ROOT / rel).resolve()


def workspace_status(
    *,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    workspace_root: Path | str | None = None,
) -> dict[str, Any]:
    """Inspect presence and resolved import roots for every declared sibling."""
    manifest = load_workspace_manifest(manifest_path)
    root = resolve_workspace_root(manifest, workspace_root)
    entries: dict[str, Any] = {}
    for key, spec in manifest["siblings"].items():
        repo_dir = (root / spec["directory"]).resolve()
        resolved_paths = [
            str((repo_dir / rel).resolve())
            for rel in spec.get("python_paths", [])
            if (repo_dir / rel).exists()
        ]
        entries[key] = {
            "directory": spec["directory"],
            "path": str(repo_dir),
            "present": repo_dir.is_dir(),
            "pinned_rev": spec.get("pinned_rev"),
            "resolved_python_paths": resolved_paths,
        }
    return {
        "schema": "vl-i.workspace-status.v1",
        "workspace_root": str(root),
        "all_present": all(item["present"] for item in entries.values()),
        "siblings": entries,
    }


def activate_workspace_paths(
    names: list[str] | tuple[str, ...] | None = None,
    *,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    workspace_root: Path | str | None = None,
    strict: bool = False,
) -> list[str]:
    """Append resolved sibling Python import roots to ``sys.path``.

    Returns the list of newly added paths. Never raises for missing siblings
    unless ``strict=True``.
    """
    status = workspace_status(manifest_path=manifest_path, workspace_root=workspace_root)
    selected = list(names) if names is not None else list(status["siblings"].keys())
    added: list[str] = []
    for name in selected:
        if name not in status["siblings"]:
            raise KeyError(f"Unknown sibling repository key: {name}")
        entry = status["siblings"][name]
        if strict and not entry["present"]:
            raise FileNotFoundError(
                f"Required sibling repository '{name}' not found at {entry['path']}"
            )
        for path_str in entry["resolved_python_paths"]:
            if path_str not in sys.path:
                sys.path.append(path_str)
                added.append(path_str)
    return added
