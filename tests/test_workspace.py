"""Tests for VL-I local workspace adapter manifest and sibling path activation."""
from __future__ import annotations

import unittest
from pathlib import Path

from vli.workspace import (
    DEFAULT_MANIFEST_PATH,
    MANIFEST_SCHEMA,
    activate_workspace_paths,
    load_workspace_manifest,
    workspace_status,
)


class WorkspaceManifestTest(unittest.TestCase):
    def test_manifest_loads_and_declares_core_siblings(self):
        manifest = load_workspace_manifest(DEFAULT_MANIFEST_PATH)
        self.assertEqual(manifest["schema"], MANIFEST_SCHEMA)
        siblings = manifest["siblings"]
        for expected in (
            "vl-64",
            "e-cpu",
            "vld",
            "ifs",
            "vgi",
            "navigable-compute",
            "vl-k",
            "the-virtual-layer",
        ):
            self.assertIn(expected, siblings)
            self.assertTrue(siblings[expected]["directory"])
            self.assertTrue(siblings[expected]["python_paths"])

    def test_workspace_status_resolves_local_siblings(self):
        status = workspace_status()
        self.assertEqual(status["schema"], "vl-i.workspace-status.v1")
        self.assertTrue(Path(status["workspace_root"]).is_dir())
        for key, entry in status["siblings"].items():
            if entry["present"]:
                self.assertTrue(
                    len(entry["resolved_python_paths"]) >= 1,
                    f"Present sibling {key} has no resolved python paths",
                )

    def test_unknown_sibling_raises_key_error(self):
        with self.assertRaises(KeyError):
            activate_workspace_paths(["nonexistent-repo-xyz"])

    def test_strict_mode_refuses_missing_workspace_root(self):
        with self.assertRaises(FileNotFoundError):
            activate_workspace_paths(
                ["vl-k"],
                workspace_root=Path(DEFAULT_MANIFEST_PATH).parent / "__does_not_exist__",
                strict=True,
            )


if __name__ == "__main__":
    unittest.main()
