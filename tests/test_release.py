"""发行包构建与仓库契约测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from face_swap_studio import __version__
from face_swap_studio import build_release


class ReleaseContractTests(unittest.TestCase):
    def test_version_matches_package(self) -> None:
        self.assertEqual(build_release.package_version(), __version__)

    def test_required_source_files_exist(self) -> None:
        paths = [path for path in build_release.ROOT_FILES.values()]
        paths.extend(build_release.PROJECT_DIR / name for name in build_release.PACKAGE_FILES)
        paths.extend(build_release.EXAMPLE_FILES)
        missing = [str(path) for path in paths if not path.exists()]
        self.assertEqual(missing, [])

    def test_build_creates_verifiable_archive(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            release_dir = Path(temporary_dir)
            with mock.patch.object(build_release, "RELEASE_DIR", release_dir):
                archive_path = build_release.build()

            self.assertTrue(archive_path.exists())
            self.assertTrue(archive_path.with_suffix(".zip.sha256").exists())
            with zipfile.ZipFile(archive_path) as archive:
                self.assertIsNone(archive.testzip())
                names = set(archive.namelist())
                root = archive_path.stem
                self.assertIn(f"{root}/LICENSE", names)
                self.assertIn(f"{root}/README.md", names)
                self.assertIn(f"{root}/RELEASE_MANIFEST.json", names)
                manifest = json.loads(archive.read(f"{root}/RELEASE_MANIFEST.json"))

            self.assertEqual(manifest["version"], __version__)
            self.assertFalse(manifest["models_included"])
            manifest_paths = {item["path"] for item in manifest["files"]}
            self.assertIn("LICENSE", manifest_paths)
            self.assertIn("face_swap_studio/cli.py", manifest_paths)


if __name__ == "__main__":
    unittest.main()
