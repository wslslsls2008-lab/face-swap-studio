"""命令行轻量单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from face_swap_studio.cli import load_mapping, make_parser, normalize_person_id


class NormalizePersonIdTests(unittest.TestCase):
    def test_accepts_canonical_id(self) -> None:
        self.assertEqual(normalize_person_id("person_12"), "person_12")

    def test_normalizes_leading_zeroes_and_labels(self) -> None:
        self.assertEqual(normalize_person_id("person_007"), "person_7")
        self.assertEqual(normalize_person_id("人物 3"), "person_3")

    def test_rejects_value_without_number(self) -> None:
        with self.assertRaises(ValueError):
            normalize_person_id("unknown")


class LoadMappingTests(unittest.TestCase):
    def test_resolves_relative_paths_and_skips_empty_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            (root / "faces").mkdir()
            mapping_file = root / "mapping.json"
            mapping_file.write_text(
                json.dumps(
                    {
                        "person_1": "faces/a.jpg",
                        "人物2": "faces/b.png",
                        "person_3": "",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8-sig",
            )
            mapping = load_mapping(mapping_file)
            expected_first = (root / "faces" / "a.jpg").resolve()
            expected_second = (root / "faces" / "b.png").resolve()

        self.assertEqual(set(mapping), {"person_1", "person_2"})
        self.assertEqual(Path(mapping["person_1"]), expected_first)
        self.assertEqual(Path(mapping["person_2"]), expected_second)

    def test_rejects_non_object_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            mapping_file = Path(temporary_dir) / "mapping.json"
            mapping_file.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_mapping(mapping_file)


class ParserTests(unittest.TestCase):
    def test_all_commands_are_available(self) -> None:
        parser = make_parser()
        commands = set(parser._subparsers._group_actions[0].choices)
        self.assertEqual(
            commands,
            {"download", "analyze", "preview", "swap", "sheet", "batch", "web"},
        )

    def test_web_defaults_to_localhost(self) -> None:
        args = make_parser().parse_args(["web"])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 7861)
        self.assertFalse(args.share)

    def test_swap_defaults(self) -> None:
        args = make_parser().parse_args(
            ["swap", "input.mp4", "--analysis", "analysis", "--map", "map.json", "-o", "output.mp4"]
        )
        self.assertEqual(args.crf, 18)
        self.assertEqual(args.preset, "medium")
        self.assertEqual(args.temporal_weight, 0.18)
        self.assertEqual(args.max_swap_failures, 3)


if __name__ == "__main__":
    unittest.main()
