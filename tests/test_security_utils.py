import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "hdfs_web")))

from security_utils import (
    is_allowed_extension,
    parse_allowed_extensions,
    resolve_model_path,
    sanitize_entry_name,
    sanitize_hdfs_path,
)


class TestSecurityUtils(unittest.TestCase):
    def test_sanitize_hdfs_path_normal(self):
        self.assertEqual(sanitize_hdfs_path(None), "/")
        self.assertEqual(sanitize_hdfs_path(""), "/")
        self.assertEqual(sanitize_hdfs_path("data/2008.csv"), "/data/2008.csv")
        self.assertEqual(sanitize_hdfs_path(r"\data\\flights\2007.csv"), "/data/flights/2007.csv")

    def test_sanitize_hdfs_path_rejects_traversal(self):
        with self.assertRaises(ValueError):
            sanitize_hdfs_path("/data/../etc/passwd")
        with self.assertRaises(ValueError):
            sanitize_hdfs_path("../secret")
        with self.assertRaises(ValueError):
            sanitize_hdfs_path("/data/file\x00.csv")

    def test_sanitize_entry_name_valid_and_invalid(self):
        self.assertEqual(sanitize_entry_name("flights_2008.csv"), "flights_2008.csv")
        self.assertEqual(sanitize_entry_name("../../evil.csv"), "evil.csv")
        for bad in ("", "   ", ".", ".."):
            with self.assertRaises(ValueError):
                sanitize_entry_name(bad)

    def test_allowed_extensions(self):
        allowed = parse_allowed_extensions(".csv, txt, .json")
        self.assertEqual(allowed, {".csv", ".txt", ".json"})
        self.assertTrue(is_allowed_extension("flights.CSV", allowed))
        self.assertTrue(is_allowed_extension("notes.txt", allowed))
        self.assertFalse(is_allowed_extension("payload.exe", allowed))
        self.assertFalse(is_allowed_extension("script.sh", allowed))

    def test_resolve_model_path_finds_hdfs_web(self):
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        found = resolve_model_path(
            "security_utils.py",
            search_dirs=[root_dir, os.path.join(root_dir, "hdfs_web")],
        )
        self.assertTrue(found.endswith(os.path.join("hdfs_web", "security_utils.py")))


if __name__ == "__main__":
    unittest.main()
