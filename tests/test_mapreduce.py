import os
import subprocess
import sys
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MAPPER = os.path.join(ROOT_DIR, "hdfs_web", "mapper_ipcount.py")
REDUCER = os.path.join(ROOT_DIR, "hdfs_web", "reducer_ipcount.py")


class TestMapReduceIpCount(unittest.TestCase):
    def test_mapper_and_reducer_pipeline(self):
        sample_log = "\n".join(
            [
                "192.168.1.10 GET /index.html 200",
                "10.0.0.5 GET /login 200",
                "192.168.1.10 POST /upload 201",
                "",
                "192.168.1.10 GET /analysis 200",
                "10.0.0.5 GET /health 200",
            ]
        )

        map_proc = subprocess.run(
            [sys.executable, MAPPER],
            input=sample_log,
            capture_output=True,
            text=True,
            check=True,
        )
        sorted_lines = "\n".join(sorted(line for line in map_proc.stdout.splitlines() if line))

        red_proc = subprocess.run(
            [sys.executable, REDUCER],
            input=sorted_lines,
            capture_output=True,
            text=True,
            check=True,
        )
        counts = dict(line.split("\t") for line in red_proc.stdout.splitlines() if line)
        self.assertEqual(counts, {"10.0.0.5": "2", "192.168.1.10": "3"})


if __name__ == "__main__":
    unittest.main()
