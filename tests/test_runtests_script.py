# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from parameterized import parameterized

RUNTESTS = Path(__file__).resolve().parents[1] / "runtests.sh"
RUNNER_ARGS = ["./tests/runner.py", "-p", "^(?!test_integration|test_auto3dseg_ensemble).*(?<!_dist)$"]
FIELD_SEP, RECORD_SEP = "\x1f", "\x1e"

# Stand-in interpreter: records its own path and each argument with explicit separators,
# so argument boundaries survive into the log, and succeeds without doing anything else.
FAKE_PYTHON = """#!/usr/bin/env bash
{{ printf '%s\\x1f' "$0" "$@"; printf '\\x1e'; }} >> {log}
exit 0
"""

CASES = [
    # flags, interpreter arguments placed before the runner script
    [["--unittests"], []],
    [["--unittests", "--coverage"], ["-m", "coverage", "run", "--append"]],
]


@unittest.skipIf(sys.platform == "win32" or shutil.which("bash") is None, "runtests.sh needs bash on a POSIX system")
class TestRuntestsSpacedInterpreterPath(unittest.TestCase):
    """runtests.sh must keep a MONAI_PY_EXE path that contains spaces as one argument."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        # a double space would collapse to a single one if the path were ever word-split
        exe_dir = Path(self.tmp.name) / "python  with spaces" / "bin"
        exe_dir.mkdir(parents=True)
        self.log = Path(self.tmp.name) / "calls.log"
        self.exe = exe_dir / "python"
        self.exe.write_text(FAKE_PYTHON.format(log=self._quote(self.log)))
        self.exe.chmod(0o755)

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def _quote(path):
        return "'" + str(path).replace("'", "'\\''") + "'"

    def _run(self, *flags):
        env = {**os.environ, "MONAI_PY_EXE": str(self.exe)}
        result = subprocess.run(
            ["bash", str(RUNTESTS), *flags], env=env, capture_output=True, text=True, timeout=120, check=False
        )
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
        calls = []
        if self.log.exists():
            for record in self.log.read_text().split(RECORD_SEP)[:-1]:
                calls.append(record.split(FIELD_SEP)[:-1])
        return result.stdout, calls

    @parameterized.expand(CASES)
    def test_regular_run(self, flags, interpreter_args):
        _, calls = self._run(*flags)
        runner_calls = [c for c in calls if "./tests/runner.py" in c]
        self.assertEqual(runner_calls, [[str(self.exe), *interpreter_args, *RUNNER_ARGS]])

    @parameterized.expand(CASES)
    def test_dryrun(self, flags, interpreter_args):
        stdout, calls = self._run("--dryrun", *flags)
        # the test runner is only echoed, never executed
        self.assertFalse([c for c in calls if "./tests/runner.py" in c])
        expected = " ".join([str(self.exe), *interpreter_args, *RUNNER_ARGS])
        self.assertIn(expected, [line.strip() for line in stdout.splitlines()])


if __name__ == "__main__":
    unittest.main()
