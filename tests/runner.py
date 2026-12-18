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

import argparse
import inspect
import os
import re
import signal
import sys
import time
import unittest
from pathlib import Path

from monai.utils import PerfContext

results: dict = {}

_SIGALRM_AVAILABLE = hasattr(signal, "SIGALRM")


class _TestTimeoutError(Exception):
    """Raised when a single test exceeds the per-test timeout."""


def _alarm_handler(signum, frame):
    raise _TestTimeoutError("Test timed out")


class TimeLoggingTestResult(unittest.TextTestResult):
    """Overload the default results so that we can store the results."""

    # Set by the caller before running; 0 means no timeout.
    timeout: int = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timed_tests = {}

    def startTest(self, test):  # noqa: N802
        """Start timer, print test name, do normal test."""
        self.start_time = time.perf_counter()
        name = self.getDescription(test)

        if "tests." in name:  # exclude anything not in tests package, eg. synthetic tests like _FailedTest
            self.stream.write(f"Starting test: {name}...\n")
            if _SIGALRM_AVAILABLE and self.timeout > 0:
                signal.signal(signal.SIGALRM, _alarm_handler)
                signal.alarm(self.timeout)

        super().startTest(test)

    def stopTest(self, test):  # noqa: N802
        """On test end, get time, print, store and do normal behaviour."""
        if _SIGALRM_AVAILABLE and self.timeout > 0:
            signal.alarm(0)  # cancel any pending alarm
        elapsed = time.perf_counter() - self.start_time
        name = self.getDescription(test)

        if "tests." in name:
            self.stream.write(f"Finished test: {name} ({elapsed:.03}s)\n")
            if name in results:
                raise AssertionError(f"expected all keys to be unique, but {name} is duplicated")
            results[name] = elapsed

        super().stopTest(test)


def print_results(results, discovery_time, thresh, status):
    # only keep results >= threshold
    results = dict(filter(lambda x: x[1] > thresh, results.items()))
    if len(results) == 0:
        return
    print(f"\n\n{status}, printing completed times >{thresh}s in ascending order...\n")
    timings = dict(sorted(results.items(), key=lambda item: item[1]))

    for r in timings:
        if timings[r] >= thresh:
            print(f"{r} ({timings[r]:.03}s)")
    print(f"test discovery time: {discovery_time:.03}s")
    print(f"total testing time: {sum(results.values()):.03}s")
    print("Remember to check above times for any errors!")


def parse_args():
    parser = argparse.ArgumentParser(description="Runner for MONAI unittests with timing.")
    parser.add_argument(
        "-s", action="store", dest="path", default=".", help="Directory to start discovery (default: '%(default)s')"
    )
    parser.add_argument(
        "-p",
        action="store",
        dest="pattern",
        default="test_*.py",
        help="Pattern to match tests (default: '%(default)s')",
    )
    parser.add_argument(
        "-t",
        "--thresh",
        dest="thresh",
        default=10.0,
        type=float,
        help="Display tests longer than given threshold (default: %(default)d)",
    )
    parser.add_argument(
        "-v",
        "--verbosity",
        action="store",
        dest="verbosity",
        type=int,
        default=1,
        help="Verbosity level (default: %(default)d)",
    )
    parser.add_argument("-q", "--quick", action="store_true", dest="quick", default=False, help="Only do quick tests")
    parser.add_argument(
        "-f", "--failfast", action="store_true", dest="failfast", default=False, help="Stop testing on first failure"
    )
    parser.add_argument(
        "--timeout",
        dest="timeout",
        default=0,
        type=int,
        help="Per-test timeout in seconds; 0 disables (default: %(default)d). Requires SIGALRM (Linux/macOS only).",
    )
    args = parser.parse_args()
    print(f"Running tests in folder: '{args.path}'")
    if args.pattern:
        print(f"With file pattern: '{args.pattern}'")

    return args


def get_default_pattern(loader):
    signature = inspect.signature(loader.discover)
    params = {k: v.default for k, v in signature.parameters.items() if v.default is not inspect.Parameter.empty}
    return params["pattern"]


if __name__ == "__main__":
    # Parse input arguments
    args = parse_args()

    # If quick is desired, set environment variable
    if args.quick:
        os.environ["QUICKTEST"] = "True"

    # the files are searched from `tests/` folder, starting with `test_`
    tests_root = Path(__file__).resolve().parent
    tests_path = tests_root.joinpath(args.path).resolve()
    cases = []

    # Get all test names (optionally from some path with some pattern)
    with PerfContext() as pc:
        for test_file in tests_path.rglob("test_*.py"):
            test_file = str(test_file.relative_to(tests_root).as_posix())
            if re.search(args.pattern, Path(test_file).stem):
                case_str = f"tests.{test_file[:-3].replace('/', '.')}"
                cases.append(case_str)
                print(f"Adding file: {test_file} -> {case_str}")
            else:
                print(f"Excluding: {test_file}")

        print(f"Total found test files: {len(cases)}", flush=True)
        tests = unittest.TestLoader().loadTestsFromNames(cases)

    discovery_time = pc.total_time
    print(f"Time to discover tests: {discovery_time}s, total cases: {tests.countTestCases()}.")

    if args.timeout > 0:
        if _SIGALRM_AVAILABLE:
            TimeLoggingTestResult.timeout = args.timeout
            print(f"Per-test timeout enabled: {args.timeout}s")
        else:
            print("Warning: --timeout ignored; SIGALRM is not available on this platform.")

    test_runner = unittest.runner.TextTestRunner(
        resultclass=TimeLoggingTestResult, verbosity=args.verbosity, failfast=args.failfast
    )

    print("Starting tests...", flush=True)

    # Use try catches to print the current results if encountering exception or keyboard interruption
    try:
        test_result = test_runner.run(tests)
        print_results(results, discovery_time, args.thresh, "tests finished")
        sys.exit(not test_result.wasSuccessful())
    except KeyboardInterrupt:
        print_results(results, discovery_time, args.thresh, "tests cancelled")
        sys.exit(1)
    except Exception:
        print_results(results, discovery_time, args.thresh, "exception reached")
        raise
