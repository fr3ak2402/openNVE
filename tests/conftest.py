"""Test session hooks."""

import faulthandler
import os

_STDERR = None


def pytest_configure(config):
    global _STDERR
    # a copy of stderr: openNVE sends fd 2 to devnull at exit (LiteRT's shutdown messages)
    _STDERR = os.fdopen(os.dup(2), "w")


def pytest_unconfigure(config):
    # if the process has not ended 2 minutes after the tests (a thread or a library that does
    # not shut down), write the tracebacks of all threads and end it, instead of hanging
    print("pytest finished; waiting for the process to end", file=_STDERR, flush=True)
    faulthandler.dump_traceback_later(120, exit=True, file=_STDERR)
