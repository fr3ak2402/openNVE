"""Test session hooks."""

import faulthandler
import sys


def pytest_unconfigure(config):
    # if the process has not ended 2 minutes after the tests (a thread or a library that does
    # not shut down), write the tracebacks of all threads and end it, instead of hanging
    faulthandler.dump_traceback_later(120, exit=True, file=sys.__stderr__)
