"""Run the CI test suite and expose pytest's final exit state in Actions logs."""
import pytest


class CIStatus:
    def pytest_sessionfinish(self, session, exitstatus):
        print(f"CI_PYTEST_SESSION_EXITSTATUS={int(exitstatus)}")
        print(f"CI_PYTEST_TESTSFAILED={session.testsfailed}")
        print(f"CI_PYTEST_SHOULDFAIL={session.shouldfail!r}")
        print(f"CI_PYTEST_SHOULDSTOP={session.shouldstop!r}")


if __name__ == "__main__":
    result = pytest.main(["tests", "-vv", "--durations=20"], plugins=[CIStatus()])
    print(f"CI_PYTEST_MAIN_RETURN={int(result)}")
    raise SystemExit(int(result))
