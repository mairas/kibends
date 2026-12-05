"""The guard in conftest.py that fails a test reaching the fallback that
moves a whole burst back, run on inline test files against the real
conftest."""

import re
from pathlib import Path

import pytest

from kibends.bursts import FALLBACK_WARNING

pytest_plugins = ["pytester"]

# The inline runs share loguru's logger with this session, whose sink hands
# their warnings to these tests too.
pytestmark = pytest.mark.fallback

CONFTEST = Path(__file__).with_name("conftest.py")

HEADER = f"""
import pytest
from loguru import logger

WARNING = {FALLBACK_WARNING!r}
"""


@pytest.fixture
def guarded(pytester: pytest.Pytester) -> pytest.Pytester:
    pytester.makeconftest(CONFTEST.read_text())
    pytester.makeini(
        "[pytest]\nmarkers =\n    fallback: reaches the fallback on purpose\n"
    )
    return pytester


def run_inline(pytester: pytest.Pytester, body: str) -> pytest.RunResult:
    """Runs `body` as a test file. Its module-scoped fixtures set up before
    the autouse guard listens, so only the fixture setup hook sees them."""
    pytester.makepyfile(HEADER + body)
    return pytester.runpytest_inprocess("-p", "no:xdist", "-p", "no:cacheprovider")


def assert_failed_by_the_guard(result: pytest.RunResult, tests: int = 1) -> None:
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    # The traceback's `E` lines, one per failure; the short summary repeats
    # them only where the terminal is wide enough.
    failures = re.findall(
        r"^E +Failed: a burst reached the fallback", result.stdout.str(), re.M
    )
    assert len(failures) == tests


def test_a_fallback_in_a_test_fails_it(guarded: pytest.Pytester) -> None:
    result = run_inline(
        guarded,
        """
def test_it():
    logger.warning(WARNING)
""",
    )
    assert_failed_by_the_guard(result)


def test_a_fallback_in_a_fixture_fails_every_test_using_it(
    guarded: pytest.Pytester,
) -> None:
    result = run_inline(
        guarded,
        """
@pytest.fixture(scope="module")
def value():
    logger.warning(WARNING)
    return 1

def test_it(value):
    pass

def test_another(value):
    pass
""",
    )
    assert_failed_by_the_guard(result, tests=2)


def test_a_fallback_in_a_generator_fixture_setup_fails_every_test_using_it(
    guarded: pytest.Pytester,
) -> None:
    result = run_inline(
        guarded,
        """
@pytest.fixture(scope="module")
def value():
    logger.warning(WARNING)
    yield 1

def test_it(value):
    pass

def test_another(value):
    pass
""",
    )
    assert_failed_by_the_guard(result, tests=2)


def test_a_test_marked_fallback_may_reach_it(guarded: pytest.Pytester) -> None:
    result = run_inline(
        guarded,
        """
@pytest.mark.fallback
def test_it():
    logger.warning(WARNING)
""",
    )
    result.assert_outcomes(passed=1)


def test_another_warning_passes(guarded: pytest.Pytester) -> None:
    result = run_inline(
        guarded,
        """
def test_it():
    logger.warning("something else")
""",
    )
    result.assert_outcomes(passed=1)
