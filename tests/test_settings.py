import importlib.metadata
import os
import stat
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import tomlkit

from kibends.present import EXPECTED_ERRORS, error_message, is_guidance
from kibends.settings import (
    SUFFIX,
    Failed,
    FileSettings,
    Loaded,
    Saved,
    Settings,
    SettingsError,
    Unreadable,
    read_settings,
    settings_path,
    write_settings,
)

BOARD = "boat.kicad_pcb"
FILE = f"boat{SUFFIX}"

SETTINGS = Settings(
    ground_nets=("GND", "GNDA"),
    time_limit=None,
    max_iterations=500,
    weight_by_width=True,
    add_free_vias=True,
    allow_via_in_pad=False,
    move_footprints=True,
    rotate_footprints=False,
    repulsion=0.5,
    falloff_range=1.0,
    attraction=1.15,
    attraction_range=2.0,
    spacing=(0.4, 0.2, 0.1),
)

AS_READ = FileSettings(
    ground_nets=("GND", "GNDA"),
    max_iterations=500,
    weight_by_width=True,
    add_free_vias=True,
    allow_via_in_pad=False,
    move_footprints=True,
    rotate_footprints=False,
    repulsion=0.5,
    falloff_range=1.0,
    attraction=1.15,
    attraction_range=2.0,
    spacing=(0.4, 0.2, 0.1),
)
"""`SETTINGS` as a file holding them reads."""

KEYS = (
    "ground_nets",
    "max_iterations",
    "weight_by_width",
    "add_free_vias",
    "allow_via_in_pad",
    "move_footprints",
    "rotate_footprints",
    "repulsion",
    "range",
    "attraction",
    "attraction_range",
    "spacing",
    "kibends_version",
)
"""The keys a write of `SETTINGS` gives, which has no time limit."""


def loaded(path: Path) -> Loaded:
    result = read_settings(path)
    assert isinstance(result, Loaded)
    return result


def keys(path: Path) -> list[str]:
    return list(tomlkit.parse(path.read_text(encoding="utf-8")).unwrap())


def holding(tmp_path: Path, text: str | bytes) -> Path:
    path = tmp_path / FILE
    if isinstance(text, str):
        path.write_text(text, encoding="utf-8")
    else:
        path.write_bytes(text)
    return path


class TestSettingsPath:
    def test_lies_in_the_project_directory_named_by_the_board(
        self, tmp_path: Path
    ) -> None:
        assert settings_path(BOARD, str(tmp_path)) == tmp_path / FILE

    def test_a_project_given_as_its_file_gives_the_same_path(
        self, tmp_path: Path
    ) -> None:
        project = tmp_path / "boat.kicad_pro"

        assert settings_path(BOARD, str(project)) == tmp_path / FILE

    def test_follows_the_board_not_the_project(self, tmp_path: Path) -> None:
        assert settings_path("lower.kicad_pcb", str(tmp_path)) == (
            tmp_path / f"lower{SUFFIX}"
        )

    @pytest.mark.parametrize(
        ("board", "project"),
        [(BOARD, ""), ("", "/somewhere")],
        ids=["project", "board"],
    )
    def test_is_none_without_a_project_or_a_board_file(
        self, board: str, project: str
    ) -> None:
        assert settings_path(board, project) is None


class TestWriteAndRead:
    def test_values_written_to_an_empty_directory_read_back_equal(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / FILE

        assert write_settings(path, SETTINGS) is Saved.WRITTEN

        assert loaded(path) == Loaded(AS_READ, {})
        assert keys(path) == list(KEYS)

    def test_the_version_that_wrote_it_is_recorded(self, tmp_path: Path) -> None:
        path = tmp_path / FILE

        write_settings(path, SETTINGS)

        written = tomlkit.parse(path.read_text(encoding="utf-8")).unwrap()
        assert written["kibends_version"] == importlib.metadata.version("kibends")

    def test_a_time_limit_is_written_and_removed_with_no_limit(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / FILE

        write_settings(path, replace(SETTINGS, time_limit=10.0))
        assert loaded(path).values.time_limit == 10.0

        write_settings(path, SETTINGS)
        assert "time_limit" not in keys(path)

        write_settings(path, replace(SETTINGS, time_limit=2.5))
        assert loaded(path).values.time_limit == 2.5

    @pytest.mark.parametrize("value", [0.0123456789, 1e-5, 0.1 + 0.2, 1e300])
    def test_a_float_reads_back_equal(self, value: float, tmp_path: Path) -> None:
        path = tmp_path / FILE

        write_settings(path, replace(SETTINGS, repulsion=value, spacing=(value,)))

        assert loaded(path).values.repulsion == value
        assert loaded(path).values.spacing == (value,)

    def test_detected_ground_nets_are_written_as_an_empty_list(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / FILE

        write_settings(path, replace(SETTINGS, ground_nets=()))

        assert "ground_nets = []" in path.read_text(encoding="utf-8")
        assert loaded(path).values.ground_nets == ()


COMMENTED = """\
# Tuned for the sandwich's lower board.
repulsion = 0.5  # was 0.4
range = 1.0
extra = "kept"

[notes]
by = "hand"
"""


class TestRewrite:
    def test_keeps_comments_order_and_unknown_keys(self, tmp_path: Path) -> None:
        path = holding(tmp_path, COMMENTED)

        assert write_settings(path, replace(SETTINGS, repulsion=2.0)) is Saved.WRITTEN

        text = path.read_text(encoding="utf-8")
        assert text.startswith(
            "# Tuned for the sandwich's lower board.\n"
            "repulsion = 2.0  # was 0.4\n"
            "range = 1.0\n"
            'extra = "kept"\n'
        )
        assert text.endswith('[notes]\nby = "hand"\n')
        written = tomlkit.parse(text).unwrap()
        assert written["notes"] == {"by": "hand"}
        assert set(KEYS) <= written.keys()

    def test_equal_values_leave_the_file_untouched(self, tmp_path: Path) -> None:
        path = tmp_path / FILE
        write_settings(path, SETTINGS)
        before = path.read_bytes()
        modified = path.stat().st_mtime_ns
        os.utime(path, ns=(modified - 10**9, modified - 10**9))
        modified -= 10**9

        assert write_settings(path, SETTINGS) is Saved.UNCHANGED

        assert path.stat().st_mtime_ns == modified
        assert path.read_bytes() == before

    def test_an_older_version_alone_leaves_the_file_untouched(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / FILE
        write_settings(path, SETTINGS)
        older = path.read_text(encoding="utf-8").replace(
            f'kibends_version = "{importlib.metadata.version("kibends")}"',
            'kibends_version = "0.0.1"',
        )
        path.write_text(older, encoding="utf-8")

        assert write_settings(path, SETTINGS) is Saved.UNCHANGED
        assert path.read_text(encoding="utf-8") == older

    def test_a_hand_written_float_writes_back_unchanged(self, tmp_path: Path) -> None:
        path = tmp_path / FILE
        write_settings(path, SETTINGS)
        text = path.read_text(encoding="utf-8").replace(
            "repulsion = 0.5", "repulsion = 0.0123456789"
        )
        path.write_text(text, encoding="utf-8")
        value = loaded(path).values.repulsion
        assert value == 0.0123456789

        assert write_settings(path, replace(SETTINGS, repulsion=value)) is (
            Saved.UNCHANGED
        )
        assert "repulsion = 0.0123456789\n" in path.read_text(encoding="utf-8")

    def test_missing_keys_are_written_though_the_rest_is_equal(
        self, tmp_path: Path
    ) -> None:
        path = holding(tmp_path, "repulsion = 2\n")

        assert write_settings(path, replace(SETTINGS, repulsion=2.0)) is Saved.WRITTEN

        assert loaded(path).values == replace(AS_READ, repulsion=2.0)

    def test_an_ill_typed_time_limit_is_removed_with_no_limit(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / FILE
        write_settings(path, SETTINGS)
        path.write_text(
            path.read_text(encoding="utf-8") + 'time_limit = "none"\n',
            encoding="utf-8",
        )

        assert write_settings(path, SETTINGS) is Saved.WRITTEN
        assert "time_limit" not in keys(path)

    def test_an_ill_typed_value_equal_by_python_is_rewritten(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / FILE
        write_settings(path, replace(SETTINGS, max_iterations=1))
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "max_iterations = 1", "max_iterations = true"
            ),
            encoding="utf-8",
        )

        assert write_settings(path, replace(SETTINGS, max_iterations=1)) is (
            Saved.WRITTEN
        )
        assert loaded(path).values.max_iterations == 1


class TestRead:
    def test_no_file_reads_as_none(self, tmp_path: Path) -> None:
        assert read_settings(tmp_path / FILE) is None

    def test_gives_only_the_keys_present(self, tmp_path: Path) -> None:
        path = holding(tmp_path, "repulsion = 2\nadd_free_vias = false\n")

        assert loaded(path) == Loaded(
            FileSettings(repulsion=2.0, add_free_vias=False), {}
        )

    def test_a_byte_order_mark_is_read_past_and_dropped_on_a_rewrite(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / FILE
        path.write_bytes(b"\xef\xbb\xbfrepulsion = 2\n")

        assert loaded(path) == Loaded(FileSettings(repulsion=2.0), {})
        assert write_settings(path, SETTINGS) is Saved.WRITTEN
        assert path.read_bytes().startswith(b"repulsion = ")

    def test_an_integer_is_taken_for_a_float(self, tmp_path: Path) -> None:
        path = holding(tmp_path, "repulsion = 2\nspacing = [1, 0.5]\n")

        values = loaded(path).values
        assert values.repulsion == 2.0 and isinstance(values.repulsion, float)
        assert values.spacing == (1.0, 0.5)

    def test_values_out_of_range_are_left_to_the_caller(self, tmp_path: Path) -> None:
        path = holding(tmp_path, "repulsion = -1\nspacing = [0.1, 0.4]\n")

        assert loaded(path) == Loaded(
            FileSettings(repulsion=-1.0, spacing=(0.1, 0.4)), {}
        )

    def test_the_version_is_never_judged(self, tmp_path: Path) -> None:
        path = holding(tmp_path, "kibends_version = 3\n")

        assert loaded(path) == Loaded(FileSettings(), {})

    @pytest.mark.parametrize(
        ("line", "key"),
        [
            ('repulsion = "2"', "repulsion"),
            ("max_iterations = true", "max_iterations"),
            ("max_iterations = 2.0", "max_iterations"),
            ("weight_by_width = 1", "weight_by_width"),
            ('move_footprints = "yes"', "move_footprints"),
            ("rotate_footprints = 0", "rotate_footprints"),
            ("spacing = [0.4, true]", "spacing"),
            ("spacing = 0.1", "spacing"),
            ('ground_nets = "GND"', "ground_nets"),
            ("ground_nets = [1]", "ground_nets"),
            ("time_limit = false", "time_limit"),
            ("range = {}", "range"),
        ],
    )
    def test_a_wrong_type_is_ignored_with_a_warning(
        self, line: str, key: str, tmp_path: Path
    ) -> None:
        path = holding(tmp_path, f"attraction = 1.5\n{line}\n")

        result = loaded(path)

        assert result.values == FileSettings(attraction=1.5)
        assert list(result.ignored) == [key]
        assert result.ignored[key].startswith(f"{FILE} gives {key} as ")
        assert result.ignored[key].endswith("; it is ignored")

    def test_an_unknown_key_is_ignored_with_a_warning(self, tmp_path: Path) -> None:
        path = holding(tmp_path, "repulsoin = 2\nrepulsion = 3\n")

        result = loaded(path)

        assert result.values == FileSettings(repulsion=3.0)
        assert result.ignored == {
            "repulsoin": f"{FILE} holds an unknown key repulsoin; it is ignored"
        }

    def test_ignored_keys_come_in_file_order(self, tmp_path: Path) -> None:
        path = holding(tmp_path, 'zeta = 1\nrepulsion = "x"\nalpha = 2\n')

        assert list(loaded(path).ignored) == ["zeta", "repulsion", "alpha"]


class TestUnreadable:
    @pytest.mark.parametrize(
        ("text", "line"),
        [
            ("repulsion = 0.5\nrange = \n", 2),
            ("repulsion = 0.5\nrepulsion = 0.6\n", 2),
            (b"repulsion = 0.5\n# caf\xe9\n", 2),
            (b"\xef\xbb\xbfa = 1\n\xff\n", 2),
        ],
        ids=["syntax", "duplicate", "utf-8", "utf-8 after a byte-order mark"],
    )
    def test_reads_as_unreadable_at_its_line_and_is_never_overwritten(
        self, text: str | bytes, line: int, tmp_path: Path
    ) -> None:
        path = holding(tmp_path, text)
        before = path.read_bytes()

        result = read_settings(path)

        assert isinstance(result, Unreadable)
        assert result.line == line
        assert result.reason
        assert write_settings(path, SETTINGS) == result
        assert path.read_bytes() == before

    def test_names_the_problem_without_the_parsers_position(
        self, tmp_path: Path
    ) -> None:
        path = holding(tmp_path, "range = \n")

        result = read_settings(path)

        assert result == Unreadable(1, "Unexpected character: '\\n'")

    def test_invalid_utf8_says_so(self, tmp_path: Path) -> None:
        path = holding(tmp_path, b"\xff\n")

        assert read_settings(path) == Unreadable(1, "not valid UTF-8")


@pytest.fixture
def read_only(tmp_path: Path) -> Iterator[Path]:
    """`tmp_path`, which nothing may be created in until the test ends."""
    mode = tmp_path.stat().st_mode
    tmp_path.chmod(stat.S_IRUSR | stat.S_IXUSR)
    yield tmp_path
    tmp_path.chmod(mode)


class TestFailure:
    def test_a_read_only_directory_fails_with_the_reason(
        self, read_only: Path, log: list[str]
    ) -> None:
        path = read_only / FILE

        assert write_settings(path, SETTINGS) == Failed("Permission denied")

        assert not path.exists()
        assert list(read_only.iterdir()) == []
        assert any(
            m.startswith(f"WARNING Cannot save the settings to {FILE}: Permission")
            for m in log
        )

    def test_an_unexpected_error_fails_with_its_traceback_logged(
        self, tmp_path: Path, log: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(_value: object) -> str:
            raise RuntimeError("boom")

        monkeypatch.setattr(tomlkit.TOMLDocument, "as_string", broken)

        outcome = write_settings(tmp_path / FILE, SETTINGS)

        assert outcome == Failed("RuntimeError: boom")
        (line,) = [m for m in log if "boom" in m]
        assert line.startswith("ERROR Cannot save the settings")
        assert "Traceback" in line
        assert list(tmp_path.iterdir()) == []


class TestSettingsError:
    def test_names_the_file_and_the_key(self) -> None:
        error = SettingsError(
            Path("/p") / FILE, "must not be negative", key="repulsion"
        )

        assert error_message(error) == f"{FILE}: repulsion must not be negative"

    def test_names_the_file_and_the_line(self) -> None:
        error = SettingsError(Path("/p") / FILE, "Invalid number", line=3)

        assert error_message(error) == f"Cannot read {FILE}, line 3: Invalid number"

    def test_names_the_file_without_a_line(self) -> None:
        error = SettingsError(Path("/p") / FILE, "not valid UTF-8")

        assert error_message(error) == f"Cannot read {FILE}: not valid UTF-8"

    def test_is_expected_guidance(self) -> None:
        error = SettingsError(Path(FILE), "must be positive", key="range")

        assert isinstance(error, EXPECTED_ERRORS)
        assert is_guidance(error)
