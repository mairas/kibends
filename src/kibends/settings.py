"""A board's Smooth settings file, `<board stem>.kibends.toml` in the
project's directory (`settings_path`), which the panel writes and the
command line reads.

The file is TOML, meant to be read and edited by hand. Its keys follow the
command line's options: `ground_nets` (net names; empty means their
detection), `time_limit` (s; absent means no limit), `max_iterations`,
`weight_by_width`, `add_free_vias`, `allow_via_in_pad`, `move_footprints`,
`rotate_footprints`, `repulsion`, `range`, `attraction`,
`attraction_range` and `spacing` (mm, coarsest first), and
`kibends_version`, the version that last wrote it, which is never judged.
The keys are a stable format: a later rename reads the old key too.

`read_settings` gives the well-typed values the file holds as a
`FileSettings`, None where a key is missing, with a warning for each key it
ignores, unknown or of the wrong type: a number for a float may be an
integer, never a boolean. It does not judge ranges; the caller runs
`present`'s checks and may fail with a `SettingsError`. A file that does
not parse, or is not UTF-8, is `Unreadable`, with its line where known.

`write_settings` takes every value, as a `Settings`, and updates the keys
of the document the file holds, so that comments, key order and unknown
keys survive; it removes `time_limit` when there is no limit and sets
`kibends_version`. It leaves the file untouched when every key it writes
is there with the same value, the version aside, refuses to overwrite an
unreadable file, replaces the file atomically, and returns what it did
instead of raising.
"""

import codecs
import contextlib
import importlib.metadata
import os
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import cast

import tomlkit
from loguru import logger
from tomlkit.exceptions import ParseError, TOMLKitError

from kibends.rules import PROJECT_SUFFIX

SUFFIX = ".kibends.toml"
_VERSION_KEY = "kibends_version"

type _Value = str | bool | int | float | list[str] | list[float]
"""A value as the file holds it."""


@dataclass(frozen=True)
class Settings:
    """Every value the file holds, as `write_settings` writes them;
    `falloff_range` is the `range` key."""

    ground_nets: tuple[str, ...]
    """Empty: their detection."""
    time_limit: float | None
    """None: no limit, which leaves the key out."""
    max_iterations: int
    weight_by_width: bool
    add_free_vias: bool
    allow_via_in_pad: bool
    move_footprints: bool
    rotate_footprints: bool
    repulsion: float
    falloff_range: float
    attraction: float
    attraction_range: float
    spacing: tuple[float, ...]
    """Coarsest first."""


@dataclass(frozen=True)
class FileSettings:
    """The well-typed values a file holds, None for each key it lacks or
    gives the wrong type; `falloff_range` is the `range` key."""

    ground_nets: tuple[str, ...] | None = None
    time_limit: float | None = None
    max_iterations: int | None = None
    weight_by_width: bool | None = None
    add_free_vias: bool | None = None
    allow_via_in_pad: bool | None = None
    move_footprints: bool | None = None
    rotate_footprints: bool | None = None
    repulsion: float | None = None
    falloff_range: float | None = None
    attraction: float | None = None
    attraction_range: float | None = None
    spacing: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Loaded:
    """What `read_settings` read."""

    values: FileSettings
    ignored: Mapping[str, str]
    """The warning for each key it ignored, by key, in the file's order."""


@dataclass(frozen=True)
class Unreadable:
    """A file that does not parse or is not UTF-8, or that cannot be read."""

    line: int | None
    """Where it fails, from 1, where known."""
    reason: str


class Saved(Enum):
    """A write that left the file holding the values."""

    WRITTEN = "written"
    UNCHANGED = "unchanged"
    """The file held them already and was left untouched."""


@dataclass(frozen=True)
class Failed:
    """A write that could not be made, the file left as it was."""

    reason: str


class SettingsError(ValueError):
    """A settings file a run cannot use: one with a value its checks
    reject, named by `key`, or an unreadable one, at its `line` where
    known."""

    def __init__(
        self,
        path: Path,
        problem: str,
        *,
        key: str | None = None,
        line: int | None = None,
    ) -> None:
        if key is not None:
            message = f"{path.name}: {key} {problem}"
        elif line is not None:
            message = f"Cannot read {path.name}, line {line}: {problem}"
        else:
            message = f"Cannot read {path.name}: {problem}"
        super().__init__(message)
        self.path = path
        self.key = key
        self.line = line


def settings_path(board_name: str, project_path: str) -> Path | None:
    """The settings file of the board file `board_name` in the project at
    `project_path`, its directory or its `.kicad_pro`; None for a board with
    no project or no file, as one never saved."""
    if not project_path or not board_name:
        return None
    directory = Path(project_path)
    if directory.suffix == PROJECT_SUFFIX:
        directory = directory.parent
    return directory / f"{Path(board_name).stem}{SUFFIX}"


def read_settings(path: Path) -> Loaded | Unreadable | None:
    """The values the file at `path` holds, None when there is no file."""
    try:
        document = _load(path)
    except OSError as e:
        return Unreadable(None, e.strerror or str(e))
    if document is None or isinstance(document, Unreadable):
        return document
    return _narrowed(document.unwrap(), path.name)


def write_settings(path: Path, settings: Settings) -> Saved | Unreadable | Failed:
    """Write `settings` to the file at `path`, as the module says: an
    unreadable file is refused, given back as read, and any failure is
    `Failed`, logged, with its traceback if it is no `OSError`."""
    try:
        return _write(path, settings)
    except OSError as e:
        reason = e.strerror or str(e)
        logger.warning(f"Cannot save the settings to {path.name}: {reason}")
        return Failed(reason)
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
        logger.opt(exception=e).error(
            f"Cannot save the settings to {path.name}: {reason}"
        )
        return Failed(reason)


def _write(path: Path, settings: Settings) -> Saved | Unreadable:
    document = _load(path)
    if isinstance(document, Unreadable):
        where = "" if document.line is None else f", line {document.line}"
        logger.warning(
            f"Not saving the settings: cannot read {path.name}{where} "
            f"({document.reason})"
        )
        return document
    if document is None:
        document = tomlkit.document()
    before = document.unwrap()
    entries = _entries(settings)
    ill_typed = _narrowed(before, path.name).ignored.keys() & entries.keys()
    for key, value in entries.items():
        if value is None:
            if key in document:
                del document[key]
        else:
            document[key] = value
    after = document.unwrap()
    if not ill_typed and _unversioned(before) == _unversioned(after):
        logger.debug(f"The settings in {path.name} are unchanged")
        return Saved.UNCHANGED
    document[_VERSION_KEY] = importlib.metadata.version("kibends")
    _replace(path, document.as_string().encode("utf-8"))
    logger.info(f"Saved the settings to {path.name}")
    return Saved.WRITTEN


def _entries(settings: Settings) -> dict[str, _Value | None]:
    """Each value by its key, None for a key to remove, in the order a new
    file holds them."""
    return {
        "ground_nets": list(settings.ground_nets),
        "time_limit": settings.time_limit,
        "max_iterations": settings.max_iterations,
        "weight_by_width": settings.weight_by_width,
        "add_free_vias": settings.add_free_vias,
        "allow_via_in_pad": settings.allow_via_in_pad,
        "move_footprints": settings.move_footprints,
        "rotate_footprints": settings.rotate_footprints,
        "repulsion": settings.repulsion,
        "range": settings.falloff_range,
        "attraction": settings.attraction,
        "attraction_range": settings.attraction_range,
        "spacing": list(settings.spacing),
    }


def _unversioned(values: Mapping[str, object]) -> dict[str, object]:
    return {k: v for k, v in values.items() if k != _VERSION_KEY}


def _replace(path: Path, data: bytes) -> None:
    """Replace the file at `path` with `data` in one rename, from a
    temporary file beside it, which a failure removes."""
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        with temporary.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise


def _load(path: Path) -> tomlkit.TOMLDocument | Unreadable | None:
    """The document the file at `path` holds, None when there is none;
    raises `OSError` when it cannot be read."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    # Some Windows editors begin UTF-8 with a byte-order mark.
    data = data.removeprefix(codecs.BOM_UTF8)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        return Unreadable(data[: e.start].count(b"\n") + 1, "not valid UTF-8")
    try:
        return tomlkit.parse(text)
    except ParseError as e:
        return Unreadable(e.line, str(e).removesuffix(f" at line {e.line} col {e.col}"))
    except TOMLKitError as e:
        return Unreadable(None, str(e))


def _narrowed(values: Mapping[str, object], name: str) -> Loaded:
    """The well-typed values among `values`, the file `name`'s, and a
    warning for each other key."""
    problems: dict[str, str] = {}
    known = {_VERSION_KEY}

    def take[T](key: str, narrow: Callable[[object], T | None], kind: str) -> T | None:
        known.add(key)
        if key not in values:
            return None
        value = values[key]
        narrowed = narrow(value)
        if narrowed is None:
            problems[key] = f"{name} gives {key} as {value!r}, which is not {kind}"
        return narrowed

    settings = FileSettings(
        ground_nets=take("ground_nets", _names, "a list of net names"),
        time_limit=take("time_limit", _number, "a number"),
        max_iterations=take("max_iterations", _whole, "a whole number"),
        weight_by_width=take("weight_by_width", _flag, "true or false"),
        add_free_vias=take("add_free_vias", _flag, "true or false"),
        allow_via_in_pad=take("allow_via_in_pad", _flag, "true or false"),
        move_footprints=take("move_footprints", _flag, "true or false"),
        rotate_footprints=take("rotate_footprints", _flag, "true or false"),
        repulsion=take("repulsion", _number, "a number"),
        falloff_range=take("range", _number, "a number"),
        attraction=take("attraction", _number, "a number"),
        attraction_range=take("attraction_range", _number, "a number"),
        spacing=take("spacing", _numbers, "a list of numbers"),
    )
    for key in values:
        if key not in known:
            problems[key] = f"{name} holds an unknown key {key}"
    ignored = {k: f"{problems[k]}; it is ignored" for k in values if k in problems}
    return Loaded(settings, ignored)


def _number(value: object) -> float | None:
    """`value` as a float when it is a TOML float or integer."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _whole(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _flag(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _names(value: object) -> tuple[str, ...] | None:
    if not isinstance(value, list):
        return None
    items = cast(list[object], value)
    if not all(isinstance(item, str) for item in items):
        return None
    return tuple(cast(list[str], items))


def _numbers(value: object) -> tuple[float, ...] | None:
    if not isinstance(value, list):
        return None
    numbers = [_number(item) for item in cast(list[object], value)]
    if any(n is None for n in numbers):
        return None
    return tuple(cast(list[float], numbers))
