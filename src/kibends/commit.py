"""Replace the tracks of one or more chains, and move the vias they join and
the footprints that carry them, in KiCad as one undoable commit
(`commit_chains`); or move the paths of layer-change detours to their shared
layer and delete their vias, also as one commit (`commit_detours`).

Every IPC step that carries items (the re-read, the deletion, the
creation and the update) sends them in requests of at most `CHUNK_SIZE`,
so that a large board's commit is not one request that must be answered
within the client's timeout; the deletions, creations and updates
all go into one open KiCad commit, pushed once, so a run stays one undo
step, and a refusal in any request drops that commit, so nothing lands.

The changed chains' tracks, the moved vias and the moved footprints are
re-read before the commit begins, and the run refuses if any changed since
it read them; a selected arc, which the run smoothed as straight segments,
is compared as the arc it was read as, and a footprint as the message it
was read as, serialized deterministically. Every created track is
straight.

A moved footprint is updated in place, keeping its id and its pads': KiCad
replaces it with the message sent, which decides every child's position,
and drops any child the message leaves out. So the message is the one
KiCad gave at the re-read, with each child moved as `CARRIED` moves its
kind through the footprint's `place.Placement`, the transform that put the
chain ends it carries on its pads; every field kibends does not read stays
as KiCad sent it, those kipy does not know included. The footprint KiCad
returns must have the pose and the pad positions sent, else the commit is
dropped (`_update_checked`).

After the push, the created items and the moved footprints are added to
the editor's selection (`_select`), but for the vias the caller leaves
out, unless the run read the whole board, which adds nothing to it; KiCad
deselects the deleted ones, and a moved footprint's update replaces it
with one that may not be selected. The selection is
outside the undo history, so the run stays one undo step, and since the
commit has landed by then, a failure to select is logged at debug and the
run reports committed. A dry run, or one with nothing to commit, never
gets here and leaves the selection alone.

`commit_label`, `create_checked` and `push_checked` are copied and
trimmed from kistitch's commit.py (MIT, Copyright (c) 2025 Hat Labs Oy).
"""

import math
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from datetime import datetime
from itertools import batched, pairwise
from time import monotonic
from typing import NamedTuple, cast

import kipy.board
import kipy.board_types as kbt
from google.protobuf.any_pb2 import Any as AnyMessage
from google.protobuf.message import Message
from kipy.common_types import Commit
from kipy.errors import ApiError
from kipy.errors import ConnectionError as KiCadConnectionError
from kipy.geometry import Vector2
from kipy.proto.board.board_types_pb2 import (
    BoardGraphicShape,
    BoardText,
    Field,
    Footprint3DModel,
)
from kipy.proto.board.board_types_pb2 import FootprintInstance as FootprintProto
from kipy.proto.board.board_types_pb2 import Pad as PadProto
from kipy.proto.common.commands.editor_commands_pb2 import (
    AddToSelection,
    CreateItems,
    CreateItemsResponse,
    DeleteItems,
    DeleteItemsResponse,
    ItemCreationResult,
    ItemDeletionStatus,
    ItemStatusCode,
    ItemUpdateResult,
    SelectionResponse,
    UpdateItems,
    UpdateItemsResponse,
)
from kipy.proto.common.envelope_pb2 import ApiStatusCode
from kipy.proto.common.types.base_types_pb2 import KIID, GraphicShape, Text
from kipy.proto.common.types.base_types_pb2 import Vector2 as Vector2Proto
from kipy.util.proto import pack_any
from kipy.wrapper import Item, Wrapper
from loguru import logger

from kibends.chain import (
    JUNCTION_TOLERANCE_NM,
    NM_PER_MM,
    Chain,
    NmPoint,
    Point2,
    Segment,
)
from kibends.detours import Detour
from kibends.energy import FloatArray
from kibends.place import Placement
from kibends.snapshot import (
    Arc,
    Footprint,
    Via,
    arc_from_kipy,
    footprints_by_id,
    segment_from_track,
    via_from_kipy,
)

COMMIT_PREFIX = "kibends"
# Rounding to KiCad's grid may move a point of a straight path this far off it.
STRAIGHT_TOLERANCE_NM = 1
CHUNK_SIZE = 1000
"""The most items one re-read, deletion or creation request carries.

KiCad must answer each request within the client's timeout
(`run.KICAD_TIMEOUT_MS`, 30 s), and its time grows with the items the
request carries: re-reading ids it cannot find costs it about 0.7 ms each.
A request of 1000 items stays far under the timeout, and a commit of a few
thousand items still needs only a few requests per step.
"""


class BoardChangedError(RuntimeError):
    """Selected tracks, vias or footprints changed in KiCad after they were
    read; `changed` names them, tracks and vias by id, footprints by
    reference."""

    def __init__(self, changed: Sequence[str]) -> None:
        self.changed = tuple(changed)
        super().__init__(
            "Selected items changed in KiCad since they were read: "
            f"{', '.join(self.changed)}; select them again and rerun"
        )


class CreateItemsError(RuntimeError):
    """KiCad did not create the items as sent, nor update the footprints,
    which it replaces with ones it creates from the messages sent."""


class DeleteItemsError(RuntimeError):
    pass


UNCERTAIN_ADVICE = "it may have landed. Check KiCad's undo history before running again"


class CommitUncertainError(RuntimeError):
    """The push timed out or lost the connection; the commit may have landed."""


@dataclass(frozen=True)
class ViaMove:
    via: Via
    """As it was read."""
    position: Point2
    """Where it moves to, mm."""


def commit_label(command: str) -> str:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"{COMMIT_PREFIX} {command} {stamp}"


def commit_chains(
    board: kipy.board.Board,
    chains: Sequence[tuple[Chain, FloatArray]],
    selected: Sequence[Segment],
    arcs: Sequence[Arc],
    vias: Sequence[ViaMove] = (),
    footprints: Sequence[Placement] = (),
    *,
    select: bool = True,
    unselected: Collection[str] = (),
    push_board: kipy.board.Board | None = None,
) -> None:
    """Replace each chain's tracks with straight tracks along its polyline
    (mm), move each of `vias`, and move each of `footprints` to its
    placement, then select what it created and moved if `select`, but for
    the vias of `unselected`, by id.

    All chains, vias and footprints go into one KiCad commit, so the run is
    one undo step, and each IPC step sends them in chunks of at most
    `CHUNK_SIZE` items. A via moves as a copy at its new position that
    replaces it; a footprint is updated in place. The tracks, the selected
    `arcs` among them, the vias and the footprints are re-read first, so
    one edited since the selection was read aborts the run instead of
    being overwritten.
    Zones are not refilled: a refill would be a second undo step. Empty
    `chains`, `vias` and `footprints` raise ValueError, since they would
    push an empty undo step. The push goes through `push_board`, a
    connection of the same client that waits longer, when one is given.
    """
    if not chains and not vias and not footprints:
        raise ValueError("Nothing to commit")
    # A track split at a junction or at a via's centre, or an arc, belongs
    # to each chain that has a part of it, and is deleted once.
    track_ids = list(dict.fromkeys(i for chain, _ in chains for i in chain.segment_ids))
    current = _unchanged_items(
        board,
        track_ids,
        selected,
        [m.via for m in vias],
        arcs,
        [p.footprint for p in footprints],
    )
    new_items: list[Wrapper] = [
        track
        for chain, polyline in collapsed_merged(chains)
        for track in track_items(
            polyline, chain.width, current.tracks[chain.segment_ids[0]]
        )
    ]
    new_items += [_moved(current.vias[m.via.id], m.position) for m in vias]
    updated = [
        (p, _placed_footprint(current.footprints[p.footprint.id], p))
        for p in footprints
    ]
    ids = [*track_ids, *(m.via.id for m in vias)]
    label = commit_label("smooth")

    commit = board.begin_commit()
    try:
        delete_checked(board, ids)
        created = create_checked(board, new_items)
        _update_checked(board, updated)
    except BaseException:
        board.drop_commit(commit)
        raise

    # Outside the try above: once pushed, the commit can't be dropped.
    push_checked(board if push_board is None else push_board, commit, label)
    if select:
        tracks = len(created) - len(vias)
        moved = zip(vias, created[tracks:], strict=True)
        _select(
            board,
            [
                *created[:tracks],
                *(kiid for m, kiid in moved if m.via.id not in unselected),
                *(KIID(value=p.footprint.id) for p in footprints),
            ],
        )
    parts: list[str] = []
    if track_ids:
        parts.append(
            f"replaced {_count(len(track_ids), 'track')} with "
            f"{len(new_items) - len(vias)}"
        )
    parts += [
        f"moved {_count(n, noun)}"
        for n, noun in ((len(vias), "via"), (len(footprints), "footprint"))
        if n
    ]
    logger.info(f"Committed '{label}': {' and '.join(parts)}")


def commit_detours(
    board: kipy.board.Board,
    detours: Sequence[Detour],
    *,
    select: bool = True,
    push_board: kipy.board.Board | None = None,
) -> None:
    """Move each detour's path to its A layer as drawn and delete its vias
    but those it keeps (`Detour.deleted`), in one KiCad commit, then select
    the moved tracks if `select`.

    Every path track, both vias, kept or not, and every A track at them
    are re-read first, in chunks of at most `CHUNK_SIZE` items, and the run
    refuses if any changed. A moved track is a copy of the path track on the A tracks'
    layer, which KiCad gives a new id.
    Empty `detours` raise ValueError, since they would push an empty undo
    step. The push goes through `push_board` when one is given, as in
    `commit_chains`."""
    if not detours:
        raise ValueError("Nothing to commit")
    path = [p for d in detours for p in d.path]
    joins = [j for d in detours for j in d.a_tracks]
    # Of two moved hops in a row, the path between them is an A track of
    # both; two moved paths that leave one via on one layer share it.
    vias = list({v.id: v for d in detours for v in d.vias}.values())
    pieces = list({p.id: p for p in [*path, *joins]}.values())
    current = _unchanged_items(
        board,
        [p.id for p in pieces],
        [p for p in pieces if isinstance(p, Segment)],
        vias,
        [p for p in pieces if isinstance(p, Arc)],
    ).tracks
    moved = [
        _on_layer(current[p.id], current[d.a_tracks[0].id])
        for d in detours
        for p in d.path
    ]
    deleted = list(dict.fromkeys(v.id for d in detours for v in d.deleted))
    label = commit_label("unhop")

    commit = board.begin_commit()
    try:
        delete_checked(board, [*(p.id for p in path), *deleted])
        created = create_checked(board, moved)
    except BaseException:
        board.drop_commit(commit)
        raise

    push_checked(board if push_board is None else push_board, commit, label)
    if select:
        _select(board, created)
    logger.info(
        f"Committed '{label}': moved {_count(len(moved), 'track')} and "
        f"deleted {_count(len(deleted), 'via')}"
    )


def _on_layer(
    track: kbt.Track | kbt.ArcTrack, model: kbt.Track | kbt.ArcTrack
) -> kbt.Track:
    """A copy of the straight `track` on the layer of `model`, for KiCad to
    give a new id."""
    # The re-read compared a path track as a straight one.
    assert isinstance(track, kbt.Track)
    moved = kbt.Track(track.proto)
    moved.proto.ClearField("id")
    moved.proto.ClearField("parent")
    moved.layer = model.layer
    return moved


def _select(board: kipy.board.Board, ids: Sequence[KIID]) -> None:
    """Add the items `ids` to the editor's selection, which is outside the
    undo history. The commit has landed, so a failure here fails nothing.

    kipy's add_to_selection unwraps the whole selection KiCad answers with,
    and fails on any item type it does not know; the answer is not needed.
    """
    command = AddToSelection()
    command.header.document.CopyFrom(board.document)
    command.items.extend(ids)
    try:
        board.client.send(command, SelectionResponse)
    except (ApiError, KiCadConnectionError, KeyboardInterrupt) as e:
        logger.debug(f"Could not select the new and moved items: {e!r}")


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


class _Current(NamedTuple):
    """Items as KiCad has them now, by id."""

    tracks: dict[str, kbt.Track | kbt.ArcTrack]
    vias: dict[str, kbt.Via]
    footprints: dict[str, FootprintProto]


def _unchanged_items(
    board: kipy.board.Board,
    track_ids: Sequence[str],
    selected: Sequence[Segment],
    vias: Sequence[Via],
    arcs: Sequence[Arc],
    footprints: Sequence[Footprint] = (),
) -> _Current:
    """The tracks and arcs `track_ids`, the `vias` and the `footprints` as
    KiCad has them now, read in chunks of at most `CHUNK_SIZE`, the
    footprints in requests of their own; raise if any changed. An arc is
    compared as the arc it was read as, not as its segments, and a
    footprint as the message it was read as."""
    expected_arcs = {a.id: a for a in arcs}
    # An arc's segments are not expected of a straight track, so a track
    # re-read under an arc's id, or the reverse, counts as changed.
    wanted = set(track_ids) - expected_arcs.keys()
    expected = {s.id: s for s in selected if s.id in wanted}
    ids = [*track_ids, *(v.id for v in vias)]
    items = [
        item
        for chunk in batched(ids, CHUNK_SIZE, strict=False)
        for item in _found_items(board, chunk)
    ]
    tracks = {i.id.value: i for i in items if isinstance(i, (kbt.Track, kbt.ArcTrack))}
    found_vias = {i.id.value: i for i in items if isinstance(i, kbt.Via)}

    def unchanged(track_id: str) -> bool:
        match tracks.get(track_id):
            case kbt.ArcTrack() as arc:
                return arc_from_kipy(arc) == expected_arcs.get(track_id)
            case kbt.Track() as track:
                return segment_from_track(track) == expected.get(track_id)
            case _:
                return False

    changed = [i for i in track_ids if not unchanged(i)]
    changed += [
        v.id
        for v in vias
        if v.id not in found_vias
        or astuple(via_from_kipy(found_vias[v.id])) != astuple(v)
    ]
    found_footprints = {
        m.id.value: m
        for chunk in batched([f.id for f in footprints], CHUNK_SIZE, strict=False)
        for m in _found_footprints(board, chunk)
    }
    changed += [
        f"footprint {f.reference}"
        for f in footprints
        if f.id not in found_footprints
        or _serialized(found_footprints[f.id]) != _serialized(f.message)
    ]
    if changed:
        raise BoardChangedError(changed)
    return _Current(tracks, found_vias, found_footprints)


def _found_footprints(
    board: kipy.board.Board, ids: Sequence[str]
) -> Sequence[FootprintProto]:
    """The footprints of `ids` that KiCad still has, as it sends them, as
    `_found_items` finds items."""
    try:
        with _timed(f"a re-read of {_items(len(ids))}"):
            return footprints_by_id(board, [KIID(value=i) for i in ids])
    except ApiError as e:
        if e.code == ApiStatusCode.AS_BAD_REQUEST:
            return []
        raise


def _serialized(message: Message) -> bytes:
    return message.SerializeToString(deterministic=True)


def _moved(via: kbt.Via, position: Point2) -> kbt.Via:
    """A copy of `via` at `position` (mm), for KiCad to give a new id."""
    moved = kbt.Via(via.proto)
    moved.proto.ClearField("id")
    # A group lists its members by id, and the old via leaves it when
    # deleted; a copy claiming the group would join it behind KiCad's back.
    moved.proto.ClearField("parent")
    moved.position = Vector2.from_xy(_nm(position[0]), _nm(position[1]))
    return moved


def _placed_footprint(current: FootprintProto, placement: Placement) -> FootprintProto:
    """`current`, a footprint as KiCad has it, at `placement`: its pose set,
    each dedicated field it has moved as a field, and each child of its definition
    as `CARRIED` moves its kind, in place, so every field kibends does not
    read stays as it was."""
    placed = FootprintProto()
    placed.CopyFrom(current)
    placed.position.x_nm, placed.position.y_nm = placement.position
    placed.orientation.value_degrees = placement.angle
    for present, field in (
        (placed.HasField("reference_field"), placed.reference_field),
        (placed.HasField("value_field"), placed.value_field),
        (placed.HasField("datasheet_field"), placed.datasheet_field),
        (placed.HasField("description_field"), placed.description_field),
    ):
        if present:
            _place_field(field, placement)
    for item in placed.definition.items:
        CARRIED[item.TypeName()](item, placement)
    return placed


def _place_point(point: Vector2Proto, placement: Placement) -> None:
    point.x_nm, point.y_nm = placement.point((point.x_nm, point.y_nm))


def _place_text(text: Text, placement: Placement) -> None:
    _place_point(text.position, placement)
    text.attributes.angle.value_degrees += placement.rotation


def _place_field(field: Field, placement: Placement) -> None:
    _place_text(field.text.text, placement)


def _place_board_text(text: BoardText, placement: Placement) -> None:
    _place_text(text.text, placement)


def _place_pad(pad: PadProto, placement: Placement) -> None:
    _place_point(pad.position, placement)
    pad.pad_stack.angle.value_degrees += placement.rotation


def _place_shape(shape: BoardGraphicShape, placement: Placement) -> None:
    """`shape` moved point by point; a rectangle that would not stay one
    becomes a polygon, as kipy and KiCad rotate it."""
    if shape.shape.HasField("rectangle") and placement.rotation % 90:
        polygon = kbt.BoardPolygon.from_rectangle(kbt.BoardRectangle(proto=shape))
        shape.CopyFrom(polygon.proto)
    for point in _shape_points(shape.shape):
        _place_point(point, placement)


def _shape_points(shape: GraphicShape) -> list[Vector2Proto]:
    match shape.WhichOneof("geometry"):
        case "segment":
            return [shape.segment.start, shape.segment.end]
        case "rectangle":
            return [shape.rectangle.top_left, shape.rectangle.bottom_right]
        case "arc":
            return [shape.arc.start, shape.arc.mid, shape.arc.end]
        case "circle":
            return [shape.circle.center, shape.circle.radius_point]
        case "bezier":
            b = shape.bezier
            return [b.start, b.control1, b.control2, b.end]
        case "polygon":
            return [
                p
                for polygon in shape.polygon.polygons
                for line in (polygon.outline, *polygon.holes)
                for node in line.nodes
                for p in (
                    (node.arc.start, node.arc.mid, node.arc.end)
                    if node.HasField("arc")
                    else (node.point,)
                )
            ]
        case _:
            return []


def _placing[M: Message](
    kind: type[M], place: Callable[[M, Placement], None]
) -> Callable[[AnyMessage, Placement], None]:
    """What moves a child of `kind`, packed as KiCad sends it, by `place`."""

    def placed(item: AnyMessage, placement: Placement) -> None:
        child = kind()
        item.Unpack(child)
        place(child, placement)
        item.Pack(child)

    return placed


def _kept(item: AnyMessage, placement: Placement) -> None:
    """A 3D model is placed relative to its footprint."""


CARRIED: Mapping[str, Callable[[AnyMessage, Placement], None]] = {
    Field.DESCRIPTOR.full_name: _placing(Field, _place_field),
    BoardText.DESCRIPTOR.full_name: _placing(BoardText, _place_board_text),
    PadProto.DESCRIPTOR.full_name: _placing(PadProto, _place_pad),
    BoardGraphicShape.DESCRIPTOR.full_name: _placing(BoardGraphicShape, _place_shape),
    Footprint3DModel.DESCRIPTOR.full_name: _kept,
}
"""What moves each kind of child the commit carries with a footprint, by
its full name; a footprint holding any other stays fixed
(`footprints.movable_footprints`)."""


def collapsed_merged(
    chains: Sequence[tuple[Chain, FloatArray]],
) -> list[tuple[Chain, FloatArray]]:
    """`chains` with each one the run left shorter than
    `JUNCTION_TOLERANCE_NM`, with one end pinned and the other loose, or
    with an end loose inside a via's ring or a pad (`Chain.loose_inside`), merged
    into its other end: it becomes that point alone, which adds no
    track, and every other chain of its layer and net ending where its
    loose end did ends there instead.

    Such a track counts as zero-length, as `chain.split_chains` merges a
    short drawn track's ends. It is a stub whose junction, or a loose end
    inside a via's ring or a pad, the optimizer drew into the via's centre
    or the pad's anchor but a few nanometres short of it; merged, the
    chains there end on the anchor, which KiCad's drag carries.
    """
    moves: dict[tuple[str, str, NmPoint], NmPoint] = {}
    merged: list[tuple[Chain, FloatArray]] = []
    for chain, polyline in chains:
        path = snapped_path(polyline)
        pinned = (chain.pinned[0], chain.pinned[-1])
        free = [i for i in (0, -1) if chain.points[i] in chain.loose_inside]
        if _length(path) >= JUNCTION_TOLERANCE_NM or (
            not free and pinned.count(True) != 1
        ):
            merged.append((chain, polyline))
            continue
        keep_first = free[0] == -1 if free else pinned[0]
        kept, loose = (path[0], path[-1]) if keep_first else (path[-1], path[0])
        moves[chain.layer, chain.net, loose] = kept
        merged.append((chain, polyline[:1] if keep_first else polyline[-1:]))
    if not moves:
        return merged
    out: list[tuple[Chain, FloatArray]] = []
    for chain, polyline in merged:
        moved = polyline.copy()
        for i in (0, -1):
            at = (_nm(moved[i][0]), _nm(moved[i][1]))
            to = moves.get((chain.layer, chain.net, at))
            if to is not None and len(moved) > 1:
                moved[i] = (to[0] / NM_PER_MM, to[1] / NM_PER_MM)
        out.append((chain, moved))
    return out


def _length(path: Sequence[NmPoint]) -> float:
    return sum(math.dist(a, b) for a, b in pairwise(path))


def track_items(
    polyline: FloatArray, width: float, model: kbt.Track | kbt.ArcTrack
) -> list[kbt.Track]:
    """Straight tracks along `polyline`, on the layer and net of `model`."""
    tracks: list[kbt.Track] = []
    for start, end in pairwise(snapped_points(polyline)):
        track = kbt.Track()
        track.start = Vector2.from_xy(_nm(start[0]), _nm(start[1]))
        track.end = Vector2.from_xy(_nm(end[0]), _nm(end[1]))
        track.width = _nm(width)
        track.layer = model.layer
        track.net = model.net
        tracks.append(track)
    return tracks


def snapped_points(polyline: FloatArray) -> list[Point2]:
    """`polyline` (mm) rounded to KiCad's 1 nm grid, without repeated points.

    These are the committed tracks' vertices, in mm.
    """
    points: list[Point2] = []
    for x, y in polyline:
        p = (_nm(x) / NM_PER_MM, _nm(y) / NM_PER_MM)
        if not points or p != points[-1]:
            points.append(p)
    return points


def snapped_path(polyline: FloatArray) -> list[NmPoint]:
    """`polyline` on KiCad's 1 nm grid, less the vertices that do not bend it.

    A vertex goes when it lies between its neighbours, within
    `STRAIGHT_TOLERANCE_NM` of the line through them, so two polylines with
    the same path compare equal however many vertices each has.
    """
    path: list[NmPoint] = []
    for x, y in polyline:
        p = (_nm(x), _nm(y))
        if path and p == path[-1]:
            continue
        if len(path) > 1 and _between(path[-2], path[-1], p):
            path.pop()
        path.append(p)
    return path


def _between(a: NmPoint, q: NmPoint, b: NmPoint) -> bool:
    """Whether `q` lies on the segment from `a` to `b`, within tolerance."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    qx, qy = q[0] - a[0], q[1] - a[1]
    length_sq = dx * dx + dy * dy
    cross = dx * qy - dy * qx
    return (
        0 <= qx * dx + qy * dy <= length_sq
        and cross * cross <= STRAIGHT_TOLERANCE_NM**2 * length_sq
    )


def _found_items(board: kipy.board.Board, ids: Sequence[str]) -> Sequence[Item]:
    """The items of `ids` that KiCad still has; KiCad refuses a request in
    which it finds none as a bad request, which here means all are gone."""
    try:
        with _timed(f"a re-read of {_items(len(ids))}"):
            return board.get_items_by_id([KIID(value=i) for i in ids])
    except ApiError as e:
        if e.code == ApiStatusCode.AS_BAD_REQUEST:
            return []
        raise


@contextmanager
def _timed(request: str) -> Generator[None]:
    """Log at debug how long KiCad took to answer `request`, or how long it
    was waited for when it failed."""
    started = monotonic()
    try:
        yield
    except BaseException as e:
        logger.debug(
            f"KiCad failed {request} after {monotonic() - started:.3f} s: {e!r}"
        )
        raise
    logger.debug(f"KiCad answered {request} in {monotonic() - started:.3f} s")


def _items(count: int) -> str:
    return f"{count} item" if count == 1 else f"{count} items"


def _nm(v: float) -> int:
    return round(v * NM_PER_MM)


def delete_checked(board: kipy.board.Board, ids: Sequence[str]) -> None:
    """Delete items by id, in requests of at most `CHUNK_SIZE`, and raise
    unless KiCad deleted every one.

    kipy's remove_items discards the per-item results, so a refused deletion
    would otherwise leave the old item under the new ones. Every request is
    sent before the check, so the error counts over all of `ids`.
    """
    statuses: dict[str, ItemDeletionStatus.ValueType] = {}
    for chunk in batched(ids, CHUNK_SIZE, strict=False):
        command = DeleteItems()
        command.header.document.CopyFrom(board.document)
        command.item_ids.extend(KIID(value=i) for i in chunk)
        with _timed(f"a deletion of {_items(len(chunk))}"):
            response = board.client.send(command, DeleteItemsResponse)
        statuses.update((r.id.value, r.status) for r in response.deleted_items)
    names = {i: ItemDeletionStatus.Name(s) for i, s in statuses.items()}
    failed = [
        f"{i} ({names.get(i, 'no answer')})"
        for i in ids
        if statuses.get(i) != ItemDeletionStatus.IDS_OK
    ]
    if failed:
        raise DeleteItemsError(
            f"KiCad did not delete {len(failed)} of {len(ids)} items: "
            + ", ".join(failed)
        )


def create_checked(board: kipy.board.Board, items: Sequence[Wrapper]) -> list[KIID]:
    """Create items, in requests of at most `CHUNK_SIZE`, and raise if
    KiCad refuses any of them; return the ids KiCad gave them, in the order
    of `items`, which the push keeps.

    KiCad reports refusals per item, and kipy's create_items discards those
    statuses, so a refused item would otherwise vanish silently. Every
    request is sent before the check, so the error counts over all of
    `items`.
    """
    results: list[ItemCreationResult] = []
    for chunk in batched(items, CHUNK_SIZE, strict=False):
        command = CreateItems()
        command.header.document.CopyFrom(board.document)
        command.items.extend(pack_any(i.proto) for i in chunk)
        with _timed(f"a creation of {_items(len(chunk))}"):
            results += board.client.send(command, CreateItemsResponse).created_items
    refused = [
        r.status.error_message or ItemStatusCode.Name(r.status.code)
        for r in results
        if r.status.code != ItemStatusCode.ISC_OK
    ]
    if refused or len(results) != len(items):
        reasons = f": {'; '.join(sorted(set(refused)))}" if refused else ""
        raise CreateItemsError(
            f"KiCad created {len(results) - len(refused)} of "
            f"{len(items)} items{reasons}"
        )
    return [cast(kbt.BoardItem, kbt.unwrap(r.item)).id for r in results]


def _update_checked(
    board: kipy.board.Board, footprints: Sequence[tuple[Placement, FootprintProto]]
) -> None:
    """Update each footprint to its message, in requests of at most
    `CHUNK_SIZE`, and raise if KiCad refuses any, or returns one that has
    not the position, angle or pad positions sent.

    KiCad replaces a footprint with the one it deserializes from the
    message, so the check finds a KiCad that places it otherwise before a
    chain end it carries is pushed off its pad's anchor."""
    results: list[ItemUpdateResult] = []
    for chunk in batched(footprints, CHUNK_SIZE, strict=False):
        command = UpdateItems()
        command.header.document.CopyFrom(board.document)
        command.items.extend(pack_any(message) for _, message in chunk)
        with _timed(f"an update of {_items(len(chunk))}"):
            results += board.client.send(command, UpdateItemsResponse).updated_items
    refused = [
        r.status.error_message or ItemStatusCode.Name(r.status.code)
        for r in results
        if r.status.code != ItemStatusCode.ISC_OK
    ]
    if refused or len(results) != len(footprints):
        reasons = f": {'; '.join(sorted(set(refused)))}" if refused else ""
        raise CreateItemsError(
            f"KiCad updated {len(results) - len(refused)} of "
            f"{len(footprints)} items{reasons}"
        )
    elsewhere = [
        p.footprint.reference
        for (p, sent), r in zip(footprints, results, strict=True)
        if _pose(sent) != _pose(_unpacked_as(r.item, FootprintProto))
    ]
    if elsewhere:
        raise CreateItemsError(
            f"KiCad placed {', '.join(elsewhere)} other than sent; nothing committed"
        )


def _pose(
    footprint: FootprintProto,
) -> tuple[str, NmPoint, float, dict[str, NmPoint]]:
    """`footprint`'s id, position, angle and pad positions by id."""
    pads = (
        _unpacked_as(item, PadProto)
        for item in footprint.definition.items
        if item.Is(PadProto.DESCRIPTOR)
    )
    return (
        footprint.id.value,
        (footprint.position.x_nm, footprint.position.y_nm),
        footprint.orientation.value_degrees,
        {p.id.value: (p.position.x_nm, p.position.y_nm) for p in pads},
    )


def _unpacked_as[M: Message](item: AnyMessage, kind: type[M]) -> M:
    message = kind()
    item.Unpack(message)
    return message


def push_checked(board: kipy.board.Board, commit: Commit, label: str) -> None:
    """Push the commit and raise unless KiCad confirms it landed.

    A lost or timed-out connection, or an interrupt, doesn't mean KiCad
    didn't land it, so the commit is kept and `CommitUncertainError` raised.
    An ApiError is KiCad's answer, so nothing landed and the commit is
    dropped.
    """
    try:
        with _timed("the push"):
            board.push_commit(commit, label)
    except KiCadConnectionError as e:
        raise CommitUncertainError(
            f"Committing '{label}' timed out or lost the connection to KiCad "
            f"({e}); {UNCERTAIN_ADVICE}"
        ) from None
    except KeyboardInterrupt:
        raise CommitUncertainError(
            f"Interrupted while committing '{label}'; {UNCERTAIN_ADVICE}"
        ) from None
    except ApiError:
        board.drop_commit(commit)
        raise
