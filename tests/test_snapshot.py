import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields, is_dataclass
from functools import partial
from itertools import pairwise
from typing import cast

import kipy.board
import kipy.board_types as kbt
import pytest
from conftest import (
    BOARD_FRAME,
    HOLDERS,
    PAD_HALF_SIZE,
    TEXT_HALF_HEIGHT,
    TEXT_HALF_WIDTH,
    TYPELESS,
    UNKNOWN_TYPE,
    FakeBoard,
    FakeClient,
    holding,
    kipy_arc,
    kipy_bezier,
    kipy_board_arc,
    kipy_board_polygon,
    kipy_circle,
    kipy_circular_outline,
    kipy_copper_zone,
    kipy_field,
    kipy_footprint,
    kipy_group,
    kipy_pad,
    kipy_rect,
    kipy_rectangle,
    kipy_segment,
    kipy_text,
    kipy_track,
    kipy_via,
    kipy_zone,
    layer_snapshot,
    netclass,
    nm,
    one_chain,
    packed_footprint,
    rotate_field,
)
from google.protobuf import any_pb2
from kipy.errors import ApiError
from kipy.errors import ConnectionError as KiCadConnectionError
from kipy.geometry import Angle, Vector2
from kipy.project_types import NetClass
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.board.board_types_pb2 import (
    DrillShape,
    PadType,
    ViaType,
    ZoneConnectionStyle,
    ZoneType,
)
from kipy.proto.common import ApiStatusCode
from kipy.proto.common.types import KIID
from kipy.util.board_layer import iter_copper_layers
from kipy.wrapper import Wrapper
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from kibends import snapshot as snapshot_module
from kibends.chain import NM_PER_MM, AnchoredCopper, Point2, SameNetTrack, Segment
from kibends.coords import UserFrame
from kibends.pairs import complementary_net
from kibends.snapshot import (
    Arc,
    BoardSnapshot,
    CarriedDisc,
    GroundNets,
    GroundSource,
    LayerSnapshot,
    PadKind,
    SelectionError,
    Via,
    ViaContact,
    ViaZone,
    arc_from_kipy,
    arc_points,
    edge_paths_closed,
    outline_from_edge_paths,
    read_board,
    read_selection,
    read_user_frame,
)

LAYER = "F.Cu"
URL = "type.googleapis.com/kiapi.board.types."
PAD_URL = f"{URL}Pad"


def board(fake: FakeBoard) -> kipy.board.Board:
    return cast(kipy.board.Board, fake)


def snapshot(fake: FakeBoard, replaced: frozenset[str] = frozenset()) -> LayerSnapshot:
    return layer_snapshot(fake, LAYER, replaced)


class TestReadSelection:
    def test_tracks_become_segments_in_nanometres(self) -> None:
        fake = FakeBoard(
            selection=[
                kipy_track("a", "SIG", (1, 2), (3, 2.5), width=0.3),
                kipy_track("b", "SIG", (3, 2.5), (4, 4), locked=True),
            ]
        )

        segments = read_selection(board(fake)).segments

        assert segments == [
            Segment(
                "a",
                (1_000_000, 2_000_000),
                (3_000_000, 2_500_000),
                300_000,
                "F.Cu",
                "SIG",
            ),
            Segment(
                "b",
                (3_000_000, 2_500_000),
                (4_000_000, 4_000_000),
                250_000,
                "F.Cu",
                "SIG",
                locked=True,
            ),
        ]

    def test_groups_are_read_as_their_items_held(self) -> None:
        # A tuning pattern inside a group inside a group, the pattern also
        # selected on its own.
        loose = kipy_track("loose", "SIG", (0, 0), (1, 0))
        straight = kipy_track("straight", "SIG", (1, 0), (2, 0))
        bump = kipy_arc("bump", "SIG", (2, 0), (2.5, 0.5), (3, 0))
        via = kipy_via("v", "SIG", 3, 0)
        pattern = kipy_group("Tuning Pattern", [straight, bump])
        middle = kipy_group("middle", [pattern, via])
        outer = kipy_group("outer", [middle])
        fake = FakeBoard(
            selection=[loose, outer, pattern],
            tracks=[loose, straight, bump],
            vias=[via],
            groups=[pattern, middle, outer],
        )

        selection = read_selection(board(fake))

        held = {s.id: s.held for s in selection.segments}
        assert held == {"loose": False, "straight": True, "bump": True}
        assert len(selection.segments) == 1 + 1 + len(arc_from_kipy(bump).segments())
        assert [a.held for a in selection.arcs] == [True]
        assert [(v.id, v.locked) for v in selection.vias] == [("v", True)]

    def test_layer_is_canonical(self) -> None:
        fake = FakeBoard(
            selection=[kipy_track("a", "SIG", (0, 0), (1, 0), layer=BL.BL_In1_Cu)]
        )

        assert read_selection(board(fake)).segments[0].layer == "In1.Cu"

    def test_other_selected_items_are_ignored_silently(self, log: list[str]) -> None:
        fake = FakeBoard(
            selection=[
                kipy_footprint("fp"),
                kipy_track("a", "SIG", (0, 0), (1, 0)),
                kipy_footprint("fp2"),
            ]
        )

        selection = read_selection(board(fake))

        assert [s.id for s in selection.segments] == ["a"]
        assert selection.vias == ()
        assert not [line for line in log if line.startswith("WARNING")]

    def test_selected_vias_are_kept_with_type_span_and_lock(
        self, log: list[str]
    ) -> None:
        fake = FakeBoard(
            selection=[
                kipy_via("v", "SIG", 1, 2, diameter=0.5, drill=0.25),
                kipy_track("a", "SIG", (0, 0), (1, 0)),
                kipy_via(
                    "w",
                    "SIG",
                    3,
                    0,
                    locked=True,
                    via_type=ViaType.VT_BLIND,
                    span=(BL.BL_F_Cu, BL.BL_In2_Cu),
                ),
            ]
        )

        selection = read_selection(board(fake))

        assert plain(selection.vias) == plain(
            (
                Via("v", "SIG", (1.0, 2.0), 0.5, 0.25, ("F.Cu", "B.Cu")),
                Via(
                    "w",
                    "SIG",
                    (3.0, 0.0),
                    0.6,
                    0.3,
                    ("F.Cu", "In2.Cu"),
                    locked=True,
                ),
            )
        )
        assert not [line for line in log if line.startswith("WARNING")]

    def test_arc_becomes_segments_of_its_id_along_it(self) -> None:
        fake = FakeBoard(
            selection=[
                kipy_track("a", "SIG", (-1, 0), (0, 0)),
                kipy_arc(
                    "arc",
                    start=(0, 0),
                    mid=(1, 1),
                    end=(2, 0),
                    width=0.3,
                    layer=BL.BL_B_Cu,
                    locked=True,
                ),
            ]
        )

        selection = read_selection(board(fake))

        track, *pieces = selection.segments
        assert track.id == "a"
        assert {(s.id, s.width, s.layer, s.net, s.locked) for s in pieces} == {
            ("arc", 300_000, "B.Cu", "SIG", True)
        }
        assert (pieces[0].start, pieces[-1].end) == ((0, 0), (2_000_000, 0))
        assert all(p.end == q.start for p, q in pairwise(pieces))
        # Rounding a point on the circle to whole nanometres moves it less
        # than a nanometre off it.
        assert all(
            abs(math.hypot(x - 1_000_000, y) - 1_000_000) < 1
            for s in pieces
            for x, y in (s.start, s.end)
        )
        assert selection.arcs == (
            Arc(
                "arc",
                (0, 0),
                (1_000_000, 1_000_000),
                (2_000_000, 0),
                300_000,
                "B.Cu",
                "SIG",
                locked=True,
            ),
        )

    def test_small_half_circle_becomes_pieces_with_exact_ends(self) -> None:
        fake = FakeBoard(
            selection=[kipy_arc("arc", start=(5, 5), mid=(5.05, 5.05), end=(5.1, 5))]
        )

        pieces = read_selection(board(fake)).segments

        assert (pieces[0].start, pieces[-1].end) == (
            (5_000_000, 5_000_000),
            (5_100_000, 5_000_000),
        )
        assert all(p.end == q.start and p.start != p.end for p, q in pairwise(pieces))
        assert all(type(c) is int for s in pieces for c in (*s.start, *s.end))

    def test_vias_alone_are_a_selection(self) -> None:
        fake = FakeBoard(selection=[kipy_via("v", "SIG", 0, 0)])

        selection = read_selection(board(fake))

        assert selection.segments == []
        assert [v.id for v in selection.vias] == ["v"]

    def test_empty_selection_is_an_error(self) -> None:
        with pytest.raises(SelectionError, match="no tracks or vias"):
            read_selection(board(FakeBoard()))

    def test_ignores_items_kipy_cannot_read(self) -> None:
        track = kipy_track("a", "SIG", (0, 0), (1, 0))
        fake = FakeBoard(selection=[track], unreadable=[TYPELESS, UNKNOWN_TYPE])

        assert [s.id for s in read_selection(board(fake)).segments] == ["a"]

    def test_ignores_a_footprint_holding_a_child_kipy_cannot_read(self) -> None:
        track = kipy_track("a", "SIG", (0, 0), (1, 0))
        footprint = packed_footprint(kipy_footprint("fp"), [UNKNOWN_TYPE])
        fake = FakeBoard(selection=[track], unreadable=[footprint])

        assert [s.id for s in read_selection(board(fake)).segments] == ["a"]

    def test_a_group_reads_its_members_kipy_can_read(self) -> None:
        track = kipy_track("a", "SIG", (0, 0), (1, 0))
        group = kipy_group("g", [track])
        group.proto.items.extend([KIID(value="table"), KIID(value="mark")])
        fake = FakeBoard(
            selection=[group],
            tracks=[track],
            unreadable_members={"table": UNKNOWN_TYPE, "mark": TYPELESS},
        )

        (segment,) = read_selection(board(fake)).segments

        assert (segment.id, segment.held) == ("a", True)

    def test_is_not_the_whole_board(self) -> None:
        fake = FakeBoard(selection=[kipy_track("a", "SIG", (0, 0), (1, 0))])

        assert not read_selection(board(fake)).whole_board


class TestSelectedFootprints:
    def test_a_selected_footprint_is_kept_as_its_message(self) -> None:
        track = kipy_track("a", "SIG", (0, 0), (1, 0))
        fp = kipy_footprint("fp", "R1")
        fake = FakeBoard(selection=[track, fp], tracks=[track], footprints=[fp])

        selection = read_selection(board(fake))

        assert [s.id for s in selection.segments] == ["a"]
        assert [f.id.value for f in selection.footprints] == ["fp"]
        assert selection.footprints[0].reference_field.text.text.text == "R1"

    def test_a_selection_without_footprints_holds_none(self) -> None:
        track = kipy_track("a", "SIG", (0, 0), (1, 0))
        fake = FakeBoard(selection=[track], footprints=[kipy_footprint("fp")])

        assert read_selection(board(fake)).footprints == ()

    def test_footprints_alone_are_refused_unless_asked_for(self) -> None:
        fp = kipy_footprint("fp")
        fake = FakeBoard(selection=[fp], footprints=[fp])

        with pytest.raises(SelectionError, match="no tracks or vias"):
            read_selection(board(fake))
        selection = read_selection(board(fake), with_footprints=True)

        assert (selection.segments, selection.vias) == ([], ())
        assert [f.id.value for f in selection.footprints] == ["fp"]

    def test_nothing_selected_is_refused_even_when_footprints_may_be_alone(
        self,
    ) -> None:
        with pytest.raises(SelectionError, match="no tracks, vias or footprints"):
            read_selection(board(FakeBoard()), with_footprints=True)

    def test_a_footprint_holding_a_point_is_kept_with_every_child(self) -> None:
        fp = kipy_footprint("fp", items=[kipy_pad("p", "A", 0, 0)])
        fake = FakeBoard(
            selection=[fp], footprints=[fp], unreadable_children={"fp": [UNKNOWN_TYPE]}
        )

        (read,) = read_selection(board(fake), with_footprints=True).footprints

        assert [c.type_url for c in read.definition.items] == [
            PAD_URL,
            UNKNOWN_TYPE.type_url,
        ]

    def test_a_selected_group_s_footprint_is_kept(self) -> None:
        track = kipy_track("a", "SIG", (0, 0), (1, 0))
        fp = kipy_footprint("fp")
        fake = FakeBoard(
            selection=[kipy_group("g", [fp, track])],
            tracks=[track],
            footprints=[fp],
            unreadable_children={"fp": [UNKNOWN_TYPE]},
        )

        selection = read_selection(board(fake))

        assert [(s.id, s.held) for s in selection.segments] == [("a", True)]
        assert [f.id.value for f in selection.footprints] == ["fp"]

    def test_a_footprint_selected_twice_is_kept_once(self) -> None:
        fp = kipy_footprint("fp")
        fake = FakeBoard(
            selection=[fp, kipy_group("g", [fp])], footprints=[fp], groups=[]
        )

        selection = read_selection(board(fake), with_footprints=True)

        assert [f.id.value for f in selection.footprints] == ["fp"]


def whole_board_fake(selection: Sequence[kbt.BoardItem] = ()) -> FakeBoard:
    """Two tracks and a via, none in a group, with `selection` selected."""
    a = kipy_track("a", "SIG", (0, 0), (1, 0))
    b = kipy_track("b", "SIG", (1, 0), (2, 0), locked=True)
    return FakeBoard(
        selection=list(selection),
        tracks=[a, b],
        vias=[kipy_via("v", "SIG", 2, 0)],
    )


class TestReadBoard:
    def test_reads_every_track_and_via_none_held(self) -> None:
        fake = whole_board_fake()

        selection = read_board(board(fake))

        assert [(s.id, s.held, s.locked) for s in selection.segments] == [
            ("a", False, False),
            ("b", False, True),
        ]
        assert [(v.id, v.locked) for v in selection.vias] == [("v", False)]
        assert selection.nets == {"SIG"}
        assert selection.whole_board

    def test_ignores_the_selection(self) -> None:
        fake = whole_board_fake([kipy_track("x", "SIG", (5, 5), (6, 5))])

        assert [s.id for s in read_board(board(fake)).segments] == ["a", "b"]

    def test_group_members_are_read_once_held_at_any_depth(self) -> None:
        straight = kipy_track("straight", "SIG", (1, 0), (2, 0))
        bump = kipy_arc("bump", "SIG", (2, 0), (2.5, 0.5), (3, 0))
        via = kipy_via("v", "SIG", 3, 0)
        loose = kipy_track("loose", "SIG", (0, 0), (1, 0))
        pattern = kipy_group("Tuning Pattern", [straight, bump])
        middle = kipy_group("middle", [pattern, via])
        outer = kipy_group("outer", [middle])
        fake = FakeBoard(
            tracks=[loose, straight, bump],
            vias=[via],
            groups=[outer, middle, pattern],
        )

        selection = read_board(board(fake))

        held = {s.id: s.held for s in selection.segments}
        assert held == {"loose": False, "straight": True, "bump": True}
        assert len(selection.segments) == 1 + 1 + len(arc_from_kipy(bump).segments())
        assert [(a.id, a.held) for a in selection.arcs] == [("bump", True)]
        assert [(v.id, v.locked) for v in selection.vias] == [("v", True)]

    def test_a_tuning_pattern_is_held_as_when_selected(self) -> None:
        meander = kipy_track("meander", "SIG", (1, 0), (2, 0))
        bump = kipy_arc("bump", "SIG", (2, 0), (2.5, 0.5), (3, 0))
        loose = kipy_track("loose", "SIG", (0, 0), (1, 0))
        fake = FakeBoard(
            tracks=[loose, meander, bump],
            patterns=[kipy_group("Tuning Pattern", [meander, bump])],
        )

        selection = read_board(board(fake))

        held = {s.id: s.held for s in selection.segments}
        assert held == {"loose": False, "meander": True, "bump": True}
        assert [(a.id, a.held) for a in selection.arcs] == [("bump", True)]

    def test_a_nested_group_found_only_through_its_parent_holds_its_members(
        self,
    ) -> None:
        inner_track = kipy_track("inner", "SIG", (0, 0), (1, 0))
        inner = kipy_group("inner", [inner_track])
        outer = kipy_group("outer", [inner])
        fake = FakeBoard(tracks=[inner_track], groups=[inner])
        # get_groups gives only the outer group; the inner one is found by id.
        fake.top_groups = [outer]

        (segment,) = read_board(board(fake)).segments

        assert segment.held

    def test_a_group_member_kipy_cannot_read_is_skipped(self) -> None:
        fake = whole_board_fake()
        group = kipy_group("g", [fake.tracks[0]])
        group.proto.items.append(KIID(value="table"))
        fake.groups = [group]
        fake.unreadable_members = {"table": TYPELESS}

        held = {s.id: s.held for s in read_board(board(fake)).segments}

        assert held == {"a": True, "b": False}

    def test_an_empty_board_is_an_error(self) -> None:
        fake = FakeBoard(
            selection=[kipy_track("x", "SIG", (0, 0), (1, 0))],
            pads=[kipy_pad("p", "SIG", 0, 0)],
        )

        with pytest.raises(SelectionError, match="board has no tracks or vias"):
            read_board(board(fake))

    def test_holds_no_footprint_and_reads_none_unless_asked_for(self) -> None:
        fake = whole_board_fake()
        fake.footprints = [kipy_footprint("fp")]

        selection = read_board(board(fake))

        assert selection.footprints == ()
        assert fake.reads["get_footprints"] == 0

    def test_with_footprints_holds_every_footprint_with_every_child(self) -> None:
        fake = whole_board_fake([kipy_footprint("selected")])
        fake.footprints = [
            kipy_footprint("fp", items=[kipy_pad("p", "A", 0, 0)]),
            kipy_footprint("locked", locked=True),
        ]
        fake.unreadable_children = {"fp": [UNKNOWN_TYPE]}

        selection = read_board(board(fake), with_footprints=True)

        assert [f.id.value for f in selection.footprints] == ["fp", "locked"]
        assert [c.type_url for c in selection.footprints[0].definition.items] == [
            PAD_URL,
            UNKNOWN_TYPE.type_url,
        ]
        assert [s.id for s in selection.segments] == ["a", "b"]
        assert selection.whole_board

    def test_a_board_of_footprints_alone_is_read_with_footprints(self) -> None:
        fake = FakeBoard(footprints=[kipy_footprint("fp")])

        with pytest.raises(SelectionError, match="board has no tracks or vias"):
            read_board(board(fake))
        selection = read_board(board(fake), with_footprints=True)

        assert (selection.segments, selection.vias) == ([], ())
        assert [f.id.value for f in selection.footprints] == ["fp"]

    def test_an_empty_board_with_footprints_is_an_error(self) -> None:
        with pytest.raises(
            SelectionError, match="board has no tracks, vias or footprints"
        ):
            read_board(board(FakeBoard()), with_footprints=True)


class TestReadSelectionElseBoard:
    def test_an_empty_selection_reads_the_whole_board(self) -> None:
        selection = read_selection(board(whole_board_fake()), else_board=True)

        assert [s.id for s in selection.segments] == ["a", "b"]
        assert selection.whole_board

    def test_an_empty_selection_with_footprints_reads_every_footprint(
        self,
    ) -> None:
        fake = whole_board_fake()
        fake.footprints = [kipy_footprint("fp"), kipy_footprint("other")]

        selection = read_selection(board(fake), else_board=True, with_footprints=True)

        assert [f.id.value for f in selection.footprints] == ["fp", "other"]
        assert [s.id for s in selection.segments] == ["a", "b"]
        assert selection.whole_board

    def test_an_empty_selection_without_footprints_reads_none(self) -> None:
        fake = whole_board_fake()
        fake.footprints = [kipy_footprint("fp")]

        selection = read_selection(board(fake), else_board=True)

        assert selection.footprints == ()
        assert fake.reads["get_footprints"] == 0

    def test_a_selection_reads_only_the_selection(self) -> None:
        fake = whole_board_fake([kipy_track("x", "SIG", (5, 5), (6, 5))])

        selection = read_selection(board(fake), else_board=True)

        assert [s.id for s in selection.segments] == ["x"]
        assert not selection.whole_board

    def test_a_selection_without_copper_is_an_error(self) -> None:
        fake = whole_board_fake([kipy_footprint("fp")])

        with pytest.raises(SelectionError, match="selection has no tracks or vias"):
            read_selection(board(fake), else_board=True)

    def test_a_selection_of_items_without_a_type_is_an_error(self) -> None:
        fake = whole_board_fake()
        fake.unreadable = [TYPELESS]

        with pytest.raises(SelectionError, match="selection has no tracks or vias"):
            read_selection(board(fake), else_board=True)


def test_user_frame_is_at_the_grid_origin() -> None:
    frame = read_user_frame(board(FakeBoard(grid_origin=(50.0, 40.25))))

    assert frame == UserFrame((50.0, 40.25))


class TestCopperOnLayer:
    def test_replaced_tracks_and_other_layers_are_left_out(self) -> None:
        fake = FakeBoard(
            tracks=[
                kipy_track("sel", "SIG", (0, 0), (1, 0)),
                kipy_track("other", "GND", (0, 1), (1, 1), width=0.4),
                kipy_track("back", "GND", (0, 2), (1, 2), layer=BL.BL_B_Cu),
            ]
        )

        snap = snapshot(fake, frozenset({"sel"}))

        assert [t.id for t in snap.tracks] == ["other"]
        assert snap.tracks[0].width == pytest.approx(0.4)
        assert snap.tracks[0].net == "GND"
        assert snap.tracks[0].centreline.equals(LineString([(0, 1), (1, 1)]))

    def test_arc_tracks_of_other_nets_are_read_as_polylines(self) -> None:
        snap = snapshot(FakeBoard(tracks=[kipy_arc("arc", net="GND")]))

        (track,) = snap.tracks
        assert track.centreline.coords[0] == pytest.approx((0, 0))
        assert track.centreline.coords[-1] == pytest.approx((2, 0))
        assert track.centreline.distance(Point(1, 1)) == pytest.approx(0, abs=1e-9)

    def test_pad_shape_on_the_layer_and_its_hole(self) -> None:
        pads = [
            kipy_pad(
                "tht",
                "GND",
                2,
                3,
                layers=(BL.BL_F_Cu, BL.BL_B_Cu),
                pad_type=PadType.PT_PTH,
                drill=0.8,
            ),
            kipy_pad("back", "GND", 5, 5, layers=(BL.BL_B_Cu,)),
        ]

        tht, back = snapshot(FakeBoard(pads=pads)).pads

        assert tht.kind is PadKind.PTH
        assert tht.drill == pytest.approx(0.8)
        assert tht.position == pytest.approx((2, 3))
        assert tht.shape is not None
        assert tht.shape.area == pytest.approx((2 * PAD_HALF_SIZE) ** 2)
        assert back.shape is None
        assert back.drill == 0

    def test_an_unselected_arc_reads_as_its_chords_about_its_centre(self) -> None:
        tracks = [
            kipy_arc("arc", "GND", (3, 0), (2, 1), (1, 0)),
            kipy_track("line", "GND", (0, 5), (4, 5)),
        ]

        arc, line = snapshot(FakeBoard(tracks=tracks)).tracks

        assert arc.arc_centre == pytest.approx((2.0, 0.0))
        assert len(arc.centreline.coords) > 2
        assert line.arc_centre is None

    @pytest.mark.parametrize(
        ("size", "degrees", "end"),
        [
            ((0.6, 1.7), 0.0, (2.0, 3.55)),
            # KiCad rotates a pad anticlockwise on screen, with y down.
            ((0.6, 1.7), 90.0, (2.55, 3.0)),
            ((0.6, 1.7), 45.0, (2.0 + 0.55 / math.sqrt(2), 3.0 + 0.55 / math.sqrt(2))),
            ((1.7, 0.6), 0.0, (2.55, 3.0)),
            ((1.7, 0.6), 90.0, (2.0, 3.55)),
        ],
    )
    def test_a_slot_reads_as_a_capsule_rotated_with_its_pad(
        self, size: tuple[float, float], degrees: float, end: Point2
    ) -> None:
        # A 0.6 mm wide slot 1.7 mm long: its round ends' centres are
        # (1.7 - 0.6) / 2 from its centre.
        slot = kipy_pad(
            "slot",
            "GND",
            2,
            3,
            layers=(BL.BL_F_Cu, BL.BL_B_Cu),
            pad_type=PadType.PT_PTH,
        )
        slot.padstack.drill.diameter = Vector2.from_xy(nm(size[0]), nm(size[1]))
        slot.padstack.drill.shape = DrillShape.DS_OBLONG
        slot.padstack.angle = Angle.from_degrees(degrees)

        (read,) = snapshot(FakeBoard(pads=[slot])).pads

        assert read.drill == pytest.approx(0.6)
        ends = sorted(read.hole_ends)
        mirrored = (2 * 2.0 - end[0], 2 * 3.0 - end[1])
        assert ends[0] == pytest.approx(min(end, mirrored))
        assert ends[1] == pytest.approx(max(end, mirrored))

    def test_a_round_drill_reads_as_a_capsule_of_no_length(self) -> None:
        round_hole = kipy_pad(
            "round",
            "GND",
            5,
            5,
            layers=(BL.BL_F_Cu, BL.BL_B_Cu),
            pad_type=PadType.PT_PTH,
            drill=0.8,
        )
        round_hole.padstack.drill.shape = DrillShape.DS_CIRCLE
        round_hole.padstack.angle = Angle.from_degrees(30.0)

        (read,) = snapshot(FakeBoard(pads=[round_hole])).pads

        assert read.drill == pytest.approx(0.8)
        assert read.hole_ends == (read.position, read.position)

    def test_pad_shapes_are_read_for_the_snapshot_layer(self) -> None:
        pads = [
            kipy_pad("front", "GND", 2, 3),
            kipy_pad("back", "GND", 5, 5, layers=(BL.BL_B_Cu,)),
        ]

        front, back = layer_snapshot(FakeBoard(pads=pads), "B.Cu").pads

        assert front.shape is None
        assert back.shape is not None
        assert back.shape.centroid.coords[0] == pytest.approx((5, 5))

    def test_pad_shape_fallback_fills_every_pad_when_the_batch_drops_one(
        self,
    ) -> None:
        pads = [kipy_pad(f"p{i}", "GND", i, 0) for i in range(3)]

        snap = snapshot(FakeBoard(pads=pads, drops_pads=True))

        assert all(p.shape is not None for p in snap.pads)
        assert snap.pads[2].shape is not None
        assert snap.pads[2].shape.centroid.x == pytest.approx(2)

    def test_pad_names_its_footprint_and_number(self) -> None:
        pads = [kipy_pad("p", "GND", 0, 0, parent="fp", number="3")]
        fake = FakeBoard(pads=pads, footprints=[kipy_footprint("fp", "J7")])

        assert snapshot(fake).pads[0].name == "J7:3"

    def test_pad_inherits_footprint_clearance_override_unless_it_has_its_own(
        self,
    ) -> None:
        pads = [
            kipy_pad("own", "GND", 0, 0, override=0.2, parent="fp"),
            kipy_pad("inherits", "GND", 1, 0, parent="fp"),
            kipy_pad("free", "GND", 2, 0),
        ]
        fake = FakeBoard(pads=pads, footprints=[kipy_footprint("fp", override=1.6)])

        snap = snapshot(fake)

        assert [p.clearance_override for p in snap.pads] == [0.2, 1.6, None]

    def test_vias_are_read_with_their_sizes(self) -> None:
        (via,) = snapshot(FakeBoard(vias=[kipy_via("v", "GND", 1, 2, 0.8, 0.4)])).vias

        assert via.position == pytest.approx((1, 2))
        assert via.diameter == pytest.approx(0.8)
        assert via.drill == pytest.approx(0.4)


class TestClearances:
    def test_netclass_clearance_is_used_when_set(self) -> None:
        fake = FakeBoard(
            tracks=[kipy_track("t", "HV", (0, 0), (1, 0))],
            netclasses={"HV": netclass("HighVoltage", 0.5)},
        )

        assert snapshot(fake).clearance("HV") == pytest.approx(0.5)

    def test_unset_netclass_clearance_falls_back_to_default(self) -> None:
        fake = FakeBoard(
            tracks=[kipy_track("t", "SIG", (0, 0), (1, 0))],
            netclasses={"SIG": netclass("Bare")},
            default_clearance=0.15,
        )

        assert snapshot(fake).clearance("SIG") == pytest.approx(0.15)

    def test_no_net_and_unknown_nets_get_the_default(self) -> None:
        snap = snapshot(FakeBoard(default_clearance=0.15))

        assert snap.clearance("") == pytest.approx(0.15)
        assert snap.clearance("NOT_ON_LAYER") == pytest.approx(0.15)

    def test_replaced_net_is_looked_up_even_without_other_copper(self) -> None:
        fake = FakeBoard(
            tracks=[kipy_track("sel", "HV", (0, 0), (1, 0))],
            netclasses={"HV": netclass("HighVoltage", 0.5)},
        )

        assert snapshot(fake, frozenset({"sel"})).clearance("HV") == pytest.approx(0.5)


PAIR_NETS = ("/USB/D+", "/USB/D-")
DIFF_CLEARANCE = 0.2
DIFF_GAP = 0.15


def pair_board(
    plus: NetClass, minus: NetClass | None = None, *, nets: tuple[str, str] = PAIR_NETS
) -> FakeBoard:
    """A track of each of `nets`, `plus` the netclass of the first and
    `minus`, or `plus`, of the second."""
    a, b = nets
    return FakeBoard(
        tracks=[
            kipy_track("a", a, (0, 0), (1, 0)),
            kipy_track("b", b, (0, 1), (1, 1)),
        ],
        netclasses={a: plus, b: plus if minus is None else minus},
    )


class TestPairGaps:
    def test_a_gap_narrower_than_the_clearance_is_kept_between_the_pair(self) -> None:
        nc = netclass("Diff", DIFF_CLEARANCE, DIFF_GAP)

        snap = snapshot(pair_board(nc))

        assert snap.pair_gaps == pytest.approx(dict.fromkeys(PAIR_NETS, DIFF_GAP))

    def test_no_gap_or_one_no_narrower_keeps_the_clearance(self) -> None:
        bare = snapshot(pair_board(netclass("Diff", DIFF_CLEARANCE)))
        wide = snapshot(pair_board(netclass("Diff", DIFF_CLEARANCE, 0.3)))

        assert bare.pair_gaps == {}
        assert wide.pair_gaps == {}

    def test_nets_that_are_no_pair_keep_the_clearance(self) -> None:
        nc = netclass("Diff", DIFF_CLEARANCE, DIFF_GAP)

        snap = snapshot(pair_board(nc, nets=("/USB/D+", "/USB/DX")))

        assert snap.pair_gaps == {}

    def test_one_net_s_narrower_gap_holds_for_both(self) -> None:
        # KiCad's rule fires for either net of the pair; with two gaps the
        # wider one is kept, since KiCad's choice depends on rule order.
        diff = netclass("Diff", DIFF_CLEARANCE, DIFF_GAP)
        other = netclass("Other", 0.3)
        wider = netclass("Wider", DIFF_CLEARANCE, 0.18)

        one = snapshot(pair_board(diff, other))
        both = snapshot(pair_board(diff, wider))

        assert one.pair_gaps == pytest.approx(dict.fromkeys(PAIR_NETS, DIFF_GAP))
        assert both.pair_gaps == pytest.approx(dict.fromkeys(PAIR_NETS, 0.18))

    def test_a_slice_keeps_the_pair_gaps(self) -> None:
        nc = netclass("Diff", DIFF_CLEARANCE, DIFF_GAP)

        snap = layer_snapshot(pair_board(nc), "F.Cu")

        assert snap.pair_gaps == pytest.approx(dict.fromkeys(PAIR_NETS, DIFF_GAP))


class TestSameNetCopper:
    def test_same_net_pads_vias_tracks_and_copper_shapes(self) -> None:
        fake = FakeBoard(
            pads=[kipy_pad("p", "SIG", 0, 0), kipy_pad("q", "GND", 5, 0)],
            vias=[kipy_via("v", "SIG", 2, 0, 0.6), kipy_via("w", "GND", 3, 0)],
            tracks=[
                kipy_track("sel", "SIG", (0, 0), (2, 0)),
                kipy_track("stub", "SIG", (2, 0), (2, 3), width=0.3),
                kipy_track("gnd", "GND", (0, 5), (5, 5)),
            ],
            shapes=[
                kipy_segment((0, 7), (4, 7), width=0.2, net="SIG", shape_id="s"),
                kipy_segment((0, 8), (4, 8), width=0.2, net="GND", shape_id="g"),
            ],
        )

        copper = snapshot(fake, frozenset({"sel"})).same_net_copper("SIG")

        pad, via, stub, shape = copper
        assert isinstance(pad, AnchoredCopper) and pad.shape.contains(Point(0, 0))
        assert isinstance(via, AnchoredCopper)
        assert via.shape.area == pytest.approx(math.pi * 0.3**2, rel=1e-2)
        assert (pad.anchor, via.anchor) == ((0, 0), (2, 0))
        assert (pad.pad, via.pad) == (True, False)
        assert isinstance(stub, SameNetTrack)
        assert stub.centreline.equals(LineString([(2, 0), (2, 3)]))
        assert stub.width == pytest.approx(0.3)
        assert isinstance(shape, Polygon) and shape.contains(Point(2, 7))

    def test_same_net_copper_shape_over_the_route_pins_the_chain(self) -> None:
        fake = FakeBoard(
            shapes=[kipy_segment((5, -1), (5, 1), width=1, net="SIG")],
        )
        chain_segment = Segment("a", (0, 0), (10 * NM_PER_MM, 0), 250_000, LAYER, "SIG")

        chain = one_chain(
            [chain_segment], snapshot(fake).same_net_copper("SIG"), frame=BOARD_FRAME
        )

        assert chain.points == ((0, 0), (4.5, 0), (5.5, 0), (10, 0))
        assert chain.pinned == (True, True, True, True)

    def test_same_net_copper_zone_is_never_included(self) -> None:
        zone = kipy_zone(kipy_rect(-5, -5, 5, 5), [BL.BL_F_Cu], rule_area=False)

        assert snapshot(FakeBoard(zones=[zone])).same_net_copper("GND") == []


class TestGraphicsAndText:
    def test_copper_shapes_on_the_layer_including_footprint_ones(self) -> None:
        fake = FakeBoard(
            shapes=[
                kipy_segment((0, 0), (4, 0), width=0.2, net="GND", shape_id="g"),
                kipy_segment((0, 1), (4, 1), layer=BL.BL_B_Cu, shape_id="back"),
                kipy_segment((0, 2), (4, 2), layer=BL.BL_F_SilkS, shape_id="silk"),
            ],
            footprints=[
                kipy_footprint(
                    "fp", items=[kipy_segment((0, 3), (4, 3), shape_id="fpcu")]
                )
            ],
        )

        graphics = snapshot(fake).graphics

        assert [(g.description, g.net) for g in graphics] == [
            ("copper shape g", "GND"),
            ("copper shape fpcu", ""),
        ]
        assert graphics[0].geometry.area == pytest.approx(
            4 * 0.2 + math.pi * 0.01, rel=1e-2
        )

    @pytest.mark.parametrize(
        ("shape", "centre", "on_outline"),
        [
            (partial(kipy_circle, (5, 5), 1), (5, 5), (6, 5)),
            (partial(kipy_rectangle, (2, 2), (6, 4)), (4, 3), (6, 3)),
        ],
        ids=["circle", "rectangle"],
    )
    @pytest.mark.parametrize("filled", [True, False], ids=["filled", "unfilled"])
    def test_closed_copper_shape_covers_its_inside_only_when_filled(
        self,
        shape: Callable[[bool], kbt.BoardShape],
        centre: tuple[float, float],
        on_outline: tuple[float, float],
        filled: bool,
    ) -> None:
        (graphic,) = snapshot(FakeBoard(shapes=[shape(filled)])).graphics

        assert graphic.geometry.contains(Point(on_outline))
        assert graphic.geometry.contains(Point(centre)) == filled

    @pytest.mark.parametrize("filled", [True, False], ids=["filled", "unfilled"])
    def test_copper_rounded_rectangle_follows_its_rounded_corners(
        self, filled: bool
    ) -> None:
        d = 1 - math.sqrt(0.5)
        rect = kipy_rectangle((2, 2), (6, 4), filled, corner_radius=1)

        (graphic,) = snapshot(FakeBoard(shapes=[rect])).graphics

        assert graphic.geometry.contains(Point(2 + d, 2 + d))
        assert not graphic.geometry.contains(Point(2.1, 2.1))

    def test_unconvertible_copper_shape_is_skipped_with_a_warning(
        self, log: list[str]
    ) -> None:
        fake = FakeBoard(shapes=[kipy_bezier("bz")])

        assert snapshot(fake).graphics == ()
        assert any(
            line.startswith("WARNING") and "Ignoring copper BoardBezier bz" in line
            for line in log
        )

    def test_board_text_and_visible_footprint_fields_become_polygons(self) -> None:
        fake = FakeBoard(
            texts=[
                kipy_text("TOP", 10, 10),
                kipy_text("SILK", 20, 20, layer=BL.BL_F_SilkS),
            ],
            footprints=[
                kipy_footprint(
                    "fp",
                    items=[
                        kipy_field("R1", 5, 5),
                        kipy_field("hidden", 6, 6, visible=False),
                    ],
                )
            ],
        )

        graphics = snapshot(fake).graphics

        assert [g.description for g in graphics] == [
            "copper text 'TOP'",
            "copper text 'R1'",
        ]
        assert graphics[0].geometry.area == pytest.approx(
            4 * TEXT_HALF_WIDTH * TEXT_HALF_HEIGHT
        )
        assert graphics[1].geometry.contains(Point(5, 5))

    def test_text_matches_no_net_and_keeps_the_default_clearance(self) -> None:
        fake = FakeBoard(
            texts=[kipy_text("TOP", 10, 10)],
            netclasses={"SIG": netclass("Wide", 0.5)},
        )

        snap = snapshot(fake)

        (text,) = snap.graphics
        assert text.net not in {"", "SIG"}
        assert snap.clearance(text.net) == snap.default_clearance
        assert complementary_net(text.net) is None

    def test_each_text_item_has_a_net_and_id_of_its_own(self) -> None:
        # KiCad's DRC counts copper text as sharing no net with any copper,
        # other text included: two texts keep their clearance from each other.
        fake = FakeBoard(
            texts=[kipy_text("TOP", 10, 10), kipy_text("TOP", 20, 10)],
            footprints=[kipy_footprint("fp", items=[kipy_field("R1", 5, 5)])],
            shapes=[kipy_rectangle((0, 0), (1, 1), True, shape_id="logo")],
        )

        graphics = snapshot(fake).graphics

        shape, *texts = graphics
        assert shape.id == "logo"
        assert len(texts) == 3
        assert len({t.net for t in texts}) == 3
        assert all(t.id == t.net for t in texts)
        assert all(t.net not in {"", shape.net} for t in texts)

    def test_netclass_request_asks_for_neither_text_nor_no_net(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeBoard(
            texts=[kipy_text("TOP", 10, 10)],
            tracks=[
                kipy_track("loose", "", (0, 0), (1, 0)),
                kipy_track("sig", "SIG", (0, 1), (1, 1)),
            ],
        )
        asked: list[str] = []
        answer = fake.get_netclass_for_nets

        def recording(nets: Sequence[kbt.Net]) -> dict[str, NetClass]:
            asked.extend(n.name for n in nets)
            return answer(nets)

        monkeypatch.setattr(fake, "get_netclass_for_nets", recording)

        snapshot(fake)

        assert asked == ["SIG"]

    def test_text_the_api_cannot_render_is_skipped_with_a_warning(
        self, log: list[str]
    ) -> None:
        fake = FakeBoard(
            texts=[kipy_text("TOP", 10, 10)],
            client=FakeClient(error=ApiError("unsupported")),
        )

        assert snapshot(fake).graphics == ()
        assert any(line.startswith("WARNING") and "text" in line for line in log)

    @pytest.mark.parametrize(
        "error",
        [
            ApiError("busy", code=ApiStatusCode.AS_BUSY),
            KiCadConnectionError("timed out"),
        ],
        ids=["busy", "unreachable"],
    )
    def test_busy_or_unreachable_kicad_ends_the_read(self, error: Exception) -> None:
        fake = FakeBoard(texts=[kipy_text("TOP", 10, 10)], client=FakeClient(error))

        with pytest.raises(type(error)) as raised:
            snapshot(fake)

        assert raised.value is error


class TestFootprintChildrenKipyCannotRead:
    @pytest.mark.parametrize(
        "child", [UNKNOWN_TYPE, TYPELESS], ids=["unknown type", "typeless"]
    )
    def test_board_reads_as_it_would_without_them(self, child: any_pb2.Any) -> None:
        def fake() -> FakeBoard:
            return FakeBoard(
                pads=[kipy_pad("p", "GND", 0, 0, parent="fp", number="3")],
                footprints=[
                    kipy_footprint(
                        "fp",
                        "J7",
                        override=1.6,
                        items=[
                            kipy_segment((0, 3), (4, 3), shape_id="fpcu"),
                            kipy_field("R1", 5, 5),
                        ],
                    )
                ],
            )

        without = snapshot(fake())
        holding = fake()
        holding.unreadable_children = {"fp": [child]}

        snap = snapshot(holding)

        assert [g.description for g in without.graphics] == [
            "copper shape fpcu",
            "copper text 'R1'",
        ]
        assert plain((snap.pads, snap.graphics)) == plain(
            (without.pads, without.graphics)
        )


class TestKeepoutsAndEdge:
    def test_track_keepouts_on_the_layer(self) -> None:
        zones = [
            kipy_zone(kipy_rect(0, 0, 2, 2), [BL.BL_F_Cu, BL.BL_B_Cu], zone_id="k"),
            kipy_zone(kipy_rect(0, 0, 3, 3), [BL.BL_F_Cu], keepout_tracks=False),
            kipy_zone(
                kipy_rect(0, 0, 6, 6),
                [BL.BL_F_Cu],
                keepout_tracks=False,
                keepout_vias=True,
            ),
            kipy_zone(kipy_rect(0, 0, 4, 4), [BL.BL_B_Cu]),
            kipy_zone(kipy_rect(0, 0, 5, 5), [BL.BL_F_Cu], rule_area=False),
        ]

        (keepout,) = snapshot(FakeBoard(zones=zones)).track_keepouts

        assert keepout.id == "k"
        assert keepout.outline.area == pytest.approx(4)

    def test_via_keepouts_on_the_layer(self) -> None:
        zones = [
            kipy_zone(
                kipy_rect(0, 0, 2, 2),
                [BL.BL_F_Cu, BL.BL_B_Cu],
                keepout_tracks=False,
                keepout_vias=True,
            ),
            kipy_zone(kipy_rect(0, 0, 3, 3), [BL.BL_F_Cu]),
            kipy_zone(kipy_rect(0, 0, 4, 4), [BL.BL_B_Cu], keepout_vias=True),
            kipy_zone(kipy_rect(0, 0, 5, 5), [BL.BL_F_Cu], rule_area=False),
        ]

        (keepout,) = snapshot(FakeBoard(zones=zones)).via_keepouts

        assert keepout.outline.area == pytest.approx(4)

    def test_a_circular_keepout_keeps_out_its_disc(self) -> None:
        zone = kipy_zone(kipy_circular_outline((5.0, 5.0), 2.0), [BL.BL_F_Cu])

        (keepout,) = snapshot(FakeBoard(zones=[zone])).track_keepouts

        assert keepout.outline.is_valid
        assert keepout.outline.area == pytest.approx(math.pi * 2.0**2, rel=0.01)
        assert keepout.outline.contains(Point(5, 5))

    def test_edge_paths_from_board_and_footprint_edge_cuts(self) -> None:
        def edge(a: tuple[float, float], b: tuple[float, float]) -> kbt.BoardSegment:
            return kipy_segment(a, b, layer=BL.BL_Edge_Cuts)

        fake = FakeBoard(
            shapes=[
                edge((0, 0), (10, 0)),
                edge((10, 0), (10, 10)),
                edge((10, 10), (0, 10)),
            ],
            footprints=[kipy_footprint("fp", items=[edge((0, 10), (0, 0))])],
        )

        snap = snapshot(fake)

        assert edge_paths_closed(snap.edge_paths)
        assert outline_from_edge_paths(snap.edge_paths).area == pytest.approx(100)

    def test_edge_arcs_give_each_outline_chord_its_arc(self) -> None:
        arc = kipy_board_arc((10, 0), (0, 10), (-10, 0), layer=BL.BL_Edge_Cuts)
        fake = FakeBoard(
            shapes=[arc, kipy_segment((-10, 0), (10, 0), layer=BL.BL_Edge_Cuts)]
        )

        snap = snapshot(fake)

        outline = outline_from_edge_paths(snap.edge_paths)
        assert isinstance(outline, Polygon)
        ring = [(float(x), float(y)) for x, y in outline.exterior.coords]
        arcs = [snap.edge_arcs.get(edge) for edge in pairwise(ring)]
        assert sum(a is None for a in arcs) == 1
        assert {a for a in arcs if a is not None} == {((0.0, 0.0), 10.0)}

    def test_edge_rectangle_is_a_closed_outline(self) -> None:
        fake = FakeBoard(
            shapes=[kipy_rectangle((0, 0), (10, 6), layer=BL.BL_Edge_Cuts)]
        )

        snap = snapshot(fake)

        assert edge_paths_closed(snap.edge_paths)
        assert outline_from_edge_paths(snap.edge_paths).area == pytest.approx(60)

    def test_edge_rectangle_with_corner_radius_has_arc_corners(self) -> None:
        rect = kipy_rectangle((0, 0), (10, 6), layer=BL.BL_Edge_Cuts, corner_radius=1)

        snap = snapshot(FakeBoard(shapes=[rect]))

        assert edge_paths_closed(snap.edge_paths)
        # Chords of 5° arcs lose about 1e-3 mm² per corner.
        assert outline_from_edge_paths(snap.edge_paths).area == pytest.approx(
            60 - (4 - math.pi), abs=1e-2
        )

    def test_edge_corner_radius_over_half_the_short_side_gives_a_stadium(
        self,
    ) -> None:
        rect = kipy_rectangle((0, 0), (4, 2), layer=BL.BL_Edge_Cuts, corner_radius=1.5)

        (path,) = snapshot(FakeBoard(shapes=[rect])).edge_paths

        # The radius clamps to 1 mm, half the 2 mm side.
        assert Polygon(path).is_valid
        assert Polygon(path).area == pytest.approx(8 - (4 - math.pi), abs=1e-2)

    def test_edge_rounded_rectangle_of_segments_and_arcs_closes(self) -> None:
        # A 10 x 6 mm board with 1 mm corner radii.
        d = 1 - math.sqrt(0.5)

        def edge(a: tuple[float, float], b: tuple[float, float]) -> kbt.BoardSegment:
            return kipy_segment(a, b, layer=BL.BL_Edge_Cuts)

        def corner(
            a: tuple[float, float], mid: tuple[float, float], b: tuple[float, float]
        ) -> kbt.BoardArc:
            return kipy_board_arc(a, mid, b, layer=BL.BL_Edge_Cuts)

        fake = FakeBoard(
            shapes=[
                edge((1, 0), (9, 0)),
                corner((9, 0), (10 - d, d), (10, 1)),
                edge((10, 1), (10, 5)),
                corner((10, 5), (10 - d, 6 - d), (9, 6)),
                edge((9, 6), (1, 6)),
                corner((1, 6), (d, 6 - d), (0, 5)),
                edge((0, 5), (0, 1)),
                corner((0, 1), (d, d), (1, 0)),
            ]
        )

        snap = snapshot(fake)

        assert edge_paths_closed(snap.edge_paths)
        # Chords of 5° arcs lose about 1e-3 mm² per corner.
        assert outline_from_edge_paths(snap.edge_paths).area == pytest.approx(
            60 - (4 - math.pi), abs=1e-2
        )


def plain(value: object) -> object:
    """`value` with snapshot dataclasses and geometry made comparable with ==."""
    if isinstance(value, BaseGeometry):
        return value.wkb
    if is_dataclass(value) and not isinstance(value, type):
        return tuple(plain(getattr(value, f.name)) for f in fields(value))
    if isinstance(value, Mapping):
        items = cast(Mapping[object, object], value).items()
        return {k: plain(v) for k, v in items}
    if isinstance(value, tuple | list):
        return tuple(plain(v) for v in cast(Sequence[object], value))
    return value


def two_layer_board() -> FakeBoard:
    """Copper of every kind on F.Cu and B.Cu, with a replaced track on each."""
    return FakeBoard(
        tracks=[
            kipy_track("f-sel", "SIG", (0, 0), (1, 0)),
            kipy_track("f-gnd", "GND", (0, 1), (1, 1), width=0.4),
            kipy_track("b-sel", "B_ONLY", (0, 2), (1, 2), layer=BL.BL_B_Cu),
            kipy_track("b-gnd", "GND", (0, 3), (1, 3), layer=BL.BL_B_Cu),
        ],
        pads=[
            kipy_pad("top", "SIG", 2, 0),
            kipy_pad("bottom", "GND", 2, 3, layers=[BL.BL_B_Cu]),
            kipy_pad(
                "thru",
                "PWR",
                4,
                4,
                layers=[BL.BL_F_Cu, BL.BL_B_Cu],
                pad_type=PadType.PT_PTH,
                drill=0.8,
            ),
        ],
        vias=[kipy_via("v", "GND", 5, 5)],
        shapes=[
            kipy_segment((0, 6), (2, 6), net="PWR", shape_id="f-shape"),
            kipy_segment((0, 7), (2, 7), layer=BL.BL_B_Cu, shape_id="b-shape"),
            kipy_segment((0, 0), (9, 0), layer=BL.BL_Edge_Cuts, shape_id="edge"),
        ],
        texts=[
            kipy_text("TOP", 10, 10),
            kipy_text("BOTTOM", 10, 12, layer=BL.BL_B_Cu),
        ],
        zones=[
            kipy_zone(kipy_rect(0, 0, 2, 2), [BL.BL_F_Cu], zone_id="f-k"),
            kipy_zone(kipy_rect(0, 0, 3, 3), [BL.BL_B_Cu], zone_id="b-k"),
        ],
        netclasses={"PWR": netclass("Power", 0.3), "B_ONLY": netclass("B", 0.25)},
    )


class TestBoardSnapshot:
    LAYERS = ("F.Cu", "B.Cu")
    REPLACED = frozenset({"f-sel", "b-sel"})

    def test_slices_equal_single_layer_reads(self) -> None:
        fake = two_layer_board()

        snap = BoardSnapshot.read(board(fake), self.LAYERS)

        for layer in self.LAYERS:
            alone = layer_snapshot(fake, layer, self.REPLACED)
            assert plain(snap.slice(layer, self.REPLACED)) == plain(alone)

    def test_a_run_on_two_layers_reads_the_board_once(self) -> None:
        """A run reads the board once however many layers it touches, but
        for pad shapes, which KiCad gives one layer at a time."""
        fake = two_layer_board()

        snap = BoardSnapshot.read(board(fake), self.LAYERS)
        for layer in self.LAYERS:
            snap.slice(layer, self.REPLACED)

        by_layer = "get_pad_shapes_as_polygons"
        assert fake.reads[by_layer] == len(self.LAYERS)
        assert {n for kind, n in fake.reads.items() if kind != by_layer} == {1}
        assert fake.client.renders == len(fake.texts)

    def test_tracks_given_are_not_fetched_again(self) -> None:
        fake = two_layer_board()
        given = fake.get_tracks()

        snap = BoardSnapshot.read(board(fake), self.LAYERS, board_tracks=given)

        assert fake.reads["get_tracks"] == 1
        assert plain(snap.slice("F.Cu", self.REPLACED)) == plain(
            layer_snapshot(fake, "F.Cu", self.REPLACED)
        )

    def test_layer_without_copper_gives_an_empty_slice(self) -> None:
        fake = FakeBoard(
            tracks=[kipy_track("t", "SIG", (0, 0), (1, 0))],
            pads=[kipy_pad("p", "SIG", 2, 0)],
            texts=[kipy_text("TOP", 10, 10)],
        )

        inner = BoardSnapshot.read(board(fake), ["F.Cu", "In1.Cu"]).slice(
            "In1.Cu", frozenset()
        )

        assert (inner.tracks, inner.graphics, inner.track_keepouts) == ((), (), ())
        assert [(p.id, p.shape) for p in inner.pads] == [("p", None)]
        assert inner.clearance("SIG") == pytest.approx(0.2)

    def test_a_via_is_on_the_layers_its_drill_spans(self) -> None:
        fake = FakeBoard(
            vias=[
                kipy_via("through", "SIG", 0, 0),
                kipy_via(
                    "blind",
                    "SIG",
                    1,
                    0,
                    via_type=ViaType.VT_BLIND,
                    span=(BL.BL_F_Cu, BL.BL_In1_Cu),
                ),
                kipy_via(
                    "buried",
                    "SIG",
                    2,
                    0,
                    via_type=ViaType.VT_BURIED,
                    span=(BL.BL_In2_Cu, BL.BL_In1_Cu),
                ),
            ]
        )
        layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]

        snap = BoardSnapshot.read(board(fake), layers)

        assert {
            layer: [v.id for v in snap.slice(layer, ()).vias] for layer in layers
        } == {
            "F.Cu": ["through", "blind"],
            "In1.Cu": ["through", "blind", "buried"],
            "In2.Cu": ["through", "buried"],
            "B.Cu": ["through"],
        }

    @pytest.mark.parametrize(
        "span",
        [
            (BL.BL_UNKNOWN, BL.BL_UNKNOWN),
            (BL.BL_F_Cu, BL.BL_UNKNOWN),
            (BL.BL_UNKNOWN, BL.BL_In1_Cu),
        ],
    )
    def test_a_via_with_an_unknown_drill_layer_spans_the_board(
        self, span: tuple[BL.ValueType, BL.ValueType]
    ) -> None:
        fake = FakeBoard(vias=[kipy_via("v", "SIG", 0, 0, span=span)])
        layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]

        snap = BoardSnapshot.read(board(fake), layers)

        assert snap.vias[0].span == ("F.Cu", "B.Cu")
        assert all(snap.slice(layer, ()).vias for layer in layers)

    @pytest.mark.parametrize(
        ("span", "expected"),
        [
            (("F.Cu", "B.Cu"), True),
            (("In1.Cu", "In2.Cu"), True),
            (("In2.Cu", "In1.Cu"), True),
            (("F.Cu", "In1.Cu"), True),
            (("F.Cu", "F.Cu"), False),
            (("In3.Cu", "B.Cu"), False),
        ],
    )
    def test_vias_share_a_layer_where_their_spans_overlap(
        self, span: tuple[str, str], expected: bool
    ) -> None:
        buried = Via("b", "N", (0, 0), 0.6, 0.3, ("In2.Cu", "In1.Cu"))
        other = Via("o", "N", (1, 0), 0.6, 0.3, span)

        assert buried.shares_layer(other) is expected
        assert other.shares_layer(buried) is expected

    def test_slicing_a_layer_not_read_is_an_error(self) -> None:
        snap = BoardSnapshot.read(board(FakeBoard()), ["F.Cu"])

        with pytest.raises(ValueError, match=r"B\.Cu"):
            snap.slice("B.Cu", frozenset())


class TestViaContacts:
    VIA = (5.0, 5.0)

    def contact_board(self) -> FakeBoard:
        x, y = self.VIA
        return FakeBoard(
            selection=[
                kipy_via("v", "SIG", x, y),
                kipy_track("front", "SIG", (0, y), self.VIA),
            ],
            vias=[
                kipy_via("v", "SIG", x, y),
                kipy_via("w", "SIG", x + 0.5, y),
                kipy_via("far", "SIG", x + 2, y),
                kipy_via("other", "GND", x, y + 0.5),
            ],
            tracks=[
                kipy_track("front", "SIG", (0, y), self.VIA),
                kipy_track("inner", "SIG", self.VIA, (x, 9), layer=BL.BL_In1_Cu),
                kipy_track("far", "SIG", (0, 0), (1, 0)),
                kipy_track("gnd", "GND", (x, 0), (x, 10)),
            ],
            pads=[
                kipy_pad("back", "SIG", x, y + 0.4, layers=(BL.BL_B_Cu,)),
                kipy_pad("gnd", "GND", x, y),
            ],
            shapes=[kipy_segment(self.VIA, (7, y), BL.BL_B_Cu, net="SIG")],
            zones=[
                kipy_copper_zone("near", "SIG", kipy_rect(4, 4, 6, 6), [BL.BL_In2_Cu]),
                kipy_copper_zone("away", "SIG", kipy_rect(0, 0, 1, 1), [BL.BL_In3_Cu]),
                kipy_copper_zone("gnd", "GND", kipy_rect(4, 4, 6, 6), [BL.BL_F_Cu]),
                kipy_copper_zone(
                    "drop",
                    "SIG",
                    kipy_rect(4, 4, 6, 6),
                    [BL.BL_F_Cu],
                    ZoneType.ZT_TEARDROP,
                ),
            ],
        )

    def test_same_net_copper_touching_on_any_layer(self) -> None:
        fake = self.contact_board()
        (via,) = read_selection(board(fake)).vias

        snap = BoardSnapshot.read(board(fake), ["F.Cu"], [via])

        assert snap.via_contacts == {
            "v": (
                ViaContact("copper shape shape on B.Cu", "B.Cu"),
                ViaContact("pad back", "B.Cu", pad_id="back"),
                ViaContact("track front on F.Cu", "F.Cu", "front"),
                ViaContact("track inner on In1.Cu", "In1.Cu", "inner"),
                ViaContact("via w", "B.Cu", via_id="w"),
                ViaContact("via w", "F.Cu", via_id="w"),
            )
        }

    def test_copper_on_layers_a_blind_via_misses_does_not_touch_it(self) -> None:
        x, y = self.VIA
        fake = self.contact_board()
        span = (BL.BL_F_Cu, BL.BL_In1_Cu)
        fake.selection[0] = kipy_via("v", "SIG", x, y, span=span)
        fake.vias[0] = kipy_via("v", "SIG", x, y, span=span)
        fake.vias[1] = kipy_via("w", "SIG", x + 0.5, y, span=(BL.BL_In2_Cu, BL.BL_B_Cu))
        (via,) = read_selection(board(fake)).vias

        snap = BoardSnapshot.read(board(fake), ["F.Cu"], [via])

        assert snap.via_contacts == {
            "v": (
                ViaContact("track front on F.Cu", "F.Cu", "front"),
                ViaContact("track inner on In1.Cu", "In1.Cu", "inner"),
            )
        }

    def test_copper_touching_what_a_via_carries_counts(self) -> None:
        fake = self.contact_board()
        (via,) = read_selection(board(fake)).vias
        # Clear of the via, 0.1 mm from the far track and the far zone.
        end = CarriedDisc((1.1, 0.0), 0.2, "F.Cu")

        snap = BoardSnapshot.read(board(fake), ["F.Cu"], [via])

        contacts = snap.via_copper.contacts({"v": [end]})["v"]
        assert ViaContact("track far on F.Cu", "F.Cu", "far") in contacts
        # A zone touching only a carried end is no zone the via connects to.
        assert [z.name for z in snap.via_zones["v"]] == ["near"]

    @pytest.mark.parametrize("own", [False, True], ids=["other-layer", "own-layer"])
    def test_copper_touches_what_a_via_carries_on_its_own_layer_only(
        self, own: bool
    ) -> None:
        # Each carried disc lies 0.1 mm from the copper of a track or of the
        # blind via u, clear of v's ring: on that copper's layer, or on
        # another layer v spans.
        f = kipy_track("f", "SIG", (0, 0), (1, 0))
        b = kipy_track("b", "SIG", (0, 2), (1, 2), layer=BL.BL_B_Cu)
        u = kipy_via("u", "SIG", 1.55, 4.0, span=(BL.BL_F_Cu, BL.BL_In1_Cu))
        v = kipy_via("v", "SIG", 5.0, 5.0)
        fake = FakeBoard(selection=[v], tracks=[f, b], vias=[v, u])
        layers = ("F.Cu", "B.Cu", "F.Cu") if own else ("B.Cu", "F.Cu", "B.Cu")
        near = ((1.1, 0.0), (1.1, 2.0), (1.1, 4.0))
        discs = [
            CarriedDisc(at, 0.2, layer) for at, layer in zip(near, layers, strict=True)
        ]
        (via,) = read_selection(board(fake)).vias

        snap = BoardSnapshot.read(board(fake), ["F.Cu", "B.Cu"], [via])

        assert snap.via_copper.contacts({"v": discs})["v"] == (
            (
                ViaContact("track b on B.Cu", "B.Cu", "b"),
                ViaContact("track f on F.Cu", "F.Cu", "f"),
                ViaContact("via u", "F.Cu", via_id="u"),
            )
            if own
            else ()
        )

    def via_zones(self, *zones: kbt.Zone) -> tuple[ViaZone, ...]:
        """The zones recorded for the via, with `zones` added to the board."""
        fake = self.contact_board()
        fake.zones = [*fake.zones, *zones]
        (via,) = read_selection(board(fake)).vias
        return BoardSnapshot.read(board(fake), ["F.Cu"], [via]).via_zones["v"]

    def test_same_net_zones_are_recorded_by_their_outline_on_each_layer(
        self,
    ) -> None:
        drawn = kipy_copper_zone(
            "plane",
            "SIG",
            kipy_rect(0, 0, 9, 9),
            [BL.BL_In1_Cu, BL.BL_In2_Cu],
            min_width=0.25,
        )
        drawn.clearance = nm(0.3)

        near, plane = self.via_zones(drawn)

        assert (near.name, near.layers, near.min_width) == ("near", ("In2.Cu",), 0.0)
        assert near.regions["In2.Cu"].equals(box(4, 4, 6, 6))
        assert (plane.name, plane.layers, plane.min_width, plane.clearance) == (
            "plane",
            ("In1.Cu", "In2.Cu"),
            0.25,
            0.3,
        )
        assert plane.regions["In1.Cu"].equals(box(0, 0, 9, 9))
        assert plane.regions["In2.Cu"].equals(box(0, 0, 9, 9))
        assert plane.description == "zone plane on In1.Cu and In2.Cu"

    def test_a_cut_out_of_the_outline_is_kept(self) -> None:
        outline = kipy_rect(2, 2, 8, 8)
        outline.add_hole(kipy_rect(5.5, 4, 6.5, 6).outline)

        (_, plane) = self.via_zones(
            kipy_copper_zone("plane", "SIG", outline, [BL.BL_In1_Cu])
        )

        hole = box(5.5, 4, 6.5, 6)
        assert plane.regions["In1.Cu"].equals(box(2, 2, 8, 8).difference(hole))

    def test_a_fill_is_never_read(self) -> None:
        # The fill holds where other copper stood at the last refill: one
        # that misses the via inside the outline still connects it, and one
        # reaching it outside the outline does not.
        x = self.VIA[0]
        missing = kipy_copper_zone("missing", "SIG", kipy_rect(0, 0, 9, 9), [])
        stray = kipy_copper_zone("stray", "SIG", kipy_rect(7, 7, 9, 9), [])
        for zone, fill in (
            (missing, kipy_rect(x + 1, 0, 9, 9)),
            (stray, kipy_rect(0, 0, 9, 9)),
        ):
            zone.proto.layers.append(BL.BL_In1_Cu)
            zone.proto.filled = True
            filled = zone.proto.filled_polygons.add()
            filled.layer = BL.BL_In1_Cu
            filled.shapes.polygons.add().CopyFrom(fill.proto)

        found = self.via_zones(missing, stray)

        assert [(z.name, z.layers) for z in found] == [
            ("near", ("In2.Cu",)),
            ("missing", ("In1.Cu",)),
        ]

    @pytest.mark.parametrize(
        ("short", "zoned"),
        [(-0.001, True), (0.1, True), (0.299, True), (0.301, False)],
        ids=["centre inside", "centre outside", "ring touching", "ring outside"],
    )
    def test_a_zone_counts_when_its_region_reaches_the_via_ring(
        self, short: float, zoned: bool
    ) -> None:
        # The region ends `short` of the centre of the via, of radius 0.3.
        # However close to the edge: whether it is deep enough to move is
        # `movable_vias`'s to judge.
        edge = self.VIA[0] - short
        zone = kipy_copper_zone(
            "plane", "SIG", kipy_rect(0, 0, edge, 9), [BL.BL_In1_Cu]
        )

        found = self.via_zones(zone)

        assert [z.name for z in found] == (["near", "plane"] if zoned else ["near"])

    @pytest.mark.parametrize(
        ("layer", "zoned"), [(BL.BL_In1_Cu, True), (BL.BL_In2_Cu, False)]
    )
    def test_only_layers_the_via_spans_count(
        self, layer: BL.ValueType, zoned: bool
    ) -> None:
        x, y = self.VIA
        blind = kipy_via(
            "v",
            "SIG",
            x,
            y,
            via_type=ViaType.VT_BLIND,
            span=(BL.BL_F_Cu, BL.BL_In1_Cu),
        )
        fake = FakeBoard(
            selection=[blind, kipy_track("t", "SIG", (0, y), self.VIA)],
            vias=[blind],
            zones=[kipy_copper_zone("plane", "SIG", kipy_rect(0, 0, 9, 9), [layer])],
        )
        (via,) = read_selection(board(fake)).vias

        found = BoardSnapshot.read(board(fake), ["F.Cu"], [via]).via_zones["v"]

        assert [z.layers for z in found] == ([("In1.Cu",)] if zoned else [])

    def test_each_region_is_built_once_per_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reading costs the same whether a run moves one via on a plane or
        a hundred stitching it."""
        built: list[tuple[str, str]] = []

        def spy(zones: Sequence[kbt.Zone], zone: kbt.Zone, layer: str) -> BaseGeometry:
            built.append((zone.id.value, layer))
            return box(0, 0, 9, 9)

        monkeypatch.setattr(snapshot_module, "_zone_region", spy)
        vias = [kipy_via(f"v{k}", "SIG", 2 + k, 5) for k in range(3)]
        plane = kipy_copper_zone(
            "plane", "SIG", kipy_rect(0, 0, 9, 9), [BL.BL_In1_Cu, BL.BL_In2_Cu]
        )
        fake = FakeBoard(
            selection=[*vias, kipy_track("t", "SIG", (2, 5), (4, 5))],
            vias=list(vias),
            zones=[plane],
        )
        selected = read_selection(board(fake)).vias

        snap = BoardSnapshot.read(board(fake), ["F.Cu"], selected)

        assert all(len(snap.via_zones[v.id]) == 1 for v in selected)
        assert sorted(built) == [("plane", "In1.Cu"), ("plane", "In2.Cu")]

    def plane_region(self, *others: kbt.Zone, priority: int = 1) -> BaseGeometry:
        """The region on In1.Cu of a SIG plane over the whole board with
        clearance 0.2 and `priority`, with `others` on the board."""
        plane = kipy_copper_zone(
            "plane", "SIG", kipy_rect(0, 0, 10, 10), [BL.BL_In1_Cu]
        )
        plane.clearance = nm(0.2)
        plane.priority = priority
        (_, found) = self.via_zones(plane, *others)
        return found.regions["In1.Cu"]

    @staticmethod
    def drawn_zone(
        net: str,
        priority: int,
        clearance: float = 0.0,
        layer: int = BL.BL_In1_Cu,
        top: float = 3,
    ) -> kbt.Zone:
        """An unfilled copper zone over y < `top`."""
        z = kipy_zone(kipy_rect(0, 0, 10, top), [layer], rule_area=False, net=net)
        z.priority = priority
        z.clearance = nm(clearance)
        return z

    @pytest.mark.parametrize("priority", [2, 1], ids=["higher", "equal"])
    @pytest.mark.parametrize("clearance", [0.1, 0.3])
    def test_a_zone_of_another_net_filling_first_cuts_it_at_the_clearance(
        self, clearance: float, priority: int
    ) -> None:
        # KiCad breaks a tie of priorities by uuid, so a zone of equal
        # priority may fill first.
        region = self.plane_region(self.drawn_zone("PWR", priority, clearance))

        _, top, _, _ = region.bounds
        assert top == pytest.approx(3 + max(clearance, 0.2))

    @pytest.mark.parametrize(
        ("priority", "layers"),
        [(2, ("In2.Cu",)), (1, ("In2.Cu",)), (0, ("In1.Cu", "In2.Cu"))],
        ids=["higher", "equal", "lower"],
    )
    def test_a_zone_of_another_net_filling_first_over_the_via_leaves_out_its_layer(
        self, priority: int, layers: tuple[str, ...]
    ) -> None:
        plane = kipy_copper_zone(
            "plane", "SIG", kipy_rect(0, 0, 10, 10), [BL.BL_In1_Cu, BL.BL_In2_Cu]
        )
        plane.priority = 1

        (_, found) = self.via_zones(plane, self.drawn_zone("PWR", priority, top=10))

        assert found.layers == layers

    @pytest.mark.parametrize(
        ("net", "priority", "layer"),
        [
            ("PWR", 0, BL.BL_In1_Cu),
            ("SIG", 2, BL.BL_In1_Cu),
            ("PWR", 2, BL.BL_In2_Cu),
        ],
        ids=["lower priority", "same net", "another layer"],
    )
    def test_other_zones_leave_it(self, net: str, priority: int, layer: int) -> None:
        region = self.plane_region(self.drawn_zone(net, priority, 0.3, layer))

        assert region.equals(box(0, 0, 10, 10))

    @pytest.mark.parametrize("pour", [True, False])
    def test_a_rule_area_keeping_out_pour_cuts_it_at_its_outline(
        self, pour: bool
    ) -> None:
        area = kipy_zone(kipy_rect(0, 0, 10, 3), [BL.BL_In1_Cu], keepout_tracks=False)
        area.proto.rule_area_settings.keepout_copper = pour

        region = self.plane_region(area)

        _, top, _, _ = region.bounds
        assert top == (3 if pour else 0)

    def test_pad_shapes_beyond_the_run_s_layers_are_read_once_for_all_vias(
        self,
    ) -> None:
        fake = self.contact_board()
        fake.selection = [*fake.selection, *fake.vias[1:3]]
        vias = read_selection(board(fake)).vias
        assert len(vias) == 3

        BoardSnapshot.read(board(fake), ["F.Cu"], vias)

        assert fake.reads["get_pad_shapes_as_polygons"] == 2

    @pytest.mark.parametrize(
        ("layers", "shape_reads", "layer_reads"),
        [(["F.Cu"], 2, 1), (["F.Cu", "B.Cu"], 2, 1)],
    )
    def test_pad_layers_the_board_lacks_are_not_read(
        self, layers: list[str], shape_reads: int, layer_reads: int
    ) -> None:
        via = kipy_via("v", "SIG", *self.VIA)
        pth = kipy_pad("pth", "SIG", 0, 0, layers=list(iter_copper_layers()))
        fake = FakeBoard(
            selection=[via, kipy_track("t", "SIG", (0, 0), self.VIA)],
            vias=[via],
            pads=[pth],
        )
        (selected,) = read_selection(board(fake)).vias

        BoardSnapshot.read(board(fake), layers, [selected])

        assert fake.reads["get_pad_shapes_as_polygons"] == shape_reads
        assert fake.reads["get_enabled_layers"] == layer_reads

    def test_no_selected_via_reads_nothing_more(self) -> None:
        fake = self.contact_board()

        snap = BoardSnapshot.read(board(fake), ["F.Cu"])

        assert snap.via_contacts == {}
        assert fake.reads["get_pad_shapes_as_polygons"] == 1


PLANE = kipy_rect(0, 0, 10, 10)
INNER = (BL.BL_In1_Cu, BL.BL_In2_Cu)


def plane(net: str, *layers: BL.ValueType, zone_id: str = "") -> kbt.Zone:
    return kipy_copper_zone(zone_id or f"{net} plane", net, PLANE, list(layers))


def ground_of(fake: FakeBoard, given: Sequence[str] = ()) -> GroundNets:
    return BoardSnapshot.read(board(fake), ["F.Cu"]).ground_nets(given)


class TestGroundNets:
    def test_a_net_with_zones_on_two_inner_layers_is_ground(self) -> None:
        fake = FakeBoard(zones=[plane("RET", *INNER), plane("GND", BL.BL_F_Cu)])

        assert ground_of(fake) == GroundNets(
            frozenset({"RET"}), GroundSource.INNER_ZONES
        )

    def test_its_inner_layers_may_come_from_separate_zones(self) -> None:
        fake = FakeBoard(
            zones=[
                plane("RET", BL.BL_In1_Cu, zone_id="a"),
                plane("RET", BL.BL_In2_Cu, zone_id="b"),
            ]
        )

        assert ground_of(fake).nets == {"RET"}

    def test_a_power_net_poured_on_two_inner_layers_is_ground_too(self) -> None:
        fake = FakeBoard(zones=[plane("GND", *INNER), plane("+3V3", *INNER)])

        assert ground_of(fake) == GroundNets(
            frozenset({"GND", "+3V3"}), GroundSource.INNER_ZONES
        )

    def test_one_inner_and_one_outer_zone_is_not_enough(self) -> None:
        fake = FakeBoard(zones=[plane("RET", BL.BL_In1_Cu, BL.BL_B_Cu)])

        assert ground_of(fake) == GroundNets(frozenset(), GroundSource.NONE)

    def test_a_rule_area_does_not_count(self) -> None:
        keepout = kipy_zone(PLANE, list(INNER), zone_id="keepout")
        fake = FakeBoard(zones=[plane("RET", BL.BL_In1_Cu), keepout])

        assert ground_of(fake) == GroundNets(frozenset(), GroundSource.NONE)

    @pytest.mark.parametrize("copper", ["zone", "via", "pad"])
    def test_without_one_gnd_is_ground_when_it_has_copper(self, copper: str) -> None:
        fake = FakeBoard(zones=[plane("RET", BL.BL_In1_Cu)])
        if copper == "zone":
            fake.zones.append(plane("GND", BL.BL_B_Cu))
        elif copper == "via":
            fake.vias.append(kipy_via("v", "GND", 5, 5))
        else:
            fake.pads.append(kipy_pad("p", "GND", 5, 5))

        assert ground_of(fake) == GroundNets(frozenset({"GND"}), GroundSource.FALLBACK)

    def test_a_gnd_track_alone_is_no_copper_to_fall_back_on(self) -> None:
        fake = FakeBoard(tracks=[kipy_track("t", "GND", (0, 0), (1, 0))])

        assert ground_of(fake) == GroundNets(frozenset(), GroundSource.NONE)

    def test_given_nets_override_detection(self) -> None:
        fake = FakeBoard(zones=[plane("GND", *INNER)])

        assert ground_of(fake, ["PGND", "AGND"]) == GroundNets(
            frozenset({"AGND", "PGND"}), GroundSource.GIVEN
        )

    def test_copper_nets_hold_zones_vias_and_pads_but_not_tracks(self) -> None:
        fake = FakeBoard(
            zones=[plane("Z", BL.BL_F_Cu), kipy_zone(PLANE, [BL.BL_F_Cu])],
            vias=[kipy_via("v", "V", 5, 5)],
            pads=[kipy_pad("p", "P", 5, 5)],
            tracks=[kipy_track("t", "T", (0, 0), (1, 0))],
        )

        snap = BoardSnapshot.read(board(fake), ["F.Cu"])

        assert snap.copper_nets == {"Z", "V", "P"}

    def test_detection_makes_no_read(self) -> None:
        fake = FakeBoard(zones=[plane("GND", *INNER)])
        snap = BoardSnapshot.read(board(fake), ["F.Cu"])
        reads = dict(fake.reads)

        snap.ground_nets()

        assert fake.reads == reads


FOUR_LAYERS = [BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_In2_Cu, BL.BL_B_Cu]
PAD_AT = (5.0, 5.0)


def pth(pad_id: str = "p", net: str = "SIG") -> kbt.Pad:
    """A plated through-hole pad at PAD_AT with copper on FOUR_LAYERS."""
    return kipy_pad(
        pad_id, net, *PAD_AT, layers=FOUR_LAYERS, pad_type=PadType.PT_PTH, drill=0.3
    )


def to_pad(
    track_id: str, layer: BL.ValueType, net: str = "SIG", end_x: float = PAD_AT[0]
) -> kbt.Track:
    """A track along y = PAD_AT's y from x = 0 to `end_x`."""
    return kipy_track(track_id, net, (0, PAD_AT[1]), (end_x, PAD_AT[1]), layer=layer)


def four_layer_board(
    *copper: kbt.Track | kbt.ArcTrack | kbt.Zone, pads: Sequence[kbt.Pad] = ()
) -> FakeBoard:
    """`pads`, or one SIG PTH pad at PAD_AT, with `copper` on a board of
    four copper layers."""
    return FakeBoard(
        pads=list(pads) or [pth()],
        tracks=[c for c in copper if not isinstance(c, kbt.Zone)],
        zones=[c for c in copper if isinstance(c, kbt.Zone)],
        enabled_layers=FOUR_LAYERS,
    )


def read_four_layers(fake: FakeBoard, *, with_pad_connections: bool) -> BoardSnapshot:
    return BoardSnapshot.read(
        board(fake),
        ["F.Cu"],
        every_copper_layer=True,
        with_pad_connections=with_pad_connections,
    )


def pad_connections(
    *copper: kbt.Track | kbt.ArcTrack | kbt.Zone, pads: Sequence[kbt.Pad] = ()
) -> Mapping[str, frozenset[str]]:
    fake = four_layer_board(*copper, pads=pads)
    return read_four_layers(fake, with_pad_connections=True).pad_connections


def spy_regions(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The layers of the zone regions built from now on, in order."""
    built: list[str] = []
    region = snapshot_module._zone_region  # pyright: ignore[reportPrivateUsage]

    def spy(zones: Sequence[kbt.Zone], zone: kbt.Zone, layer: str) -> BaseGeometry:
        built.append(layer)
        return region(zones, zone, layer)

    monkeypatch.setattr(snapshot_module, "_zone_region", spy)
    return built


class TestPadConnections:
    def test_tracks_on_two_layers_connect_it_on_both(self) -> None:
        found = pad_connections(to_pad("f", BL.BL_F_Cu), to_pad("b", BL.BL_B_Cu))

        assert found == {"p": {"F.Cu", "B.Cu"}}

    def test_a_zone_of_its_net_reaching_it_connects_it_there(self) -> None:
        zone = kipy_copper_zone("plane", "SIG", PLANE, [BL.BL_In1_Cu])

        found = pad_connections(to_pad("f", BL.BL_F_Cu), zone)

        assert found == {"p": {"F.Cu", "In1.Cu"}}

    def test_one_track_connects_it_on_one_layer(self) -> None:
        assert pad_connections(to_pad("f", BL.BL_F_Cu)) == {"p": {"F.Cu"}}

    def test_an_arc_counts_by_its_chords(self) -> None:
        arc = kipy_arc("a", "SIG", (0, 5), (2.5, 4), PAD_AT, layer=BL.BL_B_Cu)

        assert pad_connections(arc) == {"p": {"B.Cu"}}

    @pytest.mark.parametrize(
        ("end_x", "connected"),
        # The pad's copper starts at x = 4.75; the track is 0.25 wide.
        [(4.6, False), (4.65, True)],
        ids=["short of it", "copper overlapping"],
    )
    def test_a_track_connects_where_its_copper_reaches_the_pad(
        self, end_x: float, connected: bool
    ) -> None:
        found = pad_connections(to_pad("f", BL.BL_F_Cu, end_x=end_x))

        assert found == {"p": {"F.Cu"} if connected else set()}

    def test_a_zone_ending_short_of_it_does_not_count(self) -> None:
        zone = kipy_copper_zone(
            "plane", "SIG", kipy_rect(0, 0, 4.5, 10), [BL.BL_In1_Cu]
        )

        assert pad_connections(zone) == {"p": set()}

    def test_a_zone_kept_out_of_it_does_not_count(self) -> None:
        zone = kipy_copper_zone("plane", "SIG", PLANE, [BL.BL_In1_Cu])
        area = kipy_zone(
            kipy_rect(4, 4, 6, 6), [BL.BL_In1_Cu], keepout_tracks=False, zone_id="ko"
        )
        area.proto.rule_area_settings.keepout_copper = True

        assert pad_connections(zone, area) == {"p": set()}

    def test_copper_of_another_net_does_not_count(self) -> None:
        zone = kipy_copper_zone("plane", "PWR", PLANE, [BL.BL_In1_Cu])

        found = pad_connections(to_pad("f", BL.BL_F_Cu, "PWR"), zone)

        assert found == {"p": set()}

    def test_only_plated_through_hole_pads_with_a_net_are_judged(self) -> None:
        pads = [
            pth(),
            pth("no-net", ""),
            kipy_pad("smd", "SIG", *PAD_AT, pad_type=PadType.PT_SMD),
            kipy_pad(
                "npth", "SIG", *PAD_AT, layers=FOUR_LAYERS, pad_type=PadType.PT_NPTH
            ),
        ]

        found = pad_connections(to_pad("f", BL.BL_F_Cu), pads=pads)

        assert found == {"p": {"F.Cu"}}

    def test_ground_pads_are_judged_too(self) -> None:
        """The ground nets come from this same read, so the caller leaves
        them out."""
        found = pad_connections(to_pad("f", BL.BL_F_Cu, "GND"), pads=[pth("g", "GND")])

        assert found == {"g": {"F.Cu"}}

    @pytest.mark.parametrize("asked", [True, False])
    def test_it_makes_no_request_and_builds_no_region_unless_asked(
        self, asked: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def board_with_plane() -> FakeBoard:
            zone = kipy_copper_zone("plane", "SIG", PLANE, [BL.BL_In1_Cu])
            return four_layer_board(to_pad("f", BL.BL_F_Cu), zone)

        unasked = board_with_plane()
        read_four_layers(unasked, with_pad_connections=False)
        built = spy_regions(monkeypatch)
        fake = board_with_plane()

        snap = read_four_layers(fake, with_pad_connections=asked)

        assert fake.reads == unasked.reads
        assert built == (["In1.Cu"] if asked else [])
        assert snap.pad_connections == ({"p": {"F.Cu", "In1.Cu"}} if asked else {})

    def test_vias_and_pads_share_each_region(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built = spy_regions(monkeypatch)
        via = kipy_via("v", "SIG", 2, 5)
        fake = four_layer_board(kipy_copper_zone("plane", "SIG", PLANE, [BL.BL_In1_Cu]))
        fake.vias = [via]
        fake.selection = [via, kipy_track("t", "SIG", (2, 5), (4, 5))]
        selected = read_selection(board(fake)).vias

        snap = BoardSnapshot.read(
            board(fake),
            ["F.Cu"],
            selected,
            every_copper_layer=True,
            with_pad_connections=True,
        )

        assert [z.layers for z in snap.via_zones["v"]] == [("In1.Cu",)]
        assert snap.pad_connections == {"p": {"In1.Cu"}}
        assert built == ["In1.Cu"]


MOVED = kipy_track("t", "SIG", (2, 5), (8, 5), layer=BL.BL_B_Cu)
"""A B.Cu track that a run would move to F.Cu, 0.25 mm wide."""


class TestZonesOfNoNet:
    """KiCad's fill of a zone with no net connects nothing and keeps the
    zone clearance from copper of no net."""

    @pytest.mark.parametrize("net", ["SIG", ""], ids=["of a net", "of no net"])
    def test_a_pour_is_a_via_s_zone_only_of_a_net(self, net: str) -> None:
        via = kipy_via("v", net, 5, 5)
        pour = kipy_copper_zone("pour", net, kipy_rect(0, 0, 10, 10), [BL.BL_F_Cu])
        fake = FakeBoard(selection=[via], vias=[via], zones=[pour])
        (read,) = read_selection(board(fake)).vias

        found = BoardSnapshot.read(board(fake), ["F.Cu"], [read]).via_zones["v"]

        assert [z.name for z in found] == (["pour"] if net else [])

    def test_overlapping_zones_of_no_net_leave_out_the_one_filling_first(
        self,
    ) -> None:
        low = kipy_copper_zone("low", "", kipy_rect(0, 0, 10, 10), [BL.BL_F_Cu])
        high = kipy_copper_zone("high", "", kipy_rect(5, 0, 10, 10), [BL.BL_F_Cu])
        high.priority = 1
        zones = [low, high]
        region = snapshot_module._zone_region  # pyright: ignore[reportPrivateUsage]

        assert region(zones, low, LAYER).equals(box(0, 0, 5, 10))
        assert region(zones, high, LAYER).equals(box(5, 0, 10, 10))


def moved_zones(*zones: kbt.Zone) -> Mapping[str, bool]:
    fake = FakeBoard(tracks=[MOVED], zones=list(zones))
    return BoardSnapshot.read(
        board(fake), ["F.Cu", "B.Cu"], moved_tracks=["t"]
    ).moved_zones


class TestMovedZones:
    @pytest.mark.parametrize(
        ("net", "layer", "found"),
        [
            ("SIG", BL.BL_B_Cu, True),
            ("SIG", BL.BL_F_Cu, False),
            ("PWR", BL.BL_F_Cu, False),
            ("PWR", BL.BL_B_Cu, False),
        ],
        ids=[
            "its net on its layer",
            "its net where it goes",
            "another net where it goes",
            "another net on its layer",
        ],
    )
    def test_a_zone_counts_by_net_and_layer(
        self, net: str, layer: BL.ValueType, found: bool
    ) -> None:
        zone = kipy_copper_zone("plane", net, PLANE, [layer])

        assert moved_zones(zone) == {"t": found}

    @pytest.mark.parametrize(
        ("top", "found"),
        # The track's copper reaches y = 5.125.
        [(5.2, False), (5.1, True)],
        ids=["short of its copper", "overlapping its copper"],
    )
    def test_a_zone_counts_where_its_region_meets_the_tracks_copper(
        self, top: float, found: bool
    ) -> None:
        zone = kipy_copper_zone("plane", "SIG", kipy_rect(0, top, 10, 10), [BL.BL_B_Cu])

        assert moved_zones(zone)["t"] is found

    def test_a_region_another_zone_fills_first_does_not_count(self) -> None:
        own = kipy_copper_zone("plane", "SIG", PLANE, [BL.BL_B_Cu])
        first = kipy_copper_zone("first", "PWR", kipy_rect(1, 4, 9, 6), [BL.BL_B_Cu])
        first.proto.priority = 1

        assert moved_zones(own, first)["t"] is False

    def test_only_the_tracks_asked_for_are_judged(self) -> None:
        fake = FakeBoard(tracks=[MOVED], zones=[plane("SIG", BL.BL_B_Cu)])

        snap = BoardSnapshot.read(board(fake), ["F.Cu", "B.Cu"])

        assert snap.moved_zones == {}


@pytest.mark.parametrize("by", HOLDERS)
class TestFootprintZones:
    def test_keepouts_are_read_on_their_layer(self, by: str) -> None:
        tracks = kipy_zone(kipy_rect(0, 0, 2, 2), [BL.BL_F_Cu])
        vias = kipy_zone(
            kipy_rect(0, 0, 3, 3), [BL.BL_F_Cu], keepout_tracks=False, keepout_vias=True
        )

        snap = snapshot(holding(FakeBoard(), by, tracks, vias))

        assert [k.outline.area for k in snap.track_keepouts] == [pytest.approx(4)]
        assert [k.outline.area for k in snap.via_keepouts] == [pytest.approx(9)]

    def test_a_keepout_counts_only_on_its_own_layer(self, by: str) -> None:
        fake = holding(FakeBoard(), by, kipy_zone(PLANE, [BL.BL_B_Cu]))

        front = BoardSnapshot.read(board(fake), ["F.Cu"])
        both = BoardSnapshot.read(board(fake), ["F.Cu", "B.Cu"])

        assert front.slice("F.Cu", ()).track_keepouts == ()
        assert [k.outline.area for k in both.slice("B.Cu", ()).track_keepouts] == [
            pytest.approx(100)
        ]

    def test_a_copper_zone_off_the_layers_read_holds_a_via_of_its_net(
        self, by: str
    ) -> None:
        via = kipy_via("v", "SIG", 5, 5)
        fake = holding(
            FakeBoard(selection=[via], vias=[via]), by, plane("SIG", BL.BL_In1_Cu)
        )
        (read,) = read_selection(board(fake)).vias

        snap = BoardSnapshot.read(board(fake), ["F.Cu"], [read])

        (zone,) = snap.via_zones["v"]
        assert (zone.name, zone.layers) == ("SIG plane", ("In1.Cu",))
        assert zone.regions["In1.Cu"].equals(box(0, 0, 10, 10))
        assert snap.zone_layers == {"SIG": {"In1.Cu"}}
        assert "SIG" in snap.copper_nets

    def test_a_zone_that_fills_first_cuts_another_s_region(self, by: str) -> None:
        via = kipy_via("v", "SIG", 2, 5)
        first = kipy_copper_zone("first", "PWR", kipy_rect(4, 0, 10, 10), INNER[:1])
        first.proto.priority = 1
        fake = FakeBoard(
            selection=[via], vias=[via], zones=[plane("SIG", BL.BL_In1_Cu)]
        )
        holding(fake, by, first)
        (read,) = read_selection(board(fake)).vias

        (zone,) = BoardSnapshot.read(board(fake), ["F.Cu"], [read]).via_zones["v"]

        assert zone.regions["In1.Cu"].equals(box(0, 0, 4, 10))


def test_footprints_holding_no_zones_read_as_if_absent() -> None:
    def fake(*footprints: kbt.FootprintInstance) -> FakeBoard:
        via = kipy_via("v", "SIG", 5, 5)
        return FakeBoard(
            selection=[via],
            vias=[via],
            tracks=[MOVED],
            zones=[
                plane("SIG", BL.BL_In1_Cu),
                kipy_zone(kipy_rect(0, 0, 2, 2), [BL.BL_F_Cu]),
            ],
            footprints=list(footprints),
            enabled_layers=FOUR_LAYERS,
        )

    def read(fake: FakeBoard) -> BoardSnapshot:
        (via,) = read_selection(board(fake)).vias
        return BoardSnapshot.read(
            board(fake),
            ["F.Cu"],
            [via],
            every_copper_layer=True,
            moved_tracks=["t"],
        )

    silk = kipy_segment((0, 0), (1, 1), layer=BL.BL_F_SilkS)
    held = read(fake(kipy_footprint("fp", items=[silk])))

    assert plain(held) == plain(read(fake()))


def read_footprints(
    fake: FakeBoard, layers: Sequence[str] = ("F.Cu",)
) -> BoardSnapshot:
    """The board read for `layers` and the selected footprints."""
    selection = read_selection(board(fake), with_footprints=True)
    return BoardSnapshot.read(
        board(fake), layers, selected_footprints=selection.footprints
    )


def part(
    *items: Wrapper,
    fp_id: str = "fp",
    ref: str = "R1",
    position: tuple[float, float] = (0.0, 0.0),
    angle: float = 0.0,
    locked: bool = False,
) -> kbt.FootprintInstance:
    """A footprint holding a pad of net A at (1, 0) and `items`."""
    pad = kipy_pad(f"{fp_id}-1", "A", 1, 0, number="1")
    return kipy_footprint(
        fp_id,
        ref,
        items=[pad, *items],
        position=position,
        angle=angle,
        locked=locked,
    )


class TestFootprintRecords:
    def test_a_footprint_and_its_tracks_give_one_record_owning_its_copper(
        self,
    ) -> None:
        copper = kipy_segment((0, 1), (2, 1), net="A", shape_id="cu")
        silk = kipy_segment((0, 2), (2, 2), layer=BL.BL_F_SilkS, shape_id="silk")
        fp = part(
            kipy_pad("fp-2", "B", 3, 0, number="2"),
            copper,
            silk,
            position=(2, 0),
            angle=90,
        )
        track = kipy_track("a", "A", (1, 0), (1, -3))
        fake = FakeBoard(
            selection=[track, fp],
            tracks=[track],
            pads=[kipy_pad("loose", "A", 9, 9)],
            shapes=[kipy_segment((5, 5), (6, 5), net="A", shape_id="board")],
            footprints=[fp],
        )

        snap = read_footprints(fake)

        (record,) = snap.footprints.values()
        assert (record.id, record.reference, record.position, record.angle) == (
            "fp",
            "R1",
            (nm(2), 0),
            90.0,
        )
        assert (record.layer, record.locked, record.grouped, record.own_group) == (
            "F.Cu",
            False,
            False,
            False,
        )
        assert record.pad_ids == ("fp-1", "fp-2")
        assert record.shape_ids == ("cu",)
        assert record.shape_layers == {"cu": "F.Cu", "silk": "F.SilkS"}
        assert record.message.id.value == "fp"
        assert {p.id: p.owner for p in snap.pads["F.Cu"]} == {
            "loose": None,
            "fp-1": "fp",
            "fp-2": "fp",
        }
        assert {g.id: g.owner for g in snap.graphics["F.Cu"]} == {
            "board": None,
            "cu": "fp",
        }

    def test_no_footprint_selected_reads_no_more(self) -> None:
        track = kipy_track("a", "A", (1, 0), (1, -3))
        fp = part(kipy_segment((0, 1), (2, 1), layer=BL.BL_B_Cu, shape_id="cu"))
        fake = FakeBoard(selection=[track], tracks=[track], footprints=[fp])

        snap = read_footprints(fake)

        assert snap.footprints == {}
        assert snap.layers == {"F.Cu"}
        assert not {"get_as_string", "get_groups", "get_enabled_layers"} & set(
            fake.reads
        )

    def test_every_child_s_type_is_recorded_those_kipy_cannot_read_included(
        self,
    ) -> None:
        fp = part(kipy_field("note", 0, 3, layer=BL.BL_F_Fab))
        fake = FakeBoard(
            selection=[fp],
            footprints=[fp],
            unreadable_children={"fp": [UNKNOWN_TYPE, TYPELESS]},
        )

        (record,) = read_footprints(fake).footprints.values()

        assert record.children == (
            PAD_URL,
            f"{URL}Field",
            UNKNOWN_TYPE.type_url,
            "",
        )
        assert [c.type_url for c in record.message.definition.items] == [
            PAD_URL,
            f"{URL}Field",
            UNKNOWN_TYPE.type_url,
            "",
        ]

    def test_a_group_of_its_own_is_read_from_the_board_text(self) -> None:
        own, other = part(fp_id="own"), part(fp_id="other", ref="R2")
        fake = FakeBoard(
            selection=[own, other], footprints=[own, other], own_groups={"own": "g"}
        )

        snap = read_footprints(fake)

        assert {i: f.own_group for i, f in snap.footprints.items()} == {
            "own": True,
            "other": False,
        }
        assert fake.reads["get_as_string"] == 1

    def test_lock_and_group_are_read(self) -> None:
        locked, grouped = part(fp_id="locked", locked=True), part(fp_id="grouped")
        free = part(fp_id="free")
        fake = FakeBoard(
            selection=[locked, grouped, free],
            footprints=[locked, grouped, free],
            groups=[kipy_group("g", [grouped])],
        )

        snap = read_footprints(fake)

        assert {i: (f.locked, f.grouped) for i, f in snap.footprints.items()} == {
            "locked": (True, False),
            "grouped": (False, True),
            "free": (False, False),
        }

    @pytest.mark.parametrize(
        ("value", "held"),
        [(None, False), ("true", False), ("false", True), (" FALSE ", True)],
    )
    def test_its_rotate_field_false_holds_its_rotation(
        self, value: str | None, held: bool, log: list[str]
    ) -> None:
        fp = part(*([] if value is None else [rotate_field(value)]))
        fake = FakeBoard(selection=[fp], footprints=[fp])

        (record,) = read_footprints(fake).footprints.values()

        assert record.rotation_held == held
        assert not [m for m in log if m.startswith("WARNING")]

    def test_another_rotate_value_is_ignored_and_named_once(
        self, log: list[str]
    ) -> None:
        odd, fine = part(rotate_field("no")), part(fp_id="fine", ref="R2")
        fake = FakeBoard(selection=[odd, fine], footprints=[odd, fine])

        snap = read_footprints(fake)

        assert not any(f.rotation_held for f in snap.footprints.values())
        assert [m for m in log if m.startswith("WARNING")] == [
            "WARNING Footprint R1 gives Kibends.Rotate as 'no', which is not "
            "true or false; it is ignored\n"
        ]

    def test_a_grouped_footprint_kipy_cannot_fully_read_stays_grouped(
        self,
    ) -> None:
        fp = part()
        fake = FakeBoard(
            selection=[fp],
            footprints=[fp],
            groups=[kipy_group("g", [fp])],
            unreadable_children={"fp": [UNKNOWN_TYPE]},
        )

        snap = read_footprints(fake)

        assert snap.footprints["fp"].grouped

    def test_a_drilled_pad_a_3d_model_and_a_text_box_are_read(self) -> None:
        drilled = kipy_pad(
            "th",
            "A",
            4,
            0,
            layers=[BL.BL_F_Cu, BL.BL_B_Cu],
            pad_type=PadType.PT_PTH,
            drill=0.8,
        )
        model = kbt.Footprint3DModel()
        model.filename = "part.step"
        box_text = kbt.BoardTextBox()
        box_text.layer = BL.BL_F_Fab
        fp = part(drilled, model, box_text)
        fake = FakeBoard(selection=[fp], footprints=[fp])

        snap = read_footprints(fake)

        (record,) = snap.footprints.values()
        assert record.children == (
            PAD_URL,
            PAD_URL,
            f"{URL}Footprint3DModel",
            f"{URL}BoardTextBox",
        )
        assert {p.id: p.drill for p in snap.pads["F.Cu"] if p.owner == "fp"} == {
            "fp-1": 0.0,
            "th": 0.8,
        }

    def test_the_layers_its_copper_is_on_are_read_and_every_one_if_drilled(
        self,
    ) -> None:
        # The drilled pad's hole runs through In2.Cu, where it has no
        # copper.
        through = kipy_pad(
            "th",
            "A",
            4,
            0,
            layers=[BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_In7_Cu, BL.BL_B_Cu],
            pad_type=PadType.PT_PTH,
            drill=0.8,
        )
        back = kipy_segment((0, 1), (2, 1), layer=BL.BL_B_Cu, shape_id="cu")
        on_back = part(back, fp_id="back")
        drilled = part(through, fp_id="drilled")
        fake = FakeBoard(
            selection=[on_back],
            footprints=[on_back, drilled],
            enabled_layers=[BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_In2_Cu, BL.BL_B_Cu],
        )

        assert read_footprints(fake).layers == {"F.Cu", "B.Cu"}
        fake.selection = [drilled]
        assert read_footprints(fake).layers == {"F.Cu", "In1.Cu", "In2.Cu", "B.Cu"}

    def test_a_field_on_a_copper_layer_is_copper_text(self) -> None:
        fp = part(
            kipy_field("note", 0, 3, layer=BL.BL_B_Cu),
            kipy_field("hidden", 0, 4, visible=False),
            kipy_text("logo", 0, 5),
            kipy_text("fab", 0, 6, layer=BL.BL_F_Fab),
        )
        fp.reference_field.text.layer = BL.BL_F_Cu
        fp.reference_field.visible = True
        fp.value_field.text.value = "10k"
        fp.value_field.text.layer = BL.BL_F_Fab
        fp.value_field.visible = True
        fake = FakeBoard(selection=[fp], footprints=[fp])

        (record,) = read_footprints(fake).footprints.values()

        assert record.copper_texts == (
            "copper text 'note' on B.Cu",
            "copper text 'logo' on F.Cu",
            "copper text 'R1' on F.Cu",
        )

    def test_copper_text_is_owned_by_its_footprint(self) -> None:
        fp = part(kipy_text("logo", 0, 5))
        fake = FakeBoard(
            selection=[fp], footprints=[fp], texts=[kipy_text("board", 5, 5)]
        )

        snap = read_footprints(fake)

        assert {g.description: g.owner for g in snap.graphics["F.Cu"]} == {
            "copper text 'board'": None,
            "copper text 'logo'": "fp",
        }


Z = ZoneConnectionStyle


def courtyard_line(
    a: tuple[float, float],
    b: tuple[float, float],
    layer: BL.ValueType = BL.BL_F_CrtYd,
    shape_id: str = "crtyd",
) -> kbt.BoardSegment:
    return kipy_segment(a, b, layer=layer, width=0.05, shape_id=shape_id)


def square_lines(x0: float, y0: float, x1: float, y1: float) -> list[kbt.BoardSegment]:
    """A courtyard drawn as four loose segments, end to end."""
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [
        courtyard_line(a, b, shape_id=f"crtyd-{k}")
        for k, (a, b) in enumerate(pairwise([*corners, corners[0]]))
    ]


class TestCourtyards:
    def test_a_rectangle_gives_one_outline_on_the_front_at_its_corners(
        self,
    ) -> None:
        crtyd = kipy_rectangle((-1, -1), (3, 2), layer=BL.BL_F_CrtYd)
        fp = part(crtyd)

        (courtyard,) = read_footprints(
            FakeBoard(selection=[fp], footprints=[fp])
        ).courtyards

        assert (courtyard.footprint, courtyard.reference, courtyard.layer) == (
            "fp",
            "R1",
            "F.CrtYd",
        )
        assert courtyard.description == "courtyard of R1"
        assert courtyard.outline.equals(box(-1, -1, 3, 2))

    def test_four_loose_segments_closing_a_rectangle_give_one_outline(
        self,
    ) -> None:
        fp = part(*square_lines(0, 0, 2, 1))

        (courtyard,) = read_footprints(
            FakeBoard(selection=[fp], footprints=[fp])
        ).courtyards

        assert courtyard.outline.equals(box(0, 0, 2, 1))

    def test_a_circle_gives_its_disc(self) -> None:
        fp = part(kipy_circle((0, 0), 2, layer=BL.BL_F_CrtYd, width=0.05))

        (courtyard,) = read_footprints(
            FakeBoard(selection=[fp], footprints=[fp])
        ).courtyards

        assert courtyard.outline.area == pytest.approx(math.pi * 4, rel=0.01)

    def test_a_back_side_footprint_s_courtyard_is_on_the_back(self) -> None:
        crtyd = kipy_rectangle((0, 0), (2, 1), layer=BL.BL_B_CrtYd)
        fp = kipy_footprint("fp", "U2", items=[crtyd], layer=BL.BL_B_Cu)

        (courtyard,) = read_footprints(
            FakeBoard(selection=[fp], footprints=[fp])
        ).courtyards

        assert (courtyard.reference, courtyard.layer) == ("U2", "B.CrtYd")

    def test_two_separate_polygons_give_both(self) -> None:
        crtyd = kipy_board_polygon(
            [(0, 0), (1, 0), (1, 1), (0, 1)],
            [(3, 0), (4, 0), (4, 1), (3, 1)],
            layer=BL.BL_F_CrtYd,
        )
        fp = part(crtyd)

        (courtyard,) = read_footprints(
            FakeBoard(selection=[fp], footprints=[fp])
        ).courtyards

        assert courtyard.outline.equals(box(0, 0, 1, 1).union(box(3, 0, 4, 1)))

    def test_a_footprint_without_courtyard_shapes_gives_none(self) -> None:
        fp = part(kipy_rectangle((0, 0), (2, 1), layer=BL.BL_F_SilkS))

        snap = read_footprints(FakeBoard(selection=[fp], footprints=[fp]))

        assert snap.courtyards == ()
        assert set(snap.footprints) == {"fp"}

    def test_segments_that_do_not_close_give_none_and_say_so(
        self, log: list[str]
    ) -> None:
        open_one = part(*square_lines(0, 0, 2, 1)[:3], fp_id="open", ref="U7")
        closed = part(
            kipy_rectangle((5, 0), (6, 1), layer=BL.BL_F_CrtYd), fp_id="closed"
        )
        fake = FakeBoard(selection=[open_one], footprints=[open_one, closed])

        snap = read_footprints(fake)

        assert [c.footprint for c in snap.courtyards] == ["closed"]
        assert any(
            line.startswith("DEBUG") and "U7" in line and "courtyard" in line
            for line in log
        )

    def test_every_footprint_s_courtyards_are_read_those_unselected_too(
        self,
    ) -> None:
        selected = part(kipy_rectangle((0, 0), (1, 1), layer=BL.BL_F_CrtYd))
        other = part(kipy_rectangle((3, 0), (4, 1), layer=BL.BL_B_CrtYd), fp_id="other")
        fake = FakeBoard(selection=[selected], footprints=[selected, other])

        snap = read_footprints(fake)

        assert {(c.footprint, c.layer) for c in snap.courtyards} == {
            ("fp", "F.CrtYd"),
            ("other", "B.CrtYd"),
        }

    def test_a_read_given_no_footprints_reads_no_courtyards(self) -> None:
        fp = part(kipy_rectangle((0, 0), (1, 1), layer=BL.BL_F_CrtYd))

        snap = BoardSnapshot.read(board(FakeBoard(footprints=[fp])), ["F.Cu"])

        assert snap.courtyards == ()


class TestPadZones:
    @staticmethod
    def zones(
        pad: Z.ValueType = Z.ZCS_INHERITED,
        footprint: Z.ValueType = Z.ZCS_INHERITED,
        zone: Z.ValueType = Z.ZCS_THERMAL,
        net: str = "A",
        outline: tuple[float, float, float, float] = (-5, -5, 5, 5),
    ) -> tuple[ViaZone, ...]:
        """The zones of the pad at (1, 0), connected as given, under one
        zone of `net` drawn as `outline`."""
        fp = kipy_footprint(
            "fp",
            items=[kipy_pad("p", "A", 1, 0, zone_connection=pad)],
            zone_connection=footprint,
        )
        plane = kipy_copper_zone(
            "plane", net, kipy_rect(*outline), [BL.BL_F_Cu], connection=zone
        )
        fake = FakeBoard(selection=[fp], footprints=[fp], zones=[plane])
        return read_footprints(fake).pad_zones["p"]

    def test_a_zone_of_its_net_reaching_its_copper_holds_it(self) -> None:
        (zone,) = self.zones()

        assert (zone.name, zone.layers) == ("plane", ("F.Cu",))
        assert zone.regions["F.Cu"].equals(box(-5, -5, 5, 5))

    def test_a_zone_of_its_net_short_of_its_copper_does_not(self) -> None:
        assert self.zones(outline=(2, -5, 5, 5)) == ()

    def test_a_zone_of_another_net_does_not(self) -> None:
        assert self.zones(net="B") == ()

    @pytest.mark.parametrize(("priority", "held"), [(1, False), (-1, True)])
    def test_a_zone_of_another_net_filling_first_over_it_cuts_it_off(
        self, priority: int, held: bool
    ) -> None:
        fp = kipy_footprint("fp", items=[kipy_pad("p", "A", 1, 0)])
        plane = kipy_copper_zone("plane", "A", kipy_rect(-5, -5, 5, 5), [BL.BL_F_Cu])
        other = kipy_copper_zone("other", "B", kipy_rect(-1, -2, 3, 2), [BL.BL_F_Cu])
        plane.priority, other.priority = 1, 1 + priority
        fake = FakeBoard(selection=[fp], footprints=[fp], zones=[plane, other])

        held_by = read_footprints(fake).pad_zones["p"]

        assert [z.name for z in held_by] == (["plane"] if held else [])

    @pytest.mark.parametrize(
        ("pad", "footprint", "zone", "held"),
        [
            (Z.ZCS_NONE, Z.ZCS_INHERITED, Z.ZCS_THERMAL, False),
            (Z.ZCS_INHERITED, Z.ZCS_NONE, Z.ZCS_THERMAL, False),
            (Z.ZCS_INHERITED, Z.ZCS_INHERITED, Z.ZCS_NONE, False),
            (Z.ZCS_FULL, Z.ZCS_INHERITED, Z.ZCS_NONE, True),
            (Z.ZCS_INHERITED, Z.ZCS_FULL, Z.ZCS_NONE, True),
            (Z.ZCS_FULL, Z.ZCS_NONE, Z.ZCS_THERMAL, True),
            (Z.ZCS_UNKNOWN, Z.ZCS_UNKNOWN, Z.ZCS_UNKNOWN, True),
        ],
        ids=[
            "pad none",
            "footprint none",
            "zone none",
            "pad solid over zone none",
            "footprint solid over zone none",
            "pad solid over footprint none",
            "unknown everywhere",
        ],
    )
    def test_its_connection_resolves_pad_then_footprint_then_zone(
        self,
        pad: Z.ValueType,
        footprint: Z.ValueType,
        zone: Z.ValueType,
        held: bool,
    ) -> None:
        assert bool(self.zones(pad, footprint, zone)) is held

    def test_no_footprint_selected_judges_no_pad(self) -> None:
        plane = kipy_copper_zone("plane", "A", kipy_rect(-5, -5, 5, 5), [BL.BL_F_Cu])
        fake = FakeBoard(footprints=[part()], zones=[plane])

        assert BoardSnapshot.read(board(fake), ["F.Cu"]).pad_zones == {}

    def test_only_the_pads_of_selected_footprints_are_judged(self) -> None:
        selected = part()
        other = part(fp_id="other")
        plane = kipy_copper_zone("plane", "A", kipy_rect(-5, -5, 5, 5), [BL.BL_F_Cu])
        fake = FakeBoard(
            selection=[selected], footprints=[selected, other], zones=[plane]
        )

        assert set(read_footprints(fake).pad_zones) == {"fp-1"}


class TestPadKeepouts:
    def test_a_rule_area_keeping_out_pads_is_a_pad_keepout_on_its_layers(
        self,
    ) -> None:
        zones = [
            kipy_zone(
                kipy_rect(0, 0, 2, 2),
                [BL.BL_F_Cu, BL.BL_B_Cu],
                keepout_tracks=False,
                keepout_pads=True,
            ),
            kipy_zone(kipy_rect(0, 0, 3, 3), [BL.BL_F_Cu]),
            kipy_zone(kipy_rect(0, 0, 4, 4), [BL.BL_In1_Cu], keepout_pads=True),
        ]
        fake = FakeBoard(zones=zones)

        snap = BoardSnapshot.read(board(fake), ["F.Cu", "B.Cu"])

        for layer in ("F.Cu", "B.Cu"):
            (keepout,) = snap.pad_keepouts[layer]
            assert keepout.outline.area == pytest.approx(4)
        (sliced,) = snap.slice("F.Cu", ()).pad_keepouts
        assert sliced.outline.area == pytest.approx(4)


class TestGeometryHelpers:
    def test_arc_points_keep_exact_endpoints_and_pass_through_mid(self) -> None:
        start, mid, end = (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)

        pts = arc_points(start, mid, end)

        assert pts[0] == start and pts[-1] == end
        assert all(math.hypot(x, y) == pytest.approx(1.0) for x, y in pts)
        assert all(y >= -1e-12 for _, y in pts)

    def test_arc_ending_where_it_starts_is_the_circle_through_mid(self) -> None:
        # KiCad gives a circular zone outline as one such arc.
        start, mid = (1.0, 0.0), (-1.0, 0.0)

        pts = arc_points(start, mid, start)

        assert pts[0] == start and pts[-1] == start
        assert all(math.hypot(x, y) == pytest.approx(1.0) for x, y in pts)
        assert Polygon(pts).area == pytest.approx(math.pi, rel=0.01)

    def test_arc_of_no_length_stays_one_point_pair(self) -> None:
        p = (1.0, 2.0)

        assert arc_points(p, p, p) == [p, p]

    def test_open_outline_is_not_closed(self) -> None:
        square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]

        assert not edge_paths_closed([square])
        assert edge_paths_closed([[*square, (0.0, 0.0)]])

    def test_internal_cutout_is_a_hole_in_the_outline(self) -> None:
        def square(x0: float, x1: float) -> list[tuple[float, float]]:
            return [(x0, x0), (x1, x0), (x1, x1), (x0, x1), (x0, x0)]

        outline = outline_from_edge_paths([square(0, 10), square(4, 6)])

        assert outline.area == pytest.approx(96)
        assert not outline.contains(Point(5, 5))
