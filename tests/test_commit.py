import math
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import cast

import kipy.board
import kipy.board_types as kbt
import numpy as np
import pytest
from conftest import (
    BOARD_FRAME,
    COMMIT_CALLS,
    CommitBoard,
    Hop,
    hop,
    in_a_row,
    kipy_arc,
    kipy_bezier,
    kipy_board_arc,
    kipy_circle,
    kipy_circular_outline,
    kipy_footprint,
    kipy_pad,
    kipy_rect,
    kipy_rectangle,
    kipy_segment,
    kipy_text,
    kipy_track,
    kipy_via,
    nm,
    one_chain,
    vec,
)
from google.protobuf.message import Message
from google.protobuf.unknown_fields import UnknownFieldSet
from kipy.errors import ApiError
from kipy.errors import ConnectionError as KiCadConnectionError
from kipy.proto.board.board_types_pb2 import BoardGraphicShape
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.board.board_types_pb2 import BoardText as BoardTextProto
from kipy.proto.board.board_types_pb2 import Field as FieldProto
from kipy.proto.board.board_types_pb2 import Footprint3DModel as Footprint3DModelProto
from kipy.proto.board.board_types_pb2 import FootprintInstance as FootprintProto
from kipy.proto.board.board_types_pb2 import Pad as PadProto
from kipy.proto.common.envelope_pb2 import ApiStatusCode
from kipy.proto.common.types.base_types_pb2 import GraphicShape
from kipy.proto.common.types.base_types_pb2 import Vector2 as Vector2Proto
from kipy.wrapper import Wrapper

from kibends import commit, detours
from kibends.chain import Chain, NmPoint, Segment
from kibends.detours import Detour
from kibends.energy import FloatArray
from kibends.place import Placement
from kibends.snapshot import (
    BoardSnapshot,
    Footprint,
    read_selection,
    read_vias,
    segment_from_track,
    via_from_kipy,
)

WIDTH = 0.3
NEW_PATH = np.array([[0.0, 0.0], [2.0, 1.0], [4.0000004, 3.0], [5.0, 5.0]])


def l_tracks() -> list[kbt.Track]:
    return [
        kipy_track("a", "SIG", (0, 0), (5, 0), width=WIDTH),
        kipy_track("b", "SIG", (5, 0), (5, 5), width=WIDTH),
    ]


def setup(
    *,
    refuse_create: bool = False,
    short_create: bool = False,
    refuse_delete: frozenset[str] = frozenset(),
    unanswered_delete: frozenset[str] = frozenset(),
    push_error: BaseException | None = None,
) -> tuple[CommitBoard, Chain, list[Segment]]:
    tracks = l_tracks()
    board = CommitBoard(
        selection=list(tracks),
        tracks=list(tracks),
        refuse_create=refuse_create,
        short_create=short_create,
        refuse_delete=refuse_delete,
        unanswered_delete=unanswered_delete,
        push_error=push_error,
    )
    selected = [segment_from_track(t) for t in tracks]
    return board, one_chain(selected, frame=BOARD_FRAME), selected


def run_commit(
    board: CommitBoard,
    chain: Chain,
    selected: list[Segment],
    polyline: FloatArray = NEW_PATH,
) -> None:
    commit.commit_chains(
        cast(kipy.board.Board, board), [(chain, polyline)], selected, ()
    )


class TestCommitChain:
    def test_replaces_the_chain_in_one_commit(self) -> None:
        board, chain, selected = setup()

        run_commit(board, chain, selected)

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == ["a", "b"]
        assert board.labels[0].startswith("kibends smooth ")

    def test_creates_straight_tracks_along_the_polyline(self) -> None:
        board, chain, selected = setup()

        run_commit(board, chain, selected)

        tracks = board.created
        assert all(type(t) is kbt.Track for t in tracks)
        created = cast(list[kbt.Track], tracks)
        nm_path = [(nm(x), nm(y)) for x, y in NEW_PATH]
        assert [(t.start.x, t.start.y) for t in created] == nm_path[:-1]
        assert [(t.end.x, t.end.y) for t in created] == nm_path[1:]
        assert {t.width for t in created} == {nm(WIDTH)}
        assert {t.layer for t in created} == {BL.BL_F_Cu}
        assert {t.net.name for t in created} == {"SIG"}

    def test_vertices_on_the_same_nanometre_make_no_track(self) -> None:
        board, chain, selected = setup()
        doubled = np.array([[0.0, 0.0], [2.0, 1.0], [2.0000000001, 1.0], [5.0, 5.0]])

        run_commit(board, chain, selected, doubled)

        assert len(board.created) == 2

    def test_locked_segments_are_left_alone(self) -> None:
        tracks = [*l_tracks(), kipy_track("c", "SIG", (5, 5), (8, 5), locked=True)]
        tracks[2].width = nm(WIDTH)
        board = CommitBoard(selection=list(tracks), tracks=list(tracks))
        selected = [segment_from_track(t) for t in tracks]

        run_commit(board, one_chain(selected, frame=BOARD_FRAME), selected)

        assert sorted(board.deleted) == ["a", "b"]


class TestBoardChanged:
    def test_vanished_track_aborts_before_any_change(self) -> None:
        board, chain, selected = setup()
        board.tracks = board.tracks[:1]

        with pytest.raises(commit.BoardChangedError, match="b"):
            run_commit(board, chain, selected)

        assert board.calls == []

    def test_moved_track_aborts_before_any_change(self) -> None:
        board, chain, selected = setup()
        board.tracks[1] = kipy_track("b", "SIG", (5, 0), (5, 6), width=WIDTH)

        with pytest.raises(commit.BoardChangedError, match="b"):
            run_commit(board, chain, selected)

        assert board.calls == []


ARC_MID = (5 + 5 * math.sqrt(0.5), 5 - 5 * math.sqrt(0.5))
"""On the 90° arc from (5, 0) to (10, 5) around (5, 5)."""


def arc_board() -> CommitBoard:
    """A track "a" and a 90° arc "arc" after it, both selected."""
    track = kipy_track("a", "SIG", (0, 0), (5, 0), width=WIDTH)
    arc = kipy_arc("arc", start=(5, 0), mid=ARC_MID, end=(10, 5), width=WIDTH)
    return CommitBoard(selection=[track, arc], tracks=[track, arc])


ARC_EDITS: dict[str, list[kbt.Track | kbt.ArcTrack]] = {
    "mid point moved": [
        kipy_track("a", "SIG", (0, 0), (5, 0), width=WIDTH),
        kipy_arc(
            "arc",
            start=(5, 0),
            mid=(ARC_MID[0] + 0.001, ARC_MID[1]),
            end=(10, 5),
            width=WIDTH,
        ),
    ],
    "arc now a track": [
        kipy_track("a", "SIG", (0, 0), (5, 0), width=WIDTH),
        kipy_track("arc", "SIG", (5, 0), (10, 5), width=WIDTH),
    ],
    "track now an arc": [
        kipy_arc("a", start=(0, 0), mid=(2.5, 0.5), end=(5, 0), width=WIDTH),
        kipy_arc("arc", start=(5, 0), mid=ARC_MID, end=(10, 5), width=WIDTH),
    ],
    "arc deleted": [kipy_track("a", "SIG", (0, 0), (5, 0), width=WIDTH)],
}
"""What the board holds at the commit instead of what `arc_board` selected."""


def commit_selection(board: CommitBoard) -> None:
    selection = read_selection(cast(kipy.board.Board, board))
    chain = one_chain(selection.segments, frame=BOARD_FRAME)
    commit.commit_chains(
        cast(kipy.board.Board, board),
        [(chain, NEW_PATH)],
        selection.segments,
        selection.arcs,
    )


class TestArcs:
    def test_arc_is_deleted_once_and_replaced_by_straight_tracks(self) -> None:
        board = arc_board()

        commit_selection(board)

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == ["a", "arc"]
        assert board.created and all(type(t) is kbt.Track for t in board.created)
        created = cast(list[kbt.Track], board.created)
        assert {(t.width, t.layer, t.net.name) for t in created} == {
            (nm(WIDTH), BL.BL_F_Cu, "SIG")
        }

    @pytest.mark.parametrize("edit", ARC_EDITS)
    def test_edited_arc_or_track_aborts_before_any_change(self, edit: str) -> None:
        board = arc_board()
        board.tracks = ARC_EDITS[edit]
        changed = "a" if edit == "track now an arc" else "arc"

        with pytest.raises(commit.BoardChangedError, match=f": {changed};") as e:
            commit_selection(board)

        assert e.value.changed == (changed,)
        assert board.calls == []


class TestRefusals:
    def test_refused_create_drops_the_commit(self) -> None:
        board, chain, selected = setup(refuse_create=True)

        with pytest.raises(commit.CreateItemsError):
            run_commit(board, chain, selected)

        assert board.calls[-1] == "drop_commit"
        assert "push_commit" not in board.calls

    def test_short_create_reply_drops_the_commit(self) -> None:
        board, chain, selected = setup(short_create=True)

        with pytest.raises(
            commit.CreateItemsError, match=r"^KiCad created 2 of 3 items$"
        ):
            run_commit(board, chain, selected)

        assert board.calls[-1] == "drop_commit"
        assert "push_commit" not in board.calls

    def test_refused_delete_drops_the_commit(self) -> None:
        board, chain, selected = setup(refuse_delete=frozenset({"b"}))

        with pytest.raises(
            commit.DeleteItemsError, match=r"items: b \(IDS_IMMUTABLE\)$"
        ):
            run_commit(board, chain, selected)

        assert board.calls == ["begin_commit", "delete", "drop_commit"]

    def test_unanswered_delete_drops_the_commit(self) -> None:
        board, chain, selected = setup(unanswered_delete=frozenset({"b"}))

        with pytest.raises(commit.DeleteItemsError, match=r"items: b \(no answer\)$"):
            run_commit(board, chain, selected)

        assert board.calls == ["begin_commit", "delete", "drop_commit"]

    def test_push_refused_by_kicad_drops_the_commit(self) -> None:
        board, chain, selected = setup(
            push_error=ApiError("busy", code=ApiStatusCode.AS_BUSY)
        )

        with pytest.raises(ApiError):
            run_commit(board, chain, selected)

        assert board.calls[-1] == "drop_commit"

    def test_push_timeout_keeps_the_commit_and_raises(self) -> None:
        # The commit may have landed: dropping it then would be wrong.
        board, chain, selected = setup(push_error=KiCadConnectionError("timed out"))

        with pytest.raises(commit.CommitUncertainError, match="may have landed"):
            run_commit(board, chain, selected)

        assert "drop_commit" not in board.calls


SECOND_PATH = np.array([[0.0, 10.0], [3.0, 12.0], [5.0, 15.0]])


def two_chains(
    *, refuse_create_nets: frozenset[str] = frozenset()
) -> tuple[CommitBoard, list[tuple[Chain, FloatArray]], list[Segment]]:
    tracks = [
        *l_tracks(),
        kipy_track("c", "PWR", (0, 10), (5, 10), width=WIDTH),
        kipy_track("d", "PWR", (5, 10), (5, 15), width=WIDTH),
    ]
    board = CommitBoard(
        selection=list(tracks),
        tracks=list(tracks),
        refuse_create_nets=refuse_create_nets,
    )
    selected = [segment_from_track(t) for t in tracks]
    chains = [
        (one_chain(selected[:2], frame=BOARD_FRAME), NEW_PATH),
        (one_chain(selected[2:], frame=BOARD_FRAME), SECOND_PATH),
    ]
    return board, chains, selected


def run_commit_chains(
    board: CommitBoard,
    chains: list[tuple[Chain, FloatArray]],
    selected: list[Segment],
) -> None:
    commit.commit_chains(cast(kipy.board.Board, board), chains, selected, ())


class TestCommitChains:
    def test_pushes_through_the_push_board(self) -> None:
        board, chains, selected = two_chains()
        pusher = CommitBoard()

        commit.commit_chains(
            cast(kipy.board.Board, board),
            chains,
            selected,
            (),
            push_board=cast(kipy.board.Board, pusher),
        )

        assert "push_commit" not in board.calls
        assert pusher.calls == ["push_commit"]

    def test_replaces_every_chain_in_one_commit(self) -> None:
        board, chains, selected = two_chains()

        run_commit_chains(board, chains, selected)

        assert board.calls == COMMIT_CALLS
        assert len(board.labels) == 1
        assert sorted(board.deleted) == ["a", "b", "c", "d"]
        created = cast(list[kbt.Track], board.created)
        assert [t.net.name for t in created] == ["SIG"] * 3 + ["PWR"] * 2
        assert [(t.end.x, t.end.y) for t in created[3:]] == [
            (nm(x), nm(y)) for x, y in SECOND_PATH[1:]
        ]

    def test_one_changed_chain_refuses_the_whole_commit(self) -> None:
        board, chains, selected = two_chains()
        board.tracks[3] = kipy_track("d", "PWR", (5, 10), (5, 16), width=WIDTH)

        with pytest.raises(commit.BoardChangedError) as e:
            run_commit_chains(board, chains, selected)

        assert e.value.changed == ("d",)
        assert board.calls == []
        assert board.deleted == []

    def test_refused_create_on_the_second_chain_drops_everything(self) -> None:
        board, chains, selected = two_chains(refuse_create_nets=frozenset({"PWR"}))

        with pytest.raises(commit.CreateItemsError, match="created 3 of 5"):
            run_commit_chains(board, chains, selected)

        assert board.calls == ["begin_commit", "delete", "create", "drop_commit"]

    def test_no_chains_and_no_vias_is_an_error(self) -> None:
        board, _, selected = two_chains()

        with pytest.raises(ValueError, match="Nothing to commit"):
            run_commit_chains(board, [], selected)

        assert board.calls == []


class TestSnappedPath:
    def test_drops_vertices_that_do_not_bend_the_path(self) -> None:
        polyline = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 1.0]])

        assert commit.snapped_path(polyline) == [(0, 0), (nm(2), 0), (nm(2), nm(1))]

    def test_drops_a_vertex_one_nanometre_off_the_line(self) -> None:
        polyline = np.array([[0.0, 0.0], [1.0, 1e-6], [2.0, 0.0]])

        assert commit.snapped_path(polyline) == [(0, 0), (nm(2), 0)]

    def test_keeps_a_vertex_two_nanometres_off_the_line(self) -> None:
        polyline = np.array([[0.0, 0.0], [1.0, 2e-6], [2.0, 0.0]])

        assert len(commit.snapped_path(polyline)) == 3

    def test_keeps_a_reversal(self) -> None:
        polyline = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]])

        assert len(commit.snapped_path(polyline)) == 3


VIA = (5.0, 5.0)
MOVED_TO = (4.0, 4.5)


def via_route(
    *, refuse_create_vias: bool = False
) -> tuple[
    CommitBoard, list[tuple[Chain, FloatArray]], list[Segment], list[commit.ViaMove]
]:
    """SIG from (0, 0) on F.Cu down the via `v` at VIA and on to (10, 0) on
    B.Cu, with the via moved to MOVED_TO and both chains straight to it."""
    tracks = [
        kipy_track("a", "SIG", (0, 0), VIA, width=WIDTH),
        kipy_track("e", "SIG", VIA, (10, 0), width=WIDTH, layer=BL.BL_B_Cu),
    ]
    via = kipy_via("v", "SIG", *VIA, diameter=0.8, drill=0.4)
    board = CommitBoard(
        selection=[*tracks, via],
        tracks=list(tracks),
        vias=[via],
        refuse_create_vias=refuse_create_vias,
    )
    selected = [segment_from_track(t) for t in tracks]
    chains = [
        (
            one_chain(selected[:1], frame=BOARD_FRAME),
            np.array([[0.0, 0.0], MOVED_TO]),
        ),
        (
            one_chain(selected[1:], frame=BOARD_FRAME),
            np.array([MOVED_TO, [10.0, 0.0]]),
        ),
    ]
    return board, chains, selected, [commit.ViaMove(via_from_kipy(via), MOVED_TO)]


def run_commit_vias(
    board: CommitBoard,
    chains: list[tuple[Chain, FloatArray]],
    selected: list[Segment],
    vias: list[commit.ViaMove],
) -> None:
    commit.commit_chains(cast(kipy.board.Board, board), chains, selected, (), vias)


class TestMovedVias:
    def test_moves_the_via_with_its_chains_in_one_commit(self) -> None:
        board, chains, selected, vias = via_route()
        old = board.vias[0]

        run_commit_vias(board, chains, selected, vias)

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == ["a", "e", "v"]
        (via,) = [i for i in board.created if isinstance(i, kbt.Via)]
        assert (via.position.x, via.position.y) == (nm(4.0), nm(4.5))
        assert via.id.value in board.assigned_ids
        assert (via.net.name, via.diameter, via.drill_diameter, via.type) == (
            old.net.name,
            old.diameter,
            old.drill_diameter,
            old.type,
        )
        assert via.padstack.drill.start_layer == old.padstack.drill.start_layer
        assert via.padstack.drill.end_layer == old.padstack.drill.end_layer
        tracks = [i for i in board.created if isinstance(i, kbt.Track)]
        moved = (nm(4.0), nm(4.5))
        assert [(t.layer, (t.end.x, t.end.y)) for t in tracks[:1]] == [
            (BL.BL_F_Cu, moved)
        ]
        assert [(t.layer, (t.start.x, t.start.y)) for t in tracks[1:]] == [
            (BL.BL_B_Cu, moved)
        ]

    def test_rereads_every_chain_and_via_in_one_request(self) -> None:
        """A whole-board run waits on one round trip to KiCad before its
        commit, not one for each chain or via."""
        board, chains, selected, vias = via_route()

        run_commit_vias(board, chains, selected, vias)

        assert board.reads["get_items_by_id"] == 1

    def test_moves_a_via_without_chains(self) -> None:
        board, _, selected, vias = via_route()

        run_commit_vias(board, [], selected, vias)

        assert board.calls == COMMIT_CALLS
        assert board.deleted == ["v"]
        (via,) = board.created
        assert isinstance(via, kbt.Via)
        assert (via.position.x, via.position.y) == (nm(4.0), nm(4.5))

    @pytest.mark.parametrize(
        ("with_chains", "summary"),
        [(True, "replaced 2 tracks with 2 and moved 1 via"), (False, "moved 1 via")],
    )
    def test_logs_only_what_it_committed(
        self, log: list[str], with_chains: bool, summary: str
    ) -> None:
        board, chains, selected, vias = via_route()

        run_commit_vias(board, chains if with_chains else [], selected, vias)

        (line,) = [line for line in log if "Committed" in line]
        assert line.rstrip().endswith(f"': {summary}")

    def test_refused_via_create_drops_the_whole_commit(self) -> None:
        board, chains, selected, vias = via_route(refuse_create_vias=True)

        with pytest.raises(commit.CreateItemsError, match="created 2 of 3 items"):
            run_commit_vias(board, chains, selected, vias)

        assert board.calls == ["begin_commit", "delete", "create", "drop_commit"]

    @pytest.mark.parametrize(
        "now",
        [
            kipy_via("v", "SIG", 5.0, 5.1, diameter=0.8, drill=0.4),
            kipy_via("v", "SIG", *VIA, diameter=0.8, drill=0.3),
            kipy_via("v", "SIG", *VIA, diameter=0.6, drill=0.4),
            kipy_via("v", "GND", *VIA, diameter=0.8, drill=0.4),
            kipy_via("v", "SIG", *VIA, diameter=0.8, drill=0.4, locked=True),
            kipy_via(
                "v",
                "SIG",
                *VIA,
                diameter=0.8,
                drill=0.4,
                span=(BL.BL_F_Cu, BL.BL_In1_Cu),
            ),
            None,
        ],
        ids=["moved", "drill", "diameter", "net", "locked", "span", "deleted"],
    )
    def test_via_changed_since_reading_refuses_the_commit(
        self, now: kbt.Via | None
    ) -> None:
        board, chains, selected, vias = via_route()
        board.vias = [] if now is None else [now]

        with pytest.raises(commit.BoardChangedError, match="v"):
            run_commit_vias(board, chains, selected, vias)

        assert board.calls == []

    def test_the_moved_via_leaves_its_group(self) -> None:
        board, chains, selected, vias = via_route()
        board.vias[0].proto.parent.value = "group"

        run_commit_vias(board, chains, selected, vias)

        (via,) = [i for i in board.created if isinstance(i, kbt.Via)]
        assert not via.proto.HasField("parent")


class TestSelection:
    def test_selects_the_new_tracks_and_keeps_the_unchanged_ones(self) -> None:
        tracks = [*l_tracks(), kipy_track("c", "SIG", (5, 5), (8, 5), locked=True)]
        tracks[2].width = nm(WIDTH)
        board = CommitBoard(selection=list(tracks), tracks=list(tracks))
        selected = [segment_from_track(t) for t in tracks]

        run_commit(board, one_chain(selected, frame=BOARD_FRAME), selected)

        assert board.selected_ids() == ["c", *board.assigned_ids]
        assert len(board.assigned_ids) == len(NEW_PATH) - 1

    def test_adds_nothing_to_the_selection_when_told_not_to(self) -> None:
        tracks = [*l_tracks(), kipy_track("c", "SIG", (5, 5), (8, 5), locked=True)]
        tracks[2].width = nm(WIDTH)
        board = CommitBoard(selection=list(tracks), tracks=list(tracks))
        selected = [segment_from_track(t) for t in tracks]

        commit.commit_chains(
            cast(kipy.board.Board, board),
            [(one_chain(selected, frame=BOARD_FRAME), NEW_PATH)],
            selected,
            (),
            select=False,
        )

        assert board.calls == [c for c in COMMIT_CALLS if c != "select"]
        assert board.selected_ids() == ["c"]

    def test_selects_the_moved_via(self) -> None:
        board, chains, selected, vias = via_route()

        run_commit_vias(board, chains, selected, vias)

        assert board.selected_ids() == board.assigned_ids
        (via,) = [i for i in board.selection if isinstance(i, kbt.Via)]
        assert (via.position.x, via.position.y) == (nm(4.0), nm(4.5))
        assert via.id.value in board.assigned_ids

    @pytest.mark.parametrize(
        "error",
        [
            ApiError("busy", code=ApiStatusCode.AS_BUSY),
            KiCadConnectionError("timed out"),
            KeyboardInterrupt(),
        ],
    )
    def test_a_failure_to_select_after_the_push_is_logged_at_debug(
        self, log: list[str], error: BaseException
    ) -> None:
        board, chain, selected = setup()
        board.select_error = error

        run_commit(board, chain, selected)

        assert board.calls[-2:] == ["push_commit", "select"]
        (line,) = [line for line in log if "Could not select" in line]
        assert line.startswith("DEBUG")
        assert any("Committed" in line for line in log)

    @pytest.mark.parametrize(
        ("error", "raised"),
        [
            (ApiError("refused"), ApiError),
            (KiCadConnectionError("timed out"), commit.CommitUncertainError),
            (KeyboardInterrupt(), commit.CommitUncertainError),
        ],
    )
    def test_a_push_that_fails_or_may_not_have_landed_selects_nothing(
        self, error: BaseException, raised: type[Exception]
    ) -> None:
        board, chain, selected = setup(push_error=error)
        before = list(board.selection)

        with pytest.raises(raised):
            run_commit(board, chain, selected)

        assert "select" not in board.calls
        assert board.selection == before

    def test_a_dropped_commit_leaves_the_selection_alone(self) -> None:
        board, chain, selected = setup(refuse_create=True)
        before = list(board.selection)

        with pytest.raises(commit.CreateItemsError):
            run_commit(board, chain, selected)

        assert board.selection == before


def chain_of(points: list[tuple[float, float]], pinned: tuple[bool, ...]) -> Chain:
    return Chain(tuple(points), pinned, 0.25, "F.Cu", "SIG", ("t",))


class TestCollapsedMerged:
    """A chain the run left under the junction tolerance, pinned at one end,
    merges its loose end into the pinned one."""

    def test_a_stub_drawn_nearly_into_its_via_merges_onto_the_centre(self) -> None:
        # The stub's junction ended 1 nm from the via's centre; the rail
        # piece that met it there now ends on the centre.
        stub = chain_of([(4.0, 4.0), (4.2, 4.0)], (True, False))
        rail = chain_of([(4.0, 4.000001), (8.0, 4.0)], (False, True))
        polylines = [np.array([[4.0, 4.0], [4.0, 4.000001]]), np.array(rail.points)]

        merged = commit.collapsed_merged([(stub, polylines[0]), (rail, polylines[1])])

        assert [p.tolist() for _, p in merged] == [
            [[4.0, 4.0]],
            [[4.0, 4.0], [8.0, 4.0]],
        ]

    @pytest.mark.parametrize(
        "pinned", [(True, True), (False, False)], ids=["both-pinned", "both-loose"]
    )
    def test_a_short_chain_without_one_loose_end_stays(
        self, pinned: tuple[bool, bool]
    ) -> None:
        short = chain_of([(4.0, 4.0), (4.0, 4.000001)], pinned)
        polyline = np.array(short.points)

        ((_, kept),) = commit.collapsed_merged([(short, polyline)])

        assert kept.tolist() == polyline.tolist()


HOP_POINTS = [(5.0, 5.0), (7.0, 6.0), (10.0, 5.0)]
"""The vias' centres, first and last, and a bend between, mm."""


def detour_board(
    *hops: Hop,
    refuse_create: bool = False,
    refuse_delete: frozenset[str] = frozenset(),
) -> CommitBoard:
    return CommitBoard(
        tracks=[t for h in hops for t in h.tracks],
        vias=[v for h in hops for v in h.vias],
        refuse_create=refuse_create,
        refuse_delete=refuse_delete,
    )


def found(board: CommitBoard) -> list[Detour]:
    """The detours `detours.find` finds on `board`, as unhop commits them."""
    return list(
        detours.find(
            [segment_from_track(t) for t in board.tracks if isinstance(t, kbt.Track)],
            [],
            read_vias(cast(kipy.board.Board, board)),
        ).detours
    )


def run_unhop_commit(board: CommitBoard, *, select: bool = True) -> None:
    commit.commit_detours(cast(kipy.board.Board, board), found(board), select=select)


def ends(track: kbt.Track) -> tuple[tuple[int, int], tuple[int, int], int, str, int]:
    return (
        (track.start.x, track.start.y),
        (track.end.x, track.end.y),
        track.width,
        track.net.name,
        track.layer,
    )


class TestCommitDetours:
    def test_moves_the_path_to_a_and_deletes_both_vias_in_one_commit(self) -> None:
        board = detour_board(hop("h", HOP_POINTS, widths=(0.25, 0.4)))
        path = [t for t in board.tracks if t.id.value.startswith("h.p")]
        assert all(isinstance(t, kbt.Track) for t in path)

        run_unhop_commit(board)

        assert board.calls == COMMIT_CALLS
        (label,) = board.labels
        assert label.startswith("kibends unhop ")
        assert sorted(board.deleted) == ["h.p0", "h.p1", "h.v1", "h.v2"]
        created = [i for i in board.created if isinstance(i, kbt.Track)]
        assert len(created) == len(board.created)
        assert [ends(t) for t in created] == [
            (*ends(cast(kbt.Track, t))[:4], BL.BL_F_Cu) for t in path
        ]
        assert all(t.id.value in board.assigned_ids for t in created)

    def test_a_kept_via_stays(self) -> None:
        board = detour_board(hop("h", HOP_POINTS))
        (detour,) = found(board)

        commit.commit_detours(
            cast(kipy.board.Board, board), [replace(detour, kept=frozenset({"h.v2"}))]
        )

        assert sorted(board.deleted) == ["h.p0", "h.p1", "h.v1"]
        assert "h.v2" in board.read_ids

    def test_pushes_through_the_push_board(self) -> None:
        board = detour_board(hop("h", HOP_POINTS, widths=(0.25, 0.4)))
        pusher = CommitBoard()

        commit.commit_detours(
            cast(kipy.board.Board, board),
            found(board),
            push_board=cast(kipy.board.Board, pusher),
        )

        assert "push_commit" not in board.calls
        assert pusher.calls == ["push_commit"]

    def test_two_detours_go_in_one_commit(self) -> None:
        board = detour_board(
            hop("h", HOP_POINTS), hop("k", [(5, 15), (10, 15)], "OTHER")
        )

        run_unhop_commit(board)

        assert board.calls == COMMIT_CALLS
        assert sorted(board.deleted) == [
            "h.p0",
            "h.p1",
            "h.v1",
            "h.v2",
            "k.p0",
            "k.v1",
            "k.v2",
        ]
        assert board.reads["get_items_by_id"] == 1

    def test_a_path_that_is_an_a_track_of_two_detours_is_read_once(self) -> None:
        """Of three hops in a row the outer ones move; the middle path p1
        is an A track of both."""
        board = detour_board(in_a_row(5, 10, 18, 23))
        outer = [d for d in found(board) if d.order in {("v0", "v1"), ("v2", "v3")}]

        commit.commit_detours(cast(kipy.board.Board, board), outer)

        assert board.read_ids.count("p1") == 1
        assert len(board.read_ids) == len(set(board.read_ids))

    def test_a_via_two_detours_share_is_read_and_deleted_once(self) -> None:
        """h's path and q leave h.v1 on B.Cu, to h.v2 and to w."""
        h = hop("h", HOP_POINTS)
        q = kipy_track("q", "SIG", HOP_POINTS[0], (5, 10), layer=BL.BL_B_Cu)
        wa = kipy_track("wa", "SIG", (5, 10), (5, 15))
        w = kipy_via("w", "SIG", 5, 10)
        board = detour_board(Hop([*h.tracks, q, wa], [*h.vias, w]))

        run_unhop_commit(board)

        assert sorted(board.deleted) == ["h.p0", "h.p1", "h.v1", "h.v2", "q", "w"]
        assert len(board.read_ids) == len(set(board.read_ids))

    def test_the_moved_track_leaves_its_group(self) -> None:
        board = detour_board(hop("h", HOP_POINTS))
        board.tracks[2].proto.parent.value = "group"

        run_unhop_commit(board)

        assert not any(t.proto.HasField("parent") for t in board.created)

    @pytest.mark.parametrize("changed", ["h.p1", "h.v2", "h.a1"])
    def test_an_item_changed_since_reading_refuses_the_commit(
        self, changed: str
    ) -> None:
        board = detour_board(hop("h", HOP_POINTS))
        detoured = found(board)
        for item in [*board.tracks, *board.vias]:
            if item.id.value == changed:
                item.locked = True

        with pytest.raises(commit.BoardChangedError, match=re.escape(changed)):
            commit.commit_detours(cast(kipy.board.Board, board), detoured)

        assert board.calls == []

    def test_an_extra_a_track_changed_since_reading_refuses_the_commit(
        self,
    ) -> None:
        h = hop("h", HOP_POINTS)
        tee = kipy_track("tee", "SIG", HOP_POINTS[-1], (10, 0))
        board = detour_board(Hop([*h.tracks, tee], h.vias))
        detoured = found(board)
        tee.locked = True

        with pytest.raises(commit.BoardChangedError, match="tee"):
            commit.commit_detours(cast(kipy.board.Board, board), detoured)

        assert board.calls == []

    def test_a_refused_create_drops_the_commit(self) -> None:
        board = detour_board(hop("h", HOP_POINTS), refuse_create=True)

        with pytest.raises(commit.CreateItemsError):
            run_unhop_commit(board)

        assert board.calls[-1] == "drop_commit"
        assert "push_commit" not in board.calls

    def test_a_refused_delete_drops_the_commit(self) -> None:
        board = detour_board(hop("h", HOP_POINTS), refuse_delete=frozenset({"h.v1"}))

        with pytest.raises(commit.DeleteItemsError, match=r"h\.v1"):
            run_unhop_commit(board)

        assert board.calls == ["begin_commit", "delete", "drop_commit"]

    def test_a_deleted_a_track_refuses_the_commit(self) -> None:
        board = detour_board(hop("h", HOP_POINTS))
        detoured = found(board)
        board.tracks = [t for t in board.tracks if t.id.value != "h.a2"]

        with pytest.raises(commit.BoardChangedError, match=r"h\.a2"):
            commit.commit_detours(cast(kipy.board.Board, board), detoured)

        assert board.calls == []

    def test_selects_the_moved_tracks(self) -> None:
        board = detour_board(hop("h", HOP_POINTS))

        run_unhop_commit(board)

        assert board.selected_ids() == board.assigned_ids
        assert len(board.assigned_ids) == len(HOP_POINTS) - 1

    def test_selects_nothing_when_told_not_to(self) -> None:
        board = detour_board(hop("h", HOP_POINTS))

        run_unhop_commit(board, select=False)

        assert board.calls == [c for c in COMMIT_CALLS if c != "select"]
        assert board.selection == []

    def test_logs_what_it_committed(self, log: list[str]) -> None:
        board = detour_board(hop("h", HOP_POINTS))

        run_unhop_commit(board)

        (line,) = [line for line in log if "Committed" in line]
        assert line.rstrip().endswith("': moved 2 tracks and deleted 2 vias")

    def test_no_detours_is_an_error(self) -> None:
        board = detour_board()

        with pytest.raises(ValueError, match="Nothing to commit"):
            commit.commit_detours(cast(kipy.board.Board, board), [])

        assert board.calls == []


CHUNK = 2
"""A chunk size small enough that the test boards need several requests."""


class TestChunks:
    """A commit too large for one request sends its items in chunks, all in
    one KiCad commit."""

    @pytest.fixture(autouse=True)
    def small_chunks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(commit, "CHUNK_SIZE", CHUNK)

    def test_sends_every_item_in_chunks_inside_one_commit(self) -> None:
        board, chains, selected = two_chains()

        run_commit_chains(board, chains, selected)

        assert board.calls == [
            "begin_commit",
            *["delete"] * 2,
            *["create"] * 3,
            "push_commit",
            "select",
        ]
        assert board.sizes == {
            "get_items_by_id": [2, 2],
            "delete": [2, 2],
            "create": [2, 2, 1],
        }
        assert sorted(board.deleted) == ["a", "b", "c", "d"]
        created = cast(list[kbt.Track], board.created)
        assert [t.net.name for t in created] == ["SIG"] * 3 + ["PWR"] * 2
        assert board.selected_ids()[-5:] == board.assigned_ids

    def test_logs_how_long_kicad_took_for_each_request(self, log: list[str]) -> None:
        board, chains, selected = two_chains()

        run_commit_chains(board, chains, selected)

        timed = [
            re.sub(r"[0-9.]+ s$", "T s", line.rstrip())
            for line in log
            if line.startswith("DEBUG KiCad answered")
        ]
        assert timed == [
            *["DEBUG KiCad answered a re-read of 2 items in T s"] * 2,
            *["DEBUG KiCad answered a deletion of 2 items in T s"] * 2,
            *["DEBUG KiCad answered a creation of 2 items in T s"] * 2,
            "DEBUG KiCad answered a creation of 1 item in T s",
            "DEBUG KiCad answered the push in T s",
        ]

    def test_logs_how_long_a_failed_request_was_waited_for(
        self, log: list[str]
    ) -> None:
        board, chains, selected = two_chains()
        board.read_error = ApiError("busy", code=ApiStatusCode.AS_BUSY)

        with pytest.raises(ApiError):
            run_commit_chains(board, chains, selected)

        (line,) = [line for line in log if "KiCad failed" in line]
        assert line.startswith("DEBUG KiCad failed a re-read of 2 items after ")
        assert "busy" in line

    def test_a_change_read_in_a_later_chunk_refuses_the_commit(self) -> None:
        board, chains, selected = two_chains()
        board.tracks[3] = kipy_track("d", "PWR", (5, 10), (5, 16), width=WIDTH)

        with pytest.raises(commit.BoardChangedError) as e:
            run_commit_chains(board, chains, selected)

        assert e.value.changed == ("d",)
        assert board.calls == []

    def test_a_moved_via_created_in_a_later_chunk_keeps_its_id(self) -> None:
        board, chains, selected, vias = via_route()

        run_commit_vias(board, chains, selected, vias)

        assert board.sizes["create"] == [2, 1]
        (via,) = [i for i in board.created if isinstance(i, kbt.Via)]
        assert (via.position.x, via.position.y) == (nm(4.0), nm(4.5))
        assert board.assigned_ids[-1] == via.id.value
        assert board.selected_ids()[-3:] == board.assigned_ids

    def test_a_chunk_whose_items_are_all_gone_refuses_the_commit(self) -> None:
        board, chains, selected = two_chains()
        del board.tracks[2:4]

        with pytest.raises(commit.BoardChangedError) as e:
            run_commit_chains(board, chains, selected)

        assert e.value.changed == ("c", "d")
        assert board.calls == []

    def test_a_busy_kicad_while_re_reading_is_kicads_error(self) -> None:
        board, chains, selected = two_chains()
        board.read_error = ApiError("busy", code=ApiStatusCode.AS_BUSY)

        with pytest.raises(ApiError) as e:
            run_commit_chains(board, chains, selected)

        assert e.value.code == ApiStatusCode.AS_BUSY
        assert board.calls == []

    def test_a_refused_create_in_a_later_chunk_drops_the_commit(self) -> None:
        board, chains, selected = two_chains(refuse_create_nets=frozenset({"PWR"}))

        with pytest.raises(commit.CreateItemsError, match=r"^KiCad created 3 of 5 "):
            run_commit_chains(board, chains, selected)

        assert board.calls[-1] == "drop_commit"
        assert "push_commit" not in board.calls

    def test_a_short_create_reply_counts_over_every_chunk(self) -> None:
        board, chains, selected = two_chains()
        board.short_create = True

        with pytest.raises(commit.CreateItemsError, match=r"^KiCad created 2 of 5 "):
            run_commit_chains(board, chains, selected)

        assert board.calls[-1] == "drop_commit"

    def test_a_refused_delete_in_a_later_chunk_drops_the_commit(self) -> None:
        board, chains, selected = two_chains()
        board.refuse_delete = frozenset({"d"})

        with pytest.raises(
            commit.DeleteItemsError,
            match=r"^KiCad did not delete 1 of 4 items: d \(IDS_IMMUTABLE\)$",
        ):
            run_commit_chains(board, chains, selected)

        assert board.calls == ["begin_commit", "delete", "delete", "drop_commit"]

    def test_unhop_sends_every_item_in_chunks_inside_one_commit(self) -> None:
        board = detour_board(
            hop("h", HOP_POINTS), hop("k", [(5, 15), (10, 15)], "OTHER")
        )
        detoured = found(board)

        commit.commit_detours(cast(kipy.board.Board, board), detoured)

        assert board.calls == [
            "begin_commit",
            *["delete"] * 4,
            *["create"] * 2,
            "push_commit",
            "select",
        ]
        assert board.sizes["delete"] == [2, 2, 2, 1]
        assert board.sizes["create"] == [2, 1]
        assert board.sizes["get_items_by_id"] == [2] * 5 + [1]
        assert len(board.deleted) == 7
        assert board.selected_ids() == board.assigned_ids == ["new-0", "new-1", "new-2"]

    def test_unhop_drops_the_commit_on_a_refusal_in_a_later_chunk(self) -> None:
        board = detour_board(
            hop("h", HOP_POINTS),
            hop("k", [(5, 15), (10, 15)], "OTHER"),
            refuse_delete=frozenset({"k.v2"}),
        )

        with pytest.raises(
            commit.DeleteItemsError, match=r"^KiCad did not delete 1 of 7 items: k\.v2"
        ):
            run_unhop_commit(board)

        assert board.calls[-1] == "drop_commit"
        assert "push_commit" not in board.calls


FP_AT = (5.0, 1.0)
"""Where `part` puts its footprint's origin, mm."""
PADS = {"R1-1": (4.2, 1.0), "R1-2": (5.8, 1.0)}
"""`part`'s pads by id, at their anchors, mm."""
ROTATION = -12.3
"""The rotation `placed` gives, degrees counterclockwise: 12.3° clockwise."""
UNKNOWN_FIELD = 127
"""A field number neither a footprint's message nor a pad's knows."""


def part(*children: Wrapper, angle: float = 0.0) -> kbt.FootprintInstance:
    """R1, of two pads of nets A and B, at FP_AT, holding `children` too."""
    pads = [
        kipy_pad(pad_id, net, *at, number=pad_id[-1])
        for (pad_id, at), net in zip(PADS.items(), ("A", "B"), strict=True)
    ]
    return kipy_footprint(
        "R1", "R1", items=[*pads, *children], position=FP_AT, angle=angle
    )


def footprint_board(
    fp: kbt.FootprintInstance,
    tracks: Sequence[kbt.Track] = (),
    *,
    refuse_update: bool = False,
    answer_update_with: Callable[[FootprintProto], None] | None = None,
    push_error: BaseException | None = None,
) -> CommitBoard:
    return CommitBoard(
        selection=[*tracks, fp],
        tracks=list(tracks),
        footprints=[fp],
        refuse_update=refuse_update,
        answer_update_with=answer_update_with,
        push_error=push_error,
    )


def read_footprint(board: CommitBoard) -> Footprint:
    """R1 as a run reads it."""
    kipy_board = cast(kipy.board.Board, board)
    selection = read_selection(kipy_board, with_footprints=True)
    snapshot = BoardSnapshot.read(
        kipy_board, ["F.Cu"], selected_footprints=selection.footprints
    )
    return snapshot.footprints["R1"]


def placed(board: CommitBoard, rotation: float = ROTATION) -> Placement:
    """R1 moved by (1, -0.5) mm and rotated by `rotation`."""
    fp = read_footprint(board)
    x, y = fp.position
    return Placement(fp, (x + nm(1.0), y - nm(0.5)), rotation)


def commit_footprints(
    board: CommitBoard,
    footprints: Sequence[Placement],
    chains: Sequence[tuple[Chain, FloatArray]] = (),
    selected: Sequence[Segment] = (),
) -> None:
    commit.commit_chains(
        cast(kipy.board.Board, board), chains, selected, (), footprints=footprints
    )


def children[M: Message](footprint: FootprintProto, kind: type[M]) -> list[M]:
    """The children of `footprint` of `kind`, in order."""
    found: list[M] = []
    for item in footprint.definition.items:
        if item.TypeName() == kind.DESCRIPTOR.full_name:
            child = kind()
            item.Unpack(child)
            found.append(child)
    return found


def at(v: Vector2Proto) -> NmPoint:
    return v.x_nm, v.y_nm


def nm_at(p: tuple[float, float]) -> NmPoint:
    return nm(p[0]), nm(p[1])


def unknown(message: Message) -> list[int]:
    """The numbers of the fields of `message` that it does not know."""
    return [f.field_number for f in UnknownFieldSet(message)]


def with_unknown_field[M: Message](message: M) -> M:
    """`message` with a varint field it does not know, as a newer KiCad's."""
    tag = UNKNOWN_FIELD << 3
    message.MergeFromString(bytes([0x80 | tag & 0x7F, tag >> 7, 1]))
    return message


BEZIER = ("start", "control1", "control2", "end")


def point(shape: GraphicShape, path: str) -> Vector2Proto:
    """The point of `shape` at `path`, such as `segment.start`."""
    geometry, name = path.split(".")
    return cast(Vector2Proto, getattr(getattr(shape, geometry), name))


def shifted(footprint: FootprintProto) -> None:
    footprint.position.x_nm += 1


def rotated_back(footprint: FootprintProto) -> None:
    footprint.orientation.value_degrees = 0.0


def moved_pad(footprint: FootprintProto) -> None:
    """Move `footprint`'s first pad 1 nm along x."""
    item = next(i for i in footprint.definition.items if i.Is(PadProto.DESCRIPTOR))
    pad = PadProto()
    item.Unpack(pad)
    pad.position.x_nm += 1
    item.Pack(pad)


class TestMovedFootprints:
    def test_moves_a_footprint_alone_in_one_commit(self) -> None:
        board = footprint_board(part())
        placement = placed(board)

        commit_footprints(board, [placement])

        assert board.calls == ["begin_commit", "update", "push_commit", "select"]
        (sent,) = board.updated
        assert sent.id.value == "R1"
        assert at(sent.position) == placement.position
        assert sent.orientation.value_degrees == placement.angle == ROTATION
        pads = children(sent, PadProto)
        assert [p.id.value for p in pads] == list(PADS)
        assert [at(p.position) for p in pads] == [
            placement.point(nm_at(a)) for a in PADS.values()
        ]
        assert [p.pad_stack.angle.value_degrees for p in pads] == [ROTATION, ROTATION]

    def test_a_held_rotation_keeps_the_angle_as_drawn(self) -> None:
        board = footprint_board(part(angle=360 / 7))
        placement = placed(board, rotation=0.0)

        commit_footprints(board, [placement])

        (sent,) = board.updated
        assert sent.orientation.value_degrees == 360 / 7
        assert [at(p.position) for p in children(sent, PadProto)] == [
            (x + nm(1.0), y - nm(0.5)) for x, y in map(nm_at, PADS.values())
        ]

    def test_keeps_every_child_and_moves_each_with_the_footprint(self) -> None:
        model = kbt.Footprint3DModel()
        model.filename = "${KICAD9_3DMODEL_DIR}/Resistor_SMD.3dshapes/R_0603.wrl"
        fab = kipy_text("fab", 5.0, 1.5, layer=BL.BL_F_Fab)
        fab.attributes.angle = 90.0
        silk = kipy_rectangle((4.0, 0.5), (6.0, 1.5), layer=BL.BL_F_SilkS)
        mpn = kbt.Field()
        mpn.name = "MPN"
        mpn.layer = BL.BL_F_Fab
        mpn.text.position = vec(5.0, 2.5)
        mpn.text.attributes.angle = 45.0
        fp = part(fab, silk, model, mpn)
        fp.reference_field.text.position = vec(5.0, 0.0)
        fp.reference_field.layer = BL.BL_F_SilkS
        fp.value_field.text.position = vec(5.0, 2.0)
        fp.value_field.layer = BL.BL_F_Fab
        fp.datasheet_field.text.position = vec(5.0, 3.0)
        with_unknown_field(fp.proto)
        with_unknown_field(fp.definition.pads[0].proto)
        board = footprint_board(fp)
        drawn = read_footprint(board).message
        placement = placed(board)

        commit_footprints(board, [placement])

        (sent,) = board.updated
        assert [i.type_url for i in sent.definition.items] == [
            i.type_url for i in drawn.definition.items
        ]
        assert children(sent, Footprint3DModelProto) == children(
            drawn, Footprint3DModelProto
        )
        (user_field,) = children(sent, FieldProto)
        for field, was, angle in (
            (sent.reference_field, (5.0, 0.0), 0.0),
            (sent.value_field, (5.0, 2.0), 0.0),
            (sent.datasheet_field, (5.0, 3.0), 0.0),
            (user_field, (5.0, 2.5), 45.0),
        ):
            assert at(field.text.text.position) == placement.point(nm_at(was))
            assert field.text.text.attributes.angle.value_degrees == angle + ROTATION
        assert user_field.name == "MPN"
        (text,) = children(sent, BoardTextProto)
        assert at(text.text.position) == placement.point(nm_at((5.0, 1.5)))
        assert text.text.attributes.angle.value_degrees == 90.0 + ROTATION
        (shape,) = children(sent, BoardGraphicShape)
        assert shape.id.value == "rect"
        assert shape.shape.WhichOneof("geometry") == "polygon"
        (polygon,) = shape.shape.polygon.polygons
        assert [at(n.point) for n in polygon.outline.nodes] == [
            placement.point(nm_at(c))
            for c in ((4.0, 0.5), (4.0, 1.5), (6.0, 1.5), (6.0, 0.5))
        ]
        assert unknown(sent) == [UNKNOWN_FIELD]
        assert [unknown(p) for p in children(sent, PadProto)] == [[UNKNOWN_FIELD], []]

    def test_leaves_out_a_dedicated_field_kicad_did_not_send(self) -> None:
        fp = part()
        fp.proto.ClearField("description_field")
        board = footprint_board(fp)

        commit_footprints(board, [placed(board)])

        (sent,) = board.updated
        assert not sent.HasField("description_field")

    @pytest.mark.parametrize(
        ("shape", "points"),
        [
            (kipy_segment((4.0, 0.0), (6.0, 0.0)), ["segment.start", "segment.end"]),
            (
                kipy_board_arc((4.0, 0.0), (5.0, -1.0), (6.0, 0.0)),
                ["arc.start", "arc.mid", "arc.end"],
            ),
            (kipy_circle((5.0, 1.0), 0.5), ["circle.center", "circle.radius_point"]),
            (kipy_bezier(), [f"bezier.{p}" for p in BEZIER]),
            (
                kipy_rectangle((4.0, 0.5), (6.0, 1.5)),
                ["rectangle.top_left", "rectangle.bottom_right"],
            ),
        ],
        ids=["segment", "arc", "circle", "bezier", "rectangle"],
    )
    def test_moves_each_point_of_a_shape(
        self, shape: kbt.BoardShape, points: list[str]
    ) -> None:
        """A rectangle rotated by a multiple of 90° stays a rectangle."""
        shape.layer = BL.BL_F_SilkS
        board = footprint_board(part(shape))
        (drawn,) = children(read_footprint(board).message, BoardGraphicShape)
        placement = placed(board, rotation=90.0)

        commit_footprints(board, [placement])

        (sent,) = children(board.updated[0], BoardGraphicShape)
        assert [at(point(sent.shape, p)) for p in points] == [
            placement.point(at(point(drawn.shape, p))) for p in points
        ]

    def test_moves_each_node_of_a_polygon_and_its_holes(self) -> None:
        outline = kipy_circular_outline((5.0, 1.0), 1.0)
        outline.proto.holes.add().CopyFrom(kipy_rect(4.8, 0.8, 5.2, 1.2).outline.proto)
        shape = kbt.BoardPolygon()
        shape.proto.id.value = "poly"
        shape.layer = BL.BL_F_SilkS
        shape.polygons.append(outline)
        board = footprint_board(part(shape))
        placement = placed(board)

        commit_footprints(board, [placement])

        (sent,) = children(board.updated[0], BoardGraphicShape)
        (polygon,) = sent.shape.polygon.polygons
        (arc,) = polygon.outline.nodes
        assert [at(arc.arc.start), at(arc.arc.mid), at(arc.arc.end)] == [
            placement.point(nm_at(p)) for p in ((6.0, 1.0), (4.0, 1.0), (6.0, 1.0))
        ]
        (hole,) = polygon.holes
        assert [at(n.point) for n in hole.nodes] == [
            placement.point(nm_at(p))
            for p in ((4.8, 0.8), (5.2, 0.8), (5.2, 1.2), (4.8, 1.2))
        ]

    def test_moves_the_footprint_with_its_chains_in_one_commit(
        self, log: list[str]
    ) -> None:
        tracks = l_tracks()
        board = footprint_board(part(), tracks)
        selected = [segment_from_track(t) for t in tracks]
        chain = one_chain(selected, frame=BOARD_FRAME)

        commit_footprints(board, [placed(board)], [(chain, NEW_PATH)], selected)

        assert board.calls == [
            "begin_commit",
            "delete",
            "create",
            "update",
            "push_commit",
            "select",
        ]
        (line,) = [line for line in log if "Committed" in line]
        assert line.rstrip().endswith(
            "': replaced 2 tracks with 3 and moved 1 footprint"
        )

    def test_selects_the_moved_footprint_with_the_new_tracks(self) -> None:
        tracks = l_tracks()
        board = footprint_board(part(), tracks)
        selected = [segment_from_track(t) for t in tracks]
        chain = one_chain(selected, frame=BOARD_FRAME)

        commit_footprints(board, [placed(board)], [(chain, NEW_PATH)], selected)

        assert board.selected_ids() == [*board.assigned_ids, "R1"]

    @pytest.mark.parametrize(
        "now",
        [
            part(angle=90.0),
            part(kipy_text("fab", 5.0, 1.5, layer=BL.BL_F_Fab)),
            kipy_footprint("R1", "R1", position=FP_AT),
            None,
        ],
        ids=["rotated", "a child added", "its pads gone", "deleted"],
    )
    def test_a_footprint_changed_since_reading_refuses_the_commit(
        self, now: kbt.FootprintInstance | None
    ) -> None:
        board = footprint_board(part())
        placement = placed(board)
        board.footprints = [] if now is None else [now]

        with pytest.raises(commit.BoardChangedError, match="footprint R1"):
            commit_footprints(board, [placement])

        assert board.calls == []

    @pytest.mark.parametrize(
        "elsewhere",
        [shifted, rotated_back, moved_pad],
        ids=["position", "angle", "a pad"],
    )
    def test_a_footprint_kicad_places_otherwise_drops_the_commit(
        self, elsewhere: Callable[[FootprintProto], None]
    ) -> None:
        board = footprint_board(part(), answer_update_with=elsewhere)

        with pytest.raises(commit.CreateItemsError, match="R1"):
            commit_footprints(board, [placed(board)])

        assert board.calls == ["begin_commit", "update", "drop_commit"]

    def test_a_refused_update_drops_the_commit(self) -> None:
        board = footprint_board(part(), refuse_update=True)

        with pytest.raises(commit.CreateItemsError, match="updated 0 of 1 items"):
            commit_footprints(board, [placed(board)])

        assert board.calls == ["begin_commit", "update", "drop_commit"]

    def test_a_lost_push_may_have_landed(self) -> None:
        board = footprint_board(part(), push_error=KiCadConnectionError("timed out"))

        with pytest.raises(commit.CommitUncertainError, match="may have landed"):
            commit_footprints(board, [placed(board)])

        assert "drop_commit" not in board.calls
