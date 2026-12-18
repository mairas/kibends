from collections.abc import Callable, Sequence
from typing import cast

import kipy.board_types as kbt
import pytest
from conftest import (
    COMMIT_CALLS,
    CommitBoard,
    FakeKiCad,
    Hop,
    hop,
    in_a_row,
    kipy_pad,
    kipy_track,
    kipy_via,
    nm,
)
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.board.board_types_pb2 import PadType
from kipy.wrapper import Wrapper

from kibends import commit, unhop
from kibends.coords import UserFrame
from kibends.present import unhop_headline
from kibends.run import ScopeKind, Stage
from kibends.unhop import RemovedDetour, UnhopReport

FOUR_LAYERS = (BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_In2_Cu, BL.BL_B_Cu)
GRID_ORIGIN = (1.0, 2.0)
"""mm, away from the page origin, so that printed positions differ from
board positions."""


def bent(name: str, y: float, net: str = "SIG") -> Hop:
    """A hop from (5, y) to (10, y) on B.Cu with a bend between."""
    return hop(name, [(5, y), (7, y + 1), (10, y)], net)


BLOCKER = kipy_track("blocker", "OTHER", (7.5, 23), (7.5, 27))
"""An other-net F.Cu track across where `bent("c", 25)`'s path would land."""


def detour_board(
    *hops: Hop,
    tracks: Sequence[kbt.Track | kbt.ArcTrack] = (),
    vias: Sequence[kbt.Via] = (),
    pads: Sequence[kbt.Pad] = (),
    selection: Sequence[str] = (),
    layers: Sequence[BL.ValueType] = (BL.BL_F_Cu, BL.BL_B_Cu),
) -> CommitBoard:
    """A board of `hops` and the other items, with the ids `selection`
    selected."""
    every_track = [*(t for h in hops for t in h.tracks), *tracks]
    every_via = [*(v for h in hops for v in h.vias), *vias]
    items: list[Wrapper] = [*every_track, *every_via]
    return CommitBoard(
        selection=[i for i in items if cast(kbt.BoardItem, i).id.value in selection],
        tracks=every_track,
        vias=every_via,
        pads=list(pads),
        enabled_layers=list(layers),
        grid_origin=GRID_ORIGIN,
    )


def ids(h: Hop) -> list[str]:
    return [i.id.value for i in (*h.tracks, *h.vias)]


@pytest.fixture
def connect(monkeypatch: pytest.MonkeyPatch) -> Callable[[CommitBoard], CommitBoard]:
    def to(board: CommitBoard) -> CommitBoard:
        def kicad(**_options: object) -> FakeKiCad:
            return FakeKiCad(board)

        monkeypatch.setattr(unhop.kipy, "KiCad", kicad)
        return board

    return to


Connect = Callable[[CommitBoard], CommitBoard]


def removed_pairs(report: UnhopReport) -> list[tuple[str, tuple[float, float]]]:
    return [(r.net, r.vias[0]) for r in report.removed]


class TestRunUnhop:
    def test_removes_a_detour_in_one_commit(self, connect: Connect) -> None:
        h = bent("h", 5)
        board = connect(detour_board(h, selection=ids(h)))
        path = [cast(kbt.Track, t) for t in h.tracks if ".p" in t.id.value]

        report = unhop.run_unhop()

        assert board.calls == COMMIT_CALLS
        (label,) = board.labels
        assert label.startswith("kibends unhop ")
        assert sorted(board.deleted) == ["h.p0", "h.p1", "h.v1", "h.v2"]
        created = [cast(kbt.Track, t) for t in board.created]
        assert [(t.start, t.end, t.width, t.net.name, t.layer) for t in created] == [
            (t.start, t.end, t.width, t.net.name, BL.BL_F_Cu) for t in path
        ]
        assert report == UnhopReport(
            (RemovedDetour("SIG", ((5.0, 5.0), (10.0, 5.0)), "B.Cu", "F.Cu", 2),),
            0,
            ScopeKind.SELECTION,
            UserFrame(GRID_ORIGIN),
        )
        assert (report.committed, report.vias, report.nets) == (True, 2, 1)

    def test_selects_the_moved_tracks_and_the_vias_are_gone(
        self, connect: Connect
    ) -> None:
        h = bent("h", 5)
        board = connect(detour_board(h, selection=ids(h)))

        unhop.run_unhop()

        assert board.selected_ids() == ["h.a1", "h.a2", *board.assigned_ids]
        assert {"h.v1", "h.v2"} <= set(board.deleted)
        assert not any(isinstance(i, kbt.Via) for i in board.selection)

    def test_moved_paths_meet_the_a_tracks_at_the_former_via_centres(
        self, connect: Connect
    ) -> None:
        board = connect(detour_board(bent("h", 5), bent("k", 15, "OTHER")))

        unhop.run_unhop()

        assert sorted(board.deleted) == sorted(
            f"{n}.{i}" for n in "hk" for i in ("p0", "p1", "v1", "v2")
        )
        for net, y in (("SIG", 5), ("OTHER", 15)):
            on_a = {
                point
                for t in board.tracks
                if t.net.name == net and t.layer == BL.BL_F_Cu
                for point in ((t.start.x, t.start.y), (t.end.x, t.end.y))
            }
            moved = [
                t
                for t in board.created
                if isinstance(t, kbt.Track) and t.net.name == net
            ]
            assert all(t.layer == BL.BL_F_Cu for t in moved)
            assert (moved[0].start.x, moved[0].start.y) == (nm(5), nm(y))
            assert (moved[-1].end.x, moved[-1].end.y) == (nm(10), nm(y))
            assert {(nm(5), nm(y)), (nm(10), nm(y))} <= on_a

    def test_tracks_branching_on_a_at_a_via_meet_the_moved_path_there(
        self, connect: Connect
    ) -> None:
        h = bent("h", 5)
        branches = [
            kipy_track("up", "SIG", (10, 5), (10, 0)),
            kipy_track("down", "SIG", (10, 5), (10, 10)),
        ]
        board = connect(detour_board(h, tracks=branches))

        report = unhop.run_unhop()

        assert removed_pairs(report) == [("SIG", (5.0, 5.0))]
        assert sorted(board.deleted) == ["h.p0", "h.p1", "h.v1", "h.v2"]
        centre = (nm(10), nm(5))
        after = [
            t
            for t in (*board.tracks, *board.created)
            if isinstance(t, kbt.Track)
            and t.id.value not in board.deleted
            and centre in ((t.start.x, t.start.y), (t.end.x, t.end.y))
        ]
        assert {t.layer for t in after} == {BL.BL_F_Cu}
        kept = sorted(t.id.value for t in after if t not in board.created)
        assert kept == ["down", "h.a2", "up"]
        [moved] = [t for t in after if t in board.created]
        assert (moved.end.x, moved.end.y) == centre

    def test_a_via_inside_a_pad_on_a_is_removed(self, connect: Connect) -> None:
        h = bent("h", 5)
        pad = kipy_pad("pad", "SIG", 10, 5, pad_type=PadType.PT_SMD)
        board = connect(detour_board(h, pads=[pad]))

        report = unhop.run_unhop()

        assert removed_pairs(report) == [("SIG", (5.0, 5.0))]
        assert sorted(board.deleted) == ["h.p0", "h.p1", "h.v1", "h.v2"]
        moved = [cast(kbt.Track, t) for t in board.created]
        assert {t.layer for t in moved} == {BL.BL_F_Cu}
        assert (moved[-1].end.x, moved[-1].end.y) == (nm(10), nm(5))

    def test_a_via_a_pad_on_b_needs_stays_while_the_path_moves(
        self, connect: Connect
    ) -> None:
        """The pad reaches h.v2's ring on B.Cu only, so h.v2 joins it to
        the moved path's end on F.Cu."""
        pad = kipy_pad("pad", "SIG", 10.5, 5, (BL.BL_B_Cu,))
        board = connect(detour_board(bent("h", 5), pads=[pad]))

        report = unhop.run_unhop()

        assert [r.vias for r in report.removed] == [((5.0, 5.0),)]
        assert sorted(board.deleted) == ["h.p0", "h.p1", "h.v1"]
        assert {cast(kbt.Track, t).layer for t in board.created} == {BL.BL_F_Cu}

    def test_a_branched_hop_is_left_without_reading_the_board(
        self, connect: Connect, log: list[str]
    ) -> None:
        spur = kipy_track("spur", "SIG", (10, 5), (10, 9), layer=BL.BL_B_Cu)
        plain = connect(detour_board(tracks=[spur]))
        unhop.run_unhop()
        board = connect(detour_board(bent("h", 5), tracks=[spur]))

        report = unhop.run_unhop()

        assert (report.removed, report.left) == ((), 1)
        assert unhop_headline(report).startswith("No detours removed; 1 left")
        assert board.calls == []
        assert board.reads == plain.reads
        (line,) = [line for line in log if "Left " in line]
        assert line.startswith("DEBUG")
        assert line.rstrip().endswith("(4.000, 3.000) and (9.000, 3.000): branch")

    def test_a_detour_moves_beside_a_branched_hop(self, connect: Connect) -> None:
        spur = kipy_track("spur", "SIG", (10, 25), (10, 29), layer=BL.BL_B_Cu)
        tee = kipy_track("tee", "SIG", (10, 5), (10, 0))
        board = connect(detour_board(bent("h", 5), bent("c", 25), tracks=[spur, tee]))

        report = unhop.run_unhop()

        assert removed_pairs(report) == [("SIG", (5.0, 5.0))]
        assert report.left == 1
        assert sorted(board.deleted) == ["h.p0", "h.p1", "h.v1", "h.v2"]

    @pytest.mark.parametrize(
        ("xs", "removed"),
        [
            ((5, 10, 18), ["p0", "v0", "v1"]),
            ((5, 10, 18, 23), ["p0", "p2", "v0", "v1", "v2", "v3"]),
        ],
        ids=["two", "three, the outer ones shorter"],
    )
    def test_of_hops_in_a_row_the_shorter_are_removed(
        self, connect: Connect, xs: tuple[float, ...], removed: list[str]
    ) -> None:
        """The middle path of three, the A track of both moved ones, stays
        on F.Cu and meets both where the vias were."""
        board = connect(detour_board(in_a_row(*xs)))

        report = unhop.run_unhop()

        assert report.left == 0
        assert sorted(board.deleted) == removed
        created = [t for t in board.created if isinstance(t, kbt.Track)]
        assert {t.layer for t in created} == {BL.BL_F_Cu}
        assert (created[0].end.x, created[0].end.y) == (nm(10), nm(5))
        assert [(t.start.x, t.end.x) for t in created[1:]] == (
            [(nm(18), nm(23))] if len(xs) > 3 else []
        )

    def test_two_removed_and_one_left_for_clearance(
        self, connect: Connect, log: list[str]
    ) -> None:
        board = connect(
            detour_board(
                bent("h", 5), bent("k", 15, "OTHER"), bent("c", 25), tracks=[BLOCKER]
            )
        )

        report = unhop.run_unhop()

        assert board.calls.count("push_commit") == 1
        assert removed_pairs(report) == [("SIG", (5.0, 5.0)), ("OTHER", (5.0, 15.0))]
        assert report.left == 1
        assert not any(i.startswith("c.") for i in board.deleted)
        (line,) = [line for line in log if "c.v1" in line or "(4.000, 23.000)" in line]
        assert line.startswith("DEBUG")
        assert "SIG" in line and "clearance" in line
        assert "(4.000, 23.000)" in line and "(9.000, 23.000)" in line

    def test_no_detours_commits_nothing(self, connect: Connect) -> None:
        track = kipy_track("t", "SIG", (0, 0), (5, 0))
        board = connect(detour_board(tracks=[track]))
        stages: list[Stage] = []

        report = unhop.run_unhop(on_stage=stages.append)

        assert report == UnhopReport((), 0, ScopeKind.BOARD, UserFrame(GRID_ORIGIN))
        assert not report.committed
        assert board.calls == []
        assert stages == [Stage.READING]
        assert board.reads["get_zones"] == 0

    def test_only_left_detours_commit_nothing(self, connect: Connect) -> None:
        board = connect(detour_board(bent("c", 25), tracks=[BLOCKER]))

        report = unhop.run_unhop()

        assert (report.removed, report.left) == ((), 1)
        assert board.calls == []

    def test_reports_reading_then_committing(self, connect: Connect) -> None:
        connect(detour_board(bent("h", 5)))
        stages: list[Stage] = []

        unhop.run_unhop(on_stage=stages.append)

        assert stages == [Stage.READING, Stage.COMMITTING]

    def test_a_whole_board_run_selects_nothing(self, connect: Connect) -> None:
        board = connect(detour_board(bent("h", 5)))

        report = unhop.run_unhop()

        assert report.scope is ScopeKind.BOARD
        assert board.calls == [c for c in COMMIT_CALLS if c != "select"]

    def test_a_whole_board_run_reads_only_the_detours_vias(
        self, connect: Connect
    ) -> None:
        """Contacts and zones are read for the found detours' vias alone,
        and the tracks are fetched once, so the reads do not grow with the
        board's other vias. A GND via's contacts would cost the pad shapes
        of its net on In1.Cu, which the read of F.Cu and B.Cu leaves out."""

        def board(stitching: int) -> CommitBoard:
            return detour_board(
                bent("h", 5),
                vias=[kipy_via(f"g{k}", "GND", 20, 40) for k in range(stitching)],
                pads=[
                    kipy_pad(
                        "gp",
                        "GND",
                        20,
                        40,
                        layers=FOUR_LAYERS,
                        pad_type=PadType.PT_PTH,
                        drill=0.3,
                    )
                ],
                layers=FOUR_LAYERS,
            )

        alone = connect(board(0))
        unhop.run_unhop()
        stitched = connect(board(10))
        unhop.run_unhop()

        assert stitched.reads == alone.reads
        assert stitched.reads["get_tracks"] == 1

    def test_a_partly_selected_detour_is_left(self, connect: Connect) -> None:
        h = bent("h", 5)
        board = connect(detour_board(h, selection=["h.v1", "h.v2", "h.p0"]))

        report = unhop.run_unhop()

        assert (report.removed, report.left) == ((), 1)
        assert board.calls == []

    def test_a_path_track_changed_after_the_read_refuses_the_commit(
        self, connect: Connect
    ) -> None:
        board = connect(detour_board(bent("h", 5)))

        def change(stage: Stage) -> None:
            if stage is Stage.COMMITTING:
                board.tracks[2].locked = True

        with pytest.raises(commit.BoardChangedError, match=r"h\.p0"):
            unhop.run_unhop(on_stage=change)

        assert board.calls == []

    def test_a_selection_of_no_tracks_or_vias_is_refused(
        self, connect: Connect
    ) -> None:
        pad = kipy_pad("pad", "SIG", 0, 0)
        board = connect(detour_board(bent("h", 5), pads=[pad]))
        board.selection = [pad]

        with pytest.raises(unhop.SelectionError, match="no tracks or vias"):
            unhop.run_unhop()

        assert board.calls == []
