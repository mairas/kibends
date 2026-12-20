from collections.abc import Collection, Sequence
from dataclasses import replace
from itertools import pairwise
from typing import cast

import kipy.board
import kipy.board_types as kbt
import pytest
from conftest import (
    HOLDERS,
    FakeBoard,
    Hop,
    holding,
    hop,
    in_a_row,
    kipy_arc,
    kipy_copper_zone,
    kipy_pad,
    kipy_rect,
    kipy_segment,
    kipy_text,
    kipy_track,
    kipy_via,
)
from kipy.geometry import PolygonWithHoles
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.board.board_types_pb2 import PadType

from kibends import detours
from kibends.detours import Detour, Found, Judged, Reason
from kibends.obstacles import EDGE_CLEARANCE, HOLE_CLEARANCE, HOLE_TO_HOLE
from kibends.rules import Clearances
from kibends.snapshot import (
    BoardSnapshot,
    arc_from_kipy,
    read_vias,
    segment_from_track,
)

F, IN1, IN2, B = BL.BL_F_Cu, BL.BL_In1_Cu, BL.BL_In2_Cu, BL.BL_B_Cu
FOUR_LAYERS = [F, IN1, IN2, B]
WIDTH = 0.25
CLEARANCE = 0.2
"""FakeBoard's Default netclass clearance, mm."""
CLEARANCES = Clearances(EDGE_CLEARANCE, HOLE_CLEARANCE, HOLE_TO_HOLE)


def straight(name: str = "h", y: float = 5.0, net: str = "SIG") -> Hop:
    """A hop from (5, y) to (10, y) on B.Cu, one path track."""
    return hop(name, [(5, y), (10, y)], net)


def board_of(
    *hops: Hop,
    tracks: Sequence[kbt.Track | kbt.ArcTrack] = (),
    vias: Sequence[kbt.Via] = (),
    pads: Sequence[kbt.Pad] = (),
    shapes: Sequence[kbt.BoardShape] = (),
    zones: Sequence[kbt.Zone] = (),
    layers: Sequence[BL.ValueType] = (F, B),
) -> FakeBoard:
    return FakeBoard(
        tracks=[*(t for h in hops for t in h.tracks), *tracks],
        vias=[*(v for h in hops for v in h.vias), *vias],
        pads=list(pads),
        shapes=list(shapes),
        zones=list(zones),
        enabled_layers=list(layers),
    )


def board(fake: FakeBoard) -> kipy.board.Board:
    return cast(kipy.board.Board, fake)


def find(fake: FakeBoard, selected: Collection[str] | None = None) -> Found:
    """`detours.find` over every track, arc and via of `fake`."""
    return detours.find(
        [segment_from_track(t) for t in fake.tracks if isinstance(t, kbt.Track)],
        [arc_from_kipy(a) for a in fake.tracks if isinstance(a, kbt.ArcTrack)],
        read_vias(board(fake)),
        selected,
    )


def judge(
    fake: FakeBoard,
    selected: Collection[str] | None = None,
    *,
    grouped: Collection[str] = frozenset(),
    clearances: Clearances = CLEARANCES,
) -> Judged:
    """`detours.judge` over `find`'s detours and a read of their layers."""
    return judge_found(
        fake, find(fake, selected), grouped=grouped, clearances=clearances
    )


def judge_found(
    fake: FakeBoard,
    found: Found,
    *,
    grouped: Collection[str] = frozenset(),
    clearances: Clearances = CLEARANCES,
) -> Judged:
    snapshot = BoardSnapshot.read(
        board(fake), found.layers, found.vias, moved_tracks=found.moved_tracks
    )
    nets = frozenset(n.name for n in fake.get_nets())
    return detours.judge(
        found, snapshot, nets=nets, grouped=grouped, clearances=clearances
    )


def pair(detour: Detour) -> tuple[str, str]:
    return detour.vias[0].id, detour.vias[1].id


def moved(judged: Judged) -> list[tuple[str, str]]:
    return [pair(d) for d in judged.moved]


def left(judged: Judged) -> list[tuple[tuple[str, str], Reason]]:
    return [(pair(d), reason) for d, reason in judged.left]


def kept(judged: Judged) -> list[set[str]]:
    """The ids of the vias each moved detour keeps."""
    return [set(d.kept) for d in judged.moved]


def outcome(
    judged: Judged,
) -> tuple[list[tuple[str, str]], list[tuple[tuple[str, str], Reason]]]:
    return moved(judged), left(judged)


HOP = ("h.v1", "h.v2")
NOTHING: tuple[list[tuple[str, str]], list[tuple[tuple[str, str], Reason]]] = ([], [])


def left_for(reason: Reason) -> tuple[list[tuple[str, str]], list[object]]:
    return [], [(HOP, reason)]


def tee(name: str = "tee", at: tuple[float, float] = (10, 5)) -> kbt.Track:
    """An F.Cu track of SIG from `at`, by default `straight()`'s second
    via, up to y = 0."""
    return kipy_track(name, "SIG", at, (at[0], 0))


def joined(detour: Detour) -> list[set[str]]:
    """The ids of the A tracks at each of `detour`'s vias."""
    return [{j.id for j in js} for js in detour.joins]


SPUR = kipy_track("spur", "SIG", (10, 5), (10, 9), layer=B)
"""A B.Cu track of SIG from `straight()`'s second via."""
SPUR_AT_W = kipy_track("spur_w", "SIG", (5, 10), (1, 10), layer=B)
"""A B.Cu track of SIG from `two_paths()`'s via w."""


def two_paths() -> FakeBoard:
    """`straight()` and a second B.Cu path from its first via, down to a
    via `w` back to F.Cu."""
    return board_of(
        straight(),
        tracks=[
            kipy_track("q", "SIG", (5, 5), (5, 10), layer=B),
            kipy_track("wa", "SIG", (5, 10), (5, 15)),
        ],
        vias=[kipy_via("w", "SIG", 5, 10)],
    )


def two_hops() -> FakeBoard:
    """F, B, F, B, F: vias v0 to v3 along y = 5, each path 5 mm."""
    return board_of(in_a_row(5, 10, 15, 20))


def after(fake: FakeBoard, judged: Judged) -> Found:
    """`detours.find` over the whole of `fake` as the run leaves it: each
    moved path on its A layer, the deleted vias gone."""
    to_layer = {p.id: d.to_layer for d in judged.moved for p in d.path}
    deleted = {v.id for d in judged.moved for v in d.deleted}
    segments = [segment_from_track(t) for t in fake.tracks if isinstance(t, kbt.Track)]
    return detours.find(
        [replace(s, layer=to_layer.get(s.id, s.layer)) for s in segments],
        [arc_from_kipy(a) for a in fake.tracks if isinstance(a, kbt.ArcTrack)],
        [v for v in read_vias(board(fake)) if v.id not in deleted],
    )


def hops_back(fake: FakeBoard, judged: Judged) -> list[tuple[str, str]]:
    """The hops on `fake` after the run that hold a moved track, which the
    next run would move back."""
    moved_ids = {p.id for d in judged.moved for p in d.path}
    return [pair(d) for d in after(fake, judged).detours if d.path_ids & moved_ids]


class TestFind:
    def test_one_track_between_two_vias_is_a_detour_back_to_f(self) -> None:
        found = find(board_of(straight()))

        [detour] = found.detours
        assert pair(detour) == HOP
        assert (detour.layer, detour.to_layer, detour.net) == ("B.Cu", "F.Cu", "SIG")
        assert [p.id for p in detour.path] == ["h.p0"]
        assert [[j.id for j in js] for js in detour.joins] == [["h.a1"], ["h.a2"]]

    def test_a_long_path_of_mixed_widths_is_one_detour(self) -> None:
        points = [(5.0 + 1.6 * k, 5.0 + (k % 2) * 0.4) for k in range(11)]
        long = hop("h", points, widths=(0.25, 0.4, 0.3))

        [detour] = find(board_of(long)).detours

        assert [p.id for p in detour.path] == [f"h.p{k}" for k in range(10)]
        assert {p.width for p in detour.path} == {250_000, 400_000, 300_000}

    def test_it_is_found_once_from_both_vias(self) -> None:
        fake = board_of(straight())

        assert [pair(d) for d in find(fake).detours] == [HOP]
        assert [pair(d) for d in find(fake, {"h.v1", "h.v2", "h.p0"}).detours] == [HOP]

    def test_its_path_runs_from_the_smaller_via_id(self) -> None:
        backwards = hop("h", [(10, 5), (7, 6), (5, 5)])
        for via, name in zip(backwards.vias, ("h.v2", "h.v1"), strict=True):
            via.proto.id.value = name

        [detour] = find(board_of(backwards)).detours

        assert pair(detour) == HOP
        assert [p.id for p in detour.path] == ["h.p1", "h.p0"]
        assert [[j.id for j in js] for js in detour.joins] == [["h.a2"], ["h.a1"]]

    def test_an_inner_layer_path_is_not_a_detour(self) -> None:
        inner = hop("h", [(5, 5), (10, 5)], layer=IN1)

        assert find(board_of(inner, layers=FOUR_LAYERS)).detours == ()

    def test_a_via_that_does_not_span_the_path_layer_is_not_one(self) -> None:
        blind = straight()
        blind.vias[0].padstack.drill.end_layer = IN1

        assert find(board_of(blind, layers=FOUR_LAYERS)).detours == ()

    def test_vias_joined_on_different_layers_are_not_one(self) -> None:
        split = straight()
        split.tracks[1].layer = IN1

        assert find(board_of(split, layers=FOUR_LAYERS)).detours == ()

    def test_a_branching_path_is_not_one(self) -> None:
        bent = hop("h", [(5, 5), (7.5, 6), (10, 5)])
        branch = kipy_track("branch", "SIG", (7.5, 6), (7.5, 9), layer=B)

        assert find(board_of(bent, tracks=[branch])).detours == ()

    def test_a_via_at_a_joint_is_not_one(self) -> None:
        bent = hop("h", [(5, 5), (7.5, 6), (10, 5)])
        joint = kipy_via("joint", "SIG", 7.5, 6)

        assert find(board_of(bent, vias=[joint])).detours == ()

    def test_a_path_short_of_the_via_centre_is_not_one(self) -> None:
        short = hop("h", [(5.1, 5), (10, 5)])
        short.vias[0].position = kipy_via("x", "SIG", 5, 5).position
        short.tracks[0].end = short.vias[0].position

        assert find(board_of(short)).detours == ()

    def test_a_via_with_two_tracks_on_the_other_layer_is_one(self) -> None:
        [detour] = find(board_of(straight(), tracks=[tee()])).detours

        assert pair(detour) == HOP
        assert joined(detour) == [{"h.a1"}, {"h.a2", "tee"}]

    def test_a_path_looping_back_to_its_via_is_not_one(self) -> None:
        loop = hop("h", [(5, 5), (7, 7), (9, 5), (5, 5)])

        assert find(board_of(loop)).detours == ()

    def test_one_track_joining_both_vias_on_the_other_layer_is_not_one(self) -> None:
        both = Hop(
            [
                kipy_track("h.a", "SIG", (5, 5), (10, 5), layer=F),
                kipy_track("h.p0", "SIG", (5, 5), (10, 5), layer=B),
            ],
            straight().vias,
        )

        assert find(board_of(both)).detours == ()
        assert find(board_of(both, tracks=[tee(at=(5, 5))])).detours == ()

    def test_two_hops_in_a_row_are_all_judged(self) -> None:
        found = find(two_hops())

        assert [(pair(d), d.layer) for d in found.detours] == [
            (("v0", "v1"), "B.Cu"),
            (("v1", "v2"), "F.Cu"),
            (("v2", "v3"), "B.Cu"),
        ]
        assert found.moved_tracks == ["p0", "p1", "p2"]

    def test_two_paths_on_one_layer_from_a_via_are_both_found(self) -> None:
        found = find(two_paths())

        assert [pair(d) for d in found.detours] == [HOP, ("h.v1", "w")]

    def test_a_hop_whose_via_holds_another_track_end_is_found(self) -> None:
        # The F.Cu hop's v1 holds the tee, which stays on F.Cu there.
        fake = two_hops()
        fake.tracks.append(tee(at=(10, 5)))

        found = find(fake)

        assert [pair(d) for d in found.detours] == [
            ("v0", "v1"),
            ("v1", "v2"),
            ("v2", "v3"),
        ]

    def test_a_track_on_the_path_layer_at_a_via_is_read_with_it(self) -> None:
        found = find(board_of(straight(), tracks=[SPUR]))

        assert [pair(d) for d in found.detours] == [HOP]
        assert [v.id for v in found.vias] == ["h.v1", "h.v2"]

    def test_a_selection_run_starts_from_selected_vias_and_tracks(self) -> None:
        fake = board_of(straight())

        assert find(fake, {"other"}).detours == ()
        assert [pair(d) for d in find(fake, {"h.v2"}).detours] == [HOP]
        assert [pair(d) for d in find(fake, {"h.p0"}).detours] == [HOP]

    def test_the_read_covers_both_layers_the_vias_and_the_path(self) -> None:
        found = find(board_of(straight()))

        assert sorted(found.layers) == ["B.Cu", "F.Cu"]
        assert [v.id for v in found.vias] == ["h.v1", "h.v2"]
        assert found.moved_tracks == ["h.p0"]


class TestJudge:
    def test_a_clear_detour_moves(self) -> None:
        assert outcome(judge(board_of(straight()))) == ([HOP], [])

    def test_a_long_path_of_mixed_widths_moves(self) -> None:
        points = [(5.0 + 1.6 * k, 5.0 + (k % 2) * 0.4) for k in range(11)]
        long = hop("h", points, widths=(0.25, 0.4, 0.3))

        assert outcome(judge(board_of(long))) == ([HOP], [])

    @pytest.mark.parametrize(
        "extra",
        [
            [tee()],
            [
                tee(),
                kipy_track("down", "SIG", (10, 5), (10, 10)),
                kipy_track("back", "SIG", (10, 5), (7, 9)),
            ],
            [tee(), tee("first", (5, 5))],
        ],
        ids=["tee", "star", "tee at each via"],
    )
    def test_a_via_joining_several_tracks_on_the_other_layer_moves(
        self, extra: list[kbt.Track]
    ) -> None:
        assert outcome(judge(board_of(straight(), tracks=extra))) == ([HOP], [])

    @pytest.mark.parametrize(
        ("selected", "moves"),
        [({"h.v1", "h.p0"}, False), ({"h.v1", "h.v2", "h.p0"}, True)],
        ids=["one via", "both vias and the path"],
    )
    def test_a_selection_need_not_hold_the_other_layers_tracks(
        self, selected: set[str], moves: bool
    ) -> None:
        judged = judge(board_of(straight(), tracks=[tee()]), selected)

        assert outcome(judged) == (
            ([HOP], []) if moves else left_for(Reason.PARTLY_SELECTED)
        )

    def test_a_track_off_a_ring_meeting_another_of_its_a_tracks_is_exempt(
        self,
    ) -> None:
        # It reaches h.v2's ring and meets the tee's copper, not h.a2's.
        near = kipy_track("near", "SIG", (9.8, 4.7), (9.8, 1))

        judged = judge(board_of(straight(), tracks=[tee(), near]))

        assert outcome(judged) == ([HOP], [])

    @pytest.mark.parametrize(
        ("extra", "layers"),
        [
            (SPUR, (F, B)),
            (kipy_track("inner", "SIG", (10, 5), (10, 0), layer=IN1), FOUR_LAYERS),
        ],
        ids=["on the path's layer", "on a third layer"],
    )
    def test_a_track_at_a_via_not_on_the_other_layer_keeps_that_via(
        self, extra: kbt.Track, layers: Sequence[BL.ValueType]
    ) -> None:
        fake = board_of(straight(), tracks=[extra], layers=layers)

        judged = judge(fake)

        assert outcome(judged) == ([HOP], [])
        assert kept(judged) == [{"h.v2"}]
        assert hops_back(fake, judged) == []

    @pytest.mark.parametrize(
        "first",
        [
            kipy_track("spur1", "SIG", (5, 5), (5, 9), layer=B),
            kipy_track("inner", "SIG", (5, 5), (5, 0), layer=IN1),
        ],
        ids=["on the path's layer", "on a third layer"],
    )
    def test_tracks_that_need_both_vias_make_it_none(self, first: kbt.Track) -> None:
        fake = board_of(straight(), tracks=[first, SPUR], layers=FOUR_LAYERS)

        assert outcome(judge(fake)) == NOTHING

    @pytest.mark.parametrize(
        ("selected", "moves"),
        [({"h.v1", "h.v2", "h.p0"}, True), ({"h.v1"}, False)],
        ids=["whole", "partly"],
    )
    def test_a_selected_hop_with_a_track_at_a_via_moves_when_whole(
        self, selected: set[str], moves: bool
    ) -> None:
        judged = judge(board_of(straight(), tracks=[SPUR]), selected)

        assert outcome(judged) == (
            ([HOP], []) if moves else left_for(Reason.PARTLY_SELECTED)
        )

    def test_hops_beside_one_holding_a_tee_move_and_take_its_vias(self) -> None:
        """v1 holds the tee on F.Cu, which v1 to v2 needs it for, but v0
        to v1 moves first and joins the tee on F.Cu there."""
        fake = two_hops()
        fake.tracks.append(tee(at=(10, 5)))

        judged = judge(fake)

        assert outcome(judged) == ([("v0", "v1"), ("v2", "v3")], [])
        assert kept(judged) == [set(), set()]
        assert hops_back(fake, judged) == []

    def test_a_hop_whose_ends_both_continue_before_the_run_is_left(
        self,
    ) -> None:
        """v3 holds a third-layer end, so v2 to v3 would keep it, and its
        end at v2 walks on F.Cu along p1 to v1, which holds p0 on B.Cu.
        Moving v0 to v1 deletes v1 in the same run, which the walk does
        not count on, so a second run moves v2 to v3."""
        fake = two_hops()
        fake.enabled_layers = FOUR_LAYERS
        fake.tracks += [
            tee(at=(10, 5)),
            kipy_track("in1", "SIG", (20, 5), (20, 9), layer=IN1),
        ]

        judged = judge(fake)

        assert outcome(judged) == (
            [("v0", "v1")],
            [(("v2", "v3"), Reason.BOTH_ENDS_CONTINUE)],
        )
        assert hops_back(fake, judged) == []

    def test_of_a_detour_and_a_hop_on_its_a_track_one_moves(self) -> None:
        """h's A track h.a2 runs to a via whose T on B makes it a hop
        too, so the two share h.v2 (docs/unhop.md, Several hops in a row).
        Both paths are 5 mm long, so h moves, by its vias' ids, and
        deletes h.v2. Selecting h whole moves it too."""
        fake = board_of(
            straight(),
            tracks=[
                kipy_track("t1", "SIG", (15, 5), (15, 0), layer=B),
                kipy_track("t2", "SIG", (15, 5), (15, 10), layer=B),
            ],
            vias=[kipy_via("v3", "SIG", 15, 5)],
        )

        assert outcome(judge(fake)) == ([HOP], [])
        assert outcome(judge(fake, {"h.v1", "h.v2", "h.p0"})) == ([HOP], [])

    def test_two_paths_from_one_via_both_move_and_delete_it(self) -> None:
        fake = two_paths()

        judged = judge(fake)

        assert outcome(judged) == ([HOP, ("h.v1", "w")], [])
        assert kept(judged) == [set(), set()]
        assert hops_back(fake, judged) == []

    @pytest.mark.parametrize("q_length", [4, 5], ids=["shorter", "of one length"])
    def test_two_paths_from_one_via_move_whichever_is_weighed_first(
        self, q_length: float
    ) -> None:
        """A spur keeps h.v2. Weighed first, h finds h.v1 kept by q, not
        taken yet, so both its vias stay; weighed again once q is taken, it
        moves too and h.v1 goes."""
        fake = two_paths()
        fake.tracks.append(SPUR)
        q, wa = fake.tracks[-3], fake.tracks[-2]
        q.end = wa.start = kipy_via("w", "SIG", 5, 5 + q_length).position
        fake.vias[-1].position = q.end

        judged = judge(fake)

        assert outcome(judged) == ([HOP, ("h.v1", "w")], [])
        assert kept(judged) == [{"h.v2"}, set()]
        assert hops_back(fake, judged) == []

    @pytest.mark.parametrize("q_length", [4, 6], ids=["shorter", "longer"])
    def test_two_paths_from_one_via_move_where_one_alone_would_not(
        self, q_length: float
    ) -> None:
        """h.a2 walks to x2, which holds an In1.Cu track. Weighed first, h
        finds h.v1 kept by q, not taken yet, so both its ends continue;
        weighed again once q is taken, it moves too and h.v1 goes."""
        w = kipy_via("w", "SIG", 5, 5 + q_length)
        fake = board_of(
            straight(),
            tracks=[
                kipy_track("q", "SIG", (5, 5), (5, 5 + q_length), layer=B),
                kipy_track("wa", "SIG", (5, 5 + q_length), (5, 10 + q_length)),
                *INNER_AT_X2,
            ],
            vias=[w, kipy_via("x2", "SIG", 15, 5)],
            layers=FOUR_LAYERS,
        )

        judged = judge(fake)

        assert outcome(judged) == ([HOP, ("h.v1", "w")], [])
        assert hops_back(fake, judged) == []

    def test_two_paths_from_one_via_with_both_far_vias_kept_move_together(
        self,
    ) -> None:
        """Spurs keep h.v2 and w. Weighed alone, each finds h.v1 kept by
        the other's path, so both its vias stay; weighed together, both
        move and delete h.v1."""
        fake = two_paths()
        fake.tracks += [SPUR, SPUR_AT_W]

        judged = judge(fake)

        assert outcome(judged) == ([HOP, ("h.v1", "w")], [])
        assert kept(judged) == [{"h.v2"}, {"w"}]
        assert hops_back(fake, judged) == []

    def test_two_paths_from_one_via_whose_ends_continue_move_together(
        self,
    ) -> None:
        """A spur keeps h.v2, and wa walks to y, which holds an In1.Cu
        track. Weighed alone, h keeps both its vias and the other's ends
        both continue; weighed together, both move and delete h.v1."""
        fake = two_paths()
        fake.enabled_layers = FOUR_LAYERS
        fake.tracks += [SPUR, kipy_track("yi", "SIG", (5, 15), (0, 15), layer=IN1)]
        fake.vias.append(kipy_via("y", "SIG", 5, 15))

        judged = judge(fake)

        assert outcome(judged) == ([HOP, ("h.v1", "w")], [])
        assert kept(judged) == [{"h.v2"}, set()]
        assert hops_back(fake, judged) == []

    def test_a_straight_route_through_a_via_dropping_to_b_moves_to_b(
        self,
    ) -> None:
        """An F.Cu route runs through v0, v1 and v2, each of which drops
        to B.Cu. The F.Cu tracks beyond v0 and v2 keep them, so each path
        alone keeps both its vias; together they move to B.Cu and delete
        v1."""
        fake = board_of(
            tracks=[
                kipy_track("f0", "SIG", (0, 5), (5, 5)),
                kipy_track("p0", "SIG", (5, 5), (10, 5)),
                kipy_track("p1", "SIG", (10, 5), (15, 5)),
                kipy_track("f2", "SIG", (15, 5), (20, 5)),
                *(
                    kipy_track(f"b{k}", "SIG", (x, 5), (x, 10), layer=B)
                    for k, x in enumerate((5, 10, 15))
                ),
            ],
            vias=[kipy_via(f"v{k}", "SIG", x, 5) for k, x in enumerate((5, 10, 15))],
        )

        judged = judge(fake)

        assert outcome(judged) == ([("v0", "v1"), ("v1", "v2")], [])
        assert kept(judged) == [{"v0"}, {"v2"}]
        assert hops_back(fake, judged) == []

    def test_of_two_paths_from_one_via_one_left_lists_the_other_kept(
        self,
    ) -> None:
        """As with spurs at both far vias, but h's path would land across x
        on F.Cu. The other keeps both its vias then, and is listed."""
        fake = two_paths()
        fake.tracks += [SPUR, SPUR_AT_W, kipy_track("x", "PWR", (7.5, 0), (7.5, 10))]

        judged = judge(fake)

        assert outcome(judged) == (
            [],
            [(HOP, Reason.CLEARANCE), (("h.v1", "w"), Reason.BOTH_VIAS_STAY)],
        )
        assert [pair(d) for d in after(fake, judged).detours] == [HOP, ("h.v1", "w")]

    def test_of_two_paths_from_one_via_one_left_keeps_it(self) -> None:
        """h's path would land across x on F.Cu. The other moves, and h.v1
        joins h's path on B.Cu to it, so h is still a detour and listed."""
        fake = two_paths()
        fake.tracks.append(kipy_track("x", "PWR", (7.5, 0), (7.5, 10)))

        judged = judge(fake)

        assert outcome(judged) == ([("h.v1", "w")], [(HOP, Reason.CLEARANCE)])
        assert kept(judged) == [{"h.v1"}]
        assert hops_back(fake, judged) == []

    def test_selecting_one_of_two_paths_from_a_via_moves_it_and_keeps_the_via(
        self,
    ) -> None:
        fake = two_paths()

        judged = judge(fake, {"h.v1", "h.v2", "h.p0"})

        assert outcome(judged) == ([HOP], [(("h.v1", "w"), Reason.PARTLY_SELECTED)])
        assert kept(judged) == [{"h.v1"}]
        assert hops_back(fake, judged) == []

    def test_a_board_without_detours_gives_nothing(self) -> None:
        plain = kipy_track("t", "SIG", (0, 5), (10, 5))

        assert outcome(judge(board_of(tracks=[plain], vias=straight().vias))) == NOTHING

    def test_the_short_case_with_overlapping_rings_moves(self) -> None:
        """Each via is the other's contact, and v1's A track reaches v2's
        ring."""
        short = hop("h", [(5, 5), (5.52, 5)], widths=(0.52,), join_width=0.52)

        assert outcome(judge(board_of(short))) == ([HOP], [])

    def test_short_first_segments_touching_the_ring_still_move(self) -> None:
        short = hop("h", [(5, 5), (5.1, 5), (10, 5)])
        short.tracks[0].start = kipy_via("x", "SIG", 4.9, 5).position
        extension = kipy_track("h.a0", "SIG", (0, 5), (4.9, 5))

        assert outcome(judge(board_of(short, tracks=[extension]))) == ([HOP], [])

    def test_a_path_holding_an_arc_is_left(self) -> None:
        arced = straight()
        arced.tracks[2] = kipy_arc("h.p0", "SIG", (5, 5), (7.5, 6), (10, 5), layer=B)

        assert outcome(judge(board_of(arced))) == left_for(Reason.ARC)

    @pytest.mark.parametrize(
        "other",
        [
            kipy_track("tee", "SIG", (7.5, 8), (7.5, 5), layer=B),
            kipy_pad("pad", "SIG", 7.5, 5.2, layers=(B,)),
            kipy_segment((7.5, 4), (7.5, 6), layer=B, width=0.2, net="SIG"),
            kipy_via("via", "SIG", 7.5, 5.3),
        ],
        ids=["track ending inside it", "pad", "copper shape", "via"],
    )
    def test_copper_of_its_net_touching_the_path_makes_it_none(
        self, other: kbt.Track | kbt.Pad | kbt.BoardSegment | kbt.Via
    ) -> None:
        h = straight()
        match other:
            case kbt.Track():
                fake = board_of(h, tracks=[other])
            case kbt.Pad():
                fake = board_of(h, pads=[other])
            case kbt.BoardSegment():
                fake = board_of(h, shapes=[other])
            case kbt.Via():
                fake = board_of(h, vias=[other])

        assert outcome(judge(fake)) == NOTHING

    def test_copper_text_touching_a_path_of_no_net_does_not_count(self) -> None:
        # KiCad's DRC counts copper text as sharing no net.
        fake = board_of(straight(net=""))
        fake.texts = [kipy_text("LOGO", 7.5, 5.5, layer=B)]

        assert outcome(judge(fake)) == ([HOP], [])

    def test_a_pad_on_a_joint_makes_it_none(self) -> None:
        bent = hop("h", [(5, 5), (7.5, 6), (10, 5)])
        pad = kipy_pad("pad", "SIG", 7.5, 6, layers=(B,))

        assert outcome(judge(board_of(bent, pads=[pad]))) == NOTHING

    def test_copper_of_another_net_touching_the_path_does_not_count(self) -> None:
        pad = kipy_pad("pad", "PWR", 7.5, 5.2, layers=(B,))

        assert outcome(judge(board_of(straight(), pads=[pad]))) == ([HOP], [])

    def test_a_track_touching_a_ring_off_its_centre_keeps_that_via(self) -> None:
        near = kipy_track("near", "SIG", (5, 8), (5, 5.4))

        judged = judge(board_of(straight(), tracks=[near]))

        assert outcome(judged) == ([HOP], [])
        assert kept(judged) == [{"h.v1"}]

    @pytest.mark.parametrize(
        "pads",
        [
            [kipy_pad("pad", "SIG", 10, 5)],
            [kipy_pad("pad1", "SIG", 5, 5), kipy_pad("pad2", "SIG", 10, 5)],
            # Off the path on B, it reaches h.v2's ring there and h.a2 on F.
            [kipy_pad("pad", "SIG", 10.5, 5, (F, B), pad_type=PadType.PT_PTH)],
        ],
        ids=["smd at a via", "smd at each via", "through hole beside a via"],
    )
    def test_a_pad_meeting_a_vias_a_track_does_not_keep_it(
        self, pads: list[kbt.Pad]
    ) -> None:
        judged = judge(board_of(straight(), pads=pads))

        assert outcome(judged) == ([HOP], [])
        assert kept(judged) == [set()]

    def test_a_pad_meeting_the_moved_path_does_not_keep_a_via(self) -> None:
        """It reaches h.v2's ring on F and lies across the path's line,
        but stops short of h.a2, which starts on h.v2's centre."""
        pad = kipy_pad("pad", "SIG", 9.5, 5)

        judged = judge(board_of(straight(), pads=[pad]))

        assert outcome(judged) == ([HOP], [])
        assert kept(judged) == [set()]

    @pytest.mark.parametrize(
        "pad",
        [
            # It reaches h.v2's ring on B, beyond the path's end.
            kipy_pad("pad", "SIG", 10.5, 5, (B,)),
            # It reaches h.v2's ring on F, but not h.a2 along y = 5.
            kipy_pad("pad", "SIG", 10, 5.5),
        ],
        ids=["on the path's layer only", "on a beside its a track"],
    )
    def test_a_pad_at_a_via_meeting_none_of_its_a_tracks_keeps_that_via(
        self, pad: kbt.Pad
    ) -> None:
        judged = judge(board_of(straight(), pads=[pad]))

        assert outcome(judged) == ([HOP], [])
        assert kept(judged) == [{"h.v2"}]

    def test_copper_that_needs_both_vias_makes_it_none(self) -> None:
        pads = [
            kipy_pad("pad1", "SIG", 4.5, 5, (B,)),
            kipy_pad("pad2", "SIG", 10.5, 5, (B,)),
        ]

        assert outcome(judge(board_of(straight(), pads=pads))) == NOTHING

    @pytest.mark.parametrize("by", HOLDERS)
    def test_a_zone_of_its_net_reaching_a_via_leaves_it(self, by: str) -> None:
        zone = kipy_copper_zone("z", "SIG", kipy_rect(9.8, 5.2, 12, 8), [F])

        assert outcome(judge(holding(board_of(straight()), by, zone))) == left_for(
            Reason.ZONE
        )

    @pytest.mark.parametrize("by", HOLDERS)
    def test_a_zone_of_its_net_meeting_the_path_leaves_it(self, by: str) -> None:
        zone = kipy_copper_zone("z", "SIG", kipy_rect(7, 5, 8, 8), [B])

        assert outcome(judge(holding(board_of(straight()), by, zone))) == left_for(
            Reason.ZONE
        )

    @pytest.mark.parametrize(
        ("outline", "layer"),
        [(kipy_rect(9.8, 5.2, 12, 8), F), (kipy_rect(7, 5, 8, 8), B)],
        ids=["reaching a via", "meeting the path"],
    )
    def test_a_zone_of_no_net_leaves_no_detour_of_no_net(
        self, outline: PolygonWithHoles, layer: BL.ValueType
    ) -> None:
        # KiCad's fill of a zone with no net connects nothing.
        zone = kipy_copper_zone("z", "", outline, [layer])

        judged = judge(board_of(straight(net=""), zones=[zone]))

        assert outcome(judged) == ([HOP], [])

    def test_another_nets_zone_where_the_path_lands_does_not_leave_it(
        self,
    ) -> None:
        zone = kipy_copper_zone("z", "PWR", kipy_rect(7, 5, 8, 8), [F])

        assert outcome(judge(board_of(straight(), zones=[zone]))) == ([HOP], [])

    @pytest.mark.parametrize("item", ["h.v1", "h.p0"])
    def test_a_locked_via_or_path_track_leaves_it(self, item: str) -> None:
        h = straight()
        for i in [*h.vias, *h.tracks]:
            if i.id.value == item:
                i.locked = True

        assert outcome(judge(board_of(h))) == left_for(Reason.LOCKED)

    @pytest.mark.parametrize("item", ["h.v2", "h.p0"])
    def test_a_grouped_via_or_path_track_leaves_it(self, item: str) -> None:
        h = straight()
        # As read_board reads a grouped via.
        h.vias[1].locked = item == "h.v2"

        assert outcome(judge(board_of(h), grouped={item})) == left_for(Reason.GROUPED)

    def test_a_path_track_held_as_read_board_holds_it_leaves_it(self) -> None:
        fake = board_of(straight())
        found = find(fake)
        held = replace(
            found,
            detours=tuple(
                replace(d, path=tuple(replace(p, held=True) for p in d.path))
                for d in found.detours
            ),
        )

        assert outcome(judge_found(fake, held)) == left_for(Reason.GROUPED)

    def test_a_diff_pair_net_leaves_it(self) -> None:
        other = kipy_track("n", "X_N", (0, 20), (5, 20))

        judged = judge(board_of(straight(net="X_P"), tracks=[other]))

        assert outcome(judged) == left_for(Reason.DIFF_PAIR)

    @pytest.mark.parametrize(
        "selected",
        [{"h.v1", "h.p0", "h.p1"}, {"h.v1", "h.v2", "h.p0"}, {"h.p0", "h.p1"}],
        ids=["one via", "part of the path", "the path without its vias"],
    )
    def test_a_partly_selected_detour_is_left(self, selected: set[str]) -> None:
        bent = hop("h", [(5, 5), (7.5, 6), (10, 5)])

        judged = judge(board_of(bent), selected)

        assert outcome(judged) == left_for(Reason.PARTLY_SELECTED)

    def test_a_whole_selection_moves(self) -> None:
        selected = {"h.v1", "h.v2", "h.p0"}

        assert outcome(judge(board_of(straight()), selected)) == ([HOP], [])

    def test_a_whole_board_run_finds_every_detour_by_via_id(self) -> None:
        fake = board_of(straight("k", 20), straight("h", 5, "PWR"))

        assert moved(judge(fake)) == [HOP, ("k.v1", "k.v2")]


class TestHopsInARow:
    """Hops that share a via, each path on the other's A layer: the
    shorter path moves, ties by `Detour.order`, and deletes the via, so
    the other is gone and not listed."""

    @pytest.mark.parametrize(
        ("xs", "moves"),
        [((5, 10, 18), ("v0", "v1")), ((5, 13, 18), ("v1", "v2"))],
        ids=["the first shorter", "the second shorter"],
    )
    def test_of_two_the_shorter_moves(
        self, xs: tuple[float, ...], moves: tuple[str, str]
    ) -> None:
        assert outcome(judge(board_of(in_a_row(*xs)))) == ([moves], [])

    def test_of_two_the_shorter_by_path_length_moves(self) -> None:
        """v0 and v1 are 5 mm apart and v1 and v2 6 mm, but p0 bends
        down to y = 10 and back, about 11.2 mm, so v1 to v2 moves."""
        fake = board_of(
            tracks=[
                kipy_track("in", "SIG", (0, 5), (5, 5)),
                kipy_track("p0a", "SIG", (5, 5), (7.5, 10), layer=B),
                kipy_track("p0b", "SIG", (7.5, 10), (10, 5), layer=B),
                kipy_track("p1", "SIG", (10, 5), (16, 5)),
                kipy_track("out", "SIG", (16, 5), (21, 5), layer=B),
            ],
            vias=[
                kipy_via("v0", "SIG", 5, 5),
                kipy_via("v1", "SIG", 10, 5),
                kipy_via("v2", "SIG", 16, 5),
            ],
        )

        assert outcome(judge(fake)) == ([("v1", "v2")], [])

    def test_of_two_of_one_length_the_first_by_via_ids_moves(self) -> None:
        assert outcome(judge(board_of(in_a_row(5, 10, 15)))) == ([("v0", "v1")], [])

    def test_the_longer_moves_where_the_shorter_is_inside_a_clearance(
        self,
    ) -> None:
        """p0 would land across x on F.Cu; it is left for clearance, but
        moving v1 to v2 deletes v1, so it is not listed."""
        crossing = kipy_track("x", "PWR", (7.5, 0), (7.5, 10))

        judged = judge(board_of(in_a_row(5, 10, 18), tracks=[crossing]))

        assert outcome(judged) == ([("v1", "v2")], [])

    def test_a_hop_left_beside_one_that_keeps_their_via_is_not_listed(
        self,
    ) -> None:
        """p0 would land across x on F.Cu, so v1 to v2 moves, and a pad on
        F.Cu beside v1's centre keeps v1. The moved p1 then meets p0 on
        B.Cu there, so p0 is no longer a detour after the run."""
        crossing = kipy_track("x", "PWR", (7.5, 0), (7.5, 10))
        pad = kipy_pad("pad", "SIG", 10, 5.5)

        judged = judge(board_of(in_a_row(5, 10, 18), tracks=[crossing], pads=[pad]))

        assert outcome(judged) == ([("v1", "v2")], [])
        assert kept(judged) == [{"v1"}]

    def test_a_hop_left_beside_one_that_keeps_their_via_for_a_track_is_listed(
        self,
    ) -> None:
        """p1 would land across x on B.Cu, so v0 to v1 moves, and a spur
        on B.Cu keeps v1. v1 still joins p1 on F.Cu to the spur, so v1 to
        v2 is still a detour after the run, and listed."""
        spur = kipy_track("spur", "SIG", (10, 5), (10, 9), layer=B)
        crossing = kipy_track("x", "PWR", (14, 0), (14, 10), layer=B)
        fake = board_of(in_a_row(5, 10, 18), tracks=[spur, crossing])

        judged = judge(fake)

        assert outcome(judged) == ([("v0", "v1")], [(("v1", "v2"), Reason.CLEARANCE)])
        assert kept(judged) == [{"v1"}]
        assert [pair(d) for d in after(fake, judged).detours] == [("v1", "v2")]

    def test_a_hop_beside_one_moved_to_an_inner_layer_is_listed(self) -> None:
        """V holds an F.Cu and an In1.Cu track and two B.Cu paths, the
        shorter to W2, which holds In1.Cu alone, the other to W1, which
        holds F.Cu alone. V to W2 moves to In1.Cu and the F.Cu track keeps
        V, so V to W1 is still a detour after the run, and listed."""
        fake = board_of(
            tracks=[
                kipy_track("f", "SIG", (5, 5), (5, 0)),
                kipy_track("i", "SIG", (5, 5), (0, 5), layer=IN1),
                kipy_track("p1", "SIG", (5, 5), (10, 5), layer=B),
                kipy_track("a1", "SIG", (10, 5), (15, 5)),
                kipy_track("p2", "SIG", (5, 5), (5, 8), layer=B),
                kipy_track("a2", "SIG", (5, 8), (5, 13), layer=IN1),
            ],
            vias=[
                kipy_via("V", "SIG", 5, 5),
                kipy_via("W1", "SIG", 10, 5),
                kipy_via("W2", "SIG", 5, 8),
            ],
            layers=FOUR_LAYERS,
        )

        judged = judge(fake)

        assert outcome(judged) == (
            [("V", "W2")],
            [(("V", "W1"), Reason.BESIDE_MOVED)],
        )
        assert [(d.to_layer, set(d.kept)) for d in judged.moved] == [("In1.Cu", {"V"})]
        assert [pair(d) for d in after(fake, judged).detours] == [("V", "W1")]

    def test_the_longer_moves_where_the_shorter_conflicts(self) -> None:
        """k, of another net, would land across p0 on F.Cu, so both are
        left for conflict, which does not hold back v1 to v2. Moving that
        deletes v1, so v0 to v1 is not listed."""
        k = hop("k", [(7.5, 2.5), (7.5, 7.5)], "PWR", layer=B, to=F)

        judged = judge(board_of(in_a_row(5, 10, 18), k))

        assert outcome(judged) == (
            [("v1", "v2")],
            [(("k.v1", "k.v2"), Reason.CONFLICT)],
        )

    def test_of_three_the_outer_shorter_ones_move(self) -> None:
        fake = board_of(in_a_row(5, 10, 18, 23))

        judged = judge(fake)

        assert outcome(judged) == ([("v0", "v1"), ("v2", "v3")], [])
        assert hops_back(fake, judged) == []

    def test_of_three_the_shorter_middle_one_is_left_where_it_would_hop_back(
        self,
    ) -> None:
        """p1's ends walk on B.Cu to v0 and v3, which hold F.Cu ends, so
        moving it alone would leave one B.Cu path from v0 to v3, a hop the
        next run would move back to F.Cu; so the outer ones move instead,
        and the middle one is gone with its vias."""
        fake = board_of(in_a_row(5, 13, 18, 26))

        judged = judge(fake)

        assert outcome(judged) == ([("v0", "v1"), ("v2", "v3")], [])
        assert hops_back(fake, judged) == []

    def test_two_hops_in_a_row_of_one_length_move_the_outer_ones(self) -> None:
        assert outcome(judge(two_hops())) == ([("v0", "v1"), ("v2", "v3")], [])

    def test_two_paths_from_a_via_move_before_a_hop_on_the_other_layer(
        self,
    ) -> None:
        """Two B.Cu paths leave a, to b and to w, and an F.Cu path to u,
        all 5 mm. a to b moves first, by its vias' ids, and a to w with
        it, since its path leaves a on B.Cu too; a to u, whose path is
        their A track at a, does not."""
        fake = board_of(
            tracks=[
                kipy_track("pb", "SIG", (10, 10), (15, 10), layer=B),
                kipy_track("pw", "SIG", (10, 10), (10, 15), layer=B),
                kipy_track("fb", "SIG", (15, 10), (20, 10)),
                kipy_track("fw", "SIG", (10, 15), (10, 20)),
                kipy_track("pu", "SIG", (10, 10), (5, 10)),
                kipy_track("bu", "SIG", (5, 10), (0, 10), layer=B),
            ],
            vias=[
                kipy_via("a", "SIG", 10, 10),
                kipy_via("b", "SIG", 15, 10),
                kipy_via("w", "SIG", 10, 15),
                kipy_via("u", "SIG", 5, 10),
            ],
        )

        judged = judge(fake)

        assert outcome(judged) == ([("a", "b"), ("a", "w")], [])
        assert hops_back(fake, judged) == []

    @pytest.mark.parametrize(
        "selected",
        [{"v0", "v1", "p0"}, {"v1", "v2", "p1"}],
        ids=["the shorter", "the longer"],
    )
    def test_a_hop_selected_whole_moves_beside_a_partly_selected_one(
        self, selected: set[str]
    ) -> None:
        """The other is partly selected, but its via is deleted, so it is
        gone after the run and not left."""
        moves = tuple(sorted(v for v in selected if v.startswith("v")))

        judged = judge(board_of(in_a_row(5, 10, 18)), selected)

        assert outcome(judged) == ([moves], [])

    def test_a_path_whose_ends_both_continue_is_left_for_the_other(
        self,
    ) -> None:
        """A B.Cu spur on v0 keeps it, so the shorter p0's end there
        continues on B.Cu, and its end at v1 walks on F.Cu along p1 to v2,
        which holds out on B.Cu. Moving it would leave one F.Cu route from
        v0 to v2, a hop the next run would move back; so p1 moves to B.Cu
        instead and deletes v1 and v2."""
        spur = kipy_track("spur", "SIG", (5, 5), (5, 9), layer=B)
        fake = board_of(in_a_row(5, 10, 18), tracks=[spur])

        judged = judge(fake)

        assert outcome(judged) == ([("v1", "v2")], [])
        assert kept(judged) == [set()]
        assert hops_back(fake, judged) == []

    def test_a_path_whose_end_continues_to_a_hop_inside_a_clearance_moves(
        self,
    ) -> None:
        """As above, but p1 would land across x on B.Cu, so p0 moves: the
        F.Cu route it leaves from v0 to v2 holds p1, so it cannot move
        either."""
        spur = kipy_track("spur", "SIG", (5, 5), (5, 9), layer=B)
        crossing = kipy_track("x", "PWR", (14, 0), (14, 10), layer=B)
        fake = board_of(in_a_row(5, 10, 18), tracks=[spur, crossing])

        judged = judge(fake)

        assert outcome(judged) == ([("v0", "v1")], [])
        assert kept(judged) == [{"v0"}]
        assert paths_back(fake, judged) == [{"p0", "p1"}]

    def test_of_two_selected_hops_in_a_row_one_moves(self) -> None:
        judged = judge(two_hops(), {"v0", "v1", "v2", "p0", "p1"})

        assert outcome(judged) == (
            [("v0", "v1")],
            [(("v2", "v3"), Reason.PARTLY_SELECTED)],
        )


def far_vias(*at_ends: Sequence[kbt.Track]) -> FakeBoard:
    """`straight()` on four layers, each of its A tracks, h.a1 to (0, 5)
    and h.a2 to (15, 5), ending on a via of its own, x1 and x2, with the
    tracks `at_ends` on it."""
    vias = [kipy_via("x1", "SIG", 0, 5), kipy_via("x2", "SIG", 15, 5)]
    return board_of(
        straight(),
        tracks=[t for ts in at_ends for t in ts],
        vias=vias,
        layers=FOUR_LAYERS,
    )


INNER_AT_X1 = [kipy_track("i1", "SIG", (0, 5), (0, 0), layer=IN1)]
INNER_AT_X2 = [kipy_track("i2", "SIG", (15, 5), (15, 0), layer=IN1)]


class TestOpenEnds:
    """A detour moves only where an end of its moved path is open, so that
    no later run finds a hop holding it."""

    def test_both_ends_walking_to_vias_with_ends_on_another_layer_leave_it(
        self,
    ) -> None:
        judged = judge(far_vias(INNER_AT_X1, INNER_AT_X2))

        assert outcome(judged) == left_for(Reason.BOTH_ENDS_CONTINUE)

    @pytest.mark.parametrize(
        ("at_x1", "vias"),
        [
            (
                [
                    kipy_track("j1", "SIG", (0, 5), (0, 0)),
                    kipy_track("j2", "SIG", (0, 5), (0, 10)),
                ],
                [],
            ),
            (
                [kipy_track("j1", "SIG", (0, 5), (0, 0))],
                [kipy_via("x1", "SIG", 0, 5)],
            ),
            (
                [
                    kipy_track("j1", "SIG", (0, 5), (-5, 5)),
                    kipy_track("j2", "SIG", (-5, 5), (-5, 0)),
                ],
                [kipy_via("x3", "SIG", -5, 5)],
            ),
        ],
        ids=["a junction", "a via with ends on a alone", "a run on to one"],
    )
    def test_an_end_whose_route_stops_short_of_another_layer_moves(
        self, at_x1: list[kbt.Track], vias: list[kbt.Via]
    ) -> None:
        """h.a1 ends at (0, 5) with no via there, but for `vias`."""
        fake = far_vias(at_x1, INNER_AT_X2)
        fake.vias = [v for v in fake.vias if v.id.value != "x1"] + vias

        judged = judge(fake)

        assert outcome(judged) == ([HOP], [])
        assert hops_back(fake, judged) == []

    def test_an_end_at_a_dead_end_moves(self) -> None:
        fake = far_vias(INNER_AT_X2)
        fake.vias = [v for v in fake.vias if v.id.value != "x1"]

        judged = judge(fake)

        assert outcome(judged) == ([HOP], [])
        assert hops_back(fake, judged) == []

    def test_an_end_with_two_tracks_on_a_is_open(self) -> None:
        fake = far_vias(INNER_AT_X1, INNER_AT_X2)
        fake.tracks.append(tee(at=(5, 5)))

        judged = judge(fake)

        assert outcome(judged) == ([HOP], [])
        assert hops_back(fake, judged) == []

    def test_a_kept_via_with_ends_on_a_alone_is_open(self) -> None:
        """A pad on B.Cu keeps h.v1, which holds no track end but on F.Cu
        once the path moves."""
        fake = far_vias(INNER_AT_X1, INNER_AT_X2)
        fake.pads.append(kipy_pad("pad", "SIG", 4.5, 5, (B,)))

        judged = judge(fake)

        assert outcome(judged) == ([HOP], [])
        assert kept(judged) == [{"h.v1"}]
        assert hops_back(fake, judged) == []

    def test_an_end_walking_to_a_hop_left_for_clearance_is_open(self) -> None:
        """p0 and p2 would land across x0 and x2 on F.Cu. The shorter p1's
        ends walk on B.Cu along them to v0 and v3, which hold F.Cu ends,
        but the B.Cu path the run leaves from v0 to v3 holds p0 and p2, so
        it cannot move either, and p1 moves."""
        fake = board_of(in_a_row(5, 13, 18, 26), tracks=[CROSSING_P0, CROSSING_P2])

        judged = judge(fake)

        assert outcome(judged) == ([("v1", "v2")], [])
        assert paths_back(fake, judged) == [{"p0", "p1", "p2"}]

    def test_an_end_walking_to_a_hop_left_for_clearance_opens_beside_another(
        self,
    ) -> None:
        """As above, but only p0 is blocked: p1's end at v2 walks along p2,
        which could move, so it is closed, and its end at v1 open. The hop
        the run leaves holds the blocked p0, so it cannot move either."""
        fake = board_of(in_a_row(5, 13, 18, 26), tracks=[CROSSING_P0])

        judged = judge(fake)

        assert outcome(judged) == ([("v1", "v2")], [])
        assert paths_back(fake, judged) == [{"p0", "p1", "p2"}]

    def test_an_end_walking_to_a_locked_hop_is_open(self) -> None:
        """As for clearance, with p0 and p2 locked."""
        route = in_a_row(5, 13, 18, 26)
        for t in route.tracks:
            t.locked = t.id.value in {"p0", "p2"}
        fake = board_of(route)

        judged = judge(fake)

        assert outcome(judged) == ([("v1", "v2")], [])
        assert paths_back(fake, judged) == [{"p0", "p1", "p2"}]

    def test_an_end_walking_to_a_path_its_nets_copper_touches_is_open(
        self,
    ) -> None:
        """Pads of SIG on B.Cu touch p0 and p2, so neither is a detour,
        and the B.Cu path the run leaves from v0 to v3 is none either."""
        pads = [kipy_pad(f"pad{x}", "SIG", x, 5, (B,)) for x in (2.5, 10.5)]
        fake = board_of(in_a_row(0, 5, 8, 13), pads=pads)

        judged = judge(fake)

        assert outcome(judged) == ([("v1", "v2")], [])
        assert paths_back(fake, judged) == [{"p0", "p1", "p2"}]

    def test_an_end_walking_to_a_partly_selected_hop_is_closed(self) -> None:
        judged = judge(board_of(in_a_row(5, 13, 18, 26)), {"v1", "v2", "p1"})

        assert outcome(judged) == (
            [],
            [
                (("v0", "v1"), Reason.PARTLY_SELECTED),
                (("v1", "v2"), Reason.BOTH_ENDS_CONTINUE),
                (("v2", "v3"), Reason.PARTLY_SELECTED),
            ],
        )


CROSSING_P0 = kipy_track("x0", "PWR", (9, 0), (9, 10))
"""A F.Cu track of another net where `in_a_row(5, 13, ...)`'s p0 lands."""
CROSSING_P2 = kipy_track("x2", "PWR", (22, 0), (22, 10))
"""A F.Cu track of another net where `in_a_row(..., 18, 26)`'s p2 lands."""


def paths_back(fake: FakeBoard, judged: Judged) -> list[set[str]]:
    """The path track ids of the hops `hops_back` finds."""
    moved_ids = {p.id for d in judged.moved for p in d.path}
    found = after(fake, judged).detours
    return [set(d.path_ids) for d in found if d.path_ids & moved_ids]


class TestClearance:
    def test_another_nets_track_where_the_path_lands_leaves_it(self) -> None:
        crossing = kipy_track("x", "PWR", (7.5, 0), (7.5, 10))

        judged = judge(board_of(straight(), tracks=[crossing]))

        assert outcome(judged) == left_for(Reason.CLEARANCE)

    def test_copper_text_where_a_path_of_no_net_lands_leaves_it(self) -> None:
        fake = board_of(straight(net=""))
        fake.texts = [kipy_text("LOGO", 7.5, 5.5, layer=F)]

        assert outcome(judge(fake)) == left_for(Reason.CLEARANCE)

    def test_its_own_nets_copper_where_the_path_lands_does_not_count(self) -> None:
        crossing = kipy_track("x", "SIG", (7.5, 3), (7.5, 4.8))

        judged = judge(board_of(straight(), tracks=[crossing]))

        assert outcome(judged) == ([HOP], [])

    @pytest.mark.parametrize(
        ("edge", "kept"), [(0.3, False), (0.1, True)], ids=["inside", "outside"]
    )
    def test_the_board_edge_on_the_other_layer_counts(
        self, edge: float, kept: bool
    ) -> None:
        # The path's copper ends 0.175 mm short of the edge at y = 5.3.
        corners = [(0, 0), (20, 0), (20, 5.3), (0, 5.3)]
        outline = [
            kipy_segment(a, b, layer=BL.BL_Edge_Cuts, shape_id=f"e{k}")
            for k, (a, b) in enumerate(pairwise([*corners, corners[0]]))
        ]
        clearances = CLEARANCES._replace(edge=edge)

        judged = judge(board_of(straight(), shapes=outline), clearances=clearances)

        assert outcome(judged) == (([HOP], []) if kept else left_for(Reason.CLEARANCE))

    @pytest.mark.parametrize(
        ("hole", "kept"), [(0.25, False), (0.2, True)], ids=["inside", "outside"]
    )
    def test_another_nets_hole_counts(self, hole: float, kept: bool) -> None:
        # The hole's edge is 0.225 mm from the path's copper.
        npth = kipy_pad(
            "npth", "", 7.5, 5.6, layers=(), pad_type=PadType.PT_NPTH, drill=0.5
        )
        clearances = CLEARANCES._replace(hole=hole)

        judged = judge(board_of(straight(), pads=[npth]), clearances=clearances)

        assert outcome(judged) == (([HOP], []) if kept else left_for(Reason.CLEARANCE))

    @pytest.mark.parametrize(
        ("inside_nm", "kept"),
        [(0, True), (1, True), (2, False)],
        ids=["at the clearance", "1 nm inside", "2 nm inside"],
    )
    def test_copper_within_the_start_tolerance_is_clear(
        self, inside_nm: int, kept: bool
    ) -> None:
        y = 5 + WIDTH + CLEARANCE - inside_nm * 1e-6
        beside = kipy_track("x", "PWR", (0, y), (15, y))

        judged = judge(board_of(straight(), tracks=[beside]))

        assert outcome(judged) == (([HOP], []) if kept else left_for(Reason.CLEARANCE))

    def test_two_moved_paths_of_different_nets_crossing_are_both_left(
        self,
    ) -> None:
        across = hop("h", [(5, 5), (10, 5)], layer=F, to=IN1)
        down = hop("k", [(7.5, 2.5), (7.5, 7.5)], "PWR", layer=B, to=IN1)

        judged = judge(board_of(across, down, layers=FOUR_LAYERS))

        assert outcome(judged) == (
            [],
            [(HOP, Reason.CONFLICT), (("k.v1", "k.v2"), Reason.CONFLICT)],
        )

    def test_another_nets_path_landing_on_an_extra_a_track_is_left(self) -> None:
        # k's path would land across the tee on F.Cu; h keeps its tee.
        k = hop("k", [(8, 2.5), (12, 2.5)], "PWR")

        judged = judge(board_of(straight(), k, tracks=[tee()]))

        assert outcome(judged) == ([HOP], [(("k.v1", "k.v2"), Reason.CLEARANCE)])

    def test_crossing_paths_moved_to_different_layers_both_move(self) -> None:
        across = hop("h", [(5, 5), (10, 5)], layer=F, to=IN1)
        down = hop("k", [(7.5, 2.5), (7.5, 7.5)], "PWR", layer=B, to=IN2)

        judged = judge(board_of(across, down, layers=FOUR_LAYERS))

        assert moved(judged) == [HOP, ("k.v1", "k.v2")]

    def test_two_moved_paths_of_one_net_crossing_both_move(self) -> None:
        across = hop("h", [(5, 5), (10, 5)], layer=F, to=IN1)
        down = hop("k", [(7.5, 2.5), (7.5, 7.5)], layer=B, to=IN1)

        judged = judge(board_of(across, down, layers=FOUR_LAYERS))

        assert moved(judged) == [HOP, ("k.v1", "k.v2")]
