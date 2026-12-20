from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import cast

import kipy.board
import kipy.board_types as kbt
import pytest
from conftest import (
    BOARD_FRAME,
    UNKNOWN_TYPE,
    FakeBoard,
    extract_chains,
    kipy_bezier,
    kipy_copper_zone,
    kipy_field,
    kipy_footprint,
    kipy_group,
    kipy_pad,
    kipy_rect,
    kipy_segment,
    kipy_text,
    kipy_track,
    kipy_via,
    kipy_zone,
)
from google.protobuf import any_pb2
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.board.board_types_pb2 import PadType
from kipy.wrapper import Wrapper

from kibends.bursts import DEFAULT_CHORD_TOLERANCE
from kibends.chain import Chain
from kibends.footprints import Judged, movable_footprints, pad_cuts
from kibends.pair_layout import coupled_chains, cut_parts, find_pairs
from kibends.snapshot import BoardSnapshot, LayerSnapshot, read_selection, read_vias
from kibends.vias import ChainEnd, chain_cuts, may_move

LEFT = (4.2, 0.0)
"""Where `part`'s first pad, of net A, is anchored."""
RIGHT = (5.8, 0.0)
"""Where `part`'s second pad, of net B, is anchored."""


def part(
    *items: Wrapper,
    fp_id: str = "R1",
    dx: float = 0.0,
    dy: float = 0.0,
    right_net: str = "B",
    locked: bool = False,
) -> kbt.FootprintInstance:
    """A 0603 of reference `fp_id` with its pads at `LEFT` and `RIGHT`
    shifted by (`dx`, `dy`), the second of `right_net`, holding `items` too.
    Each pad is the fake board's square of 0.5 mm."""
    return kipy_footprint(
        fp_id,
        fp_id,
        items=[
            kipy_pad(f"{fp_id}-1", "A", LEFT[0] + dx, dy, number="1"),
            kipy_pad(f"{fp_id}-2", right_net, RIGHT[0] + dx, dy, number="2"),
            *items,
        ],
        position=(5 + dx, dy),
        locked=locked,
    )


def route() -> list[kbt.Track]:
    """A track to each of `part`'s pads, each ending on its anchor."""
    return [
        kipy_track("a", "A", (0, 0), LEFT),
        kipy_track("b", "B", RIGHT, (10, 0)),
    ]


def judge(
    selection: Sequence[Wrapper],
    *,
    tracks: Sequence[kbt.Track] = (),
    vias: Sequence[kbt.Via] = (),
    footprints: Sequence[kbt.FootprintInstance] = (),
    shapes: Sequence[kbt.BoardShape] = (),
    groups: Sequence[kbt.Group] = (),
    own_groups: Mapping[str, str] | None = None,
    unreadable_children: Mapping[str, list[any_pb2.Any]] | None = None,
    shapeless: Collection[str] = (),
) -> tuple[Judged, list[Chain]]:
    """The selected footprints judged, and the selection's chains, read as
    a run reads them with every selected footprint a candidate: cut at the
    candidates' pads, which pin nothing, and at the selected vias that may
    move. The rest is `FakeBoard`'s, which gives the `shapeless` pads no
    copper."""
    fake = FakeBoard(
        shapeless=set(shapeless),
        selection=list(selection),
        tracks=list[kbt.Track | kbt.ArcTrack](tracks),
        vias=list(vias),
        footprints=list(footprints),
        shapes=list(shapes),
        groups=list(groups),
        own_groups=dict(own_groups or {}),
        unreadable_children=dict(unreadable_children or {}),
    )
    kicad = cast(kipy.board.Board, fake)
    chosen = read_selection(kicad)
    replaced = {s.id for s in chosen.segments if not s.locked}
    board_vias = read_vias(kicad)
    may = [v for v in chosen.vias if may_move(v, chosen.nets)]
    whole = BoardSnapshot.read(
        kicad,
        {s.layer for s in chosen.segments if not s.locked},
        may,
        board_vias=board_vias,
        selected_footprints=chosen.footprints,
    )
    snapshots = {layer: whole.slice(layer, replaced) for layer in sorted(whole.layers)}
    candidates = set(whole.footprints)
    chains = extract_chains(
        chosen.segments,
        lambda layer, net: staying(snapshots[layer], candidates).same_net_copper(net),
        frame=BOARD_FRAME,
        cuts=pad_cuts(candidates, snapshots, chain_cuts(may, chosen.vias)),
        vias=board_vias,
    )
    parts = cut_parts(chains, DEFAULT_CHORD_TOLERANCE)
    pairs = find_pairs([p.chain for p in parts], DEFAULT_CHORD_TOLERANCE)
    judged = movable_footprints(
        list(whole.footprints.values()),
        chains,
        snapshots,
        vias=chosen.vias,
        nets=chosen.nets,
        coupled=coupled_chains(parts, pairs),
    )
    return judged, chains


def staying(snapshot: LayerSnapshot, moving: set[str]) -> LayerSnapshot:
    """`snapshot` without the pads of the footprints `moving`."""
    return replace(
        snapshot, pads=tuple(p for p in snapshot.pads if p.owner not in moving)
    )


def reasons(judged: Judged) -> Mapping[str, str]:
    return {f.footprint.reference: f.reason for f in judged.fixed}


def stays(
    *items: Wrapper,
    tracks: Sequence[kbt.Track] = (),
    vias: Sequence[kbt.Via] = (),
    others: Sequence[kbt.FootprintInstance] = (),
    shapes: Sequence[kbt.BoardShape] = (),
    own_groups: Mapping[str, str] | None = None,
    unreadable_children: Mapping[str, list[any_pb2.Any]] | None = None,
) -> str:
    """Why `part` holding `items`, selected with `route`, stays fixed, on a
    board holding `tracks`, `vias`, `others` and `shapes` besides."""
    fp = part(*items)
    judged, _ = judge(
        [*route(), fp],
        tracks=[*route(), *tracks],
        vias=vias,
        footprints=[fp, *others],
        shapes=shapes,
        own_groups=own_groups,
        unreadable_children=unreadable_children,
    )
    assert judged.movable == []
    return reasons(judged)["R1"]


def tht_pad() -> kbt.Pad:
    """A plated through-hole pad 3 of net C at (5, 3), on both sides."""
    return kipy_pad(
        "R1-3",
        "C",
        5,
        3,
        layers=[BL.BL_F_Cu, BL.BL_B_Cu],
        pad_type=PadType.PT_PTH,
        drill=0.8,
        number="3",
    )


class TestMovableFootprints:
    def test_a_part_with_a_plated_through_hole_pad_moves(self) -> None:
        fp = part(tht_pad())

        judged, _ = judge([*route(), fp], tracks=route(), footprints=[fp])

        assert [m.footprint.id for m in judged.movable] == ["R1"]

    def test_a_part_whose_two_tracks_are_selected_moves_carrying_their_ends(
        self, log: list[str]
    ) -> None:
        fp = part()

        judged, chains = judge([*route(), fp], tracks=route(), footprints=[fp])

        (moving,) = judged.movable
        assert moving.footprint.id == "R1"
        assert moving.ends == (ChainEnd(0, last=True), ChainEnd(1, last=False))
        assert [chains[e.chain].points[-1 if e.last else 0] for e in moving.ends] == [
            LEFT,
            RIGHT,
        ]
        assert judged.fixed == []
        assert not [line for line in log if "stays fixed" in line]

    def test_a_pad_with_no_net_and_nothing_connected_lets_it_move(self) -> None:
        fp = part(right_net="")
        tracks = route()[:1]

        judged, _ = judge([*tracks, fp], tracks=tracks, footprints=[fp])

        (moving,) = judged.movable
        assert moving.ends == (ChainEnd(0, last=True),)

    def test_a_branch_touching_a_pad_off_the_end_it_carries_lets_it_move(
        self,
    ) -> None:
        # The branch leaves the route to the pad and grazes the pad's edge;
        # the junction joins it to the carried end, which keeps it connected.
        branch = kipy_track("c", "A", (3, 0), (3.9, 0.2))
        tracks = [*route(), branch]
        fp = part()

        judged, _ = judge([*tracks, fp], tracks=tracks, footprints=[fp])

        assert [m.footprint.id for m in judged.movable] == ["R1"]

    def test_a_branch_touching_a_copper_shape_on_the_pad_it_carries_moves(
        self,
    ) -> None:
        # The shape overlaps the first pad, so the two are one piece of its
        # copper, which the branch's junction with the route joins.
        shape = kipy_segment(LEFT, (4.2, 2), net="A", shape_id="cu")
        branch = kipy_track("c", "A", (3, 0), (3, 1.5))
        twig = kipy_track("d", "A", (3, 1.5), (4.1, 1.5))
        tracks = [*route(), branch, twig]
        fp = part(shape)

        judged, _ = judge([*tracks, fp], tracks=tracks, footprints=[fp])

        assert [m.footprint.id for m in judged.movable] == ["R1"]

    def test_a_route_to_a_pad_joined_by_a_copper_shape_touching_another_moves(
        self,
    ) -> None:
        # The shape overlaps both net-A pads, joining them into one piece,
        # so the route carried at the third touches the piece it is on where
        # its branch reaches the shape. The shape stops at the third pad's
        # edge, short of the copper of the route's end on its anchor.
        third = kipy_pad("R1-3", "A", 4.2, 3, number="3")
        shape = kipy_segment(LEFT, (4.2, 2.75), net="A", shape_id="cu")
        to_third = kipy_track("c", "A", (3, 3), (4.2, 3))
        branch = kipy_track("d", "A", (3, 3), (4.1, 1))
        tracks = [route()[1], to_third, branch]
        fp = part(third, shape)

        judged, _ = judge([*tracks, fp], tracks=tracks, footprints=[fp])

        assert [m.footprint.id for m in judged.movable] == ["R1"]

    def test_a_copper_shape_reached_only_by_the_end_it_carries_lets_it_move(
        self,
    ) -> None:
        # The wide track's body ends at the anchor; only its round end, which
        # moves with the pad, reaches the shape, which overlaps no pad.
        shape = kipy_segment((4.2, 0.9), (4.2, 1.5), net="A", shape_id="cu")
        tracks = [kipy_track("a", "A", (4.2, -3), LEFT, width=2.4), route()[1]]
        fp = part(shape)

        judged, _ = judge([*tracks, fp], tracks=tracks, footprints=[fp])

        assert [m.footprint.id for m in judged.movable] == ["R1"]

    def test_a_footprint_that_stays_is_logged_with_its_reason(
        self, log: list[str]
    ) -> None:
        fp = part(locked=True)

        judge([*route(), fp], tracks=route(), footprints=[fp])

        assert [line.strip() for line in log if "stays fixed" in line] == [
            "DEBUG Footprint R1 stays fixed: it is locked"
        ]


class TestFixedFootprints:
    """Each footprint stays fixed with one reason."""

    def test_locked(self) -> None:
        fp = part(locked=True)

        judged, _ = judge([*route(), fp], tracks=route(), footprints=[fp])

        assert reasons(judged) == {"R1": "it is locked"}

    def test_in_a_group(self) -> None:
        fp = part()

        judged, _ = judge(
            [*route(), fp],
            tracks=route(),
            footprints=[fp],
            groups=[kipy_group("g", [fp])],
        )

        assert reasons(judged) == {"R1": "it is in a group"}

    def test_holding_a_group_of_its_own(self) -> None:
        assert stays(own_groups={"R1": "g"}) == "it holds a group of its own"

    def test_holding_no_copper(self) -> None:
        silk = kipy_segment((0, 2), (2, 2), layer=BL.BL_F_SilkS, shape_id="silk")
        fp = kipy_footprint("R1", "R1", items=[silk], position=(5, 0))

        judged, _ = judge([*route(), fp], tracks=route(), footprints=[fp])

        assert reasons(judged) == {"R1": "it holds no copper"}

    def test_holding_a_bezier_copper_shape(self) -> None:
        reason = stays(kipy_bezier("curve"))

        assert reason == "it holds copper shape curve, which kibends does not model"

    def test_holding_only_an_unplated_hole(self) -> None:
        hole = kipy_pad(
            "H1-1",
            "",
            5,
            3,
            layers=[BL.BL_F_Cu, BL.BL_B_Cu],
            pad_type=PadType.PT_NPTH,
            drill=1.0,
        )
        fp = kipy_footprint("H1", "H1", items=[hole], position=(5, 3))

        judged, _ = judge(
            [*route(), fp], tracks=route(), footprints=[fp], shapeless={"H1-1"}
        )

        assert reasons(judged) == {"H1": "it holds no copper"}

    def test_a_locked_through_hole_part_stays_for_its_lock(self) -> None:
        fp = part(tht_pad(), locked=True)

        judged, _ = judge([*route(), fp], tracks=route(), footprints=[fp])

        assert reasons(judged) == {"R1": "it is locked"}

    def test_holding_copper_text(self) -> None:
        assert stays(kipy_text("logo", 5, 3)) == "it holds copper text 'logo' on F.Cu"

    def test_with_its_reference_field_on_a_copper_layer(self) -> None:
        fp = part()
        fp.reference_field.text.layer = BL.BL_F_Cu
        fp.reference_field.visible = True

        judged, _ = judge([*route(), fp], tracks=route(), footprints=[fp])

        assert reasons(judged) == {"R1": "it holds copper text 'R1' on F.Cu"}

    def test_a_field_on_another_layer_lets_it_move(self) -> None:
        fp = part(kipy_field("note", 5, 3, layer=BL.BL_F_Fab))

        judged, _ = judge([*route(), fp], tracks=route(), footprints=[fp])

        assert [m.footprint.id for m in judged.movable] == ["R1"]

    def test_holding_a_zone(self) -> None:
        zone = kipy_copper_zone("plane", "A", kipy_rect(3, 2, 7, 4), [BL.BL_F_Cu])

        assert stays(zone) == "it holds a zone"

    def test_holding_a_rule_area(self) -> None:
        keepout = kipy_zone(kipy_rect(3, 2, 7, 4), [BL.BL_F_Cu], zone_id="keepout")

        assert stays(keepout) == "it holds a rule area"

    def test_holding_a_shape_on_the_board_edge(self) -> None:
        edge = kipy_segment((3, 3), (7, 3), layer=BL.BL_Edge_Cuts, shape_id="edge")

        assert stays(edge) == "it holds shape edge on Edge.Cuts"

    def test_holding_a_text_box(self) -> None:
        box_text = kbt.BoardTextBox()
        box_text.layer = BL.BL_F_Fab

        reason = stays(box_text)

        assert (
            reason == "it holds a child of type BoardTextBox, which kibends cannot move"
        )

    def test_holding_a_point(self) -> None:
        reason = stays(unreadable_children={"R1": [UNKNOWN_TYPE]})

        assert reason == "it holds a child of type Unknown, which kibends cannot move"

    def test_an_unselected_track_touching_a_pad(self) -> None:
        reason = stays(tracks=[kipy_track("u", "A", LEFT, (4.2, 3))])

        assert reason == "track u on F.Cu connects to it"

    def test_a_via_that_stays_touching_a_pad(self) -> None:
        # The via's ring reaches 0.05 mm into the pad's copper.
        reason = stays(vias=[kipy_via("v", "A", 4.2, 0.5)])

        assert reason == "via v connects to it"

    def test_a_via_touching_the_copper_of_an_end_it_carries(self) -> None:
        # The wide track's end on the anchor reaches the via, the pad not.
        wide = [kipy_track("a", "A", (0, 0), LEFT, width=1.0), route()[1]]
        fp = part()

        judged, _ = judge(
            [*wide, fp],
            tracks=wide,
            vias=[kipy_via("v", "A", 4.2, 0.75)],
            footprints=[fp],
        )

        assert reasons(judged) == {"R1": "via v connects to it"}

    def test_a_via_of_its_net_in_a_pad(self) -> None:
        # An exposed pad over thermal vias, which no track joins.
        exposed = kipy_pad("R1-3", "GND", 5, 3, number="3")
        thermal = [kipy_via("t1", "GND", 4.9, 3), kipy_via("t2", "GND", 5.1, 3)]

        reason = stays(exposed, vias=thermal)

        assert reason == "via t1, via t2 connect to it"

    def test_another_footprint_s_copper_touching_its_copper(self) -> None:
        # Another part's pad of net A overlaps the first pad.
        other = kipy_footprint(
            "R9", "R9", items=[kipy_pad("R9-1", "A", 4.2, 0.4)], position=(4, 1)
        )

        assert stays(others=[other]) == "pad R9:1 connects to it"

    def test_a_selected_track_touching_one_of_its_copper_shapes(self) -> None:
        shape = kipy_segment((5, 2), (5, 3), net="A", shape_id="cu")
        crossing = kipy_track("s", "A", (3, 2.5), (7, 2.5))
        tracks = [*route(), crossing]
        fp = part(shape)

        judged, _ = judge([*tracks, fp], tracks=tracks, footprints=[fp])

        assert reasons(judged) == {"R1": "selected track s on F.Cu connects to it"}

    def test_a_selected_track_to_another_part_joined_back_by_another_net(
        self,
    ) -> None:
        # The crossing track ends on R2's net-A pad, and only a net-B route
        # joins R2 back to R1: the move would not keep the crossing.
        shape = kipy_segment((5, 2), (5, 3), net="A", shape_id="cu")
        crossing = kipy_track("s", "A", (3, 2.5), (7, 2.5))
        back = kipy_track("b", "B", RIGHT, (8.6, 2.5))
        tracks = [route()[0], back, crossing]
        fp, other = part(shape), part(fp_id="R2", dx=2.8, dy=2.5)

        judged, _ = judge([*tracks, fp, other], tracks=tracks, footprints=[fp, other])

        assert reasons(judged) == {"R1": "selected track s on F.Cu connects to it"}

    def test_its_route_crossing_a_copper_shape_that_overlaps_no_pad(self) -> None:
        # The route carried at the first pad crosses the part's own net-A
        # shape on its way, a contact the move would not keep.
        shape = kipy_segment((5, 2), (5, 3), net="A", shape_id="cu")
        tracks = [
            kipy_track("a1", "A", (3, 2.5), (7, 2.5)),
            kipy_track("a2", "A", (7, 2.5), LEFT),
            route()[1],
        ]
        fp = part(shape)

        judged, _ = judge([*tracks, fp], tracks=tracks, footprints=[fp])

        assert reasons(judged) == {"R1": "selected track a1 on F.Cu connects to it"}

    def test_a_route_to_one_pad_crossing_the_end_carried_at_another(
        self,
    ) -> None:
        # The route to the third pad crosses the wide end on the first pad's
        # anchor beside the pad, the only copper joining the two routes.
        third = kipy_pad("R1-3", "A", 4.6, 3, number="3")
        tracks = [
            kipy_track("w", "A", (0, 0), LEFT, width=1.0),
            kipy_track("n", "A", (4.6, -3), (4.6, 3)),
            route()[1],
        ]
        fp = part(third)

        judged, _ = judge([*tracks, fp], tracks=tracks, footprints=[fp])

        assert reasons(judged) == {"R1": "selected track n on F.Cu connects to it"}

    def test_a_copper_shape_of_the_board_touching_a_pad(self) -> None:
        board = kipy_segment(LEFT, (4.2, 3), net="A", shape_id="cu")

        assert stays(shapes=[board]) == "copper shape cu on F.Cu connects to it"

    def test_another_footprint_s_copper_shape_touching_a_pad(self) -> None:
        shape = kipy_segment(LEFT, (4.2, 3), net="A", shape_id="cu")
        other = kipy_footprint("R9", "R9", items=[shape], position=(4.2, 2))

        assert stays(others=[other]) == "copper shape cu on F.Cu connects to it"

    def test_a_chain_on_a_pad_holding_a_coupled_section(self) -> None:
        # A diff pair runs coupled to the pads of a two-pin part.
        fp = kipy_footprint(
            "R1",
            "R1",
            items=[
                kipy_pad("R1-1", "D_P", 10, 0, number="1"),
                kipy_pad("R1-2", "D_N", 10, 0.6, number="2"),
            ],
            position=(10, 0.3),
        )
        pair = [
            kipy_track("p", "D_P", (0, 0), (10, 0)),
            kipy_track("n", "D_N", (0, 0.6), (10, 0.6)),
        ]

        judged, _ = judge([*pair, fp], tracks=pair, footprints=[fp])

        assert reasons(judged) == {
            "R1": "a chain on pad R1:2 holds a coupled section of a diff pair"
        }

    def test_a_track_of_a_selected_group_ending_on_a_pad(self) -> None:
        fp = part()
        tracks = route()

        judged, _ = judge(
            [kipy_group("g", tracks[:1]), tracks[1], fp],
            tracks=tracks,
            footprints=[fp],
        )

        assert reasons(judged) == {"R1": "a track of a group ends on pad R1:1"}


class TestTouchingFootprints:
    def test_one_touching_a_footprint_that_stays_stays(self) -> None:
        # The other is selected too, but locked; each pad overlaps the
        # other's pad of its net.
        fp, other = part(), part(fp_id="R2", dy=0.4, locked=True)

        judged, _ = judge([*route(), fp, other], tracks=route(), footprints=[fp, other])

        assert reasons(judged) == {
            "R1": "pad R2:1, pad R2:2 connect to it",
            "R2": "it is locked",
        }

    def test_two_touching_candidates_both_stay(self) -> None:
        fp, other = part(), part(fp_id="R2", dy=0.4)

        judged, _ = judge([*route(), fp, other], tracks=route(), footprints=[fp, other])

        assert judged.movable == []
        assert reasons(judged) == {
            "R1": "pad R2:1, pad R2:2 connect to it",
            "R2": "pad R1:1, pad R1:2 connect to it",
        }

    def test_two_candidates_apart_both_move(self) -> None:
        fp, other = part(), part(fp_id="R2", dx=20)

        judged, _ = judge([*route(), fp, other], tracks=route(), footprints=[fp, other])

        assert [m.footprint.id for m in judged.movable] == ["R1", "R2"]
        assert [len(m.ends) for m in judged.movable] == [2, 0]


@pytest.mark.parametrize("held", [False, True])
def test_a_footprint_that_is_not_selected_is_no_candidate(held: bool) -> None:
    fp = part(locked=held)

    judged, _ = judge(route(), tracks=route(), footprints=[fp])

    assert judged == Judged([], [])
