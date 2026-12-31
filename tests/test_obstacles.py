import math
import threading
import time
from dataclasses import dataclass, replace
from itertools import pairwise

import kipy.board_types as kbt
import numpy as np
import pytest
import shapely
from conftest import (
    CENTRAL_ATOL,
    CENTRAL_RTOL,
    CENTRAL_STEP,
    NM_TOLERANCE,
    PAD_HALF_SIZE,
    POSITION_ROUND_OFF,
    FakeBoard,
    judged_obstacles,
    kipy_footprint,
    kipy_pad,
    kipy_rect,
    kipy_segment,
    kipy_text,
    kipy_track,
    kipy_via,
    kipy_zone,
    layer_snapshot,
    netclass,
    obstacle_energy,
    static_distances,
    total_energy,
)
from kipy.proto.board.board_types_pb2 import BoardLayer as BL
from kipy.proto.board.board_types_pb2 import PadType
from reference_fields import chain_obstacles
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box

from kibends import obstacles as obstacle_module
from kibends.energy import (
    SMOOTH_REACH,
    SMOOTH_WIDTH,
    DistanceField,
    EnergyParams,
    FloatArray,
    ObstacleField,
    smooth_minimum,
    weighted_sum,
)
from kibends.obstacles import (
    EDGE_CLEARANCE,
    HOLE_CLEARANCE,
    INDEXED_EDGES,
    ChainCentreline,
    CompositeField,
    Obstacle,
    Obstacles,
    build_courtyard_obstacles,
    build_obstacles,
    build_pad_keepouts,
    build_pad_obstacles,
    build_pair_obstacles,
    build_rigid_obstacles,
    build_rigid_stops,
    containment,
)
from kibends.seen import ViaSight
from kibends.snapshot import Courtyard, ViaZone
from kibends.via_moves import free_distances

LAYER = "F.Cu"
NET = "SIG"
WIDTH = 0.25
HALF = WIDTH / 2
DEFAULT_CLEARANCE = 0.2
SLOT_WIDTH = 0.6
SLOT_LENGTH = 1.7
"""mm, a plated slot's axes, as a USB-C shield tab's."""
MEDIAL_AXIS_SHARE = 0.05
"""The share of random points that may lie so near a medial axis, where the
nearest feature switches and the distance has no gradient, that a central
difference straddles it."""


def obstacles_of(
    fake: FakeBoard,
    replaced: frozenset[str] = frozenset(),
    *,
    edge_clearance: float = EDGE_CLEARANCE,
    hole_clearance: float = HOLE_CLEARANCE,
) -> Obstacles:
    snap = layer_snapshot(fake, LAYER, replaced)
    return build_obstacles(
        snap,
        NET,
        WIDTH,
        edge_clearance=edge_clearance,
        hole_clearance=hole_clearance,
    )


def by_description(obstacles: Obstacles) -> dict[str, float]:
    return {o.description: o.inflation for o in obstacles.items}


def edge_segments(
    corners: list[tuple[float, float]], closed: bool = True
) -> list[kbt.BoardShape]:
    path = [*corners, corners[0]] if closed else corners
    return [kipy_segment(a, b, layer=BL.BL_Edge_Cuts) for a, b in pairwise(path)]


def points(*xy: tuple[float, float]) -> FloatArray:
    return np.array(xy, dtype=float)


class TestObstacleSet:
    def test_only_the_other_net_pad_inflated_by_the_larger_clearance(self) -> None:
        fake = FakeBoard(
            pads=[
                kipy_pad("same", NET, 0, 0, parent="fp", number="1"),
                kipy_pad("other", "HV", 3, 0, parent="fp", number="2"),
            ],
            footprints=[kipy_footprint("fp", "U1")],
            netclasses={"HV": netclass("HighVoltage", 0.5)},
        )

        assert by_description(obstacles_of(fake)) == {
            "pad U1:2": pytest.approx(0.5 + HALF)
        }

    def test_own_larger_clearance_wins_over_the_pads(self) -> None:
        fake = FakeBoard(
            pads=[kipy_pad("other", "GND", 3, 0)],
            tracks=[kipy_track("sel", NET, (0, 0), (1, 0))],
            netclasses={NET: netclass("Wide", 0.4)},
        )

        assert by_description(obstacles_of(fake, frozenset({"sel"}))) == {
            "pad other": pytest.approx(0.4 + HALF)
        }

    def test_same_net_tht_pad_at_the_endpoint_is_no_obstacle(self) -> None:
        fake = FakeBoard(
            pads=[
                kipy_pad(
                    "tht",
                    NET,
                    0,
                    0,
                    layers=(BL.BL_F_Cu, BL.BL_B_Cu),
                    pad_type=PadType.PT_PTH,
                    drill=1.0,
                )
            ],
            tracks=[kipy_track("sel", NET, (0, 0), (5, 0))],
        )

        assert obstacles_of(fake, frozenset({"sel"})).items == ()

    def test_other_net_tht_pad_and_its_hole(self) -> None:
        fake = FakeBoard(
            pads=[
                kipy_pad(
                    "tht",
                    "GND",
                    0,
                    0,
                    layers=(BL.BL_F_Cu, BL.BL_B_Cu),
                    pad_type=PadType.PT_PTH,
                    drill=1.0,
                )
            ]
        )

        assert by_description(obstacles_of(fake, hole_clearance=0.3)) == {
            "pad tht": pytest.approx(DEFAULT_CLEARANCE + HALF),
            "hole of pad tht": pytest.approx(0.5 + 0.3 + HALF),
        }

    def test_unset_netclass_clearance_uses_the_default(self) -> None:
        fake = FakeBoard(
            pads=[kipy_pad("other", "GND", 3, 0)],
            netclasses={NET: netclass("Bare"), "GND": netclass("AlsoBare")},
            default_clearance=0.15,
        )

        assert by_description(obstacles_of(fake)) == {
            "pad other": pytest.approx(0.15 + HALF)
        }

    def test_pad_clearance_override_larger_than_both_netclasses(self) -> None:
        fake = FakeBoard(
            pads=[kipy_pad("other", "GND", 3, 0, override=0.7)],
            netclasses={"GND": netclass("Power", 0.3)},
        )

        assert by_description(obstacles_of(fake)) == {
            "pad other": pytest.approx(0.7 + HALF)
        }

    def test_npth_mounting_hole_without_net_is_an_obstacle_on_every_layer(
        self,
    ) -> None:
        fake = FakeBoard(
            pads=[
                kipy_pad("mh", "", 5, 5, layers=(), pad_type=PadType.PT_NPTH, drill=3.2)
            ]
        )

        obstacles = obstacles_of(fake)

        assert by_description(obstacles) == {
            "hole of pad mh": pytest.approx(1.6 + HOLE_CLEARANCE + HALF)
        }
        (hole,) = obstacles.items
        assert hole.geometry.equals(Point(5, 5))

    def test_a_slot_is_a_capsule_rotated_with_its_pad(self) -> None:
        # 0.6 x 1.7 mm, long along the pad's y, rotated 90 degrees: along x.
        fake = FakeBoard(
            pads=[
                kipy_pad(
                    "slot",
                    "",
                    5,
                    5,
                    layers=(),
                    pad_type=PadType.PT_NPTH,
                    slot=(SLOT_WIDTH, SLOT_LENGTH),
                    angle=90,
                )
            ]
        )
        keep = SLOT_WIDTH / 2 + HOLE_CLEARANCE + HALF
        beyond = 0.1

        obstacles = obstacles_of(fake)

        (hole,) = obstacles.items
        assert hole.inflation == pytest.approx(keep)
        reach = (SLOT_LENGTH - SLOT_WIDTH) / 2
        assert hole.geometry.equals_exact(
            LineString([(5 - reach, 5), (5 + reach, 5)]), NM_TOLERANCE
        )
        beside = (5.0, 5 + keep + beyond)
        off_end = (5 + reach + keep + beyond, 5.0)
        distances, _ = obstacles.signed_distance(np.array([beside, off_end]))
        assert distances == pytest.approx([beyond, beyond])

    def test_an_unplated_hole_of_its_own_net_is_an_obstacle(self) -> None:
        fake = FakeBoard(
            pads=[
                kipy_pad("np", NET, 5, 5, layers=(), pad_type=PadType.PT_NPTH, drill=1)
            ]
        )

        assert by_description(obstacles_of(fake)) == {
            "hole of pad np": pytest.approx(0.5 + HOLE_CLEARANCE + HALF)
        }

    def test_same_net_pads_and_tracks_beside_the_chain_are_no_obstacle(self) -> None:
        fake = FakeBoard(
            pads=[kipy_pad("beside", NET, 2, 0.4)],
            tracks=[
                kipy_track("sel", NET, (0, 0), (5, 0)),
                kipy_track("locked", NET, (0, 0.3), (5, 0.3)),
            ],
        )

        assert by_description(obstacles_of(fake, frozenset({"sel"}))) == {}

    def test_other_net_tracks_and_vias_but_not_same_net_ones(self) -> None:
        fake = FakeBoard(
            tracks=[
                kipy_track("sel", NET, (0, 0), (5, 0)),
                kipy_track("stub", NET, (5, 0), (5, 3)),
                kipy_track("gnd", "GND", (0, 2), (5, 2), width=0.4),
            ],
            vias=[
                kipy_via("v1", NET, 5, 3),
                kipy_via("v2", "GND", 8, 8, diameter=0.8, drill=0.4),
            ],
        )

        assert by_description(obstacles_of(fake, frozenset({"sel"}))) == {
            "track gnd": pytest.approx(0.2 + DEFAULT_CLEARANCE + HALF),
            "via v2": pytest.approx(0.4 + DEFAULT_CLEARANCE + HALF),
            "hole of via v2": pytest.approx(0.2 + HOLE_CLEARANCE + HALF),
        }

    @pytest.mark.parametrize("net", [NET, ""], ids=["of a net", "of no net"])
    def test_copper_text_is_an_obstacle(self, net: str) -> None:
        fake = FakeBoard(texts=[kipy_text("LOGO", 10, 10)])
        snap = layer_snapshot(fake, LAYER)

        assert by_description(build_obstacles(snap, net, WIDTH)) == {
            "copper text 'LOGO'": pytest.approx(DEFAULT_CLEARANCE + HALF)
        }

    def test_no_net_copper_is_no_obstacle_to_a_chain_of_no_net(self) -> None:
        # KiCad's DRC treats all copper of no net as one net.
        fake = FakeBoard(
            pads=[kipy_pad("p", "", 3, 0)],
            tracks=[kipy_track("t", "", (0, 2), (5, 2))],
            shapes=[kipy_segment((0, 4), (5, 4), shape_id="s")],
        )
        snap = layer_snapshot(fake, LAYER)

        assert by_description(build_obstacles(snap, "", WIDTH)) == {}

    def test_copper_shapes_of_other_nets_and_no_net_only(self) -> None:
        fake = FakeBoard(
            shapes=[
                kipy_segment((0, 0), (1, 0), net=NET, shape_id="mine"),
                kipy_segment((0, 1), (1, 1), net="GND", shape_id="gnd"),
                kipy_segment((0, 2), (1, 2), shape_id="loose"),
            ]
        )

        assert set(by_description(obstacles_of(fake))) == {
            "copper shape gnd",
            "copper shape loose",
        }

    def test_track_keepout_is_inflated_by_half_the_width(self) -> None:
        fake = FakeBoard(zones=[kipy_zone(kipy_rect(0, 0, 2, 2), [BL.BL_F_Cu])])

        assert by_description(obstacles_of(fake)) == {
            "track keepout": pytest.approx(HALF)
        }

    def test_a_via_keepout_is_no_obstacle_to_a_track(self) -> None:
        keepout = kipy_zone(
            kipy_rect(0, 0, 2, 2), [BL.BL_F_Cu], keepout_tracks=False, keepout_vias=True
        )

        assert obstacles_of(FakeBoard(zones=[keepout])).items == ()

    def test_copper_zones_are_never_obstacles(self) -> None:
        zone = kipy_zone(kipy_rect(0, 0, 2, 2), [BL.BL_F_Cu], rule_area=False)

        assert obstacles_of(FakeBoard(zones=[zone])).items == ()


NAMING_PAUSE = 0.001
"""s each obstacle takes to name, so that two first reads overlap."""

NAMED_BOARD = FakeBoard(
    pads=[
        kipy_pad("other", "HV", 3, 1),
        kipy_pad("mh", "", 6, 4, layers=(), pad_type=PadType.PT_NPTH, drill=1.2),
    ],
    tracks=[kipy_track("gnd", "GND", (1, 6), (8, 6), width=0.4)],
    vias=[kipy_via("v", "GND", 8, 2, diameter=0.8, drill=0.4)],
    zones=[kipy_zone(kipy_rect(1, 8, 3, 9), [BL.BL_F_Cu])],
    shapes=edge_segments([(0, 0), (10, 0), (10, 10), (0, 10)]),
)


class TestNaming:
    def test_the_items_give_the_field_s_distances(self) -> None:
        field = obstacles_of(NAMED_BOARD)
        edge = field.edge
        assert edge is not None
        rebuilt = Obstacles(field.items, *edge)
        at = np.random.default_rng(0).uniform(-1, 11, size=(200, 2))

        distance, gradient = field.signed_distance(at)
        expected, expected_gradient = rebuilt.signed_distance(at)

        assert {o.description for o in field.items} == {
            "pad other",
            "hole of pad mh",
            "track gnd",
            "via v",
            "hole of via v",
            "track keepout",
        }
        np.testing.assert_allclose(distance, expected, rtol=0, atol=NM_TOLERANCE)
        np.testing.assert_allclose(
            gradient, expected_gradient, rtol=0, atol=NM_TOLERANCE
        )

    def test_items_are_named_once_when_first_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built: list[Obstacle] = []

        @dataclass(frozen=True)
        class Counted(Obstacle):
            def __post_init__(self) -> None:
                built.append(self)

        monkeypatch.setattr(obstacle_module, "Obstacle", Counted)
        field = obstacles_of(NAMED_BOARD)
        assert built == []

        items = field.items
        assert field.items is items
        assert built == list(items)

    def test_two_first_reads_at_once_give_one_tuple(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        @dataclass(frozen=True)
        class Slow(Obstacle):
            def __post_init__(self) -> None:
                time.sleep(NAMING_PAUSE)

        monkeypatch.setattr(obstacle_module, "Obstacle", Slow)
        field = obstacles_of(NAMED_BOARD)
        start = threading.Barrier(2)
        read: list[tuple[Obstacle, ...]] = []

        def first_read() -> None:
            start.wait()
            read.append(field.items)

        threads = [threading.Thread(target=first_read) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(read) == 2
        assert read[0] is read[1]


PAIR_GAP = 0.15
PAIR_HALF_EXTENT = WIDTH + PAIR_GAP / 2
"""From a pair's centreline to the outer edge of either track."""


def pair_track(net: str, y: float) -> ChainCentreline:
    """A straight section track from x = 0 to 5."""
    return ChainCentreline(net, net, WIDTH, DEFAULT_CLEARANCE, points((0, y), (5, y)))


PAIR_TRACKS: list[kbt.Track | kbt.ArcTrack] = [
    kipy_track("P", "P", (0, 0), (5, 0)),
    kipy_track("N", "N", (0, WIDTH + PAIR_GAP), (5, WIDTH + PAIR_GAP)),
    kipy_track("P fan-out", "P", (5, 0), (6, -1)),
]


def pair_obstacles_of(
    fake: FakeBoard,
    *,
    edge_clearance: float = EDGE_CLEARANCE,
    hole_clearance: float = HOLE_CLEARANCE,
) -> Obstacles:
    snap = layer_snapshot(fake, LAYER, frozenset({"P", "N", "P fan-out"}))
    pitch = WIDTH + PAIR_GAP
    return build_pair_obstacles(
        snap,
        pair_track("P", 0.0),
        pair_track("N", pitch),
        PAIR_GAP,
        edge_clearance=edge_clearance,
        hole_clearance=hole_clearance,
    )


class TestPairObstacleSet:
    def test_other_net_copper_keeps_the_larger_clearance_from_the_outer_edge(
        self,
    ) -> None:
        fake = FakeBoard(
            pads=[kipy_pad("hv", "HV", 2, 3), kipy_pad("gnd", "GND", 4, 3)],
            tracks=PAIR_TRACKS,
            netclasses={"HV": netclass("HighVoltage", 0.5), "N": netclass("DP", 0.3)},
        )

        assert by_description(pair_obstacles_of(fake)) == {
            "pad hv": pytest.approx(0.5 + PAIR_HALF_EXTENT),
            "pad gnd": pytest.approx(0.3 + PAIR_HALF_EXTENT),
        }

    def test_own_nets_copper_is_an_obstacle_unless_the_pair_connects_to_it(
        self,
    ) -> None:
        fake = FakeBoard(
            pads=[
                kipy_pad("p end", "P", 0, 0, pad_type=PadType.PT_PTH, drill=0.3),
                kipy_pad("n end", "N", 5, WIDTH + PAIR_GAP),
                kipy_pad("p loose", "P", 2, 2, pad_type=PadType.PT_PTH, drill=0.3),
            ],
            tracks=[
                *PAIR_TRACKS,
                kipy_track("n stub", "N", (0, WIDTH + PAIR_GAP), (0, 2)),
                kipy_track("n loose", "N", (3, 2), (4, 2)),
            ],
            vias=[kipy_via("p via", "P", 5, 0), kipy_via("n via", "N", 1, -2)],
        )

        assert by_description(pair_obstacles_of(fake, hole_clearance=0.3)) == {
            "pad p loose": pytest.approx(DEFAULT_CLEARANCE + PAIR_HALF_EXTENT),
            "hole of pad p loose": pytest.approx(0.15 + 0.3 + PAIR_HALF_EXTENT),
            "track n loose": pytest.approx(HALF + DEFAULT_CLEARANCE + PAIR_HALF_EXTENT),
            "via n via": pytest.approx(0.3 + DEFAULT_CLEARANCE + PAIR_HALF_EXTENT),
            "hole of via n via": pytest.approx(0.15 + 0.3 + PAIR_HALF_EXTENT),
        }

    def test_copper_a_fan_out_connects_to_stays_an_obstacle(self) -> None:
        fake = FakeBoard(pads=[kipy_pad("p fan-out", "P", 6, -1)], tracks=PAIR_TRACKS)

        obstacles = pair_obstacles_of(fake)

        assert by_description(obstacles) == {
            "pad p fan-out": pytest.approx(DEFAULT_CLEARANCE + PAIR_HALF_EXTENT)
        }

    def test_board_edge_and_keepouts_keep_from_the_outer_edge(self) -> None:
        fake = FakeBoard(
            zones=[kipy_zone(kipy_rect(0, 3, 2, 4), [BL.BL_F_Cu])],
            shapes=edge_segments([(-10, -10), (10, -10), (10, 10), (-10, 10)]),
        )

        obstacles = pair_obstacles_of(fake, edge_clearance=0.4)

        assert by_description(obstacles) == {
            "track keepout": pytest.approx(PAIR_HALF_EXTENT)
        }
        inside = np.array([[10.0 - 0.4 - PAIR_HALF_EXTENT, 0.0]])
        assert obstacles.signed_distance(inside)[0][0] == pytest.approx(
            0.0, abs=POSITION_ROUND_OFF
        )


MOVING_NETS = ("GND", "SIG", "HV", "N")
MOVING_VIAS = 30
MOVING_SHARE = 0.4
"""The share of the vias each draw moves."""


def described(field: Obstacles) -> list[tuple[str, float, str, str | None, str | None]]:
    return [
        (o.description, o.inflation, o.geometry.wkb_hex, o.net, o.layer)
        for o in field.items
    ]


class TestMovingVias:
    @pytest.mark.parametrize("seed", range(3))
    def test_fields_leave_them_out_as_a_snapshot_without_them(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        centres = rng.uniform(1, 9, size=(MOVING_VIAS, 2))
        vias = [
            kipy_via(
                f"v{i}",
                MOVING_NETS[i % len(MOVING_NETS)],
                float(x),
                float(y),
                diameter=0.6,
                drill=0.3,
            )
            for i, (x, y) in enumerate(centres)
        ]
        fake = FakeBoard(
            pads=[kipy_pad("p", "HV", 3, 1), kipy_pad("q", "GND", 7, 7)],
            tracks=[kipy_track("gnd", "GND", (1, 6), (8, 6), width=0.4), *PAIR_TRACKS],
            vias=vias,
            shapes=edge_segments([(0, 0), (10, 0), (10, 10), (0, 10)]),
        )
        snap = layer_snapshot(fake, LAYER, frozenset({"P", "N", "P fan-out"}))
        moving = {v.id for v in snap.vias if rng.random() < MOVING_SHARE}
        without = replace(snap, vias=tuple(v for v in snap.vias if v.id not in moving))
        a, b = pair_track("P", 0.0), pair_track("N", WIDTH + PAIR_GAP)
        built = [
            (
                build_obstacles(without, net, WIDTH),
                build_obstacles(snap, net, WIDTH, moving=moving),
            )
            for net in MOVING_NETS
        ]
        built.append(
            (
                build_pair_obstacles(without, a, b, PAIR_GAP),
                build_pair_obstacles(snap, a, b, PAIR_GAP, moving=moving),
            )
        )
        at = rng.uniform(-1, 11, size=(200, 2))

        for expected, field in built:
            assert described(field) == described(expected)
            np.testing.assert_array_equal(
                field.signed_distance(at)[0], expected.signed_distance(at)[0]
            )
        assert moving
        assert not any(
            o.description.endswith(tuple(f"via {i}" for i in moving))
            for _, field in built
            for o in field.items
        )


class TestRigidObstacles:
    """The field of a rigid outline of a moving body's copper."""

    @staticmethod
    def board() -> FakeBoard:
        """A body's two pads, p of NET and q of GND, and its copper text;
        another footprint's pad r of GND, a GND track and a track keepout,
        all on F.Cu."""
        return FakeBoard(
            pads=[
                kipy_pad("p", NET, 0, 0),
                kipy_pad("q", "GND", 1.6, 0),
                kipy_pad("r", "GND", 5, 0),
            ],
            tracks=[kipy_track("gnd", "GND", (0, 3), (5, 3), width=0.4)],
            texts=[kipy_text("R1", 0.8, -2)],
            zones=[kipy_zone(kipy_rect(0, 5, 2, 7), [BL.BL_F_Cu])],
        )

    def test_it_holds_no_moving_body_s_copper_and_no_track_keepout(self) -> None:
        snap = layer_snapshot(self.board(), LAYER)
        (text,) = snap.graphics
        moving = {"p", "q", text.id}

        field = build_rigid_obstacles(snap, NET, moving=moving)

        # Pad q is of another net but of the moving body: no item of the
        # field. Pad r and the track keep the larger clearance from the
        # outline, which has no width.
        (r,) = (p for p in snap.pads if p.id == "r")
        assert by_description(field) == {
            f"pad {r.name}": pytest.approx(DEFAULT_CLEARANCE),
            "track gnd": pytest.approx(0.2 + DEFAULT_CLEARANCE),
        }
        # A chain's field of that board keeps the keepout, as it leaves the
        # moving copper out.
        chain = by_description(build_obstacles(snap, NET, WIDTH, moving=moving))
        assert set(chain) == {f"pad {r.name}", "track gnd", "track keepout"}

    def test_still_copper_text_and_other_pads_are_obstacles(self) -> None:
        snap = layer_snapshot(self.board(), LAYER)

        field = build_rigid_obstacles(snap, NET, moving={"p"})

        assert len(field.items) == 4
        assert "copper text 'R1'" in by_description(field)

    def test_a_pad_s_own_clearance_replaces_its_netclass_s(self) -> None:
        snap = layer_snapshot(self.board(), LAYER)

        field = build_rigid_obstacles(snap, NET, clearance=0.5, moving={"p", "q"})

        assert by_description(field)["track gnd"] == pytest.approx(0.2 + 0.5)

    def test_its_net_s_vias_standing_still_only_stop_it_at_their_rings(self) -> None:
        fake = self.board()
        fake.vias = [
            kipy_via("still", NET, 3, 0),
            kipy_via("moving", NET, 3, 2),
            kipy_via("gnd", "GND", 3, -2),
        ]
        snap = layer_snapshot(fake, LAYER)

        stops = build_rigid_stops(snap, NET, moving={"p", "moving"})

        # Its copper may touch the ring of its net's via, not overlap it.
        assert stops is not None
        assert by_description(stops) == {"via still": pytest.approx(0.3)}
        distance, _ = stops.signed_distance(points((3.3, 0)))
        assert distance[0] == pytest.approx(0.0, abs=NM_TOLERANCE)
        assert build_rigid_stops(snap, "HV", moving={"p"}) is None

    def test_a_pad_keeps_out_of_the_rule_areas_keeping_out_pads(self) -> None:
        fake = self.board()
        fake.zones.append(
            kipy_zone(
                kipy_rect(3, -1, 4, 1),
                [BL.BL_F_Cu],
                keepout_tracks=False,
                keepout_pads=True,
                zone_id="no pads",
            )
        )
        snap = layer_snapshot(fake, LAYER)

        keepouts = build_pad_keepouts(snap)

        # Copper may touch the area, not enter it; the track keepout is
        # none of these.
        assert keepouts is not None
        assert by_description(keepouts) == {"pad keepout": pytest.approx(0.0)}
        distance, _ = keepouts.signed_distance(points((2.9, 0), (3.5, 0)))
        assert distance.tolist() == pytest.approx([0.1, -0.5])
        assert build_pad_keepouts(layer_snapshot(self.board(), LAYER)) is None
        assert [o.id for o in keepouts.items] == ["no pads"]


class TestItemIds:
    """The KiCad id of the item each obstacle was built from."""

    def test_a_built_field_gives_each_item_s_own(self) -> None:
        fake = FakeBoard(
            pads=[
                kipy_pad("p", "GND", 0, 0, pad_type=PadType.PT_PTH, drill=0.3),
                kipy_pad("bare", "GND", 5, 0, pad_type=PadType.PT_NPTH, drill=0.3),
            ],
            tracks=[kipy_track("t", "GND", (0, 3), (5, 3))],
            vias=[kipy_via("v", "GND", 8, 0)],
            shapes=[
                kipy_segment((0, 8), (5, 8), shape_id="line"),
                *edge_segments([(-9, -9), (20, -9), (20, 20), (-9, 20)]),
            ],
            texts=[kipy_text("LOGO", 8, 8)],
            zones=[kipy_zone(kipy_rect(0, 5, 2, 7), [BL.BL_F_Cu], zone_id="area")],
        )

        field = obstacles_of(fake)

        found = {(o.description.split(" ")[0], o.id) for o in field.items}
        assert found >= {
            ("pad", "p"),
            ("hole", "p"),
            ("hole", "bare"),
            ("track", "t"),
            ("track", "area"),
            ("via", "v"),
            ("hole", "v"),
        }
        assert {o.id for o in field.items if o.description.startswith("copper")} == {
            "line",
            "text-LOGO",
        }

    def test_two_texts_keep_nets_of_their_own_beside_their_ids(self) -> None:
        fake = FakeBoard(texts=[kipy_text("A", 0, 0), kipy_text("B", 9, 0)])
        snap = layer_snapshot(fake, LAYER)

        assert [g.kicad_id for g in snap.graphics] == ["text-A", "text-B"]
        # What a run names moving copper by stays the text's own net.
        assert [g.id for g in snap.graphics] == [g.net for g in snap.graphics]
        assert len({g.net for g in snap.graphics}) == 2

    def test_a_courtyard_gives_its_footprint_and_a_still_pad_itself(self) -> None:
        yard = Courtyard("fp", "R1", "F.CrtYd", box(0, 0, 1, 1))
        part = kipy_footprint("fp", items=[kipy_pad("p", "GND", 0, 0)])
        snap = layer_snapshot(FakeBoard(footprints=[part]), LAYER)

        yards = build_courtyard_obstacles([yard])
        pads = build_pad_obstacles(snap, DEFAULT_CLEARANCE, moving=())

        assert [o.id for o in yards.items] == ["fp"]
        assert [o.id for o in pads.items] == ["p"]

    def test_an_id_does_not_tell_obstacles_apart(self) -> None:
        square = box(0, 0, 1, 1)

        assert Obstacle("a", square, 0.1, id="1") == Obstacle("a", square, 0.1, id="2")


class TestBoardEdge:
    def test_point_inside_the_outline_near_the_edge_is_free(self) -> None:
        fake = FakeBoard(shapes=edge_segments([(0, 0), (20, 0), (20, 10), (0, 10)]))

        distance, gradient = obstacles_of(fake).signed_distance(points((1, 5)))

        expected = 1 - EDGE_CLEARANCE - HALF
        assert expected > 0
        assert distance[0] == pytest.approx(expected, abs=NM_TOLERANCE)
        assert gradient[0] == pytest.approx((1, 0))

    def test_edge_clearance_comes_from_the_caller(self) -> None:
        fake = FakeBoard(shapes=edge_segments([(0, 0), (20, 0), (20, 10), (0, 10)]))

        distance, _ = obstacles_of(fake, edge_clearance=0.5).signed_distance(
            points((1, 5))
        )

        assert distance[0] == pytest.approx(1 - 0.5 - HALF, abs=NM_TOLERANCE)

    def test_open_outline_warns_and_adds_no_edge_term(self, log: list[str]) -> None:
        fake = FakeBoard(
            shapes=edge_segments([(0, 0), (20, 0), (20, 10), (0, 10)], closed=False)
        )

        distance, _ = obstacles_of(fake).signed_distance(points((0.1, 5), (-5, 5)))

        assert np.all(np.isinf(distance))
        assert any(line.startswith("WARNING") and "Edge.Cuts" in line for line in log)


SQUARE = Obstacles([Obstacle("square", box(0, 0, 2, 2), 0.5)])


class TestSignedDistance:
    @pytest.mark.parametrize(
        ("point", "distance", "gradient"),
        [
            ((4, 1), 1.5, (1, 0)),
            ((2.5, 1), 0.0, (1, 0)),
            ((2, 1), -0.5, (1, 0)),
            ((0.5, 1), -1.0, (-1, 0)),
            ((1, 1.8), -0.7, (0, 1)),
            ((3, 3), math.sqrt(2) - 0.5, (math.sqrt(0.5), math.sqrt(0.5))),
            ((0, 0), -0.5, (-math.sqrt(0.5), -math.sqrt(0.5))),
        ],
        ids=[
            "outside",
            "on-inflated-boundary",
            "on-raw-boundary",
            "inside-near-left",
            "inside-near-top",
            "outside-corner",
            "on-raw-corner",
        ],
    )
    def test_square(
        self,
        point: tuple[float, float],
        distance: float,
        gradient: tuple[float, float],
    ) -> None:
        d, g = SQUARE.signed_distance(points(point))

        assert d[0] == pytest.approx(distance, abs=NM_TOLERANCE)
        assert g[0] == pytest.approx(gradient, abs=POSITION_ROUND_OFF)

    def test_vectorised_over_many_points(self) -> None:
        d, g = SQUARE.signed_distance(points((4, 1), (0.5, 1), (1, 5)))

        assert d == pytest.approx([1.5, -1.0, 2.5], abs=NM_TOLERANCE)
        assert g.shape == (3, 2)

    def test_round_obstacle_centre_has_a_unit_gradient(self) -> None:
        via = Obstacles([Obstacle("via", Point(1, 1), 0.6)])

        d, g = via.signed_distance(points((1, 1), (2, 1)))

        assert d == pytest.approx([-0.6, 0.4], abs=NM_TOLERANCE)
        assert np.linalg.norm(g, axis=1) == pytest.approx([1, 1])
        assert g[1] == pytest.approx((1, 0))

    def test_point_on_a_track_centreline_gets_its_normal(self) -> None:
        track = Obstacles([Obstacle("track", LineString([(0, 0), (4, 0)]), 0.3)])

        d, g = track.signed_distance(points((2, 0)))

        assert d[0] == pytest.approx(-0.3, abs=NM_TOLERANCE)
        assert abs(g[0][1]) == pytest.approx(1)

    def test_a_farther_obstacle_with_more_clearance_can_be_nearer(self) -> None:
        field = Obstacles(
            [Obstacle("small", Point(0, 0), 0.1), Obstacle("wide", Point(3, 0), 2.5)]
        )

        d, g = field.signed_distance(points((1, 0)))

        assert d[0] == pytest.approx(-0.5, abs=NM_TOLERANCE)
        assert g[0] == pytest.approx((-1, 0))

    def test_overlapping_obstacles_take_the_deepest(self) -> None:
        field = Obstacles(
            [
                Obstacle("a", box(0, 0, 2, 2), 0.0),
                Obstacle("b", box(1, 0, 3, 2), 0.0),
            ]
        )

        d, _ = field.signed_distance(points((1.2, 1)))

        assert d[0] == pytest.approx(-0.8, abs=NM_TOLERANCE)

    def test_no_obstacles_and_no_edge_is_free_everywhere(self) -> None:
        d, g = Obstacles([]).signed_distance(points((0, 0), (5, 5)))

        assert np.all(np.isposinf(d))
        assert np.all(g == 0)

    def test_board_outline_inside_free_outside_and_cutouts_blocked(self) -> None:
        outline = Polygon(
            [(0, 0), (10, 0), (10, 10), (0, 10)], [[(4, 4), (6, 4), (6, 6), (4, 6)]]
        )
        field = Obstacles([], outline, edge_inflation=0.5)

        d, g = field.signed_distance(points((1, 5), (-1, 5), (0, 5), (5, 5), (3, 5)))

        assert d == pytest.approx([0.5, -1.5, -0.5, -1.5, 0.5], abs=NM_TOLERANCE)
        assert g[:3] == pytest.approx(np.array([(1, 0), (1, 0), (1, 0)]))
        assert g[4] == pytest.approx((-1, 0))

    REACH = 1.0
    MIXED = Obstacles(
        [
            Obstacle("square", box(0, 0, 2, 2), 0.5),
            Obstacle("via", Point(6, 1), 0.3),
            Obstacle("track", LineString([(0, 5), (6, 5)]), 0.2),
        ],
        Polygon([(-3, -3), (9, -3), (9, 8), (-3, 8)]),
        edge_inflation=0.3,
    )

    def test_within_reach_matches_the_exact_distance(self) -> None:
        rng = np.random.default_rng(1)
        probe = rng.uniform((-4, -4), (10, 9), size=(400, 2))
        exact_d, exact_g = self.MIXED.signed_distance(probe)
        near = exact_d <= self.REACH

        d, g = self.MIXED.signed_distance(probe, reach=self.REACH)

        assert near.sum() > 50
        assert d[near] == pytest.approx(exact_d[near], abs=NM_TOLERANCE)
        assert g[near] == pytest.approx(exact_g[near], abs=NM_TOLERANCE)

    def test_beyond_reach_may_be_infinite_with_no_gradient(self) -> None:
        far = points((4, 2.8), (3, 6.6))
        exact_d, _ = self.MIXED.signed_distance(far)

        d, g = self.MIXED.signed_distance(far, reach=self.REACH)

        assert np.all(exact_d > self.REACH)
        assert np.all(np.isposinf(d) | (d == pytest.approx(exact_d)))
        assert np.all(g[np.isposinf(d)] == 0)

    def test_outside_the_board_is_reported_whatever_the_reach(self) -> None:
        d, _ = self.MIXED.signed_distance(points((20, 20)), reach=self.REACH)

        assert d[0] < 0

    def test_gradient_matches_finite_differences(self) -> None:
        field = Obstacles(
            [
                Obstacle("pad", box(0, 0, 2, 1), 0.3),
                Obstacle("via", Point(4, 3), 0.5),
                Obstacle("track", LineString([(-2, 4), (1, 6)]), 0.25),
            ],
            box(-5, -5, 10, 10),
            edge_inflation=0.4,
        )
        rng = np.random.default_rng(1)
        pts = rng.uniform(-6, 11, size=(200, 2))

        _, analytic = field.signed_distance(pts)
        step = np.eye(2) * CENTRAL_STEP
        numeric = np.stack(
            [
                (field.signed_distance(pts + s)[0] - field.signed_distance(pts - s)[0])
                / (2 * CENTRAL_STEP)
                for s in step
            ],
            axis=1,
        )

        agree = np.isclose(analytic, numeric, rtol=CENTRAL_RTOL, atol=CENTRAL_ATOL)
        assert agree.all(axis=1).mean() > 1 - MEDIAL_AXIS_SHARE


class TestSegmentsClear:
    def test_segments_against_an_inflated_square(self) -> None:
        starts = points((3, -1), (-1, 1), (2.5, -1), (4, 4), (0, 3), (5, 5))
        ends = points((3, 3), (3, 1), (2.5, 3), (4, 4), (2, 2.4), (5, 5))

        clear = SQUARE.segments_clear(starts, ends)

        assert clear.tolist() == [True, False, True, True, False, True]

    def test_clear_endpoints_with_the_middle_inside(self) -> None:
        starts, ends = points((-1, 1)), points((3, 1))
        d, _ = SQUARE.signed_distance(np.vstack([starts, ends]))

        assert np.all(d > 0)
        assert SQUARE.segments_clear(starts, ends).tolist() == [False]

    def test_segment_crossing_a_track_centreline(self) -> None:
        track = Obstacles([Obstacle("track", LineString([(0, 0), (4, 0)]), 0.3)])

        clear = track.segments_clear(points((2, -1), (2, 1)), points((2, 1), (2, 2)))

        assert clear.tolist() == [False, True]

    def test_segments_against_the_board_edge(self) -> None:
        outline = Polygon(
            [(0, 0), (10, 0), (10, 10), (0, 10)], [[(4, 4), (6, 4), (6, 6), (4, 6)]]
        )
        field = Obstacles([], outline, edge_inflation=0.5)
        starts = points((1, 1), (1, 1), (1, 5), (-3, -3), (1, 1))
        ends = points((9, 1), (11, 1), (9, 5), (-2, -2), (9, 0.4))

        clear = field.segments_clear(starts, ends)

        assert clear.tolist() == [True, False, False, False, False]

    def test_no_obstacles_everything_is_clear(self) -> None:
        clear = Obstacles([]).segments_clear(points((0, 0)), points((1, 1)))

        assert clear.tolist() == [True]

    def test_against_a_board_snapshot(self) -> None:
        fake = FakeBoard(pads=[kipy_pad("p", "GND", 5, 0)])
        field = obstacles_of(fake)
        reach = PAD_HALF_SIZE + DEFAULT_CLEARANCE + HALF

        clear = field.segments_clear(
            points((0, 0), (0, reach + 0.01)), points((10, 0), (10, reach + 0.01))
        )

        assert clear.tolist() == [False, True]


class TestAsDistanceField:
    def test_energy_terms_accept_a_board_snapshot_field(self) -> None:
        fake = FakeBoard(
            pads=[kipy_pad("p", "GND", 5, 0.5)],
            shapes=edge_segments([(-5, -5), (15, -5), (15, 5), (-5, 5)]),
        )
        field: DistanceField = obstacles_of(fake)
        polyline = points((0, 0), (5, 0), (10, 0))

        params = EnergyParams(
            repulsion=0.0,
            falloff_range=1.0,
            clearance_weight=1.0,
            standoff=0.2,
            points_per_edge=3,
        )

        value, gradient = obstacle_energy(polyline, field, params)

        assert value > 0
        assert np.all(np.isfinite(gradient))

    def test_energy_is_finite_with_no_obstacles_at_all(self) -> None:
        params = EnergyParams(
            repulsion=1.0,
            falloff_range=1.0,
            clearance_weight=10.0,
            standoff=0.2,
            points_per_edge=3,
        )
        polyline = points((0, 0), (5, 1), (10, 0))

        value, gradient = total_energy(
            polyline, np.zeros(3, dtype=bool), Obstacles([]), params
        )

        assert np.isfinite(value)
        assert np.all(np.isfinite(gradient))


OTHER_NET = "OTHER"
OTHER_WIDTH = 0.3
OTHER_CLEARANCE = 0.3
PAIR_HALF_WIDTHS = HALF + OTHER_WIDTH / 2
OTHER_NET_INFLATION = OTHER_CLEARANCE + PAIR_HALF_WIDTHS


def other_chain(net: str, *xy: tuple[float, float]) -> ChainCentreline:
    return ChainCentreline(
        f"chain {net}", net, OTHER_WIDTH, OTHER_CLEARANCE, points(*xy)
    )


def neighbours(*others: ChainCentreline) -> ObstacleField:
    return chain_obstacles(NET, WIDTH, DEFAULT_CLEARANCE, others)


BELOW = other_chain(OTHER_NET, (0, 0), (10, 0))
ABOVE = other_chain("THIRD", (0, 2), (10, 2))


class TestChainObstacles:
    def test_a_point_between_two_chains_sees_the_nearer_one(self) -> None:
        d, g = neighbours(BELOW, ABOVE).signed_distance(points((5, 0.8), (5, 1.5)))

        assert d == pytest.approx(
            [0.8 - OTHER_NET_INFLATION, 0.5 - OTHER_NET_INFLATION], abs=NM_TOLERANCE
        )
        assert g[0] == pytest.approx((0, 1), abs=POSITION_ROUND_OFF)
        assert g[1] == pytest.approx((0, -1), abs=POSITION_ROUND_OFF)

    def test_chains_of_different_vertex_counts(self) -> None:
        bent = other_chain("THIRD", (0, 2), (5, 2), (10, 2))

        d, _ = neighbours(BELOW, bent).signed_distance(points((5, 0.8)))

        assert d[0] == pytest.approx(0.8 - OTHER_NET_INFLATION, abs=NM_TOLERANCE)

    def test_a_long_chain_has_no_gap_between_its_pieces(self) -> None:
        # At 2 mm spacing a missing edge leaves its midpoint 1 mm from the
        # nearest vertex, beyond the band.
        xs = np.arange(0.0, 82.0, 2.0)
        long_chain = ChainCentreline(
            "long",
            OTHER_NET,
            OTHER_WIDTH,
            OTHER_CLEARANCE,
            np.column_stack([xs, np.zeros_like(xs)]),
        )
        midpoints = xs[:-1] + 1.0
        height = OTHER_NET_INFLATION / 2
        field = neighbours(long_chain)

        d, _ = field.signed_distance(
            np.column_stack([midpoints, np.full_like(midpoints, height)])
        )
        clear = field.segments_clear(
            np.column_stack([midpoints, np.ones_like(midpoints)]),
            np.column_stack([midpoints, -np.ones_like(midpoints)]),
        )

        assert d == pytest.approx(
            np.full(len(midpoints), height - OTHER_NET_INFLATION), abs=NM_TOLERANCE
        )
        assert not clear.any()

    def test_the_larger_clearance_of_the_pair_wins(self) -> None:
        field = chain_obstacles(NET, WIDTH, 0.5, [BELOW])

        d, _ = field.signed_distance(points((5, 1)))

        assert d[0] == pytest.approx(1 - 0.5 - PAIR_HALF_WIDTHS, abs=NM_TOLERANCE)

    def test_a_same_net_chain_is_no_obstacle(self) -> None:
        same = neighbours(other_chain(NET, (0, 0), (10, 0)))

        d, _ = same.signed_distance(points((5, 0), (5, 1)))
        clear = same.segments_clear(points((5, -1)), points((5, 1)))

        assert np.isinf(d).all()
        assert clear.all()

    def test_gradient_points_away_from_the_nearest_chain(self) -> None:
        diagonal = neighbours(other_chain(OTHER_NET, (0, 0), (4, 4)))

        _, g = diagonal.signed_distance(points((1, 3)))

        assert g[0] == pytest.approx(
            (-math.sqrt(0.5), math.sqrt(0.5)), abs=POSITION_ROUND_OFF
        )

    def test_segments_crossing_the_band_are_not_clear(self) -> None:
        inside = OTHER_NET_INFLATION / 2
        outside = OTHER_NET_INFLATION * 2

        clear = neighbours(BELOW).segments_clear(
            points((5, 1), (1, outside), (1, 1)),
            points((5, -1), (9, outside), (3, inside)),
        )

        assert clear.tolist() == [False, True, False]

    def test_segments_touching_the_band_are_clear(self) -> None:
        """A pair's fan-outs meeting its coupled tracks at a clearance equal
        to its gap: each segment ends exactly at clearance from the other."""
        width, gap = 0.2, 0.15
        half_pitch = (width + gap) / 2
        other = ChainCentreline(
            "chain P",
            "P",
            width,
            gap,
            points((-1, 1 + half_pitch), (0, half_pitch), (5, half_pitch)),
        )
        steps = np.arange(1, 200, dtype=float) * 1e-3
        starts: FloatArray = np.column_stack([-steps, -half_pitch - steps])
        ends = np.tile((0.0, -half_pitch), (len(steps), 1))

        clear = chain_obstacles("N", width, gap, [other]).segments_clear(starts, ends)

        assert clear.all()

    def test_no_other_chains_is_free_everywhere(self) -> None:
        empty = neighbours()

        d, g = empty.signed_distance(points((0, 0), (5, 5)))

        assert np.all(np.isinf(d))
        assert np.all(g == 0)
        assert empty.segments_clear(points((0, 0)), points((5, 5))).tolist() == [True]

    def test_a_zero_length_edge_blocks_segments_around_it(self) -> None:
        dot = neighbours(other_chain(OTHER_NET, (5, 0), (5, 0)))

        clear = dot.segments_clear(points((4, 0.1), (4, 5)), points((6, 0.1), (6, 5)))

        assert clear.tolist() == [False, True]

    def test_a_zero_length_segment_inside_the_band_is_not_clear(self) -> None:
        assert neighbours(BELOW).segments_clear(
            points((5, 0)), points((5, 0))
        ).tolist() == [False]

    def test_a_point_on_a_centreline_gets_its_normal_on_its_right(self) -> None:
        d, g = neighbours(BELOW).signed_distance(points((5, 0)))

        assert d[0] == pytest.approx(-OTHER_NET_INFLATION, abs=NM_TOLERANCE)
        assert g[0] == pytest.approx((0, -1), abs=POSITION_ROUND_OFF)


def random_chains(rng: np.random.Generator) -> list[ChainCentreline]:
    """Random walks of ragged length on both nets, with edges from much
    shorter to much longer than the resampling spacing and one repeated
    vertex."""
    chains: list[ChainCentreline] = []
    for i, net in enumerate([NET, OTHER_NET, "THIRD", NET]):
        count = int(rng.integers(2, 30))
        heading = rng.uniform(0, 2 * math.pi) + np.cumsum(rng.normal(0, 0.6, count - 1))
        steps = rng.uniform(0.05, 1.5) * rng.uniform(0.2, 1.0, (count - 1, 1))
        offsets = steps * np.column_stack([np.cos(heading), np.sin(heading)])
        vertices = rng.uniform(0, 3, 2) + np.vstack([(0, 0), np.cumsum(offsets, 0)])
        if i == 0:
            vertices = np.insert(vertices, 1, vertices[1], axis=0)
        chains.append(
            ChainCentreline(
                f"chain {i}",
                net,
                float(rng.uniform(0.1, 0.5)),
                float(rng.uniform(0.1, 0.4)),
                vertices,
            )
        )
    return chains


def shapely_chain_field(
    net: str, width: float, clearance: float, others: list[ChainCentreline]
) -> Obstacles:
    """The same field as whole-chain centrelines in a shapely `Obstacles`."""
    return Obstacles(
        [
            Obstacle(
                o.description,
                LineString(o.points),
                width / 2 + o.width / 2 + max(clearance, o.clearance),
            )
            for o in others
            if o.net != net
        ]
    )


def probes_around(
    chains: list[ChainCentreline], rng: np.random.Generator
) -> FloatArray:
    """Points at random, and near the vertices and edge midpoints of chains."""
    vertices = np.vstack([c.points for c in chains])
    midpoints = np.vstack([(c.points[1:] + c.points[:-1]) / 2 for c in chains])
    anchors = np.vstack([vertices, midpoints])
    angle = rng.uniform(0, 2 * math.pi, len(anchors))
    radius = rng.uniform(0, 1.5, (len(anchors), 1))
    near = anchors + radius * np.column_stack([np.cos(angle), np.sin(angle)])
    low, high = vertices.min(0) - 2, vertices.max(0) + 2
    return np.vstack([near, rng.uniform(low, high, (200, 2))])


GRADIENT_COMPARISON_MIN_DISTANCE = 1e-3
"""mm: nearer a centreline than this, the gradient is the direction of a
tiny offset and agrees only to within rounding of the nearest point."""


class TestChainFieldMatchesShapely:
    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("reach", [math.inf, 1.0, 0.2])
    def test_signed_distance(self, seed: int, reach: float) -> None:
        rng = np.random.default_rng(seed)
        chains = random_chains(rng)
        probes = probes_around(chains, rng)
        reference = shapely_chain_field(NET, WIDTH, DEFAULT_CLEARANCE, chains)

        d, g = chain_obstacles(NET, WIDTH, DEFAULT_CLEARANCE, chains).signed_distance(
            probes, reach
        )
        d_ref, g_ref = reference.signed_distance(probes, reach)

        np.testing.assert_array_equal(np.isinf(d), np.isinf(d_ref))
        finite = np.isfinite(d_ref)
        np.testing.assert_allclose(
            d[finite], d_ref[finite], rtol=0, atol=POSITION_ROUND_OFF
        )
        centrelines = MultiLineString([c.points for c in chains])
        away = finite & (
            centrelines.distance(shapely.points(probes))
            > GRADIENT_COMPARISON_MIN_DISTANCE
        )
        np.testing.assert_allclose(
            g[away], g_ref[away], rtol=0, atol=POSITION_ROUND_OFF
        )
        np.testing.assert_array_equal(g[~finite], 0.0)

    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("tolerance", [0.0, 0.05])
    def test_segments_clear(self, seed: int, tolerance: float) -> None:
        rng = np.random.default_rng(seed)
        chains = random_chains(rng)
        starts = probes_around(chains, rng)
        angle = rng.uniform(0, 2 * math.pi, len(starts))
        length = rng.uniform(0, 3, (len(starts), 1))
        ends = starts + length * np.column_stack([np.cos(angle), np.sin(angle)])
        reference = shapely_chain_field(NET, WIDTH, DEFAULT_CLEARANCE, chains)

        clear = chain_obstacles(NET, WIDTH, DEFAULT_CLEARANCE, chains).segments_clear(
            starts, ends, tolerance
        )

        np.testing.assert_array_equal(
            clear, reference.segments_clear(starts, ends, tolerance)
        )
        assert 0 < clear.sum() < len(clear)


SPREAD = points((4, 1), (0.5, 1), (1, 5), (2.5, 1), (0, 0), (-3, 2), (12, 0.1))


class TestCompositeField:
    @pytest.mark.parametrize("reach", [math.inf, 1.0])
    def test_composite_of_one_field_is_that_field(self, reach: float) -> None:
        d, g = CompositeField([SQUARE]).signed_distance(SPREAD, reach)
        d_square, g_square = SQUARE.signed_distance(SPREAD, reach)

        np.testing.assert_array_equal(d, d_square)
        np.testing.assert_array_equal(g, g_square)

    @pytest.mark.parametrize("reach", [math.inf, 1.0])
    def test_an_empty_dynamic_field_adds_nothing(self, reach: float) -> None:
        d, g = CompositeField([SQUARE, neighbours()]).signed_distance(SPREAD, reach)
        d_square, g_square = SQUARE.signed_distance(SPREAD, reach)

        np.testing.assert_array_equal(d, d_square)
        np.testing.assert_array_equal(g, g_square)

    def test_takes_the_smallest_distance_with_its_gradient(self) -> None:
        composite = CompositeField(
            [SQUARE, neighbours(other_chain(OTHER_NET, (8, -5), (8, 5)))]
        )

        d, g = composite.signed_distance(points((4, 1), (7, 1)))

        assert d == pytest.approx([1.5, 1 - OTHER_NET_INFLATION], abs=NM_TOLERANCE)
        assert g[0] == pytest.approx((1, 0), abs=POSITION_ROUND_OFF)
        assert g[1] == pytest.approx((-1, 0), abs=POSITION_ROUND_OFF)

    def test_beyond_reach_of_every_field_is_infinite(self) -> None:
        composite = CompositeField([SQUARE, neighbours(BELOW)])

        d, g = composite.signed_distance(points((5, 30)), reach=1.0)

        assert np.isinf(d[0])
        assert g[0] == pytest.approx((0, 0))

    def test_no_fields_is_free_everywhere(self) -> None:
        d, g = CompositeField([]).signed_distance(SPREAD)

        assert np.all(np.isinf(d))
        assert np.all(g == 0)

    def test_a_segment_is_clear_only_if_clear_in_every_field(self) -> None:
        composite = CompositeField([SQUARE, neighbours(BELOW)])

        clear = composite.segments_clear(
            points((-1, 1), (5, 1), (4, 4)), points((3, 1), (5, -1), (6, 4))
        )

        assert clear.tolist() == [False, False, True]


TWO_LAYERS = ("F.Cu", "B.Cu")
NEAR_PAD = np.array([[1.3, 0.0], [0.0, 1.45]])
"""Points beside `ON_EVERY_LAYER`, nearer one side of it than the other."""
ON_EVERY_LAYER = box(-1.0, -1.0, 1.0, 1.0)


def test_one_geometry_on_several_layers_is_one_obstacle() -> None:
    """A pad on two layers, kept from by two amounts, as a via's field
    holds a through-hole pad: the smooth distance is the exact one, not
    the pad's seen tau*ln 2 nearer."""
    field = Obstacles(
        [Obstacle(f"pad on {layer}", ON_EVERY_LAYER, 0.2) for layer in TWO_LAYERS]
        + [Obstacle("hole", ON_EVERY_LAYER, 0.1)]
    )

    smooth, toward = field.smooth_distance(NEAR_PAD, 1.0)

    exact, exact_toward = field.signed_distance(NEAR_PAD)
    np.testing.assert_allclose(smooth, exact, atol=NM_TOLERANCE)
    np.testing.assert_allclose(toward, exact_toward, atol=NM_TOLERANCE)


def test_a_zone_region_on_several_layers_is_one_obstacle() -> None:
    """A via's zone with the same region on two layers: the outside of it
    is seen once, at its exact distance."""
    region = box(-5.0, -5.0, 5.0, 5.0)
    zone = ViaZone("plane", dict.fromkeys(TWO_LAYERS, region), 0.2, 0.0)
    field = containment([zone])
    assert field is not None
    at = np.array([[4.0, 0.0]])

    smooth, _ = field.smooth_distance(at, 1.0)

    assert smooth[0] == pytest.approx(field.signed_distance(at)[0][0], abs=NM_TOLERANCE)


def test_a_zone_s_containment_on_one_layer_is_its_region_there() -> None:
    """A rigid outline lies on one layer: only the zone's region there holds
    it, shrunk by the zone's margin."""
    top, bottom = TWO_LAYERS
    zone = ViaZone(
        "plane",
        {top: box(-5.0, -5.0, 5.0, 5.0), bottom: box(-1.0, -1.0, 1.0, 1.0)},
        0.2,
        0.0,
    )

    field = containment([zone], top)

    assert field is not None
    distance, _ = field.signed_distance(np.array([[4.0, 0.0]]))
    assert distance[0] == pytest.approx(1.0 - zone.margin, abs=NM_TOLERANCE)
    assert containment([zone], "In2.Cu") is None


TRACK_INFLATION = 0.35
BESIDE_JOINT = np.column_stack([np.linspace(4.9, 5.1, 9), np.full(9, 0.45)])
"""Points beside the joint at (5, 0) of `split_track`, some as near to
either segment."""
OUTSIDE_BEND = np.column_stack(
    [
        5.0 + 0.45 * np.cos(angles := np.linspace(-1.87, -0.49, 9)),
        0.45 * np.sin(angles),
    ]
)
"""Points around the outside of the bend at (5, 0) of `bent_track`."""


def _track(*corners: tuple[float, float]) -> list[Obstacle]:
    """A static track through `corners`, one item per segment, as a board
    gives its segments."""
    return [
        Obstacle(f"track segment {k}", LineString([a, b]), TRACK_INFLATION)
        for k, (a, b) in enumerate(pairwise(corners))
    ]


def test_a_track_of_two_segments_is_as_near_beside_its_joint_as_one() -> None:
    """The segments of a track meet end to end and are one obstacle: beside
    the joint the smooth distance is the one-segment track's, not tau*ln 2
    nearer."""
    split = Obstacles(_track((0.0, 0.0), (5.0, 0.0), (10.0, 0.0)))
    whole = Obstacles(_track((0.0, 0.0), (10.0, 0.0)))

    smooth, toward = split.smooth_distance(BESIDE_JOINT, 1.0)

    expected, expected_toward = whole.smooth_distance(BESIDE_JOINT, 1.0)
    np.testing.assert_allclose(smooth, expected, atol=NM_TOLERANCE)
    np.testing.assert_allclose(toward, expected_toward, atol=NM_TOLERANCE)


def test_a_bent_track_is_at_its_exact_distance_outside_its_bend() -> None:
    """Outside a bend of a track, where both segments are as near, the
    smooth distance is the exact one."""
    bent = Obstacles(_track((0.0, 0.0), (5.0, 0.0), (10.0, 5.0)))

    smooth, toward = bent.smooth_distance(OUTSIDE_BEND, 1.0)

    exact, exact_toward = bent.signed_distance(OUTSIDE_BEND)
    np.testing.assert_allclose(smooth, exact, atol=NM_TOLERANCE)
    np.testing.assert_allclose(toward, exact_toward, atol=NM_TOLERANCE)


def test_tracks_of_two_inflations_meeting_end_to_end_are_two_obstacles() -> None:
    """A width change, a track meeting one of another inflation end to
    end: two obstacles, each kept from by its own amount."""
    narrow_inflation, wide_inflation, height = 0.3, 0.4, 0.55
    narrow = Obstacle("narrow", LineString([(0.0, 0.0), (5.0, 0.0)]), narrow_inflation)
    wide = Obstacle("wide", LineString([(5.0, 0.0), (10.0, 0.0)]), wide_inflation)
    field = Obstacles([narrow, wide])
    # Above the narrow one, as near to the wide one's end.
    apart = math.sqrt((height - narrow_inflation + wide_inflation) ** 2 - height**2)
    at = np.array([[5.0 - apart, height]])

    smooth, _ = field.smooth_distance(at, 1.0)

    exact = field.signed_distance(at)[0][0]
    assert smooth[0] == pytest.approx(
        exact - SMOOTH_WIDTH * math.log(2), abs=NM_TOLERANCE
    )


SCENE_OUTLINE = box(-3.0, -3.0, 9.0, 4.0)
SCENE_EDGE_INFLATION = 0.4
SCENE = [
    Obstacle("rectangular pad", box(0.0, 0.0, 1.0, 0.6), 0.3),
    Obstacle("round pad", Point(3.0, 0.3).buffer(0.4), 0.25),
    Obstacle(
        "copper with a hole",
        Polygon(
            box(5.0, -1.0, 7.0, 1.0).exterior.coords,
            [box(5.5, -0.5, 6.5, 0.5).exterior.coords],
        ),
        0.2,
    ),
    Obstacle("track", LineString([(0.0, 2.0), (4.0, 2.5)]), 0.35),
    Obstacle("via", Point(6.0, 2.5), 0.5),
    Obstacle("keepout", box(-2.0, -2.0, -1.5, -1.5), 0.0),
]
"""Static copper of every kind, each item an obstacle of its own, inside
`SCENE_OUTLINE`."""


def _scene_points(seed: int) -> FloatArray:
    """Points around and between `SCENE`'s items, some outside the board."""
    return np.random.default_rng(seed).uniform((-4.0, -4.0), (10.0, 5.0), (400, 2))


def _shapely_smooth(points: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The smooth minimum over `SCENE` and its board edge, each obstacle at
    the exact distance shapely gives with it alone (`signed_distance`)."""
    alone = [Obstacles([item]) for item in SCENE]
    alone.append(Obstacles([], SCENE_OUTLINE, SCENE_EDGE_INFLATION))
    answers = [field.signed_distance(points) for field in alone]
    count = len(points)
    point = np.tile(np.arange(count), len(answers))
    distance = np.concatenate([d for d, _ in answers])
    smooth, share = smooth_minimum(point, distance, count)
    gradient = weighted_sum(
        point, share, np.concatenate([g for _, g in answers]), count
    )
    return smooth, gradient


class TestEdgeList:
    """The static field from its edges agrees with shapely's exact distance."""

    @pytest.mark.parametrize("seed", [1, 2])
    def test_matches_shapely_per_obstacle_everywhere(self, seed: int) -> None:
        points = _scene_points(seed)
        field = Obstacles(SCENE, SCENE_OUTLINE, SCENE_EDGE_INFLATION)

        smooth, toward = field.smooth_distance(points)

        expected, expected_toward = _shapely_smooth(points)
        np.testing.assert_allclose(smooth, expected, atol=POSITION_ROUND_OFF, rtol=0.0)
        np.testing.assert_allclose(
            toward, expected_toward, atol=POSITION_ROUND_OFF, rtol=0.0
        )

    def test_matches_shapely_within_reach(self) -> None:
        reach = 0.3
        points = _scene_points(3)
        field = Obstacles(SCENE, SCENE_OUTLINE, SCENE_EDGE_INFLATION)

        smooth, toward = field.smooth_distance(points, reach)

        expected, expected_toward = _shapely_smooth(points)
        near = expected <= reach
        assert near.any() and not near.all()
        np.testing.assert_allclose(
            smooth[near], expected[near], atol=POSITION_ROUND_OFF, rtol=0.0
        )
        np.testing.assert_allclose(
            toward[near], expected_toward[near], atol=POSITION_ROUND_OFF, rtol=0.0
        )
        assert (smooth[~near] > reach).all()

    def test_is_the_exact_distance_where_one_obstacle_is_nearest(self) -> None:
        points = _scene_points(4)
        field = Obstacles(SCENE, SCENE_OUTLINE, SCENE_EDGE_INFLATION)
        alone = [Obstacles([item]).signed_distance(points)[0] for item in SCENE]
        edge = Obstacles([], SCENE_OUTLINE, SCENE_EDGE_INFLATION)
        every = np.sort(np.vstack([*alone, edge.signed_distance(points)[0]]), axis=0)
        reach = 1.0
        single = (every[1] - every[0] > SMOOTH_REACH) & (every[0] <= reach)

        smooth, toward = field.smooth_distance(points, reach)

        exact, exact_toward = field.signed_distance(points)
        assert single.sum() > len(points) // 2
        np.testing.assert_allclose(
            smooth[single], exact[single], atol=POSITION_ROUND_OFF, rtol=0.0
        )
        np.testing.assert_allclose(
            toward[single], exact_toward[single], atol=POSITION_ROUND_OFF, rtol=0.0
        )

    @pytest.mark.parametrize(
        ("item", "at"),
        [
            (Obstacle("big pad", box(0.0, 0.0, 4.0, 4.0), 0.2), (2.0, 1.5)),
            (Obstacle("pad", box(0.0, 0.0, 1.0, 0.6), 0.3), (1.0, 0.3)),
            (Obstacle("pad", box(0.0, 0.0, 1.0, 0.6), 0.3), (1.0, 0.6)),
            (Obstacle("keepout", box(0.0, 0.0, 1.0, 0.6), 0.0), (1.2, 0.3)),
            (Obstacle("keepout", box(0.0, 0.0, 1.0, 0.6), 0.0), (0.9, 0.3)),
            (Obstacle("track", LineString([(0.0, 0.0), (2.0, 0.0)]), 0.3), (1.0, 0.0)),
        ],
        ids=[
            "deep inside a pad",
            "on a pad's side",
            "at a pad's corner",
            "beside an item of no inflation",
            "inside an item of no inflation",
            "on a centreline",
        ],
    )
    def test_single_item(self, item: Obstacle, at: tuple[float, float]) -> None:
        field = Obstacles([item])
        point = np.array([at])

        smooth, toward = field.smooth_distance(point, 0.3)

        exact, exact_toward = field.signed_distance(point)
        np.testing.assert_allclose(smooth, exact, atol=POSITION_ROUND_OFF, rtol=0.0)
        np.testing.assert_allclose(
            toward, exact_toward, atol=POSITION_ROUND_OFF, rtol=0.0
        )

    def test_far_outside_the_board_is_reported(self) -> None:
        field = Obstacles([], SCENE_OUTLINE, SCENE_EDGE_INFLATION)
        points = np.array([[50.0, 0.0], [0.0, 0.0], [9.0, 0.0]])

        smooth, toward = field.smooth_distance(points, 0.3)

        exact, exact_toward = field.signed_distance(points)
        assert smooth[0] == pytest.approx(
            -41.0 - SCENE_EDGE_INFLATION, abs=POSITION_ROUND_OFF
        )
        assert smooth[1] == np.inf
        np.testing.assert_allclose(
            smooth[[0, 2]], exact[[0, 2]], atol=POSITION_ROUND_OFF, rtol=0.0
        )
        np.testing.assert_allclose(
            toward[[0, 2]], exact_toward[[0, 2]], atol=POSITION_ROUND_OFF, rtol=0.0
        )

    def test_no_items_and_no_outline_is_free(self) -> None:
        smooth, toward = Obstacles([]).smooth_distance(np.zeros((3, 2)), 0.3)

        assert (smooth == np.inf).all()
        assert (toward == 0.0).all()


def _shapely_by_obstacle(
    points: FloatArray, below: float
) -> dict[tuple[int, int], float]:
    """Each point's distance to each of `SCENE`'s items and its board edge,
    obstacles 0 to 6, with each alone (`signed_distance`), where below
    `below`."""
    alone = [Obstacles([item]) for item in SCENE]
    alone.append(Obstacles([], SCENE_OUTLINE, SCENE_EDGE_INFLATION))
    return {
        (p, o): float(d)
        for o, field in enumerate(alone)
        for p, d in enumerate(field.signed_distance(points)[0])
        if d < below
    }


class TestStaticDistances:
    """Each obstacle's exact distance from the static edges, as a clearance
    check judges it item by item."""

    @pytest.mark.parametrize("below", [0.3, -0.05])
    def test_matches_shapely_item_by_item(self, below: float) -> None:
        points = _scene_points(5)
        field = Obstacles(SCENE, SCENE_OUTLINE, SCENE_EDGE_INFLATION)

        got = static_distances(field, points, below)

        expected = _shapely_by_obstacle(points, below)
        found = {
            (int(p), int(o)): float(d)
            for p, o, d in zip(got.point, got.obstacle, got.distance, strict=True)
        }
        assert found.keys() == expected.keys()
        np.testing.assert_allclose(
            [found[key] for key in expected],
            list(expected.values()),
            atol=POSITION_ROUND_OFF,
            rtol=0.0,
        )

    def test_a_many_edged_item_matches_shapely(self) -> None:
        disc = Point(0.0, 0.0).buffer(3.0, quad_segs=256)
        assert len(disc.exterior.coords) - 1 > INDEXED_EDGES
        field = Obstacles([Obstacle("logo", disc, 0.3)])
        points = np.random.default_rng(7).uniform(-4.0, 4.0, (200, 2))

        got = static_distances(field, points, math.inf)

        assert got.point.tolist() == list(range(len(points)))
        np.testing.assert_allclose(
            got.distance,
            field.signed_distance(points)[0],
            atol=POSITION_ROUND_OFF,
            rtol=0.0,
        )

    def test_without_a_bound_holds_each_point_s_nearest(self) -> None:
        points = _scene_points(6)
        field = Obstacles(SCENE, SCENE_OUTLINE, SCENE_EDGE_INFLATION)

        got = static_distances(field, points, math.inf)

        nearest = np.full(len(points), np.inf)
        np.minimum.at(nearest, got.point, got.distance)
        np.testing.assert_allclose(
            nearest, field.signed_distance(points)[0], atol=POSITION_ROUND_OFF, rtol=0.0
        )

    def test_a_via_inside_obstacles_of_two_parts_is_inside_both(self) -> None:
        """Each part numbers its obstacles from 0: a via's clearance check
        still tells the first obstacle of one part from that of another."""
        first = Obstacles([Obstacle("pad", Point(0.0, 0.0), 0.5)])
        second = Obstacles([Obstacle("via", Point(0.2, 0.0), 0.5)])
        at = [np.array([0.1, 0.0])]

        got = free_distances(
            [[CompositeField([first, second])]], ViaSight([{}], [{}], 0), [], at, 0.0
        )

        assert len(set(got.static.key.tolist())) == 2


JOINT_EXTENT = 0.1
"""Half the width of the tracks meeting at a joint, mm."""
JOINT_INFLATION = 0.3
"""How far a clearance check keeps from the tracks' centrelines, mm."""


def _joint(
    branch: LineString,
    *,
    net: str | None = "N",
    extent: float = JOINT_EXTENT,
    inflation: float = JOINT_INFLATION,
    layer: str | None = LAYER,
) -> Obstacles:
    """A track of net N on LAYER along x from 0 to 4 mm and `branch`, the
    second item, of `net` on `layer`, reaching `extent` beyond its
    centreline."""
    return Obstacles(
        [
            Obstacle(
                "track",
                LineString([(0.0, 0.0), (4.0, 0.0)]),
                JOINT_INFLATION,
                "N",
                JOINT_EXTENT,
                LAYER,
            ),
            Obstacle("branch", branch, inflation, net, extent, layer),
        ]
    )


JUNCTION = np.array([[2.0, 0.1]])
"""A point inside the clearance of the track of `_joint` and of a branch
leaving it at (2, 0)."""


class TestClearanceObstacles:
    """Connected copper of one net is one obstacle to a clearance check,
    however the energy splits it: a via inside its clearance that slides
    along it enters no new copper's."""

    @pytest.mark.parametrize(
        ("field", "at"),
        [
            (_joint(LineString([(2.0, 0.0), (2.0, 2.0)])), JUNCTION),
            (
                _joint(LineString([(4.0, 0.0), (6.0, 0.0)]), inflation=0.4, extent=0.2),
                np.array([[4.0, 0.1]]),
            ),
            (_joint(LineString([(2.0, 0.15), (2.0, 2.0)])), JUNCTION),
        ],
        ids=["t-junction", "width-change", "overlapping"],
    )
    def test_connected_copper_of_one_net_is_one(
        self, field: Obstacles, at: FloatArray
    ) -> None:
        assert judged_obstacles(field, at) == 1

    @pytest.mark.parametrize(
        "field",
        [
            _joint(LineString([(2.0, 0.0), (2.0, 2.0)]), net="M"),
            _joint(LineString([(2.0, 0.0), (2.0, 2.0)]), net=None),
            _joint(LineString([(2.0, 0.0), (2.0, 2.0)]), layer="B.Cu"),
            _joint(LineString([(2.0, -1.0), (2.0, 2.0)]), layer="B.Cu"),
            _joint(LineString([(2.0, 0.0), (2.0, 2.0)]), layer=None),
            _joint(LineString([(2.0, 0.25), (2.0, 2.0)])),
        ],
        ids=[
            "other-net",
            "not-copper",
            "other-layer",
            "crossing-on-another-layer",
            "of-no-layer",
            "apart",
        ],
    )
    def test_other_items_stay_apart(self, field: Obstacles) -> None:
        assert judged_obstacles(field, JUNCTION) == 2

    def test_distances_judge_connected_copper_as_one(self) -> None:
        field = _joint(LineString([(2.0, 0.0), (2.0, 2.0)]))
        at = np.array([[2.0, -0.1], [2.1, 1.0]])

        got = static_distances(field, at, math.inf)

        assert got.point.tolist() == [0, 1]
        np.testing.assert_allclose(
            got.distance, [0.1 - JOINT_INFLATION] * 2, atol=POSITION_ROUND_OFF, rtol=0.0
        )

    def test_a_board_s_tracks_meeting_at_a_width_change_are_one(self) -> None:
        fake = FakeBoard(
            tracks=[
                kipy_track("narrow", "GND", (0, 0), (2, 0), width=WIDTH),
                kipy_track("wide", "GND", (2, 0), (4, 0), width=2 * WIDTH),
                kipy_track("other", "VCC", (5, 0), (7, 0), width=2 * WIDTH),
            ]
        )
        field = obstacles_of(fake)

        assert judged_obstacles(field, np.array([[2.0, 0.3]])) == 1
        assert judged_obstacles(field, np.array([[4.5, 0.0]])) == 2
