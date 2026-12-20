"""The pairwise via term: what a ground via and a regular one, or ground
vias of two ground nets, give each other, and what plated through-hole pads
standing still give the moving vias, summed over every pair in range; the
term is Rust's (`kibends._core.ViaPairs`; its design is in
`kibends_core::vias::pairs`).

A ground via is on one of the run's ground nets, a regular one on any other
net (`vias.ViaInput.ground`, `vias.StaticVia`). Two vias interact as
`vias.pair_kind` says, only where their layer spans overlap: a ground via
and a regular one attract to a neutral distance, ground vias of two ground
nets repel with the full obstacle term, and vias of one net that is a
ground net or has a copper zone (`vias.ViaInput.spreads`) spread apart by
the repulsion alone. The pairs of other nets are left out
of the optimizer's nearest-only via terms and out of a moving via's static
field (`obstacles.split_via_obstacles`); clearance judging is unchanged:
the pairs keep the distances `obstacles.via_via_inflation` gives.

A pad's barrel connects the planes as a via does (`vias.StaticPad`), standing
still or moving with its footprint, which its hole's wall carries
(`members.Wall.pair`; `kibends_core::vias::pairs::Carrier`). A moving
via and a pad interact at the barrel distance, the distance to the pad's
hole, the segment between the centres of a slot's round ends or the
centre of a round drill, less half the drill: a ground side and a regular
one attract alone, with no obstacle term, and a via whose net spreads
spreads from a pad of its net by the repulsion alone; anything else gives
nothing. A pad standing still stays in the moving via's static field,
which keeps clearance from its copper; a moving pad's copper and hole are
the members'.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from kibends import _core
from kibends.energy import EnergyParams, FloatArray
from kibends.obstacles import core_via, core_zones
from kibends.vias import StaticPad, StaticVia, ViaInput


class ViaPairs:
    """The pairwise term of a problem's moving vias, with each other and
    with the vias and pads standing still."""

    def __init__(
        self,
        vias: Sequence[ViaInput],
        apart: Sequence[Mapping[int, float]],
        static: Sequence[StaticVia],
        params: EnergyParams,
        *,
        hole_clearance: float,
        hole_to_hole: float,
        pads: Sequence[StaticPad] = (),
        carried: Sequence[tuple[int, FloatArray, StaticPad]] = (),
    ) -> None:
        """The pairs of the problem's moving `vias`, which keep the
        distances `apart` gives from each other, of them with the `static`
        vias, which keep the distances `via_via_inflation` gives with
        `hole_clearance` and `hole_to_hole`, of them with the `pads`
        standing still, and of them with the `carried` pads, each with the
        problem's member of its hole's wall and that ring as drawn."""
        self.vias = vias
        every = [*pads, *(pad for _, _, pad in carried)]
        carriers: list[tuple[int, list[tuple[float, float]]] | None] = [
            *(None for _ in pads),
            *(
                (member, [(float(x), float(y)) for x, y in ring])
                for member, ring, _ in carried
            ),
        ]
        self.core = _core.ViaPairs(
            [core_via(v.via) for v in vias],
            [v.ground for v in vias],
            [v.spreads for v in vias],
            [v.clearance for v in vias],
            [core_zones(v.zones) for v in vias],
            [dict(a) for a in apart],
            [core_via(s.via) for s in static],
            [s.ground for s in static],
            [s.clearance for s in static],
            [p.position for p in every],
            [p.drill for p in every],
            [p.slot for p in every],
            [p.net for p in every],
            [p.ground for p in every],
            [p.clearance for p in every],
            carriers,
            params,
            hole_clearance,
            hole_to_hole,
        )
        self.paired = self.core.paired
        """Per via, the problem's vias it pairs with."""

    @property
    def empty(self) -> bool:
        return self.core.empty

    def energy(
        self,
        positions: Sequence[FloatArray],
        polylines: Sequence[FloatArray] = (),
    ) -> tuple[float, FloatArray]:
        """The term's value with the problem's vias at `positions` and its
        members at `polylines`, which a carried pad needs, and its gradient
        at each via's centre."""
        return self.core.energy(
            np.array(positions, dtype=float).reshape(-1, 2),
            [np.asarray(p, dtype=float) for p in polylines],
        )
