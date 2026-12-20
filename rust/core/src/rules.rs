//! The clearance rules: how far what keeps clear, a track's centreline or a
//! via's centre, keeps from the board's items, as the inflation of each
//! item's raw geometry.
//!
//! A `Keeper` is what keeps clear of the board's items: the copper disc
//! around each point of a track's centreline, or a via's ring and hole at
//! its centre. Copper keeps the larger of both items' netclass clearances
//! beyond both reaches, but copper of the two nets of a diff pair whose
//! netclass sets a narrower diff-pair gap keeps the gap (`PairGap`), as
//! KiCad's DRC does; a via's hole also keeps the hole clearance from
//! copper, and hole-to-hole from other holes. Copper of one net does not
//! interact (decision `kibends-same-net-no-interaction`): a same-net
//! plated hole is part of the connection, so only hole-to-hole applies to
//! it. A moving footprint's hole keeps a via's hole's rules alone, from its
//! wall, as no copper (`Keeper::wall`).
//!
//! On a zone's layers a via also keeps the zone's clearance and margin
//! from other-net copper where that exceeds the netclass rule
//! (`zone_inflation`), so that the next refill reconnects it wherever the
//! other copper ends up. Two vias keep their distance, and a via's zones
//! count against another, only where their spans overlap
//! (`via_via_inflation`).
//!
//! The inflations become the fields' and so the optimizer's numbers, and
//! their order of operations keeps the optimizer's results on the recorded
//! baseline (`tests/test_scipy_baseline.py`) and the same on every
//! platform. Changing it moves moving-via cases into other local minima,
//! so re-run the baseline test after changing it.

use std::collections::HashMap;

use crate::geometry::V2;
use crate::pairs::complementary_net;

/// The span of a via's drill, as copper layer ordinals, low to high.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub low: i32,
    pub high: i32,
}

impl Span {
    /// Whether the layer of `ordinal` lies within the span.
    pub fn reaches(self, ordinal: i32) -> bool {
        self.low <= ordinal && ordinal <= self.high
    }

    /// Whether the two spans overlap.
    pub fn shares(self, other: Span) -> bool {
        self.low <= other.high && other.low <= self.high
    }
}

/// A via, with copper and a hole on the layers of its span.
#[derive(Clone, Debug, PartialEq)]
pub struct Via {
    pub id: String,
    pub net: String,
    pub position: V2,
    pub diameter: f64,
    pub drill: f64,
    pub span: Span,
}

impl Via {
    pub fn reaches(&self, ordinal: i32) -> bool {
        self.span.reaches(ordinal)
    }

    pub fn shares_layer(&self, other: &Via) -> bool {
        self.span.shares(other.span)
    }
}

/// A copper zone of a via's net that may connect to the via, as the rules
/// take it: its own clearance to other nets' copper, how far inside its
/// region the via's centre stays (`ViaZone.margin`), and the layers on
/// which it reaches the via's ring, as ordinals.
#[derive(Clone, Debug, PartialEq)]
pub struct Zone {
    pub clearance: f64,
    pub margin: f64,
    pub layers: Vec<i32>,
}

/// The zones among `zones` a via stays inside on any of `layers`.
pub fn zones_on(zones: &[Zone], layers: &[i32]) -> Vec<Zone> {
    zones
        .iter()
        .filter(|z| z.layers.iter().any(|l| layers.contains(l)))
        .cloned()
        .collect()
}

/// The zones among `zones` on a layer `via` spans. A zone's layers hold
/// only layers its own via spans, so these are the zones on the layers
/// both vias span, as `zones_on` gives them for those layers.
pub fn zones_reaching(zones: &[Zone], via: &Via) -> Vec<Zone> {
    zones
        .iter()
        .filter(|z| z.layers.iter().any(|&l| via.reaches(l)))
        .cloned()
        .collect()
}

/// The board's default copper-to-hole clearance, mm: the hole clearance
/// KiCad's own project templates set.
pub const HOLE_CLEARANCE: f64 = 0.25;
/// The board's default hole-to-hole minimum, mm, as KiCad's templates set
/// it.
pub const HOLE_TO_HOLE: f64 = 0.25;

/// The clearance a keeper keeps from copper of `nets` instead of the
/// larger netclass clearance: the diff-pair gap of a pair whose netclass
/// sets one narrower than its clearance. KiCad's DRC keeps that gap
/// between the two nets of a pair (its implicit netclass rule on
/// `AB.isCoupledDiffPair()`), for tracks, vias and pads alike.
#[derive(Clone, Debug, PartialEq)]
pub struct PairGap {
    /// The other net of a track's or a via's pair; both nets for a
    /// pair's centreline.
    pub nets: Vec<String>,
    pub gap: f64,
}

impl PairGap {
    /// The gap `net` keeps from the other net of its pair, as `gaps`
    /// gives it by net; None where it keeps the netclass clearance.
    pub fn of(net: &str, gaps: &HashMap<String, f64>) -> Option<Self> {
        let gap = *gaps.get(net)?;
        Some(Self {
            nets: vec![complementary_net(net)?],
            gap,
        })
    }

    pub(crate) fn holds(&self, net: &str) -> bool {
        self.nets.iter().any(|n| n == net)
    }
}

/// What keeps clear of the board's items: the copper disc around each
/// point of a track's centreline, or a via's ring and hole at its centre.
///
/// Each method gives the inflation of another item's raw geometry, or None
/// where no rule applies between the two.
#[derive(Clone, Debug, PartialEq)]
pub struct Keeper {
    /// None for a pair's centreline, which keeps clear of every net.
    pub net: Option<String>,
    /// Half the track width, or the via's ring radius, mm.
    pub radius: f64,
    /// Its net's netclass clearance, mm.
    pub clearance: f64,
    pub hole_clearance: f64,
    /// A via's drill radius; None for a track.
    pub hole_radius: Option<f64>,
    pub hole_to_hole: f64,
    /// For a via, the zones it stays inside on the layers at hand.
    pub zones: Vec<Zone>,
    /// The gap it keeps from the other net of its diff pair, if narrower.
    pub pair: Option<PairGap>,
    /// For the wall of a hole with no copper of its own (`Keeper::wall`),
    /// whether the hole is plated; None for copper.
    pub wall: Option<bool>,
}

impl Keeper {
    /// A track of `width` and netclass `clearance` of `net`, None for a
    /// pair's centreline.
    pub fn track(net: Option<&str>, width: f64, clearance: f64, hole_clearance: f64) -> Self {
        Self {
            net: net.map(str::to_owned),
            radius: width / 2.0,
            clearance,
            hole_clearance,
            hole_radius: None,
            hole_to_hole: HOLE_TO_HOLE,
            zones: Vec::new(),
            pair: None,
            wall: None,
        }
    }

    /// The wall of a hole of `net`, plated or not, of a moving footprint:
    /// a ring of no width keeping a via's hole's rules alone, the hole
    /// clearance from copper, but its own net's where `plated`, and
    /// hole-to-hole from every other hole, its net's too. It has no ring of
    /// copper, so it keeps no netclass clearance, zone or diff-pair gap:
    /// its pad's copper keeps those, as an outline of its own.
    pub fn wall(net: &str, plated: bool, hole_clearance: f64, hole_to_hole: f64) -> Self {
        Self {
            net: Some(net.to_owned()),
            radius: 0.0,
            clearance: 0.0,
            hole_clearance,
            hole_radius: Some(0.0),
            hole_to_hole,
            zones: Vec::new(),
            pair: None,
            wall: Some(plated),
        }
    }

    /// `via`, of netclass `clearance`, inside `zones` on the layers at hand.
    pub fn via(
        via: &Via,
        clearance: f64,
        hole_clearance: f64,
        hole_to_hole: f64,
        zones: Vec<Zone>,
    ) -> Self {
        Self {
            net: Some(via.net.clone()),
            radius: via.diameter / 2.0,
            clearance,
            hole_clearance,
            hole_radius: Some(via.drill / 2.0),
            hole_to_hole,
            zones,
            pair: None,
            wall: None,
        }
    }

    /// The keeper keeping `pair` from the other net of its diff pair.
    pub fn with_pair(self, pair: Option<PairGap>) -> Self {
        Self { pair, ..self }
    }

    /// The keeper inside `zones` instead.
    pub fn with_zones(&self, zones: Vec<Zone>) -> Self {
        Self {
            zones,
            ..self.clone()
        }
    }

    /// For copper of `net` reaching `extent` mm beyond its geometry, with
    /// `clearance` its own clearance; None for copper of its own net.
    /// Copper of the other net of its pair keeps the pair's gap instead
    /// (`PairGap`); its zones keep their own rule.
    pub fn copper(&self, net: &str, extent: f64, clearance: f64) -> Option<f64> {
        if let Some(plated) = self.wall {
            let own = plated && self.net.as_deref() == Some(net);
            return (!own).then_some(extent + self.hole_clearance);
        }
        if self.net.as_deref() == Some(net) {
            return None;
        }
        let between = match &self.pair {
            Some(pair) if pair.holds(net) => pair.gap,
            _ => py_max(self.clearance, clearance),
        };
        let inflation = py_max(
            extent + between + self.radius,
            zone_inflation(&self.zones, extent, &[self.clearance, clearance]),
        );
        Some(match self.hole_radius {
            None => inflation,
            Some(hole) => py_max(inflation, extent + hole + self.hole_clearance),
        })
    }

    /// For a hole of `radius` mm of `net`. A same-net plated hole is part
    /// of the connection, so only hole-to-hole applies to it; a wall keeps
    /// hole-to-hole alone from every hole.
    pub fn hole(&self, net: &str, radius: f64, plated: bool) -> Option<f64> {
        if self.wall.is_some() {
            return Some(radius + self.hole_to_hole);
        }
        let mut inflation: Option<f64> = None;
        if self.net.as_deref() != Some(net) || !plated {
            inflation = Some(radius + self.hole_clearance + self.radius);
        }
        if let Some(hole) = self.hole_radius {
            let apart = radius + hole + self.hole_to_hole;
            inflation = Some(inflation.map_or(apart, |i| py_max(i, apart)));
        }
        inflation
    }
}

/// Python's `max(a, b)`: `a` unless `b` is greater.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// How far a via's centre keeps from other-net copper reaching `extent` mm
/// beyond its geometry for the next refill of `zones` to connect it: the
/// refill keeps the larger of the zone's clearance and `clearances` from
/// that copper, and the fill reaches the via's centre by the zone's
/// margin. -inf without zones.
pub fn zone_inflation(zones: &[Zone], extent: f64, clearances: &[f64]) -> f64 {
    zones
        .iter()
        .map(|z| {
            let widest = clearances
                .iter()
                .copied()
                .chain([z.clearance])
                .reduce(py_max)
                .unwrap_or(z.clearance);
            extent + widest + z.margin
        })
        .fold(f64::NEG_INFINITY, py_max)
}

/// The distance a track of `width` and `clearance` keeps its centreline
/// from that of a track of another net of `other_width` and
/// `other_clearance`, mm: both half widths and the larger of both
/// clearances.
pub fn track_inflation(width: f64, clearance: f64, other_width: f64, other_clearance: f64) -> f64 {
    // A keeper of no net keeps clear of every net; tracks have no holes, so
    // its hole clearance is never asked.
    Keeper::track(None, width, clearance, HOLE_CLEARANCE)
        .copper("", other_width / 2.0, other_clearance)
        .unwrap_or(f64::NAN)
}

/// How far `keeper` keeps from `via`'s centre, by its ring and hole, and
/// by `zones`, the zones `via` stays inside where the keeper is, as the
/// via keeps from it (`Keeper::copper`). `clearance` is the via's net's
/// netclass clearance.
pub fn via_inflation(keeper: &Keeper, via: &Via, clearance: f64, zones: &[Zone]) -> Option<f64> {
    let ring = keeper
        .copper(&via.net, via.diameter / 2.0, clearance)
        .map(|ring| {
            py_max(
                ring,
                zone_inflation(zones, keeper.radius, &[keeper.clearance, clearance]),
            )
        });
    let hole = keeper.hole(&via.net, via.drill / 2.0, true);
    match (ring, hole) {
        (Some(r), Some(h)) => Some(py_max(r, h)),
        (r, h) => r.or(h),
    }
}

/// The holes' clearances a via keeps: copper-to-hole and hole-to-hole, mm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoleRules {
    pub hole_clearance: f64,
    pub hole_to_hole: f64,
}

/// The distance `via`'s centre keeps from the wall of a moving footprint's
/// hole of `net`, plated or not (`Keeper::wall`): its ring the hole
/// clearance, but from a plated hole of its net, and its hole
/// hole-to-hole. Its zones keep nothing from a hole: the wall is no
/// copper, and its pad's outline keeps them.
pub fn via_wall_inflation(via: &Via, net: &str, plated: bool, holes: HoleRules) -> Option<f64> {
    let wall = Keeper::wall(net, plated, holes.hole_clearance, holes.hole_to_hole);
    // The wall keeps no netclass clearance, so the via's is never asked.
    via_inflation(&wall, via, f64::NAN, &[])
}

/// The distance `via`'s centre keeps from `other`'s, mm, as a moving via's
/// field counts a via on the board; None if no rule applies, as for two
/// vias whose spans do not overlap. `clearance` and `other_clearance` are
/// their nets' netclass clearances, and `pair` the gap `via` keeps from the
/// other net of its diff pair, the same both ways.
///
/// Rings and holes of another net keep the copper and hole clearances,
/// holes of any net keep hole-to-hole, and rings of another net the
/// clearance and margin of `zones`, the zones `via` stays inside, and of
/// `other_zones`, those `other` stays inside, each on the layers both vias
/// span: given both, the distance is the same both ways.
#[allow(clippy::too_many_arguments)]
pub fn via_via_inflation(
    via: &Via,
    clearance: f64,
    other: &Via,
    other_clearance: f64,
    holes: HoleRules,
    zones: &[Zone],
    other_zones: &[Zone],
    pair: Option<PairGap>,
) -> Option<f64> {
    if !via.shares_layer(other) {
        return None;
    }
    let keeper = Keeper::via(
        via,
        clearance,
        holes.hole_clearance,
        holes.hole_to_hole,
        zones_reaching(zones, other),
    )
    .with_pair(pair);
    via_inflation(
        &keeper,
        other,
        other_clearance,
        &zones_reaching(other_zones, via),
    )
}

/// A chain as the rules take it: its net, width and netclass clearance.
#[derive(Clone, Copy, Debug)]
pub struct Track<'a> {
    pub net: &'a str,
    pub width: f64,
    pub clearance: f64,
}

/// The distance `via`'s centre keeps from `chain`'s centreline, mm: the
/// larger of the copper clearance from the via's ring and the hole
/// clearance from its hole, and the clearance and margin of `zones`, the
/// zones the via stays inside on the chain's layer; None for a chain of
/// its net, which is no obstacle to it. `clearance` is the via's net's,
/// and `pair` the gap it keeps from the other net of its diff pair.
pub fn via_chain_inflation(
    via: &Via,
    clearance: f64,
    chain: Track<'_>,
    hole_clearance: f64,
    zones: &[Zone],
    pair: Option<PairGap>,
) -> Option<f64> {
    if chain.net == via.net {
        return None;
    }
    // Chains have no holes, so the keeper's hole-to-hole is never asked.
    let keeper =
        Keeper::via(via, clearance, hole_clearance, HOLE_TO_HOLE, zones.to_vec()).with_pair(pair);
    keeper.copper(chain.net, chain.width / 2.0, chain.clearance)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn via(net: &str, low: i32, high: i32) -> Via {
        Via {
            id: format!("{net}{low}{high}"),
            net: net.into(),
            position: V2::new(0.0, 0.0),
            diameter: 0.6,
            drill: 0.3,
            span: Span { low, high },
        }
    }

    const HOLES: HoleRules = HoleRules {
        hole_clearance: HOLE_CLEARANCE,
        hole_to_hole: HOLE_TO_HOLE,
    };

    #[test]
    fn same_net_copper_does_not_interact() {
        let keeper = Keeper::track(Some("GND"), 0.25, 0.2, HOLE_CLEARANCE);
        assert_eq!(keeper.copper("GND", 0.1, 0.2), None);
        assert_eq!(keeper.copper("SIG", 0.1, 0.2), Some(0.1 + 0.2 + 0.125));
    }

    #[test]
    fn a_same_net_plated_hole_keeps_only_hole_to_hole() {
        let keeper = Keeper::via(&via("GND", 0, 2), 0.2, HOLE_CLEARANCE, HOLE_TO_HOLE, vec![]);
        assert_eq!(
            keeper.hole("GND", 0.15, true),
            Some(0.15 + 0.15 + HOLE_TO_HOLE)
        );
        let unplated = keeper.hole("GND", 0.15, false).unwrap();
        assert_eq!(
            unplated,
            (0.15 + HOLE_CLEARANCE + 0.3).max(0.15 + 0.15 + HOLE_TO_HOLE)
        );
        let track = Keeper::track(Some("GND"), 0.25, 0.2, HOLE_CLEARANCE);
        assert_eq!(track.hole("GND", 0.15, true), None);
    }

    #[test]
    fn a_hole_s_wall_keeps_the_hole_rules_alone() {
        let wall = Keeper::wall("GND", true, HOLE_CLEARANCE, HOLE_TO_HOLE);
        // Copper of another net keeps the hole clearance from the wall,
        // whatever the netclasses; the wall's own plated net none.
        assert_eq!(wall.copper("SIG", 0.1, 0.5), Some(0.1 + HOLE_CLEARANCE));
        assert_eq!(wall.copper("GND", 0.1, 0.5), None);
        // Every other hole keeps hole-to-hole from it, of its net too.
        assert_eq!(wall.hole("SIG", 0.15, true), Some(0.15 + HOLE_TO_HOLE));
        assert_eq!(wall.hole("GND", 0.15, true), Some(0.15 + HOLE_TO_HOLE));
        assert_eq!(wall.hole("", 0.15, false), Some(0.15 + HOLE_TO_HOLE));
        // An unplated hole keeps the hole clearance from copper of its net.
        let unplated = Keeper::wall("GND", false, HOLE_CLEARANCE, HOLE_TO_HOLE);
        assert_eq!(unplated.copper("GND", 0.1, 0.5), Some(0.1 + HOLE_CLEARANCE));
    }

    #[test]
    fn a_via_keeps_its_ring_and_hole_from_a_wall() {
        let v = via("SIG", 0, 2);
        let ring = 0.3 + HOLE_CLEARANCE;
        let hole = 0.15 + HOLE_TO_HOLE;
        assert_eq!(
            via_wall_inflation(&v, "GND", true, HOLES),
            Some(ring.max(hole))
        );
        let wide = HoleRules {
            hole_clearance: HOLE_CLEARANCE,
            hole_to_hole: 0.5,
        };
        assert_eq!(via_wall_inflation(&v, "GND", true, wide), Some(0.15 + 0.5));
        // Of its net, hole-to-hole alone.
        assert_eq!(via_wall_inflation(&v, "SIG", true, HOLES), Some(hole));
    }

    #[test]
    fn zones_keep_their_clearance_and_margin_and_none_is_minus_infinity() {
        assert_eq!(zone_inflation(&[], 0.3, &[0.2]), f64::NEG_INFINITY);
        let zone = Zone {
            clearance: 0.5,
            margin: 0.1,
            layers: vec![0],
        };
        assert_eq!(zone_inflation(&[zone], 0.3, &[0.2, 0.1]), 0.3 + 0.5 + 0.1);
    }

    #[test]
    fn a_via_with_zones_keeps_the_zone_s_clearance_plus_margin() {
        let zone = Zone {
            clearance: 0.5,
            margin: 0.1,
            layers: vec![0],
        };
        let v = via("GND", 0, 2);
        let track = Track {
            net: "SIG",
            width: 0.2,
            clearance: 0.2,
        };
        let plain = via_chain_inflation(&v, 0.2, track, HOLE_CLEARANCE, &[], None).unwrap();
        let zoned = via_chain_inflation(&v, 0.2, track, HOLE_CLEARANCE, &[zone], None).unwrap();
        assert_eq!(plain, 0.1 + 0.2 + 0.3);
        assert_eq!(zoned, 0.1 + 0.5 + 0.1);
    }

    #[test]
    fn vias_apart_only_where_their_spans_overlap_and_alike_both_ways() {
        let a = via("A", 0, 1);
        let b = via("B", 2, 3);
        assert_eq!(
            via_via_inflation(&a, 0.2, &b, 0.2, HOLES, &[], &[], None),
            None
        );
        let zone = Zone {
            clearance: 0.6,
            margin: 0.1,
            layers: vec![1],
        };
        let c = via("C", 1, 2);
        let ab = via_via_inflation(
            &a,
            0.2,
            &c,
            0.3,
            HOLES,
            std::slice::from_ref(&zone),
            &[],
            None,
        );
        let ba = via_via_inflation(&c, 0.3, &a, 0.2, HOLES, &[], &[zone], None);
        assert_eq!(ab, ba);
        assert_eq!(ab, Some(0.3 + 0.6 + 0.1));
    }

    fn gaps() -> HashMap<String, f64> {
        HashMap::from([("D+".to_owned(), 0.15), ("D-".to_owned(), 0.15)])
    }

    #[test]
    fn a_pair_keeps_its_gap_from_its_other_net_alone() {
        let keeper = Keeper::track(Some("D+"), 0.2, 0.2, HOLE_CLEARANCE)
            .with_pair(PairGap::of("D+", &gaps()));
        assert_eq!(keeper.copper("D-", 0.1, 0.2), Some(0.1 + 0.15 + 0.1));
        assert_eq!(keeper.copper("SIG", 0.1, 0.2), Some(0.1 + 0.2 + 0.1));
        assert_eq!(keeper.copper("D+", 0.1, 0.2), None);
    }

    #[test]
    fn only_a_net_of_a_pair_with_a_gap_has_one() {
        assert_eq!(PairGap::of("SIG", &gaps()), None);
        assert_eq!(PairGap::of("E+", &gaps()), None);
        let found = PairGap::of("D-", &gaps()).unwrap();
        assert_eq!((found.nets, found.gap), (vec!["D+".to_owned()], 0.15));
    }

    #[test]
    fn vias_of_a_pair_keep_its_gap_alike_both_ways() {
        let (a, b) = (via("D+", 0, 2), via("D-", 0, 2));
        let ab = via_via_inflation(
            &a,
            0.2,
            &b,
            0.2,
            HOLES,
            &[],
            &[],
            PairGap::of("D+", &gaps()),
        );
        let ba = via_via_inflation(
            &b,
            0.2,
            &a,
            0.2,
            HOLES,
            &[],
            &[],
            PairGap::of("D-", &gaps()),
        );
        assert_eq!(ab, ba);
        assert_eq!(ab, Some(0.3 + 0.15 + 0.3));
    }

    #[test]
    fn tracks_keep_both_half_widths_and_the_larger_clearance() {
        assert_eq!(track_inflation(0.2, 0.1, 0.4, 0.3), 0.2 + 0.3 + 0.1);
    }
}
