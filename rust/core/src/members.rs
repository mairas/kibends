//! The members of a problem, what they see of each other and their summed
//! energy.
//!
//! A `Member` is a chain or a coupled section as its centreline. The
//! others see a chain as itself and a section as its two tracks
//! (`Member::shown`), laid one after another, then each via's centre twice
//! (`Members::shown_flat`). `Members::seen` gives what each member sees of
//! the others on its layer as a `seen::Seen`: the rule by net and kind, and
//! as exceptions the vias and the tracks a rigid member sees or is seen by
//! outside that rule, so that without rigid members it grows with the
//! members, not with pairs of them. `Members::energy` sums each member's
//! energy in its static field plus what it sees of the others, the
//! distance its obstacle
//! term takes the smooth minimum over both
//! (`field::smooth::combine_fields`), each track and each via an obstacle,
//! and gives its gradient at every vertex and via centre: where a member's
//! obstacle term pulls on another's edge, each obstacle's share of the
//! gradient reaches the ends of its edge nearest the point, and through a
//! section's offset its centreline (`pair_blocks::PairOffset::
//! offset_pullback`). `pull_answers` takes a via's push back to what
//! answers it, by the same shares. `Members::stiffness` gives each
//! vertex's stiffness under its obstacle term, by which a burst scales its
//! variables.
//!
//! Each member's energy, its stiffness and its obstacle term's pull on the
//! others' edges are multiplied by its `Member::weight`: 1 unless the run
//! weighs its members by width (`optimize::problem::Problem::
//! weigh_by_width`), so that where a wide track and a thin one compete for
//! room, a millimetre of detour costs the wide one more and the thin one
//! gives way.
//!
//! Copper of one net does not interact: a chain sees nothing of the
//! chains, tracks and vias of its net, nor of the tracks of the other net
//! of its diff pair, and a section nothing of its two nets' chains, which
//! ignore it too, so that its fan-outs leave it freely.
//!
//! A rigid member is an outline of a footprint's copper, a ring its body
//! carries whole (`Rigid`). It is no track, so the ignore by pair does not
//! reach it: a chain sees the rigid members of the other net of its pair,
//! and a rigid member sees every net but its own, each keeping the pair's
//! gap where its netclass sets one narrower (`Member::keeps_from`). The
//! rigid members of one body do not see each other, whatever their nets,
//! since a footprint may hold its pads closer than their clearance. Where
//! the rule by net would see such copper otherwise, `Members::seen` exempts
//! the net and lists what is seen as exceptions. A rigid member's energy is
//! its obstacle term, and the clearance hinge alone over what only stops
//! it (`Rigid::stops`), as a moving via's stops term is, both integrated
//! along its edges: its length, which its body's motion keeps, would only
//! push the body by round-off, so a body nothing pushes keeps its pose
//! exactly. A footprint's courtyard is a rigid member too, on its
//! courtyard layer, which no copper is on and no via reaches, of a net of
//! its footprint's own, so that it sees only the other footprints'
//! courtyards there. So is each of its pads on its copper layer's pad
//! layer, which holds no other copper and no via reaches, of that net of
//! its footprint's own, so that it sees the other footprints' pads there,
//! whatever their nets, each pair keeping the larger of their clearances.
//!
//! A hole of a moving footprint is a rigid member too, a ring of no width
//! around its hole, its wall (`Wall`), on each copper layer, since a hole
//! crosses every one. It keeps a via's hole's rules alone
//! (`rules::Keeper::wall`), its pad's copper being an outline of its own:
//! the hole clearance from copper of every net but its own where it is
//! plated, whatever their netclasses, and hole-to-hole from the other
//! walls, of its net too, counted on one layer alone, as a moving via's
//! field counts holes on one layer (`Wall::hole_to_hole`). The rule by
//! kind holds it: a wall's kind keeps its own rule from every other's
//! (`Members::seen`), and two walls of one net see each other as
//! exceptions.
//!
//! On a rigid member's edge, where the direction to it is noise, the
//! others' distance to it takes the edge's normal out of its copper
//! (`field::pairs::unit_gradient`), so that two outlines that start
//! touching, as two courtyards may, push each other apart.
//!
//! A member may set its own repulsion range (`Member::falloff_range`),
//! which its obstacle term takes at the run's weight, against its static
//! field and the others alike: a courtyard's, and a pad's on its pad
//! layer, is far shorter than the run's. The members' searches reach as far as the farthest of them needs
//! (`Members::reach`).

use std::borrow::Cow;
use std::sync::Arc;

use rayon::prelude::*;

use crate::energy::EnergyParams;
use crate::energy::integrands::{Curvature, Integrand};
use crate::energy::polyline::{bend_radius_energy, shape_energy};
use crate::energy::quadrature::{edge_curvature, edge_integral, quadrature_points};
use crate::field::Field;
use crate::field::pairs::SmoothAnswer;
use crate::field::smooth::combine_fields;
use crate::geometry::V2;
use crate::neighbours::{NeighbourList, StaticList};
use crate::numeric::clip;
use crate::pair_blocks::PairOffset;
use crate::pairs;
use crate::polylines::LayoutLimits;
use crate::rules::{PairGap, track_inflation};

/// Python's `max(a, b)`: `a` unless `b` is greater.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}
use crate::seen::{Pieces, Seen, Track, Viewer};
use crate::vias::sight::ViaSmooth;

/// A track's net, width and clearance, mm.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub net: String,
    pub width: f64,
    pub clearance: f64,
}

/// A coupled section's offset and its bend, None for no bend-radius limit;
/// with `hinged`, its energy has the bend-radius hinge at that limit.
#[derive(Clone, Debug)]
pub struct Section {
    pub offset: PairOffset,
    pub bend: Option<Bend>,
    pub hinged: bool,
}

impl Section {
    /// Its bend-radius limit, if it has a positive one: what bursts and
    /// laying it out may not newly bend it below.
    pub fn bend_limit(&self) -> Option<f64> {
        self.bend.map(|b| b.limit).filter(|&limit| limit > 0.0)
    }

    /// What laying it out keeps, with a positive limit: its fold length
    /// (`pairs::fold_edge`), the shortest edge laying it out splits, below
    /// which laying it out between bursts merges an edge and where its
    /// short-edge barrier starts, and its bend-radius limit.
    pub fn layout_limits(&self) -> Option<LayoutLimits> {
        let bend = self.bend?;
        let bend_limit = self.bend_limit()?;
        let half_pitch = (self.offset.gap + self.offset.width) / 2.0;
        Some(LayoutLimits {
            shortest: pairs::fold_edge(half_pitch, bend_limit, bend.spacing),
            bend_limit,
        })
    }
}

/// A section's bend-radius limit and the spacing its centreline is laid
/// out at, which each edge's hinge weighs by
/// (`energy::polyline::bend_radius_energy`) and its fold length takes.
#[derive(Clone, Copy, Debug)]
pub struct Bend {
    /// The smallest bend radius its centreline keeps, mm.
    pub limit: f64,
    /// The spacing its centreline is laid out at, mm.
    pub spacing: f64,
}

/// What makes a rigid member the wall of a hole of its footprint, a ring of
/// no width around the hole (`rules::Keeper::wall`): whether the hole is
/// plated, so that copper of its net keeps nothing from it, and the
/// hole-to-hole it keeps from the other walls. Its shown trace's clearance
/// is the hole clearance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wall {
    pub plated: bool,
    /// Hole-to-hole, mm, on the one layer where its hole counts the other
    /// holes; None on the others, where walls keep nothing from each
    /// other.
    pub hole_to_hole: Option<f64>,
}

/// A member's kind as the rule by kind takes it (`Members::seen`): its
/// width and clearance, and its wall's rule if it is one.
type Kind = (f64, f64, Option<Wall>);

/// How far apart two kinds keep their centrelines, mm: two tracks
/// `track_inflation`; a wall and copper both half widths and the wall's
/// hole clearance, its clearance; two walls hole-to-hole where both count
/// holes, else none.
fn kinds_apart(
    (width, clearance, wall): Kind,
    (other_width, other_clearance, other): Kind,
) -> Option<f64> {
    let halves = width / 2.0 + other_width / 2.0;
    match (wall, other) {
        (None, None) => Some(track_inflation(
            width,
            clearance,
            other_width,
            other_clearance,
        )),
        (Some(_), None) => Some(halves + clearance),
        (None, Some(_)) => Some(halves + other_clearance),
        (Some(a), Some(b)) => Some(halves + py_max(a.hole_to_hole?, b.hole_to_hole?)),
    }
}

/// What makes a member rigid: the body whose pose carries it whole
/// (`optimize::problem::Body`), the pad whose copper it rings, if any,
/// the gap it keeps from the other net of its diff pair where that is
/// narrower than the netclass clearance, what only stops it, and the vias
/// of its net standing still that its pad may not cover.
#[derive(Clone)]
pub struct Rigid {
    pub body: usize,
    /// The pad whose copper it rings, a number its pad's other rings share
    /// and no other pad's; None for a copper shape's or text's. A via of
    /// its net is judged against each pad's rings apart, and against no
    /// copper shape or text (`optimize::outlines`).
    pub pad: Option<usize>,
    pub pair: Option<PairGap>,
    /// What stands still and only stops it, without repelling it, each of
    /// its vertices as a moving via's centre: the outside of where the
    /// zones of its net connect it; None if nothing does.
    pub stops: Option<Arc<dyn Field>>,
    /// The rings of its net's vias standing still, each its centre
    /// inflated by its radius (`field::build::rigid_stops`), which its
    /// pad's copper may not newly overlap nor overlap deeper, held apart by
    /// the pads' stop terms (`optimize::outlines::PadStops`); None if none,
    /// for no pad's ring, or with Allow via in pad.
    pub own_net: Option<Arc<dyn Field>>,
    /// For the wall of a hole, its rule; None for copper or a courtyard.
    pub wall: Option<Wall>,
}

/// A chain, or a coupled section as its centreline, or a rigid outline of
/// a footprint's copper.
#[derive(Clone)]
pub struct Member {
    pub layer: String,
    /// What it keeps clear of the others as: a chain itself, a section the
    /// diff pair's outer extent.
    pub viewer: Trace,
    /// The nets whose tracks it ignores: a chain's own and the other net
    /// of its diff pair, a section's two.
    pub ignored: Vec<String>,
    /// What the others see of it: a chain itself, a section its two
    /// tracks.
    pub shown: Vec<Trace>,
    /// Its static field, without any selected chain.
    pub field: Arc<dyn Field>,
    /// Its track width as a chain, mm (`Member::track_width`).
    pub width: f64,
    pub section: Option<Section>,
    /// The width it weighs as where that is not its track width: a stub's
    /// to a via's centre or a pad's anchor, which is as wide as the copper
    /// there allows, is the width of the track it hangs off
    /// (`Member::weight_width`).
    pub weighs_as: Option<f64>,
    /// What its whole energy and its stiffness are multiplied by: 1, or
    /// weighed by width its weight width over the problem's narrowest
    /// (`optimize::problem::Problem::weigh_by_width`).
    pub weight: f64,
    /// For an outline of a footprint's copper, a zero-width ring, the body
    /// that carries it; None for a chain or a section.
    pub rigid: Option<Rigid>,
    /// The range its repulsion falls off over where it sets its own, mm,
    /// at the run's weight, against its static field and the others alike;
    /// None for the run's (`EnergyParams::falloff_range`).
    pub falloff_range: Option<f64>,
}

impl Member {
    /// The width of its copper as a track: a chain's own, a section's
    /// tracks', not the pair's outer extent.
    pub fn track_width(&self) -> f64 {
        self.section.as_ref().map_or(self.width, |s| s.offset.width)
    }

    /// The run's `params` with its own repulsion range where it sets one.
    pub fn params(&self, params: &EnergyParams) -> EnergyParams {
        EnergyParams {
            falloff_range: self.falloff_range.unwrap_or(params.falloff_range),
            ..*params
        }
    }

    /// The width it weighs as by width: `weighs_as`, else its track width.
    pub fn weight_width(&self) -> f64 {
        self.weighs_as.unwrap_or_else(|| self.track_width())
    }

    /// A section's bend-radius limit (`Section::bend_limit`); None for a
    /// chain.
    pub fn bend_limit(&self) -> Option<f64> {
        self.section.as_ref().and_then(Section::bend_limit)
    }

    /// What laying a section out keeps (`Section::layout_limits`); None for
    /// a chain.
    pub fn layout_limits(&self) -> Option<LayoutLimits> {
        self.section.as_ref().and_then(Section::layout_limits)
    }

    /// Whether it sees nothing of the tracks of `net`: its own and those
    /// of `ignored`.
    pub fn ignores(&self, net: &str) -> bool {
        net == self.viewer.net || self.ignored.iter().any(|n| n == net)
    }

    /// What only stops it, if it is rigid and something does
    /// (`Rigid::stops`).
    pub fn stops(&self) -> Option<&Arc<dyn Field>> {
        self.rigid.as_ref().and_then(|r| r.stops.as_ref())
    }

    /// The rings of its net's vias standing still that its outline may
    /// not cover, if it is rigid and has some (`Rigid::own_net`).
    pub fn own_net(&self) -> Option<&Arc<dyn Field>> {
        self.rigid.as_ref().and_then(|r| r.own_net.as_ref())
    }

    /// Its rule, if it is the wall of a hole (`Rigid::wall`).
    pub fn wall(&self) -> Option<Wall> {
        self.rigid.as_ref().and_then(|r| r.wall)
    }

    /// Its kind as the rule by kind takes it, as `trace`.
    fn kind(&self, trace: &Trace) -> Kind {
        (trace.width, trace.clearance, self.wall())
    }

    /// Whether it and `other` are rigid members of one body.
    pub fn same_body(&self, other: &Member) -> bool {
        matches!((&self.rigid, &other.rigid), (Some(a), Some(b)) if a.body == b.body)
    }

    /// The gap its pair keeps from copper of `net`, if it is rigid and
    /// `net` is the other net of its pair.
    fn pair_gap_to(&self, net: &str) -> Option<f64> {
        let pair = self.rigid.as_ref()?.pair.as_ref()?;
        pair.holds(net).then_some(pair.gap)
    }

    /// How far its centreline keeps from `track`, one that `other` shows,
    /// mm (`track_inflation`): None where it sees nothing of it, on another
    /// layer, of its body, or of a net it ignores. A track of a net it
    /// ignores that a rigid member shows, of none of its own nets, it sees
    /// all the same, and a rigid member sees the copper of the other net
    /// of its pair, each keeping the pair's gap where one of them names it,
    /// else the netclass clearance. Where either is a wall, the walls' rule
    /// holds instead (`kinds_apart`), but copper of a plated hole's net,
    /// a chain's or a rigid outline's, keeps nothing from it, and walls of
    /// one net keep hole-to-hole all the same. `Members::seen` applies the
    /// same rule.
    pub fn keeps_from(&self, other: &Member, track: &Trace) -> Option<f64> {
        if other.layer != self.layer || self.same_body(other) {
            return None;
        }
        let me = &self.viewer;
        if let Some(wall) = self.wall().or(other.wall()) {
            let walls = self.wall().is_some() && other.wall().is_some();
            let one_net = self.section.is_none() && track.net == me.net;
            if one_net && wall.plated && !walls {
                return None;
            }
            return kinds_apart(self.kind(me), other.kind(track));
        }
        let gap = self.pair_gap_to(&track.net).or_else(|| {
            other
                .pair_gap_to(&me.net)
                .filter(|_| self.ignores(&track.net))
        });
        let own = track.net == me.net || self.shown.iter().any(|t| t.net == track.net);
        let seen = !self.ignores(&track.net) || (other.rigid.is_some() && !own);
        if !seen && gap.is_none() {
            return None;
        }
        Some(match gap {
            Some(gap) => track_inflation(me.width, gap, track.width, gap),
            None => track_inflation(me.width, me.clearance, track.width, track.clearance),
        })
    }

    /// How many vertices each track it shows at `points` has: a held
    /// section's tracks are its own, whatever its centreline.
    pub fn shown_lengths(&self, points: &[V2]) -> Vec<usize> {
        match &self.section {
            Some(section) if section.offset.held => {
                vec![section.offset.a.len(), section.offset.b.len()]
            }
            Some(_) => vec![points.len(); 2],
            None => vec![points.len()],
        }
    }

    /// What the others see of it at `points`: a chain itself, a section its
    /// two tracks.
    pub fn shown<'a>(&self, points: &'a [V2]) -> Vec<Cow<'a, [V2]>> {
        match &self.section {
            Some(section) => {
                let (a, b) = section.offset.offset(points);
                vec![Cow::Owned(a), Cow::Owned(b)]
            }
            None => vec![Cow::Borrowed(points)],
        }
    }
}

/// The summed energy of members, its gradient at every vertex of every
/// member, and at each via's centre.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Energy {
    pub value: f64,
    pub gradients: Vec<Vec<V2>>,
    pub via_gradients: Vec<V2>,
}

/// What every member's quadrature points see, one member after another.
struct Fields {
    /// Per member, its quadrature points.
    queries: Vec<Vec<V2>>,
    /// Per member, what its points see of the others.
    answers: Vec<SmoothAnswer>,
    /// Where each member's points start, and where the last one's end.
    bounds: Vec<usize>,
    /// The smooth minimum over the static field and the others, and its
    /// gradient.
    distance: Vec<f64>,
    direction: Vec<V2>,
    /// The others' share of it.
    seen_share: Vec<f64>,
}

/// One member's terms in `Members::energy`: its shape and obstacle terms,
/// its bend-radius hinge, their gradient at its vertices and the obstacle
/// integrand's slope at its quadrature points.
struct Terms {
    own: f64,
    bend: Option<f64>,
    gradient: Vec<V2>,
    slope: Vec<f64>,
}

/// The members of a problem, in order.
#[derive(Clone)]
pub struct Members {
    pub members: Vec<Member>,
}

/// Where along each segment from starts[i] to ends[i] its point nearest
/// points[i] lies, from 0 to 1.
pub fn parameter(point: V2, start: V2, end: V2) -> f64 {
    // numpy's `einsum` contracts two columns without fusing the products.
    let along = end - start;
    let squared = along.dot(along);
    let projection = (point - start).dot(along);
    clip(
        projection / if squared > 0.0 { squared } else { 1.0 },
        0.0,
        1.0,
    )
}

fn scaled(s: f64, v: V2) -> V2 {
    V2::new(s * v.x, s * v.y)
}

fn add_to(gradient: &mut [V2], other: &[V2]) {
    for (g, &o) in gradient.iter_mut().zip(other) {
        *g = *g + o;
    }
}

impl Members {
    pub fn new(members: Vec<Member>) -> Self {
        Self { members }
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// What the others see of every member, polylines one after another,
    /// then each via's centre twice, an edge of no length.
    pub fn shown_flat(&self, polylines: &[&[V2]], positions: &[V2]) -> Vec<V2> {
        let mut flat = Vec::new();
        for (member, &points) in self.members.iter().zip(polylines) {
            for part in member.shown(points) {
                flat.extend_from_slice(&part);
            }
        }
        for &at in positions {
            flat.push(at);
            flat.push(at);
        }
        flat
    }

    /// For each member at its polyline, the others on its layer at theirs:
    /// a section sees as its centreline of the diff pair's outer extent,
    /// and is seen as its two tracks. Each via of `rings` is seen by the
    /// members it names, inflated by the distance it gives.
    ///
    /// The tracks of the nets a member does not ignore are seen whole, by
    /// the rule `Seen` applies, but for those of its own body. The vias are
    /// listed as its exceptions, and so, where a rigid member is seen or
    /// sees though the rule by net would not show it, or with the pair's
    /// gap, are each such track's edges, its net being exempt
    /// (`Member::keeps_from`). Without rigid members the work grows with
    /// the members and their edges; each rigid member adds a pass over
    /// every member, as it may be such an exception to any of them.
    pub fn seen(&self, polylines: &[&[V2]], rings: &[Vec<(usize, f64)>]) -> Seen {
        let mut nets: Vec<String> = Vec::new();
        let mut kinds: Vec<Kind> = Vec::new();
        fn number<T: PartialEq + Clone>(values: &mut Vec<T>, value: &T) -> usize {
            values.iter().position(|v| v == value).unwrap_or_else(|| {
                values.push(value.clone());
                values.len() - 1
            })
        }
        let body = |m: &Member| m.rigid.as_ref().map(|r| r.body);
        let mut tracks = Vec::new();
        // Per member, each track it shows: its trace, net, first vertex and
        // vertex count.
        let mut shown: Vec<Vec<(&Trace, usize, usize, usize)>> =
            Vec::with_capacity(self.members.len());
        let mut first = 0;
        for (member, &points) in self.members.iter().zip(polylines) {
            let mut own = Vec::new();
            for (trace, vertices) in member.shown.iter().zip(member.shown_lengths(points)) {
                let net = number(&mut nets, &trace.net);
                tracks.push(Track {
                    first,
                    vertices,
                    layer: member.layer.clone(),
                    net,
                    kind: number(&mut kinds, &member.kind(trace)),
                    body: body(member),
                });
                own.push((trace, net, first, vertices));
                first += vertices;
            }
            shown.push(own);
        }
        let rigid: Vec<usize> = (0..self.members.len())
            .filter(|&i| self.members[i].rigid.is_some())
            .collect();
        let mut viewers = Vec::with_capacity(self.members.len());
        let mut exceptions = vec![Pieces::default(); self.members.len()];
        for (i, member) in self.members.iter().enumerate() {
            let me = &member.viewer;
            let mine = nets.iter().position(|n| *n == me.net);
            // A net no member shows has no tracks to ignore.
            let exempt: Vec<usize> = nets
                .iter()
                .enumerate()
                .filter(|(_, n)| {
                    **n != me.net && (member.ignores(n) || member.pair_gap_to(n).is_some())
                })
                .map(|(k, _)| k)
                .collect();
            let others: Vec<usize> = if member.rigid.is_some() {
                (0..self.members.len()).collect()
            } else {
                rigid.clone()
            };
            for j in others.into_iter().filter(|&j| j != i) {
                let other = &self.members[j];
                // Walls of one net keep hole-to-hole, which the rule by net
                // does not show.
                let walls = member.wall().is_some() && other.wall().is_some();
                for &(trace, net, start, vertices) in &shown[j] {
                    if !exempt.contains(&net) && !(walls && Some(net) == mine) {
                        continue;
                    }
                    if let Some(inflation) = member.keeps_from(other, trace) {
                        let edges = start..start + vertices.saturating_sub(1);
                        exceptions[i]
                            .inflation
                            .extend(std::iter::repeat_n(inflation, edges.len()));
                        exceptions[i].vertex.extend(edges);
                    }
                }
            }
            viewers.push(Viewer {
                layer: member.layer.clone(),
                net: number(&mut nets, &me.net),
                kind: number(&mut kinds, &member.kind(me)),
                exempt,
                body: body(member),
            });
        }
        for (k, ring) in rings.iter().enumerate() {
            for &(i, inflation) in ring {
                exceptions[i].vertex.push(first + 2 * k);
                exceptions[i].inflation.push(inflation);
            }
        }
        let table = kinds
            .iter()
            .map(|&a| kinds.iter().map(|&b| kinds_apart(a, b)).collect())
            .collect();
        Seen::new(&tracks, &viewers, table, &exceptions)
    }

    /// Distance beyond which no member's obstacle term is nonzero, mm, at
    /// the run's `params`: the farthest any member's own range reaches
    /// (`Member::params`, `EnergyParams::obstacle_reach`), so that farther
    /// copper need not be looked up.
    pub fn reach(&self, params: &EnergyParams) -> f64 {
        self.members
            .iter()
            .map(|m| m.params(params).obstacle_reach())
            .fold(params.obstacle_reach(), f64::max)
    }

    /// The members' static fields as a `StaticList` with the energy's
    /// `reach`.
    pub fn static_list(&self, reach: f64, listed: bool) -> StaticList {
        StaticList::new(
            self.members.iter().map(|m| Some(m.field.clone())).collect(),
            reach,
            listed,
        )
    }

    /// The distances of every member's quadrature points at `polylines`,
    /// the others shown as `flat`, for `energy` and `stiffness`.
    fn fields(
        &self,
        polylines: &[&[V2]],
        params: &EnergyParams,
        seen: &Seen,
        flat: &[V2],
        listed: Option<&mut NeighbourList>,
        statics: Option<&mut StaticList>,
    ) -> Fields {
        let reach = self.reach(params);
        let k = params.points_per_edge;
        let queries: Vec<Vec<V2>> = polylines
            .iter()
            .map(|points| quadrature_points(points, k))
            .collect();
        let refs: Vec<&[V2]> = queries.iter().map(Vec::as_slice).collect();
        let answers = seen.smooth_answers(&refs, flat, reach, listed);
        let static_answers = match statics {
            Some(statics) => statics.smooth(&refs),
            None => self.static_list(reach, false).smooth(&refs),
        };
        let mut bounds = vec![0];
        for q in &queries {
            bounds.push(bounds[bounds.len() - 1] + q.len());
        }
        let static_distance: Vec<f64> =
            static_answers.iter().flat_map(|(d, _)| d.clone()).collect();
        let seen_distance: Vec<f64> = answers.iter().flat_map(|a| a.distance.clone()).collect();
        let (distance, shares) = combine_fields(&[&static_distance, &seen_distance]);
        let static_gradient = static_answers.iter().flat_map(|(_, g)| g.iter().copied());
        let seen_gradient = answers.iter().flat_map(|a| a.gradient.iter().copied());
        let direction = static_gradient
            .zip(seen_gradient)
            .zip(shares[0].iter().zip(&shares[1]))
            .map(|((g, h), (&s, &t))| V2::new(s * g.x + t * h.x, s * g.y + t * h.y))
            .collect();
        let seen_share = shares.into_iter().nth(1).unwrap_or_default();
        Fields {
            queries,
            answers,
            bounds,
            distance,
            direction,
            seen_share,
        }
    }

    /// The summed energy of the members on any layers, each times its
    /// weight, in its static field plus what it sees of the others on its
    /// own layer at
    /// `polylines` as `seen` shows them, with vias at `positions` among
    /// them, a section with its bend-radius hinge; its gradient at every
    /// vertex of every chain and centreline, with the vertices of `masks`
    /// zeroed; and the gradient at each via's centre. A section's
    /// short-edge barrier starts at its fold length
    /// (`Section::layout_limits`); a chain has none. Err with the value if
    /// it is not finite.
    ///
    /// A section's centreline is what it keeps clear as, and its two
    /// tracks, offset from it, are what the others keep clear of: their
    /// part of the gradient is taken back through the offset.
    ///
    /// With `listed`, made for `seen`, each layer looks only at the pieces
    /// it lists; with `statics`, made by `static_list` with the energy's
    /// reach, the static fields answer from it, by default from one search
    /// each.
    #[allow(clippy::too_many_arguments)]
    pub fn energy(
        &self,
        polylines: &[&[V2]],
        masks: &[&[bool]],
        params: &EnergyParams,
        seen: &Seen,
        positions: &[V2],
        listed: Option<&mut NeighbourList>,
        statics: Option<&mut StaticList>,
    ) -> Result<Energy, f64> {
        let hinge = Integrand::hinge(params);
        let k = params.points_per_edge;
        let flat = self.shown_flat(polylines, positions);
        let mut at_shown = vec![V2::default(); flat.len()];
        let fields = self.fields(polylines, params, seen, &flat, listed, statics);
        // Each member's terms on its own, summed in member order after.
        let terms: Vec<Terms> = self
            .members
            .par_iter()
            .zip(polylines)
            .enumerate()
            .map(|(i, (member, &points))| {
                let mine = fields.bounds[i]..fields.bounds[i + 1];
                let (obstacle, obstacle_gradient, slope) = edge_integral(
                    points,
                    &fields.distance[mine.clone()],
                    &fields.direction[mine],
                    &Integrand::obstacle(&member.params(params)),
                    k,
                );
                let barrier = member.layout_limits().map(|limits| limits.shortest);
                // A rigid member's length, which its body's motion keeps,
                // would only push its body by round-off.
                let (shape, shape_gradient) = if member.rigid.is_some() {
                    (0.0, vec![V2::default(); points.len()])
                } else {
                    shape_energy(points, masks[i], barrier)
                };
                let mut gradient: Vec<V2> = shape_gradient
                    .iter()
                    .zip(&obstacle_gradient)
                    .map(|(&s, &o)| s + o)
                    .collect();
                let mut own = shape + obstacle;
                if let Some(stops) = member.stops() {
                    let queries = &fields.queries[i];
                    let (distance, direction) =
                        stops.smooth_distance(queries, params.obstacle_reach());
                    let (stop, stop_gradient, _) =
                        edge_integral(points, &distance, &direction, &hinge, k);
                    own += stop;
                    add_to(&mut gradient, &stop_gradient);
                }
                let hinge = member
                    .section
                    .as_ref()
                    .filter(|s| s.hinged)
                    .and_then(|s| s.bend);
                let bend = hinge.map(|h| {
                    let (bend, bend_gradient) =
                        bend_radius_energy(points, masks[i], h.limit, h.spacing, params);
                    add_to(&mut gradient, &bend_gradient);
                    bend
                });
                // Weighed as a whole, its obstacle term's pull on the
                // others' edges and vias with it, through the slope.
                let w = member.weight;
                Terms {
                    own: w * own,
                    bend: bend.map(|b| w * b),
                    gradient: gradient.into_iter().map(|g| scaled(w, g)).collect(),
                    slope: slope.into_iter().map(|s| w * s).collect(),
                }
            })
            .collect();
        let mut slopes = Vec::with_capacity(fields.distance.len());
        let mut value = 0.0;
        let mut gradients = Vec::with_capacity(self.members.len());
        for Terms {
            own,
            bend,
            gradient,
            slope,
        } in terms
        {
            value += own;
            if let Some(bend) = bend {
                value += bend;
            }
            gradients.push(gradient);
            slopes.extend(slope);
        }
        // Where a member's term pulls on an edge another shows, each
        // answer's share goes to the ends of the edge, by where along it
        // the point is nearest, or a shared vertex's to that vertex.
        let pushes: Vec<Vec<(usize, V2, f64)>> = fields
            .answers
            .par_iter()
            .enumerate()
            .map(|(i, near)| {
                let mut pushes = Vec::new();
                for n in 0..near.point.len() {
                    let at = fields.bounds[i] + near.point[n];
                    let pull = (slopes[at] * fields.seen_share[at]) * near.share[n];
                    if pull != 0.0 {
                        let piece = near.edge[n];
                        let start = seen.vertex()[piece];
                        let along = if near.vertex[n] {
                            0.0
                        } else {
                            let a = flat[start];
                            let b = a + (flat[start + 1] - a);
                            parameter(fields.queries[i][near.point[n]], a, b)
                        };
                        pushes.push((start, scaled(pull, near.direction[n]), along));
                    }
                }
                pushes
            })
            .collect();
        for &(start, push, along) in pushes.iter().flatten() {
            at_shown[start] = at_shown[start] + scaled(1.0 - along, -push);
        }
        for &(start, push, along) in pushes.iter().flatten() {
            at_shown[start + 1] = at_shown[start + 1] + scaled(along, -push);
        }
        let mut first = 0;
        for ((member, &points), gradient) in self.members.iter().zip(polylines).zip(&mut gradients)
        {
            let lengths = member.shown_lengths(points);
            match (&member.section, lengths.as_slice()) {
                (Some(section), &[a, b]) => {
                    let pulled = section.offset.offset_pullback(
                        points,
                        &at_shown[first..first + a],
                        &at_shown[first + a..first + a + b],
                    );
                    add_to(gradient, &pulled);
                }
                _ => add_to(gradient, &at_shown[first..first + points.len()]),
            }
            first += lengths.iter().sum::<usize>();
        }
        let via_gradients = (0..positions.len())
            .map(|k| at_shown[first + 2 * k] + at_shown[first + 2 * k + 1])
            .collect();
        let finite = value.is_finite()
            && gradients
                .iter()
                .all(|g| g.iter().all(|v| v.x.is_finite() && v.y.is_finite()));
        if !finite {
            return Err(value);
        }
        for (gradient, mask) in gradients.iter_mut().zip(masks) {
            for (g, &fixed) in gradient.iter_mut().zip(*mask) {
                if fixed {
                    *g = V2::default();
                }
            }
        }
        Ok(Energy {
            value,
            gradients,
            via_gradients,
        })
    }

    /// Per member, each vertex's stiffness under its obstacle term at
    /// `polylines` (`energy::quadrature::edge_curvature`), times its
    /// weight, with what it
    /// sees of its static field and the others as `energy` finds it,
    /// `listed` and `statics` as there. Only the member's own quadrature
    /// points count: where its edges are what another member's term sees,
    /// the curvature of that pull is left out.
    pub fn stiffness(
        &self,
        polylines: &[&[V2]],
        params: &EnergyParams,
        seen: &Seen,
        positions: &[V2],
        listed: Option<&mut NeighbourList>,
        statics: Option<&mut StaticList>,
    ) -> Vec<Vec<f64>> {
        let flat = self.shown_flat(polylines, positions);
        let fields = self.fields(polylines, params, seen, &flat, listed, statics);
        polylines
            .par_iter()
            .zip(&self.members)
            .enumerate()
            .map(|(i, (points, member))| {
                let mine = fields.bounds[i]..fields.bounds[i + 1];
                let own = member.params(params);
                edge_curvature(
                    points,
                    &fields.distance[mine.clone()],
                    &fields.direction[mine],
                    &Integrand::obstacle(&own),
                    &Curvature::obstacle(&own),
                    params.points_per_edge,
                )
                .into_iter()
                .map(|s| member.weight * s)
                .collect()
            })
            .collect()
    }
}

/// Take from what `near` found answering each via its share of the via's
/// push, its unit gradient times the via's `slope`: from the other via, or
/// from the ends of a member's edge in proportion to where along it the
/// via's centre at `at` is nearest.
pub fn pull_answers(
    near: &ViaSmooth,
    slope: &[f64],
    at: &[V2],
    gradients: &mut [Vec<V2>],
    via_gradients: &mut [V2],
) {
    let push: Vec<V2> = (0..near.point.len())
        .map(|n| scaled(slope[near.point[n]] * near.share[n], near.direction[n]))
        .collect();
    let mut members: Vec<usize> = Vec::new();
    for (n, member) in near.member.iter().enumerate() {
        match member {
            None => {
                let v = near.vertex[n];
                via_gradients[v] = via_gradients[v] - push[n];
            }
            Some(j) => members.push(*j),
        }
    }
    members.sort_unstable();
    members.dedup();
    for j in members {
        let edges: Vec<(usize, f64)> = (0..near.point.len())
            .filter(|&n| near.member[n] == Some(j))
            .map(|n| {
                let t = parameter(at[near.point[n]], near.starts[n], near.ends[n]);
                (n, t)
            })
            .collect();
        let gradient = &mut gradients[j];
        for &(n, t) in &edges {
            let first = near.vertex[n];
            gradient[first] = gradient[first] - scaled(1.0 - t, push[n]);
        }
        for &(n, t) in &edges {
            let first = near.vertex[n];
            gradient[first + 1] = gradient[first + 1] - scaled(t, push[n]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::{HOLE_CLEARANCE, HOLE_TO_HOLE, PairGap};
    use crate::testing::FreeSpace;

    fn chain(net: &str, layer: &str) -> Member {
        Member {
            falloff_range: None,
            layer: layer.into(),
            viewer: Trace {
                net: net.into(),
                width: 0.2,
                clearance: 0.2,
            },
            ignored: vec![net.into()],
            shown: vec![Trace {
                net: net.into(),
                width: 0.2,
                clearance: 0.2,
            }],
            field: Arc::new(FreeSpace),
            width: 0.2,
            section: None,
            weighs_as: None,
            weight: 1.0,
            rigid: None,
        }
    }

    fn params() -> EnergyParams {
        EnergyParams {
            repulsion: 0.5,
            falloff_range: 1.0,
            clearance_weight: 10.0,
            standoff: 0.05,
            points_per_edge: 3,
            attraction: 0.0,
            attraction_range: 3.0,
        }
    }

    fn line(y: f64) -> Vec<V2> {
        (0..5).map(|x| V2::new(f64::from(x) * 0.5, y)).collect()
    }

    #[test]
    fn a_member_keeps_from_tracks_of_other_nets_on_its_layer() {
        let mut a = chain("A", "F");
        a.ignored.push("A_N".into());
        let keeps = |other: &Member| a.keeps_from(other, &other.shown[0]);
        assert_eq!(keeps(&chain("B", "F")), Some(0.4));
        assert_eq!(keeps(&chain("A", "F")), None);
        assert_eq!(keeps(&chain("A_N", "F")), None);
        assert_eq!(keeps(&chain("B", "B")), None);
    }

    #[test]
    fn two_nets_on_one_layer_push_each_other_apart() {
        let members = Members::new(vec![chain("A", "F"), chain("B", "F")]);
        let (a, b) = (line(0.0), line(0.5));
        let polylines: [&[V2]; 2] = [&a, &b];
        let mask = [true, false, false, false, true];
        let masks: [&[bool]; 2] = [&mask, &mask];
        let seen = members.seen(&polylines, &[]);
        let energy = members
            .energy(&polylines, &masks, &params(), &seen, &[], None, None)
            .expect("finite");
        // A's free vertices are pushed down, away from B, and B's up.
        assert!(energy.gradients[0][2].y > 0.0);
        assert!(energy.gradients[1][2].y < 0.0);
        assert_eq!(energy.gradients[0][0], V2::default());
    }

    #[test]
    fn a_member_s_own_range_ends_its_repulsion_there() {
        // 0.1 mm past their 0.4 mm clearance: within the run's range, beyond
        // their own, which still lies beyond the standoff.
        let energy = |range: Option<f64>| {
            let [mut a, mut b] = [chain("A", "F"), chain("B", "F")];
            (a.falloff_range, b.falloff_range) = (range, range);
            let members = Members::new(vec![a, b]);
            let (a, b) = (line(0.0), line(0.5));
            let polylines: [&[V2]; 2] = [&a, &b];
            let mask = [true, false, false, false, true];
            let masks: [&[bool]; 2] = [&mask, &mask];
            let seen = members.seen(&polylines, &[]);
            members
                .energy(&polylines, &masks, &params(), &seen, &[], None, None)
                .expect("finite")
        };
        // Their lengths alone, which do not pull a straight line's vertices.
        let length = 4.0;
        let own = energy(Some(0.08));
        assert_eq!(own.value, length);
        assert!(own.gradients.iter().flatten().all(|&g| g == V2::default()));
        assert!(energy(None).value > length);
    }

    #[test]
    fn the_members_reach_covers_a_longer_own_range() {
        let mut long = chain("A", "F");
        long.falloff_range = Some(2.5);
        let mut short = chain("B", "F");
        short.falloff_range = Some(0.25);
        assert_eq!(Members::new(vec![short.clone()]).reach(&params()), 1.0);
        assert_eq!(Members::new(vec![long, short]).reach(&params()), 2.5);
    }

    #[test]
    fn a_longer_own_range_sees_copper_beyond_the_run_s_reach() {
        // 0.5 mm past their 0.4 mm clearance: beyond the run's 0.3 mm range
        // and the searches' skin, within A's own 1 mm.
        let run = EnergyParams {
            falloff_range: 0.3,
            ..params()
        };
        let mut a = chain("A", "F");
        a.falloff_range = Some(1.0);
        let members = Members::new(vec![a, chain("B", "F")]);
        let (a, b) = (line(0.0), line(0.9));
        let polylines: [&[V2]; 2] = [&a, &b];
        let mask = [true, false, false, false, true];
        let masks: [&[bool]; 2] = [&mask, &mask];
        let seen = members.seen(&polylines, &[]);
        let energy = members
            .energy(&polylines, &masks, &run, &seen, &[], None, None)
            .expect("finite");
        let length = 4.0;
        assert!(energy.value > length, "{}", energy.value);
        // A's free vertices are pushed down, away from B.
        assert!(energy.gradients[0][2].y > 0.0);
    }

    #[test]
    fn same_net_copper_does_not_interact() {
        let members = Members::new(vec![chain("A", "F"), chain("A", "F")]);
        let alone = Members::new(vec![chain("A", "F")]);
        let (a, b) = (line(0.0), line(0.1));
        let mask = [true, false, false, false, true];
        let polylines: [&[V2]; 2] = [&a, &b];
        let masks: [&[bool]; 2] = [&mask, &mask];
        let seen = members.seen(&polylines, &[]);
        let both = members
            .energy(&polylines, &masks, &params(), &seen, &[], None, None)
            .expect("finite");
        let one: [&[V2]; 1] = [&a];
        let own = alone
            .energy(
                &one,
                &masks[..1],
                &params(),
                &alone.seen(&one, &[]),
                &[],
                None,
                None,
            )
            .expect("finite");
        assert_eq!(both.gradients[0], own.gradients[0]);
    }

    #[test]
    fn a_member_on_another_layer_is_not_seen() {
        let members = Members::new(vec![chain("A", "F"), chain("B", "B")]);
        let (a, b) = (line(0.0), line(0.1));
        let polylines: [&[V2]; 2] = [&a, &b];
        let seen = members.seen(&polylines, &[]);
        let queries: [&[V2]; 2] = [&a, &b];
        let flat = members.shown_flat(&polylines, &[]);
        assert_eq!(
            seen.distances(&queries, &flat, 10.0),
            vec![vec![f64::INFINITY; 5]; 2]
        );
    }
    /// A zero-width rigid outline of `net` on layer F of `body`, keeping
    /// `pair`'s gap, if given, from the other net of its pair.
    fn rigid(net: &str, body: usize, pair: Option<(&str, f64)>) -> Member {
        let mut member = chain(net, "F");
        member.width = 0.0;
        member.viewer.width = 0.0;
        member.shown[0].width = 0.0;
        member.rigid = Some(Rigid {
            body,
            pair: pair.map(|(other, gap)| PairGap {
                nets: vec![other.into()],
                gap,
            }),
            pad: None,
            stops: None,
            own_net: None,
            wall: None,
        });
        member
    }

    /// A chain of `net` on layer F ignoring the other net of its pair.
    fn paired(net: &str, other: &str) -> Member {
        let mut member = chain(net, "F");
        member.ignored.push(other.into());
        member
    }

    /// Per member of `members` at the lines at `ys`, its nearest distance
    /// to what it sees, +inf for nothing.
    fn nearest(members: Vec<Member>, ys: &[f64]) -> Vec<f64> {
        let members = Members::new(members);
        let lines: Vec<Vec<V2>> = ys.iter().map(|&y| line(y)).collect();
        let polylines: Vec<&[V2]> = lines.iter().map(Vec::as_slice).collect();
        let seen = members.seen(&polylines, &[]);
        let flat = members.shown_flat(&polylines, &[]);
        seen.distances(&polylines, &flat, 10.0)
            .iter()
            .map(|d| d.iter().copied().fold(f64::INFINITY, f64::min))
            .collect()
    }

    /// Round-off in a distance the tests compare.
    const ROUND_OFF: f64 = 1e-12;

    fn assert_near(got: &[f64], want: &[f64]) {
        for (g, w) in got.iter().zip(want) {
            assert!(
                g == w || (g - w).abs() < ROUND_OFF,
                "{got:?} against {want:?}"
            );
        }
    }

    /// The wall of a plated hole of `net` on layer F of `body`, counting
    /// the other holes there where `counts`.
    fn wall(net: &str, body: usize, counts: bool) -> Member {
        let mut member = rigid(net, body, None);
        member.viewer.clearance = HOLE_CLEARANCE;
        member.shown[0].clearance = HOLE_CLEARANCE;
        if let Some(r) = member.rigid.as_mut() {
            r.wall = Some(Wall {
                plated: true,
                hole_to_hole: counts.then_some(HOLE_TO_HOLE),
            });
        }
        member
    }

    /// A chain of `net` on layer F keeping a netclass clearance wider than
    /// the hole clearance.
    fn wide(net: &str) -> Member {
        let mut member = chain(net, "F");
        member.viewer.clearance = 0.5;
        member.shown[0].clearance = 0.5;
        member
    }

    #[test]
    fn a_wall_keeps_the_hole_clearance_from_copper_whatever_its_netclass() {
        // 0.6 mm apart: the chain's half width and the hole clearance.
        let kept = 0.6 - (0.1 + HOLE_CLEARANCE);
        let found = nearest(vec![wide("C"), wall("A", 0, true)], &[0.0, 0.6]);
        assert_near(&found, &[kept, kept]);
        // A rigid outline of another body and net, of no width, and a chain
        // of the other net of its pair, seen as an exception, alike.
        let outline = nearest(vec![rigid("C", 1, None), wall("A", 0, false)], &[0.0, 0.6]);
        assert_near(&outline, &[0.6 - HOLE_CLEARANCE; 2]);
        let mut paired = wide("D_P");
        paired.ignored.push("D_N".into());
        let other = nearest(vec![paired, wall("D_N", 0, true)], &[0.0, 0.6]);
        assert_near(&other, &[kept, kept]);
        // A plated hole is part of its net's connection.
        let own = nearest(vec![wide("A"), wall("A", 0, true)], &[0.0, 0.6]);
        assert_eq!(own, vec![f64::INFINITY; 2]);
    }

    #[test]
    fn walls_keep_hole_to_hole_on_the_layer_that_counts_holes_alone() {
        let apart = 0.6 - HOLE_TO_HOLE;
        let counted = nearest(vec![wall("A", 0, true), wall("B", 1, true)], &[0.0, 0.6]);
        assert_near(&counted, &[apart, apart]);
        // Of one net too, as two vias of one net keep it.
        let own = nearest(vec![wall("A", 0, true), wall("A", 1, true)], &[0.0, 0.6]);
        assert_near(&own, &[apart, apart]);
        let other = nearest(vec![wall("A", 0, false), wall("B", 1, false)], &[0.0, 0.6]);
        assert_eq!(other, vec![f64::INFINITY; 2]);
        // Each holes' rule is the one `keeps_from` gives.
        let (a, b) = (wall("A", 0, true), wall("A", 1, true));
        assert_eq!(a.keeps_from(&b, &b.shown[0]), Some(HOLE_TO_HOLE));
        assert_eq!(wide("A").keeps_from(&a, &a.shown[0]), None);
        assert_eq!(
            wide("C").keeps_from(&a, &a.shown[0]),
            Some(0.1 + HOLE_CLEARANCE)
        );
    }

    #[test]
    fn the_rigid_members_of_one_body_do_not_see_each_other() {
        let same = nearest(vec![rigid("A", 0, None), rigid("B", 0, None)], &[0.0, 0.1]);
        assert_eq!(same, vec![f64::INFINITY; 2]);
        // Of two bodies, 0.1 mm apart under a 0.2 mm clearance.
        let apart = nearest(vec![rigid("A", 0, None), rigid("B", 1, None)], &[0.0, 0.1]);
        assert_near(&apart, &[-0.1, -0.1]);
        // A chain of another net sees both of one body.
        let chain_b = nearest(
            vec![rigid("A", 0, None), rigid("B", 0, None), chain("C", "F")],
            &[0.0, 0.1, 0.6],
        );
        assert_near(&chain_b, &[0.3, 0.2, 0.2]);
    }

    /// The closed counterclockwise ring of the unit square from `corner`,
    /// wound with its inside on its left as a rigid member's rings are.
    fn unit_square(corner: V2) -> Vec<V2> {
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]
            .iter()
            .map(|&(x, y)| corner + V2::new(x, y))
            .collect()
    }

    #[test]
    fn two_rigid_rings_that_touch_push_each_other_apart() {
        let members = Members::new(vec![rigid("A", 0, None), rigid("B", 1, None)]);
        // B's ring stands on A's, sharing its edge.
        let (a, b) = (
            unit_square(V2::new(0.0, 0.0)),
            unit_square(V2::new(0.0, 1.0)),
        );
        let polylines: [&[V2]; 2] = [&a, &b];
        let mask = [false; 5];
        let masks: [&[bool]; 2] = [&mask, &mask];
        let seen = members.seen(&polylines, &[]);
        let energy = members
            .energy(&polylines, &masks, &params(), &seen, &[], None, None)
            .expect("finite");
        let up = |gradient: &[V2]| -gradient.iter().map(|g| g.y).sum::<f64>();
        assert!(up(&energy.gradients[0]) < 0.0);
        assert!(up(&energy.gradients[1]) > 0.0);
    }

    #[test]
    fn a_rigid_member_alone_has_no_energy_of_its_own() {
        let members = Members::new(vec![rigid("A", 0, None)]);
        let ring = [
            V2::new(0.0, 0.0),
            V2::new(1.0, 0.0),
            V2::new(1.0, 0.5),
            V2::new(0.0, 0.5),
            V2::new(0.0, 0.0),
        ];
        let polylines: [&[V2]; 1] = [&ring];
        let seen = members.seen(&polylines, &[]);
        let energy = members
            .energy(
                &polylines,
                &[&[false; 5]],
                &params(),
                &seen,
                &[],
                None,
                None,
            )
            .expect("finite");
        assert_eq!(energy.value, 0.0);
        assert!(energy.gradients[0].iter().all(|&g| g == V2::default()));
    }

    #[test]
    fn the_rigid_members_of_one_body_add_no_energy_between_them() {
        let both = Members::new(vec![rigid("A", 0, None), rigid("B", 0, None)]);
        let alone = Members::new(vec![rigid("A", 0, None)]);
        let (a, b) = (line(0.0), line(0.1));
        let mask = [false; 5];
        let polylines: [&[V2]; 2] = [&a, &b];
        let masks: [&[bool]; 2] = [&mask, &mask];
        let energy = |members: &Members, polylines: &[&[V2]]| {
            members
                .energy(
                    polylines,
                    &masks[..polylines.len()],
                    &params(),
                    &members.seen(polylines, &[]),
                    &[],
                    None,
                    None,
                )
                .expect("finite")
        };
        let together = energy(&both, &polylines);
        let own = energy(&alone, &polylines[..1]);
        assert_eq!(together.gradients[0], own.gradients[0]);
    }

    #[test]
    fn a_chain_and_a_rigid_member_of_its_pair_s_other_net_keep_the_pair_gap() {
        // Netclass 0.2 mm, gap 0.1 mm: the chain's half width and the gap.
        let gap = nearest(
            vec![paired("P", "N"), rigid("N", 0, Some(("P", 0.1)))],
            &[0.0, 0.5],
        );
        assert_near(&gap, &[0.3, 0.3]);
        // With no narrower gap, the netclass clearance.
        let netclass = nearest(vec![paired("P", "N"), rigid("N", 0, None)], &[0.0, 0.5]);
        assert_near(&netclass, &[0.2, 0.2]);
        // The chains of the pair still ignore each other, and the chain of
        // the rigid member's own net sees nothing.
        let tracks = nearest(
            vec![
                paired("P", "N"),
                paired("N", "P"),
                rigid("N", 0, Some(("P", 0.1))),
            ],
            &[0.0, 0.1, 0.5],
        );
        assert_near(&tracks, &[0.3, f64::INFINITY, 0.3]);
    }

    #[test]
    fn keeps_from_gives_what_the_members_see() {
        let pad = rigid("N", 0, Some(("P", 0.1)));
        let near = |viewer: &Member, other: &Member| viewer.keeps_from(other, &other.shown[0]);
        assert_eq!(near(&paired("P", "N"), &pad), Some(0.2));
        assert_eq!(near(&pad, &paired("P", "N")), Some(0.2));
        assert_eq!(
            near(&paired("P", "N"), &rigid("N", 0, None)),
            Some(track_inflation(0.2, 0.2, 0.0, 0.2))
        );
        assert_eq!(near(&paired("P", "N"), &paired("N", "P")), None);
        assert_eq!(near(&pad, &rigid("Q", 0, None)), None);
        assert_eq!(near(&pad, &rigid("Q", 1, None)), Some(0.2));
        assert_eq!(near(&pad, &rigid("N", 1, None)), None);
    }
}
