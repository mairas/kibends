//! What lies wholly inside a moving outline.
//!
//! A rigid member is a zero-width ring (`members::Rigid`), so its clearance
//! checks see only copper near its edge: a via, a track or a hole that a
//! moving pad slides over whole crosses none of its edges where it ends.
//! Two shapes overlap only if their boundaries cross or one holds a point
//! of the other, so beside the edge checks the checks judge containment
//! by points. An outline (`Outline`) is the copper of one body of one net
//! on one layer: its rings, outer and interior. A point lies inside it
//! where its rings wind around the point, by the nonzero rule, and it is
//! farther than a tolerance from every ring, so that a point on an edge,
//! which the clearance checks judge, is not held twice. The rings come
//! oriented, each polygon's outer ring against its interior rings
//! (`optimize.Outline.rings`), so that a pad's interior ring holes it and
//! two outlines of one net that overlap are their union.
//!
//! The points an outline may hold (`holdings`) are those of what it sees:
//! each vertex of another member's tracks that its rings keep clear of
//! (`members::Member::keeps_from`), so of another net, another body's
//! rings included, but none of its own body; each moving via's centre
//! whose ring its rings reach (`problem::Problem::rings`); and each vertex
//! of the static copper in its rings' fields, searched in those fields' own
//! trees over the outline's box: of another net's pads, tracks, copper
//! shapes and text, each via's centre, each hole's centre, a slot's two,
//! and the vertices of the board outline's interior rings, its cutouts.
//! What static an outline could cover whole has such a point inside it. A
//! pad's anchor is none of them, and zone fills are no static copper. An
//! outline's own vertex inside static copper needs no point: the static
//! field's signed distance finds it.
//!
//! Unless Allow via in pad, a pad and a via of its net never newly
//! overlap, as a moving via and a pad standing still do
//! (`field::build::own_net_stops`); a copper shape or text may, as
//! standing still it may. So an outline judges a via of its net pad by
//! pad, each pad (`Pad`) by its own rings (`members::Rigid::pad`), as
//! `own_net_stops` judges each pad standing still apart, and against no
//! ring of a copper shape or text. The via's ring is held by its centre
//! and its radius, how far the ring reaches into the pad's copper: the
//! centre's signed distance to the pad's rings, negative where they wind
//! around it, less the radius. So a via that starts overlapping a pad may
//! move apart, its ring crossing the edge, and goes no deeper into that
//! pad than it started the run, and one that starts apart from a pad never
//! overlaps it, though it started in another pad of the outline. Those
//! vias are each moving one whose own pads name the pad's rings
//! (`problem::Problem::own_pads`, `Held::OwnVia`) and each one standing
//! still that its rings name (`members::Rigid::own_net`,
//! `Held::StillVia`). What only stops an outline (`members::Rigid::stops`),
//! the outside of its zones, it holds no point of, since its own vertices
//! are held inside them.
//!
//! An energy term holds each such pair where the checks do (`PadStops`):
//! the clearance hinge alone, as a moving via's stop term takes it
//! (`problem`), on how far the via's ring reaches into the pad less its
//! limit, how deep the pair started the run, or touching for a pair that
//! started apart. Its wall is that limit and its standoff lies on the
//! shallow side, as a still pad's is for a moving via, so that a pair
//! pressed together rests within the standoff, where the checks pass it,
//! and one that starts overlapping is pushed apart by no more than the
//! standoff, not off the pad. The checks judge the pair by the same limit
//! (`PadStops::start`), not by the burst's start: a limit that moved with
//! each burst would let the standoff push the pair apart again every
//! burst. The term is weighed as a via's stop term, by the via's diameter
//! times the moving via's weight, or the pad's for a via standing still,
//! and its gradient reaches the via's centre where it moves, and the ends
//! of the pad's edge nearest the centre, and through them the body's pose.
//! So a body pulled further over a via of its net slides or turns along
//! it, and a moving via steps aside. Judged pad by pad, a via across the
//! shared edge of two touching pads, or in the overlap of two, goes deeper
//! into one of them whichever way it crosses their edges, so it stays
//! where it is across them: the body crosses them only with the via in
//! step, which no burst's trial is.

use std::sync::Arc;

use super::INSIDE_TOLERANCE;
use super::problem::Problem;
use crate::energy::integrands::Integrand;
use crate::field::edges::StaticEdges;
use crate::field::{Field, Kind};
use crate::geometry::{Part, V2, foot, orientation, segment_distance};
use crate::members::{Energy, Member};
use crate::numeric::{exact_sum, maximum};

/// The copper of one body of one net on one layer, and what it may hold.
pub struct Outline {
    /// Its rings, rigid members, the first standing for it.
    pub rings: Vec<usize>,
    /// The tracks whose vertices count against it, each a member and the
    /// place of the track among those it shows (`Member::shown`).
    tracks: Vec<(usize, usize)>,
    /// The moving vias whose centres count against it.
    vias: Vec<usize>,
    /// Its rings' static fields as items, each once.
    statics: Vec<Arc<StaticEdges>>,
    /// Its pads, each judged apart against the vias of its net.
    pads: Vec<Pad>,
}

/// The copper of one pad among an outline's, and the vias of its net that
/// may not newly overlap it.
#[derive(Clone)]
struct Pad {
    /// Its rings, rigid members.
    rings: Vec<usize>,
    /// The moving vias of its net whose rings may not cover it, each with
    /// its radius.
    own_vias: Vec<(usize, f64)>,
    /// The vias of its net standing still that its rings may not cover, as
    /// items, each once.
    still: Vec<Arc<StaticEdges>>,
}

/// What an outline holds: a vertex of what the members show, numbered as
/// `members::Members::shown_flat` numbers them, a moving via, or a vertex
/// of a static item, the part among its outline's, the item there and the
/// vertex's place among the item's; or by its ring, against one of its
/// pads, by the pad's place among the outline's, a moving via of its net,
/// or one standing still, the part among the pad's and the item there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Held {
    Shown(usize),
    Via(usize),
    Static {
        part: usize,
        item: usize,
        vertex: usize,
    },
    OwnVia {
        pad: usize,
        via: usize,
    },
    StillVia {
        pad: usize,
        part: usize,
        item: usize,
    },
}

impl Held {
    /// Whether it is a via of the outline's net held by its ring against
    /// one of its pads.
    pub fn of_its_net(&self) -> bool {
        matches!(self, Held::OwnVia { .. } | Held::StillVia { .. })
    }
}

/// A point an outline holds: the outline, by its place among the
/// problem's, what the point is, where it lies, and how deep, negative:
/// how far inside the outline, or for a via of its net how far its ring
/// reaches into the pad's copper (`inside`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Holding {
    pub outline: usize,
    pub held: Held,
    pub at: V2,
    pub depth: f64,
}

/// Each rigid member's outline, its rings those of one body, net and
/// layer, in the order first met; what each sees of `members` and of the
/// moving vias whose rings `rings` lists, by via; and its pads, the rings
/// of each (`members::Rigid::pad`), in the order first met, each with the
/// moving vias whose own pads, `own_pads`, name one of its rings, at the
/// radius named, and the vias standing still its rings name
/// (`members::Rigid::own_net`).
pub fn outlines(
    members: &[Member],
    rings: &[Vec<(usize, f64)>],
    own_pads: &[Vec<(usize, f64)>],
) -> Vec<Outline> {
    let mut grouped: Vec<Vec<usize>> = Vec::new();
    for (i, member) in members.iter().enumerate() {
        let Some(rigid) = &member.rigid else {
            continue;
        };
        let same = |other: &Member| {
            other.rigid.as_ref().is_some_and(|r| r.body == rigid.body)
                && other.viewer.net == member.viewer.net
                && other.layer == member.layer
        };
        match grouped.iter_mut().find(|g| same(&members[g[0]])) {
            Some(group) => group.push(i),
            None => grouped.push(vec![i]),
        }
    }
    grouped
        .into_iter()
        .map(|group| {
            let first = &members[group[0]];
            let tracks = members
                .iter()
                .enumerate()
                .flat_map(|(j, other)| {
                    other
                        .shown
                        .iter()
                        .enumerate()
                        .filter(move |(_, trace)| first.keeps_from(other, trace).is_some())
                        .map(move |(t, _)| (j, t))
                })
                .collect();
            let vias = rings
                .iter()
                .enumerate()
                .filter(|(_, near)| near.iter().any(|(i, _)| group.contains(i)))
                .map(|(k, _)| k)
                .collect();
            let statics = once(&mut group.iter().map(|&i| &members[i].field));
            let mut by_pad: Vec<(usize, Vec<usize>)> = Vec::new();
            for &i in &group {
                let Some(pad) = members[i].rigid.as_ref().and_then(|r| r.pad) else {
                    continue;
                };
                match by_pad.iter_mut().find(|(p, _)| *p == pad) {
                    Some((_, rings)) => rings.push(i),
                    None => by_pad.push((pad, vec![i])),
                }
            }
            let pads = by_pad
                .into_iter()
                .map(|(_, rings)| {
                    let own_vias = own_pads
                        .iter()
                        .enumerate()
                        .filter_map(|(k, pads)| {
                            let (_, radius) = pads.iter().find(|(i, _)| rings.contains(i))?;
                            Some((k, *radius))
                        })
                        .collect();
                    let still = once(&mut rings.iter().filter_map(|&i| members[i].own_net()));
                    Pad {
                        rings,
                        own_vias,
                        still,
                    }
                })
                .collect();
            Outline {
                rings: group,
                tracks,
                vias,
                statics,
                pads,
            }
        })
        .collect()
}

/// The static parts of `fields` as items, each once.
fn once(fields: &mut dyn Iterator<Item = &Arc<dyn Field>>) -> Vec<Arc<StaticEdges>> {
    let mut parts: Vec<Arc<StaticEdges>> = Vec::new();
    for part in fields.flat_map(|f| f.static_parts().unwrap_or_default()) {
        if !parts.iter().any(|s| Arc::ptr_eq(s, &part)) {
            parts.push(part);
        }
    }
    parts
}

/// The edges of `ring`, closed from its last vertex to its first.
fn ring_edges(ring: &[V2]) -> impl Iterator<Item = (V2, V2)> + '_ {
    let closing = ring.last().copied().zip(ring.first().copied());
    ring.windows(2).map(|w| (w[0], w[1])).chain(closing)
}

/// How many times `rings` wind around `p`, counted by their direction.
fn winding(rings: &[&[V2]], p: V2) -> i32 {
    let mut wound = 0;
    for ring in rings {
        for (a, b) in ring_edges(ring) {
            if a.y <= p.y {
                if b.y > p.y && orientation(a, b, p) > 0 {
                    wound += 1;
                }
            } else if b.y <= p.y && orientation(a, b, p) < 0 {
                wound -= 1;
            }
        }
    }
    wound
}

/// How far a disc reaches into the copper of some rings, and the edge
/// nearest its centre: the ring's place among them and the edge's among
/// the ring's (`ring_edges`).
struct Reach {
    depth: f64,
    ring: usize,
    edge: usize,
}

/// How far a disc of `radius` about `p` reaches into the copper `rings`
/// bound, negative: `p`'s signed distance to the rings, negative where
/// they wind around it, as `wound` says they do, less `radius`; and the
/// first edge nearest `p`.
fn reach(rings: &[&[V2]], p: V2, radius: f64, wound: bool) -> Reach {
    let mut nearest = (f64::INFINITY, 0, 0);
    for (r, ring) in rings.iter().enumerate() {
        for (e, (a, b)) in ring_edges(ring).enumerate() {
            let distance = segment_distance(p, a, b);
            if distance < nearest.0 {
                nearest = (distance, r, e);
            }
        }
    }
    let (distance, ring, edge) = nearest;
    Reach {
        depth: if wound { -distance } else { distance } - radius,
        ring,
        edge,
    }
}

/// How far a disc of `radius` about `p` reaches into the copper `rings`
/// bound (`reach`); None unless it reaches in by more than `tolerance`.
/// Of a point, radius 0, how far inside it lies.
fn inside(rings: &[&[V2]], p: V2, radius: f64, tolerance: f64) -> Option<f64> {
    let wound = winding(rings, p) != 0;
    if !wound && radius <= tolerance {
        return None;
    }
    let depth = reach(rings, p, radius, wound).depth;
    (depth < -tolerance).then_some(depth)
}

/// The box around `points`, its low and high corners.
fn bounds(points: impl IntoIterator<Item = V2>) -> (V2, V2) {
    let mut low = V2::new(f64::INFINITY, f64::INFINITY);
    let mut high = V2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in points {
        low = V2::new(low.x.min(p.x), low.y.min(p.y));
        high = V2::new(high.x.max(p.x), high.y.max(p.y));
    }
    (low, high)
}

/// Whether `p` lies within `margin` of the box from `low` to `high`.
fn within(p: V2, (low, high): (V2, V2), margin: f64) -> bool {
    p.x >= low.x - margin
        && p.y >= low.y - margin
        && p.x <= high.x + margin
        && p.y <= high.y + margin
}

fn meet((a, b): (V2, V2), (c, d): (V2, V2)) -> bool {
    a.x <= d.x && c.x <= b.x && a.y <= d.y && c.y <= b.y
}

/// The vertices of static `item` of `part` an outline may hold: of copper
/// and holes every one, of the board outline those of its interior rings.
fn item_vertices(part: &StaticEdges, item: usize) -> Vec<V2> {
    let outside = part.kind(item) == Kind::Outside;
    let mut vertices = Vec::new();
    for p in &part.shape(item).parts {
        match p {
            Part::Line(points) => vertices.extend_from_slice(points),
            Part::Polygon(rings) => {
                for ring in rings.iter().skip(usize::from(outside)) {
                    // A ring's last vertex closes it on its first.
                    let open = match (ring.first(), ring.last()) {
                        (Some(a), Some(b)) if ring.len() > 1 && a == b => &ring[..ring.len() - 1],
                        _ => ring,
                    };
                    vertices.extend_from_slice(open);
                }
            }
        }
    }
    vertices
}

/// Each point an outline of `outlines` holds deeper than `tolerance`, the
/// members at `polylines`, showing `flat` (`members::Members::shown_flat`),
/// and the moving vias at `positions`; outline by outline, then the
/// members' points, the vias, the static ones, and pad by pad the vias of
/// its net, moving and standing still, each in order.
pub fn holdings(
    outlines: &[Outline],
    members: &[Member],
    polylines: &[&[V2]],
    flat: &[V2],
    positions: &[V2],
    tolerance: f64,
) -> Vec<Holding> {
    if outlines.is_empty() {
        return Vec::new();
    }
    // Where each member's shown tracks lie in `flat`.
    let mut first = 0;
    let shown: Vec<Vec<std::ops::Range<usize>>> = members
        .iter()
        .zip(polylines)
        .map(|(m, points)| {
            m.shown_lengths(points)
                .into_iter()
                .map(|length| {
                    let range = first..first + length;
                    first += length;
                    range
                })
                .collect()
        })
        .collect();
    let boxes: Vec<Vec<(V2, V2)>> = shown
        .iter()
        .map(|tracks| {
            tracks
                .iter()
                .map(|r| bounds(flat[r.clone()].iter().copied()))
                .collect()
        })
        .collect();
    let mut found = Vec::new();
    for (o, outline) in outlines.iter().enumerate() {
        let mut hold = |rings: &[&[V2]], around: (V2, V2), held: Held, at: V2, radius: f64| {
            if within(at, around, radius)
                && let Some(depth) = inside(rings, at, radius, tolerance)
            {
                found.push(Holding {
                    outline: o,
                    held,
                    at,
                    depth,
                });
            }
        };
        let rings: Vec<&[V2]> = outline.rings.iter().map(|&i| polylines[i]).collect();
        let around = bounds(rings.iter().flat_map(|r| r.iter().copied()));
        for &(j, t) in &outline.tracks {
            if meet(boxes[j][t], around) {
                for v in shown[j][t].clone() {
                    hold(&rings, around, Held::Shown(v), flat[v], 0.0);
                }
            }
        }
        for &k in &outline.vias {
            hold(&rings, around, Held::Via(k), positions[k], 0.0);
        }
        for (s, part) in outline.statics.iter().enumerate() {
            let mut items = part.items_near_segment(around.0, around.1, 0.0);
            items.extend_from_slice(part.outside());
            for item in items {
                for (vertex, at) in item_vertices(part, item).into_iter().enumerate() {
                    hold(
                        &rings,
                        around,
                        Held::Static {
                            part: s,
                            item,
                            vertex,
                        },
                        at,
                        0.0,
                    );
                }
            }
        }
        for (p, pad) in outline.pads.iter().enumerate() {
            pad_holdings(o, p, pad, polylines, positions, tolerance, &mut found);
        }
    }
    found
}

/// Each via of its net that `pad`, pad p of outline o, holds deeper than
/// `tolerance`, the members at `polylines` and the moving vias at
/// `positions`, into `found`: the moving ones, then those standing still,
/// each in order.
fn pad_holdings(
    o: usize,
    p: usize,
    pad: &Pad,
    polylines: &[&[V2]],
    positions: &[V2],
    tolerance: f64,
    found: &mut Vec<Holding>,
) {
    let rings: Vec<&[V2]> = pad.rings.iter().map(|&i| polylines[i]).collect();
    let around = bounds(rings.iter().flat_map(|r| r.iter().copied()));
    pad.each_via(p, around, positions, 0.0, |held, at, radius| {
        if within(at, around, radius)
            && let Some(depth) = inside(&rings, at, radius, tolerance)
        {
            found.push(Holding {
                outline: o,
                held,
                at,
                depth,
            });
        }
    });
}

/// The stop terms between the pads of moving outlines and the vias of
/// their nets they may not cover, and where each pair started.
pub struct PadStops {
    /// Each pad that may not cover some via, with its outline's place and
    /// its own among the outline's pads, and what its terms are multiplied
    /// by against a via standing still: its weight, per mm of the via's
    /// diameter.
    pads: Vec<(usize, usize, Pad, f64)>,
    /// How deep each pair that starts overlapping starts
    /// (`Holding::depth`), by its outline and what it holds, ascending.
    start: Vec<((usize, Held), f64)>,
    /// Per moving via, what its terms are multiplied by: its weight times
    /// its diameter.
    via_weights: Vec<f64>,
    hinge: Integrand,
    standoff: f64,
}

impl PadStops {
    /// The stop terms of the pads of `outlines` in `problem`, the members
    /// starting at `polylines` and the moving vias at `positions`, a pair
    /// counting as overlapping where it does by more than `tolerance`;
    /// None if no pad has a via of its net it may not cover.
    pub fn new(
        outlines: &[Outline],
        problem: &Problem,
        polylines: &[&[V2]],
        positions: &[V2],
        tolerance: f64,
    ) -> Option<Self> {
        let members = &problem.members.members;
        let pads: Vec<(usize, usize, Pad, f64)> = outlines
            .iter()
            .enumerate()
            .flat_map(|(o, outline)| {
                outline
                    .pads
                    .iter()
                    .enumerate()
                    .filter(|(_, pad)| !pad.own_vias.is_empty() || !pad.still.is_empty())
                    .map(move |(p, pad)| (o, p, pad.clone(), members[pad.rings[0]].weight))
            })
            .collect();
        if pads.is_empty() {
            return None;
        }
        let mut found = Vec::new();
        for (o, p, pad, _) in &pads {
            pad_holdings(*o, *p, pad, polylines, positions, tolerance, &mut found);
        }
        let mut start: Vec<((usize, Held), f64)> = found
            .into_iter()
            .map(|h| ((h.outline, h.held), h.depth))
            .collect();
        start.sort_unstable_by_key(|&(key, _)| key);
        Some(Self {
            pads,
            start,
            via_weights: problem.vias.iter().map(|v| v.weight * v.diameter).collect(),
            hinge: Integrand::hinge(&problem.params),
            standoff: problem.params.standoff,
        })
    }

    /// How deep each pair that starts overlapping starts, by its outline
    /// and what it holds, ascending.
    pub fn start(&self) -> &[((usize, Held), f64)] {
        &self.start
    }

    /// The deepest a via's ring may reach into a pad that outline o holds
    /// it against as `held`: as deep as it started, or touching.
    fn limit(&self, o: usize, held: Held) -> f64 {
        self.start
            .binary_search_by_key(&(o, held), |&(key, _)| key)
            .map_or(0.0, |at| self.start[at].1)
    }

    /// Add to `energy` the terms with the members at `polylines` and the
    /// moving vias at `positions`, and their gradient at the vias' centres
    /// and at the ends of each pad's edge nearest a via.
    pub fn add_to(&self, polylines: &[&[V2]], positions: &[V2], energy: &mut Energy) {
        let mut terms = Vec::new();
        for &(o, p, ref pad, weight) in &self.pads {
            let rings: Vec<&[V2]> = pad.rings.iter().map(|&i| polylines[i]).collect();
            let around = bounds(rings.iter().flat_map(|r| r.iter().copied()));
            pad.each_via(p, around, positions, self.standoff, |held, at, radius| {
                if !within(at, around, radius + self.standoff) {
                    return;
                }
                let wound = winding(&rings, at) != 0;
                let Reach { depth, ring, edge } = reach(&rings, at, radius, wound);
                let gap = depth - self.limit(o, held);
                if gap >= self.standoff {
                    return;
                }
                let weight = match held {
                    Held::OwnVia { via, .. } => self.via_weights[via],
                    _ => weight * 2.0 * radius,
                };
                let (value, slope) = self.hinge.at(gap);
                terms.push(weight * value);
                let points = rings[ring];
                let (a, b) = (edge, if edge + 1 < points.len() { edge + 1 } else { 0 });
                let along = points[b] - points[a];
                let (offset, t) = foot(at, points[a], along);
                let Some(outward) = outward(&rings, at, offset, wound, along) else {
                    return;
                };
                let push = (weight * slope) * outward;
                if let Held::OwnVia { via, .. } = held {
                    energy.via_gradients[via] = energy.via_gradients[via] + push;
                }
                let gradient = &mut energy.gradients[pad.rings[ring]];
                gradient[a] = gradient[a] - (1.0 - t) * push;
                gradient[b] = gradient[b] - t * push;
            });
        }
        energy.value += exact_sum(terms);
    }
}

/// The gradient of a centre's depth into the copper `rings` bound, at `at`
/// that lies `offset` from the nearest point of its nearest edge, running
/// `along`, inside them as `wound` says: away from the edge, toward it
/// inside. On the edge, the edge's normal away from the side the rings
/// wind around, as the signed distance is smooth across an edge; None on
/// an edge of no length.
fn outward(rings: &[&[V2]], at: V2, offset: V2, wound: bool, along: V2) -> Option<V2> {
    let distance = offset.hypot();
    if distance > 0.0 {
        return Some((if wound { -1.0 } else { 1.0 } / distance) * offset);
    }
    let length = along.hypot();
    if length == 0.0 {
        return None;
    }
    let normal = (1.0 / length) * V2::new(along.y, -along.x);
    let copper = winding(rings, at + INSIDE_TOLERANCE * normal) != 0;
    Some(if copper { -1.0 } else { 1.0 } * normal)
}

impl Pad {
    /// Each via of its net it may not cover, as `Held` names it for its
    /// place p among its outline's pads, with its centre and its radius:
    /// each moving one at `positions`, then each standing still whose ring
    /// comes within `margin` of its rings' box `around`, in order.
    fn each_via(
        &self,
        p: usize,
        around: (V2, V2),
        positions: &[V2],
        margin: f64,
        mut visit: impl FnMut(Held, V2, f64),
    ) {
        for &(via, radius) in &self.own_vias {
            visit(Held::OwnVia { pad: p, via }, positions[via], radius);
        }
        for (s, part) in self.still.iter().enumerate() {
            let radii = part.inflations();
            let widest = radii.iter().copied().fold(0.0, maximum);
            for item in part.items_near_segment(around.0, around.1, widest + margin) {
                for at in item_vertices(part, item) {
                    let held = Held::StillVia {
                        pad: p,
                        part: s,
                        item,
                    };
                    visit(held, at, radii[item]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::obstacles::{Item, Obstacles};
    use crate::geometry::Shape;

    /// A closed square of side `side` centred on `at`, counterclockwise
    /// with y up, or the other way round.
    fn square(at: V2, side: f64, counterclockwise: bool) -> Vec<V2> {
        let h = side / 2.0;
        let mut ring: Vec<V2> = [(-h, -h), (h, -h), (h, h), (-h, h), (-h, -h)]
            .iter()
            .map(|&(x, y)| at + V2::new(x, y))
            .collect();
        if !counterclockwise {
            ring.reverse();
        }
        ring
    }

    const TOLERANCE: f64 = 1e-7;

    #[test]
    fn a_point_inside_a_ring_is_held_by_its_distance_to_the_ring() {
        let ring = square(V2::default(), 2.0, true);
        let depth = inside(&[&ring], V2::new(0.5, 0.0), 0.0, TOLERANCE);
        assert_eq!(depth, Some(-0.5));
        assert_eq!(inside(&[&ring], V2::new(1.5, 0.0), 0.0, TOLERANCE), None);
    }

    #[test]
    fn either_direction_holds_a_point() {
        let ring = square(V2::default(), 2.0, false);
        assert_eq!(inside(&[&ring], V2::default(), 0.0, TOLERANCE), Some(-1.0));
    }

    #[test]
    fn a_point_within_the_tolerance_of_an_edge_is_not_held() {
        let ring = square(V2::default(), 2.0, true);
        let near = V2::new(1.0 - 0.5 * TOLERANCE, 0.3);
        assert_eq!(inside(&[&ring], near, 0.0, TOLERANCE), None);
        let on = V2::new(1.0, 0.3);
        assert_eq!(inside(&[&ring], on, 0.0, TOLERANCE), None);
    }

    #[test]
    fn a_disc_is_held_by_how_far_its_ring_reaches_into_the_copper() {
        let ring = square(V2::default(), 2.0, true);
        // Its centre 0.5 inside the edge, or 0.1 outside it, radius 0.3.
        let deep = inside(&[&ring], V2::new(0.5, 0.0), 0.3, TOLERANCE).expect("inside");
        assert!((deep + 0.8).abs() < 1e-15, "{deep}");
        let across = inside(&[&ring], V2::new(1.1, 0.0), 0.3, TOLERANCE);
        let depth = across.expect("its ring overlaps the edge");
        assert!((depth + 0.2).abs() < 1e-15, "{depth}");
        assert_eq!(inside(&[&ring], V2::new(1.3, 0.0), 0.3, TOLERANCE), None);
    }

    #[test]
    fn an_interior_ring_turned_the_other_way_holes_its_outline() {
        let outer = square(V2::default(), 2.0, true);
        let hole = square(V2::default(), 1.0, false);
        let rings: [&[V2]; 2] = [&outer, &hole];
        assert_eq!(inside(&rings, V2::default(), 0.0, TOLERANCE), None);
        let depth = inside(&rings, V2::new(0.0, 0.75), 0.0, TOLERANCE).expect("in the copper");
        assert!((depth + 0.25).abs() < 1e-15, "{depth}");
    }

    #[test]
    fn two_overlapping_outlines_of_one_net_hold_what_lies_in_both() {
        let a = square(V2::default(), 2.0, true);
        let b = square(V2::new(1.0, 0.0), 2.0, true);
        let rings: [&[V2]; 2] = [&a, &b];
        let depth = inside(&rings, V2::new(0.5, 0.0), 0.0, TOLERANCE).expect("in both");
        assert!((depth + 0.5).abs() < 1e-15, "{depth}");
    }

    #[test]
    fn a_board_outline_s_cutouts_give_their_vertices_and_its_outer_ring_none() {
        let board = Shape::polygon(vec![
            square(V2::default(), 20.0, true),
            square(V2::new(3.0, 0.0), 0.4, false),
        ]);
        let hole = Shape::line(vec![V2::new(-3.0, 0.0)]);
        let field = Obstacles::new(
            vec![Item {
                shape: hole,
                inflation: 0.3,
                net: None,
                extent: 0.0,
                layer: None,
            }],
            Some(board),
            0.3,
        );
        let part = field.edges();
        assert_eq!(item_vertices(part, 0), vec![V2::new(-3.0, 0.0)]);
        let cutout = item_vertices(part, part.outside()[0]);
        assert_eq!(cutout, square(V2::new(3.0, 0.0), 0.4, false)[..4].to_vec());
    }
}
