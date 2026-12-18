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

use std::sync::Arc;

use crate::field::Kind;
use crate::field::edges::StaticEdges;
use crate::geometry::{Part, V2, orientation, segment_distance};
use crate::members::Member;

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
}

/// What an outline holds: a vertex of what the members show, numbered as
/// `members::Members::shown_flat` numbers them, a moving via, or a vertex
/// of a static item, the static part among its outline's, the item there
/// and the vertex's place among the item's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Held {
    Shown(usize),
    Via(usize),
    Static {
        part: usize,
        item: usize,
        vertex: usize,
    },
}

/// A point an outline holds: the outline, by its place among the
/// problem's, what the point is, where it lies, and how far inside the
/// outline, negative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Holding {
    pub outline: usize,
    pub held: Held,
    pub at: V2,
    pub depth: f64,
}

/// Each rigid member's outline, its rings those of one body, net and
/// layer, in the order first met; what each sees of `members` and of the
/// moving vias whose rings `rings` lists, by via.
pub fn outlines(members: &[Member], rings: &[Vec<(usize, f64)>]) -> Vec<Outline> {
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
            let mut statics: Vec<Arc<StaticEdges>> = Vec::new();
            for &i in &group {
                for part in members[i].field.static_parts().unwrap_or_default() {
                    if !statics.iter().any(|s| Arc::ptr_eq(s, &part)) {
                        statics.push(part);
                    }
                }
            }
            Outline {
                rings: group,
                tracks,
                vias,
                statics,
            }
        })
        .collect()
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

/// How far inside `rings` `p` lies, negative, if they wind around it and
/// it is farther than `tolerance` from each.
fn inside(rings: &[&[V2]], p: V2, tolerance: f64) -> Option<f64> {
    if winding(rings, p) == 0 {
        return None;
    }
    let distance = rings
        .iter()
        .flat_map(|ring| ring_edges(ring).map(|(a, b)| segment_distance(p, a, b)))
        .fold(f64::INFINITY, f64::min);
    (distance > tolerance).then_some(-distance)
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

fn within(p: V2, (low, high): (V2, V2)) -> bool {
    p.x >= low.x && p.y >= low.y && p.x <= high.x && p.y <= high.y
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
/// members' points, the vias and the static ones, each in order.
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
        let rings: Vec<&[V2]> = outline.rings.iter().map(|&i| polylines[i]).collect();
        let around = bounds(rings.iter().flat_map(|r| r.iter().copied()));
        let mut hold = |held: Held, at: V2| {
            if within(at, around)
                && let Some(depth) = inside(&rings, at, tolerance)
            {
                found.push(Holding {
                    outline: o,
                    held,
                    at,
                    depth,
                });
            }
        };
        for &(j, t) in &outline.tracks {
            if meet(boxes[j][t], around) {
                for v in shown[j][t].clone() {
                    hold(Held::Shown(v), flat[v]);
                }
            }
        }
        for &k in &outline.vias {
            hold(Held::Via(k), positions[k]);
        }
        for (s, part) in outline.statics.iter().enumerate() {
            let mut items = part.items_near_segment(around.0, around.1, 0.0);
            items.extend_from_slice(part.outside());
            for item in items {
                for (vertex, at) in item_vertices(part, item).into_iter().enumerate() {
                    hold(
                        Held::Static {
                            part: s,
                            item,
                            vertex,
                        },
                        at,
                    );
                }
            }
        }
    }
    found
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
        let depth = inside(&[&ring], V2::new(0.5, 0.0), TOLERANCE);
        assert_eq!(depth, Some(-0.5));
        assert_eq!(inside(&[&ring], V2::new(1.5, 0.0), TOLERANCE), None);
    }

    #[test]
    fn either_direction_holds_a_point() {
        let ring = square(V2::default(), 2.0, false);
        assert_eq!(inside(&[&ring], V2::default(), TOLERANCE), Some(-1.0));
    }

    #[test]
    fn a_point_within_the_tolerance_of_an_edge_is_not_held() {
        let ring = square(V2::default(), 2.0, true);
        let near = V2::new(1.0 - 0.5 * TOLERANCE, 0.3);
        assert_eq!(inside(&[&ring], near, TOLERANCE), None);
        let on = V2::new(1.0, 0.3);
        assert_eq!(inside(&[&ring], on, TOLERANCE), None);
    }

    #[test]
    fn an_interior_ring_turned_the_other_way_holes_its_outline() {
        let outer = square(V2::default(), 2.0, true);
        let hole = square(V2::default(), 1.0, false);
        let rings: [&[V2]; 2] = [&outer, &hole];
        assert_eq!(inside(&rings, V2::default(), TOLERANCE), None);
        let depth = inside(&rings, V2::new(0.0, 0.75), TOLERANCE).expect("in the copper");
        assert!((depth + 0.25).abs() < 1e-15, "{depth}");
    }

    #[test]
    fn two_overlapping_outlines_of_one_net_hold_what_lies_in_both() {
        let a = square(V2::default(), 2.0, true);
        let b = square(V2::new(1.0, 0.0), 2.0, true);
        let rings: [&[V2]; 2] = [&a, &b];
        let depth = inside(&rings, V2::new(0.5, 0.0), TOLERANCE).expect("in both");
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
