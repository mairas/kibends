//! A static field of the board's items and its edge: signed distance to
//! the nearest inflated obstacle, and segment checks.
//!
//! Positive in free space, zero exactly at the required clearance, negative
//! inside an inflated obstacle or outside the board. Where obstacles
//! overlap, the deepest one counts.
//!
//! A field built from its own items (`Obstacles::new`) holds them in a set
//! of its own (`items::ItemSet`); one a builder makes from the board takes
//! the board's sets (`build::BoardItems`). Either numbers its obstacles
//! from the items' interned ids (`obstacle_ids`).

use std::collections::HashMap;
use std::sync::Arc;

use super::edges::{StaticEdges, number};
use super::items::{Copper, Interner, ItemIds, ItemSet, Picked};
use super::search::parts_smooth_distance;
use super::union_find::UnionFind;
use super::{DEGENERATE_DISTANCE, Field, Kind};
use crate::geometry::{Shape, V2, outward_normal};

/// An obstacle as the field takes it: raw geometry and the inflation at
/// which what keeps clear of it is at clearance.
#[derive(Clone, Debug)]
pub struct Item {
    /// Polygonal copper, or a centreline or centre point to be inflated.
    pub shape: Shape,
    pub inflation: f64,
    /// The net of copper, None for what is not copper.
    pub net: Option<String>,
    /// How far copper reaches beyond `shape`, mm.
    pub extent: f64,
    /// The layer of copper, None for what is not copper of one layer.
    pub layer: Option<String>,
}

pub struct Obstacles {
    /// The items in order, then the board edge as an `Outside` item.
    edges: Arc<StaticEdges>,
    items: usize,
    outline: bool,
    edge_inflation: f64,
    max_inflation: f64,
}

impl Obstacles {
    /// `items`, and the outside of `outline` inflated by `edge_inflation`
    /// as the board edge.
    pub fn new(items: Vec<Item>, outline: Option<Shape>, edge_inflation: f64) -> Self {
        let count = items.len();
        let mut interner = Interner::new();
        let mut copper = Copper::default();
        let mut shapes = Vec::with_capacity(count + 1);
        let mut kinds = Vec::with_capacity(count + 1);
        let mut inflations = Vec::with_capacity(count + 1);
        for item in items {
            copper.net.push(item.net.map(|n| interner.name(&n)));
            copper.layer.push(item.layer.map(|l| interner.name(&l)));
            copper.extent.push(item.extent);
            kinds.push(if item.shape.is_area() {
                Kind::Area
            } else {
                Kind::Line
            });
            inflations.push(item.inflation);
            shapes.push(item.shape);
        }
        let has_outline = outline.is_some();
        if let Some(outline) = outline {
            shapes.push(outline);
            kinds.push(Kind::Outside);
            inflations.push(edge_inflation);
            copper.net.push(None);
            copper.layer.push(None);
            copper.extent.push(0.0);
        }
        let set = Arc::new(ItemSet::new(
            shapes,
            kinds,
            Some(copper),
            Some(&mut interner),
        ));
        let keys: Vec<(ItemIds, f64)> = (0..count)
            .map(|k| (set.ids(k).expect("interned"), inflations[k]))
            .collect();
        let mut ids = obstacle_ids(&keys);
        if has_outline {
            ids.push(edge_obstacle(&ids));
        }
        let edge = has_outline.then_some(edge_inflation);
        Self::of(StaticEdges::whole(set, inflations, ids), edge)
    }

    /// The field of `edges`; with `edge_inflation`, its last item is the
    /// board edge, an `Outside` item inflated by it.
    pub fn of(edges: StaticEdges, edge_inflation: Option<f64>) -> Self {
        let outline = edge_inflation.is_some();
        if outline {
            assert!(
                !edges.is_empty() && edges.kind(edges.len() - 1) == Kind::Outside,
                "the board edge is the last item"
            );
        }
        let items = edges.len() - usize::from(outline);
        let max_inflation = edges.inflations()[..items]
            .iter()
            .copied()
            .fold(0.0, f64::max);
        Self {
            edges: Arc::new(edges),
            items,
            outline,
            edge_inflation: edge_inflation.unwrap_or(0.0),
            max_inflation,
        }
    }

    /// Where each item comes from, the board edge left out; None for a
    /// field of items without records.
    pub fn picked(&self) -> Option<Vec<Picked>> {
        let mut picked = self.edges.picked()?;
        picked.truncate(self.items);
        Some(picked)
    }

    /// How far the board edge keeps from the copper's centreline, mm; None
    /// without an outline.
    pub fn edge_inflation(&self) -> Option<f64> {
        self.outline.then_some(self.edge_inflation)
    }

    /// The field as edges, its items in order, then the board edge.
    pub fn edges(&self) -> &Arc<StaticEdges> {
        &self.edges
    }

    /// Distance and its unit gradient at each point, mm.
    ///
    /// With no obstacles and no board outline the distance is +inf and the
    /// gradient zero. Points farther than `reach` from every inflated
    /// obstacle and from the inflated board edge get +inf and a zero
    /// gradient; points outside the board are always reported.
    pub fn signed_distance(&self, points: &[V2], reach: f64) -> (Vec<f64>, Vec<V2>) {
        let mut distance = vec![f64::INFINITY; points.len()];
        let mut gradient = vec![V2::default(); points.len()];
        for (i, &p) in points.iter().enumerate() {
            if self.items > 0 {
                let search = if reach.is_finite() {
                    // An item is within reach once inflated only if its raw
                    // geometry is within reach plus the largest inflation.
                    reach + self.max_inflation
                } else {
                    // An item farther than the nearest raw geometry can
                    // still be nearer once inflated, by at most the spread
                    // of the inflations.
                    self.edges
                        .nearest_item(p)
                        .map_or(f64::NEG_INFINITY, |(item, d)| {
                            d - self.edges.inflations()[item] + self.max_inflation
                        })
                };
                let within = search + DEGENERATE_DISTANCE;
                for item in self.edges.items_within(p, within) {
                    if self.raw_distance(item, p) > within {
                        continue;
                    }
                    let (raw, toward) = self.signed_to(item, p);
                    let d = raw - self.edges.inflations()[item];
                    if d < distance[i] {
                        distance[i] = d;
                        gradient[i] = toward;
                    }
                }
            }
            if self.outline {
                let edge = self.items;
                let (raw, toward) = self.signed_to(edge, p);
                // Inside the board the raw distance is the negative of the
                // distance to its edge.
                let near = !reach.is_finite() || raw > 0.0 || -raw - self.edge_inflation <= reach;
                let d = -raw - self.edge_inflation;
                if near && d < distance[i] {
                    distance[i] = d;
                    gradient[i] = -toward;
                }
            }
        }
        (distance, gradient)
    }

    /// The distance from `p` to the item's raw geometry, zero inside an
    /// area.
    fn raw_distance(&self, item: usize, p: V2) -> f64 {
        let shape = &self.edges.shape(item);
        if shape.is_area() && shape.covers(p) {
            return 0.0;
        }
        self.edges.nearest_offset(item, p).0
    }

    /// Signed distance from `p` to the item's geometry, negative inside an
    /// area, and the unit gradient.
    fn signed_to(&self, item: usize, p: V2) -> (f64, V2) {
        let shape = &self.edges.shape(item);
        let area = shape.is_area();
        let inside = area && shape.covers(p);
        let (length, toward) = self.edges.nearest_offset(item, p);
        let sign = if inside { -1.0 } else { 1.0 };
        let gradient = if length < DEGENERATE_DISTANCE {
            outward_normal(shape, p, area)
        } else {
            V2::new(sign * toward.x / length, sign * toward.y / length)
        };
        (sign * length, gradient)
    }

    /// `signed_distance` as the energy takes it: the smooth minimum over the
    /// obstacles, from the field's edges.
    pub fn smooth_distance(&self, points: &[V2], reach: f64) -> (Vec<f64>, Vec<V2>) {
        parts_smooth_distance(std::slice::from_ref(&self.edges), points, reach)
    }

    /// Whether each segment from starts[i] to ends[i] stays out of every
    /// inflated obstacle and inside the inflated board edge.
    ///
    /// Touching an inflated boundary, which is exactly at clearance, is
    /// clear, and so is entering it by at most `tolerance` mm. The
    /// tolerance does not extend the board outline itself, which only
    /// matters with an edge clearance below it.
    pub fn segments_clear(&self, starts: &[V2], ends: &[V2], tolerance: f64) -> Vec<bool> {
        starts
            .iter()
            .zip(ends)
            .map(|(&a, &b)| self.segment_clear(a, b, tolerance))
            .collect()
    }

    fn segment_clear(&self, a: V2, b: V2, tolerance: f64) -> bool {
        if self.items > 0 {
            for item in self.edges.items_near_segment(a, b, self.max_inflation) {
                let gap = self.edges.shape(item).segment_distance(a, b);
                if gap <= self.max_inflation && gap < self.edges.inflations()[item] - tolerance {
                    return false;
                }
            }
        }
        if !self.outline {
            return true;
        }
        let edge = self.items;
        let outline = self.edges.shape(edge);
        let below = self.edge_inflation - tolerance;
        outline.covers_segment(a, b, &self.edges.edges_touching_segment(edge, a, b))
            && self.edges.segment_edge_distance(edge, a, b, below) >= below
    }
}

/// A key under which items are one obstacle.
#[derive(Hash, PartialEq, Eq)]
enum Key {
    /// The same geometry.
    Geometry(u32),
    /// An end of a centreline, with its inflation's bits.
    End(u32, u64),
}

/// The obstacle of the board edge after the items' `ids`.
pub fn edge_obstacle(ids: &[u32]) -> u32 {
    ids.iter().max().map_or(0, |&m| m + 1)
}

impl Field for Obstacles {
    fn signed_distance(&self, points: &[V2], reach: f64) -> (Vec<f64>, Vec<V2>) {
        Obstacles::signed_distance(self, points, reach)
    }

    fn smooth_distance(&self, points: &[V2], reach: f64) -> (Vec<f64>, Vec<V2>) {
        Obstacles::smooth_distance(self, points, reach)
    }

    fn segments_clear(&self, starts: &[V2], ends: &[V2], tolerance: f64) -> Vec<bool> {
        Obstacles::segments_clear(self, starts, ends, tolerance)
    }

    fn static_parts(&self) -> Option<Vec<Arc<StaticEdges>>> {
        Some(vec![self.edges().clone()])
    }
}

/// Each item's obstacle, numbered from 0 in the order of the items' first:
/// each item by its ids and its inflation. Items of one geometry are one
/// obstacle: a pad or keepout on each of the layers a via spans, a via's
/// ring and its hole. So are centrelines of one inflation that meet end to
/// end, as the segments of a track do, so that its joints and bends add
/// nothing; the joining is transitive, so a connected run of them is one
/// obstacle however it branches.
///
/// Centrelines of two inflations stay two obstacles where they meet, as at
/// a width change, and so does a centreline whose end lands on the middle
/// of another, a T-junction: opposite its stem a point reads up to τ·ln 2
/// nearer than it is. A clearance check joins them again
/// (`StaticEdges::clearance_obstacles`).
pub fn obstacle_ids(items: &[(ItemIds, f64)]) -> Vec<u32> {
    let mut sets = UnionFind::new(items.len());
    let mut first: HashMap<Key, usize> = HashMap::new();
    for (k, &(ids, inflation)) in items.iter().enumerate() {
        let mut keys = vec![Key::Geometry(ids.geometry)];
        if let Some(ends) = ids.ends {
            keys.extend(ends.map(|end| Key::End(end, inflation.to_bits())));
        }
        for key in keys {
            let f = *first.entry(key).or_insert(k);
            sets.join(k, f);
        }
    }
    let mut numbered: HashMap<usize, u32> = HashMap::new();
    (0..items.len())
        .map(|k| {
            let root = sets.root(k);
            let next = number(numbered.len());
            *numbered.entry(root).or_insert(next)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::TOUCH_TOLERANCE;

    fn line(points: &[(f64, f64)], inflation: f64) -> Item {
        Item {
            shape: Shape::line(points.iter().map(|&(x, y)| V2::new(x, y)).collect()),
            inflation,
            net: Some("N".into()),
            extent: 0.1,
            layer: Some("F.Cu".into()),
        }
    }

    fn square(x0: f64, y0: f64, size: f64) -> Shape {
        Shape::polygon(vec![vec![
            V2::new(x0, y0),
            V2::new(x0 + size, y0),
            V2::new(x0 + size, y0 + size),
            V2::new(x0, y0 + size),
            V2::new(x0, y0),
        ]])
    }

    #[test]
    fn centrelines_meeting_end_to_end_are_one_obstacle() {
        let items = vec![
            line(&[(0.0, 0.0), (1.0, 0.0)], 0.3),
            line(&[(1.0, 0.0), (2.0, 1.0)], 0.3),
            line(&[(2.0, 1.0), (3.0, 1.0)], 0.4),
            line(&[(5.0, 0.0), (6.0, 0.0)], 0.3),
        ];
        let field = Obstacles::new(items, None, 0.0);
        assert_eq!(field.edges().obstacles(), &[0, 0, 1, 2]);
    }

    #[test]
    fn a_width_change_is_one_piece_of_copper_to_a_clearance_check() {
        let items = vec![
            line(&[(0.0, 0.0), (2.0, 0.0)], 0.3),
            line(&[(2.0, 0.0), (4.0, 0.0)], 0.4),
        ];
        let field = Obstacles::new(items, None, 0.0);
        assert_eq!(field.edges().obstacles(), &[0, 1]);
        assert_eq!(field.edges().clearance_obstacles(), &[0, 0]);
    }

    #[test]
    fn the_board_edge_is_measured_from_inside() {
        let field = Obstacles::new(vec![], Some(square(0.0, 0.0, 10.0)), 0.3);
        let (d, g) = field.signed_distance(&[V2::new(1.0, 5.0), V2::new(-1.0, 5.0)], f64::INFINITY);
        assert!((d[0] - 0.7).abs() < 1e-12);
        assert!((d[1] + 1.3).abs() < 1e-12);
        assert_eq!(g[0], V2::new(1.0, 0.0));
        assert_eq!(g[1], V2::new(1.0, 0.0));
    }

    #[test]
    fn a_point_inside_an_area_is_at_minus_its_depth() {
        let items = vec![Item {
            shape: square(0.0, 0.0, 2.0),
            inflation: 0.25,
            net: None,
            extent: 0.0,
            layer: None,
        }];
        let field = Obstacles::new(items, None, 0.0);
        let (d, _) = field.signed_distance(&[V2::new(0.5, 1.0), V2::new(0.0, 1.0)], f64::INFINITY);
        assert!((d[0] + 0.75).abs() < 1e-12);
        assert!((d[1] + 0.25).abs() < 1e-12);
        let (smooth, _) = field.smooth_distance(&[V2::new(0.5, 1.0)], f64::INFINITY);
        assert!((smooth[0] + 0.75).abs() < 1e-12);
    }

    fn copper(shape: Shape, net: &str, extent: f64) -> Item {
        Item {
            shape,
            inflation: extent + 0.2,
            net: Some(net.into()),
            extent,
            layer: Some("F.Cu".into()),
        }
    }

    fn centreline(points: &[(f64, f64)]) -> Shape {
        Shape::line(points.iter().map(|&(x, y)| V2::new(x, y)).collect())
    }

    /// The items' clearance obstacles, asserting that the join measuring
    /// every candidate pair gives the same.
    fn joined(items: Vec<Item>) -> Vec<u32> {
        let field = Obstacles::new(items, None, 0.0);
        let edges = field.edges();
        assert_eq!(
            edges.clearance_obstacles(),
            edges.unfiltered_clearance_obstacles()
        );
        edges.clearance_obstacles().to_vec()
    }

    #[test]
    fn net_less_pads_join_only_where_they_touch() {
        // A proto grid, 1.6 mm pads at a 2.54 mm pitch, beside a wide track
        // that must not widen the pads' search.
        const SIDE: usize = 4;
        let mut items: Vec<Item> = (0..SIDE * SIDE)
            .map(|k| {
                let (i, j) = ((k / SIDE) as f64, (k % SIDE) as f64);
                copper(square(2.54 * i, 2.54 * j, 1.6), "", 0.0)
            })
            .collect();
        items.push(copper(centreline(&[(0.0, -4.0), (10.0, -4.0)]), "", 2.0));
        // Inside the first pad.
        items.push(copper(square(0.5, 0.5, 1.0), "", 0.0));
        let obstacles = joined(items);
        let mut grid = obstacles[..SIDE * SIDE].to_vec();
        grid.sort_unstable();
        grid.dedup();
        assert_eq!(grid.len(), SIDE * SIDE);
        assert_ne!(obstacles[SIDE * SIDE], obstacles[0]);
        assert_eq!(obstacles[SIDE * SIDE + 1], obstacles[0]);
    }

    #[test]
    fn same_net_tracks_join_within_the_touch_tolerance() {
        let half = 0.125;
        let reach = half + half + TOUCH_TOLERANCE;
        for (gap, join) in [(reach, true), (reach + TOUCH_TOLERANCE / 2.0, false)] {
            // Beside the first, then end to end with it.
            for second in [[(-1.0, gap), (0.0, gap)], [(gap, 0.0), (1.0 + gap, 0.0)]] {
                let obstacles = joined(vec![
                    copper(centreline(&[(-1.0, 0.0), (0.0, 0.0)]), "N", half),
                    copper(centreline(&second), "N", half),
                ]);
                assert_eq!(obstacles[0] == obstacles[1], join, "{second:?}");
            }
        }
    }

    #[test]
    fn a_diagonal_track_past_a_pad_s_corner_stays_apart() {
        let obstacles = joined(vec![
            copper(centreline(&[(0.0, 0.0), (2.0, 2.0)]), "N", 0.1),
            // Within the track's box, 0.85 mm from its centreline.
            copper(square(1.6, 0.0, 0.4), "N", 0.0),
            // On it.
            copper(square(0.9, 0.9, 0.2), "N", 0.0),
        ]);
        assert_ne!(obstacles[0], obstacles[1]);
        assert_eq!(obstacles[0], obstacles[2]);
    }

    #[test]
    fn segments_keep_clear_of_items_and_inside_the_board() {
        let items = vec![line(&[(5.0, 0.0), (5.0, 10.0)], 0.5)];
        let field = Obstacles::new(items, Some(square(0.0, -1.0, 12.0)), 0.3);
        let clear = field.segments_clear(
            &[V2::new(1.0, 1.0), V2::new(1.0, 1.0), V2::new(1.0, 1.0)],
            &[V2::new(4.0, 1.0), V2::new(4.6, 1.0), V2::new(1.0, -1.0)],
            0.0,
        );
        assert_eq!(clear, vec![true, false, false]);
    }
}
