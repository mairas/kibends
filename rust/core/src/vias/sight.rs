//! What each moving via sees of the members and the other vias.
//!
//! A moving via sees whole members and the other vias (`ViaSight`): one
//! tree over their edges and centres answers every via, each pair inflated
//! by the distance its via keeps from that member or via, each member and
//! each via an obstacle of the smooth distance. A member is seen as its
//! own polyline, a section as its centreline.
//!
//! A burst's checks keep the (via, edge) pairs of the free distances in a
//! list between calls (`SightList`), as they keep their edge pairs
//! (`seen::EdgeList`): a listed pair that no longer comes near lies beyond
//! its limit, so the distances are a search's bit for bit.

use crate::field::pairs::{near_segments, nearest_of_pairs, smooth_of_pairs};
use crate::field::smooth::smooth_reach;
use crate::geometry::V2;
use crate::neighbours::moved;
use crate::numeric::maximum;
use crate::seen::ROUND_OFF;

/// What each moving via sees, for its energy and its free distance: every
/// edge of the members it names, and the other vias it names as edges of
/// no length, each inflated by the distance it gives; searched with one
/// tree over the edges of every member some via sees and every via.
#[derive(Clone, Debug)]
pub struct ViaSight {
    /// Per via, the distance it keeps from each member it sees.
    rings: Vec<Vec<Option<f64>>>,
    /// Per via, the distance it keeps from each other via it sees.
    apart: Vec<Vec<Option<f64>>>,
    /// Each via's largest inflation.
    within: Vec<f64>,
    /// The members some via sees, ascending.
    seen: Vec<usize>,
}

/// (via, obstacle) pairs, in ascending order of `key`, and each via's exact
/// distance to its obstacle, a member or a via. Of a member, the first
/// vertex of its edge nearest the via comes too.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ObstacleDistances {
    /// Each pair's via times the number of obstacles, plus its obstacle.
    pub key: Vec<usize>,
    pub via: Vec<usize>,
    /// A member by its index, a via by the number of members plus its.
    pub obstacle: Vec<usize>,
    pub distance: Vec<f64>,
    /// The member's edge's first vertex, or the via's index.
    pub vertex: Vec<usize>,
}

/// Each moving via's smooth distance and its gradient, and what answers it:
/// per member or via that has a share, the via it answers, the member and
/// its edge's first vertex, or None and the via, where that edge starts and
/// ends, its share and its unit gradient.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ViaSmooth {
    pub distance: Vec<f64>,
    pub gradient: Vec<V2>,
    pub point: Vec<usize>,
    pub member: Vec<Option<usize>>,
    pub vertex: Vec<usize>,
    pub starts: Vec<V2>,
    pub ends: Vec<V2>,
    pub share: Vec<f64>,
    pub direction: Vec<V2>,
}

/// What the vias see: every edge some via may see, from a to b, each a
/// member's edge by its first vertex or a via, and the (via, edge) pairs
/// within `limit` of each via that it sees, and their inflations.
struct View {
    at: Vec<V2>,
    a: Vec<V2>,
    b: Vec<V2>,
    member: Vec<Option<usize>>,
    vertex: Vec<usize>,
    point: Vec<usize>,
    edge: Vec<usize>,
    inflation: Vec<f64>,
    limit: Vec<f64>,
}

impl View {
    /// Where each pair's edge starts and the way to its end.
    fn shapes(&self, edges: &[usize]) -> (Vec<V2>, Vec<V2>) {
        edges
            .iter()
            .map(|&e| (self.a[e], self.b[e] - self.a[e]))
            .unzip()
    }

    /// Each pair's obstacle: its member, or after `members` its via.
    fn obstacle(&self, edge: usize, members: usize) -> usize {
        self.member[edge].unwrap_or(members + self.vertex[edge])
    }
}

impl ViaSight {
    /// Each via, by its index, seeing the members its `rings` names and the
    /// vias its `apart` names, at those distances, among `members`.
    pub fn new(rings: &[Vec<(usize, f64)>], apart: &[Vec<(usize, f64)>], members: usize) -> Self {
        let vias = rings.len();
        let mut seen_rings = vec![vec![None; members]; vias];
        let mut seen_apart = vec![vec![None; vias]; vias];
        let mut within = Vec::with_capacity(vias);
        for (k, (seen, kept)) in rings.iter().zip(apart).enumerate() {
            let mut widest = 0.0f64;
            for &(j, ring) in seen {
                seen_rings[k][j] = Some(ring);
                widest = if ring > widest { ring } else { widest };
            }
            for &(u, distance) in kept {
                seen_apart[k][u] = Some(distance);
                widest = if distance > widest { distance } else { widest };
            }
            within.push(widest);
        }
        let seen = (0..members)
            .filter(|&j| seen_rings.iter().any(|row| row[j].is_some()))
            .collect();
        Self {
            rings: seen_rings,
            apart: seen_apart,
            within,
            seen,
        }
    }

    fn view(&self, polylines: &[&[V2]], positions: &[V2], reach: f64) -> View {
        let mut view = self.edges(polylines, positions, reach);
        let (point, edge, inflation) = self.near(&view, self.radius(&view.limit));
        (view.point, view.edge, view.inflation) = (point, edge, inflation);
        view
    }

    /// `view`, its pairs taken from `list` while no vertex of the members
    /// it sees nor any via has moved farther than the list's skin since it
    /// searched, else searched again into it here. A listed pair that no
    /// longer comes near answers beyond its limit.
    fn view_listed(
        &self,
        list: &mut SightList,
        polylines: &[&[V2]],
        positions: &[V2],
        reach: f64,
    ) -> View {
        let mut view = self.edges(polylines, positions, reach);
        let finite = view
            .a
            .iter()
            .chain(&view.b)
            .all(|p| p.x.is_finite() && p.y.is_finite());
        if !finite {
            return self.view(polylines, positions, reach);
        }
        let near = |found: &SightFound| {
            found.reach == reach
                && found.a.len() == view.a.len()
                && moved(&view.a, &found.a) <= list.skin
                && moved(&view.b, &found.b) <= list.skin
        };
        let at = match list.found.iter().position(near) {
            Some(at) => at,
            None => {
                if list.found.len() == LISTS_KEPT {
                    list.found.pop();
                }
                let radius = self.radius(&view.limit) + 2.0 * list.skin;
                list.found.insert(
                    0,
                    SightFound {
                        pairs: self.near(&view, radius),
                        a: view.a.clone(),
                        b: view.b.clone(),
                        reach,
                    },
                );
                0
            }
        };
        // The last used first, so that the least recently used goes.
        list.found[..=at].rotate_right(1);
        (view.point, view.edge, view.inflation) = list.found[0].pairs.clone();
        view
    }

    /// What every via may see at `polylines` and `positions`, each looked
    /// at within `reach` and its own largest inflation; no pairs yet.
    fn edges(&self, polylines: &[&[V2]], positions: &[V2], reach: f64) -> View {
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut member = Vec::new();
        let mut vertex = Vec::new();
        for &j in &self.seen {
            let points = polylines[j];
            for v in 0..points.len().saturating_sub(1) {
                a.push(points[v]);
                b.push(points[v + 1]);
                member.push(Some(j));
                vertex.push(v);
            }
        }
        for (k, &at) in positions.iter().enumerate() {
            a.push(at);
            b.push(at);
            member.push(None);
            vertex.push(k);
        }
        View {
            at: positions.to_vec(),
            a,
            b,
            member,
            vertex,
            point: Vec::new(),
            edge: Vec::new(),
            inflation: Vec::new(),
            limit: self.within.iter().map(|w| reach + w).collect(),
        }
    }

    /// How far from every via its search looks.
    fn radius(&self, limit: &[f64]) -> f64 {
        limit.iter().copied().fold(0.0, maximum) + ROUND_OFF
    }

    /// The (via, edge) pairs of `view` within `radius` that the via sees,
    /// by via, then edge, and their inflations.
    fn near(&self, view: &View, radius: f64) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let (found_point, found_edge) = near_segments(&view.a, &view.b, &view.at, radius);
        let mut point = Vec::new();
        let mut edge = Vec::new();
        let mut inflation = Vec::new();
        for (p, e) in found_point.into_iter().zip(found_edge) {
            let kept = match view.member[e] {
                Some(j) => self.rings[p][j],
                None => self.apart[p][view.vertex[e]],
            };
            if let Some(kept) = kept {
                point.push(p);
                edge.push(e);
                inflation.push(kept);
            }
        }
        (point, edge, inflation)
    }

    /// Each via's exact distance, in order, to the nearest of what it sees,
    /// with the members at `polylines` and the vias at `positions`, as a
    /// chain field of the via's own view with `reach` gives it.
    pub fn distances(&self, polylines: &[&[V2]], positions: &[V2], reach: f64) -> Vec<f64> {
        let view = self.view(polylines, positions, reach);
        let (starts, along) = view.shapes(&view.edge);
        let limit: Vec<f64> = view.point.iter().map(|&p| view.limit[p]).collect();
        nearest_of_pairs(
            &view.at,
            &view.point,
            &starts,
            &along,
            &view.inflation,
            &limit,
        )
        .distance
    }

    /// Each via's exact distance to each member and each via it sees, as
    /// `distances` gives it over that one alone, where it is below `below`.
    pub fn obstacle_distances(
        &self,
        polylines: &[&[V2]],
        positions: &[V2],
        below: f64,
    ) -> ObstacleDistances {
        let view = self.view(polylines, positions, below);
        obstacles_of(&view, polylines.len(), below)
    }

    /// `obstacle_distances`, its pairs kept in `list` (`view_listed`).
    pub fn obstacle_distances_listed(
        &self,
        list: &mut SightList,
        polylines: &[&[V2]],
        positions: &[V2],
        below: f64,
    ) -> ObstacleDistances {
        let view = self.view_listed(list, polylines, positions, below);
        obstacles_of(&view, polylines.len(), below)
    }

    /// Each via's smooth distance, in order, to what it sees, each member
    /// and each via an obstacle, and what answers it, as a chain field of
    /// the via's own view with `reach` gives it.
    pub fn smooth_answers(&self, polylines: &[&[V2]], positions: &[V2], reach: f64) -> ViaSmooth {
        let view = self.view(polylines, positions, smooth_reach(reach));
        let members = polylines.len();
        let mut order: Vec<usize> = (0..view.point.len()).collect();
        order.sort_unstable_by_key(|&k| {
            (
                view.point[k],
                view.obstacle(view.edge[k], members),
                view.edge[k],
            )
        });
        let point: Vec<usize> = order.iter().map(|&k| view.point[k]).collect();
        let edge: Vec<usize> = order.iter().map(|&k| view.edge[k]).collect();
        let (starts, along) = view.shapes(&edge);
        let inflation: Vec<f64> = order.iter().map(|&k| view.inflation[k]).collect();
        let limit: Vec<f64> = point.iter().map(|&p| view.limit[p]).collect();
        let obstacle: Vec<usize> = edge.iter().map(|&e| view.obstacle(e, members)).collect();
        let found = smooth_of_pairs(
            &view.at, &point, &starts, &along, &inflation, &limit, &obstacle,
        );
        let answering: Vec<usize> = found.edge.iter().map(|&k| edge[k]).collect();
        ViaSmooth {
            distance: found.distance,
            gradient: found.gradient,
            point: found.point,
            member: answering.iter().map(|&e| view.member[e]).collect(),
            vertex: answering.iter().map(|&e| view.vertex[e]).collect(),
            starts: answering.iter().map(|&e| view.a[e]).collect(),
            // A shared vertex as an edge of no length, which `pull_answers`
            // pulls at its start alone.
            ends: answering
                .iter()
                .zip(&found.vertex)
                .map(|(&e, &shared)| if shared { view.a[e] } else { view.b[e] })
                .collect(),
            share: found.share,
            direction: found.direction,
        }
    }
}

/// Each via's exact distance to each member and each via it sees in
/// `view`, of `members` members, where it is below `below`.
fn obstacles_of(view: &View, members: usize, below: f64) -> ObstacleDistances {
    let (starts, along) = view.shapes(&view.edge);
    let query: Vec<V2> = view.point.iter().map(|&p| view.at[p]).collect();
    let pairs: Vec<usize> = (0..view.point.len()).collect();
    let limit: Vec<f64> = view.point.iter().map(|&p| view.limit[p]).collect();
    let distance =
        nearest_of_pairs(&query, &pairs, &starts, &along, &view.inflation, &limit).distance;
    let count = members + view.at.len();
    let mut near: Vec<(usize, f64, usize, usize, usize)> = (0..pairs.len())
        .filter(|&k| distance[k] < below)
        .map(|k| {
            let e = view.edge[k];
            let via = view.point[k];
            let obstacle = view.obstacle(e, members);
            (
                via * count + obstacle,
                distance[k],
                via,
                obstacle,
                view.vertex[e],
            )
        })
        .collect();
    // By key, then distance, NaN last, as numpy's lexsort orders them.
    near.sort_by(|x, y| {
        x.0.cmp(&y.0).then_with(|| {
            x.1.partial_cmp(&y.1)
                .unwrap_or(x.1.is_nan().cmp(&y.1.is_nan()))
        })
    });
    let mut found = ObstacleDistances::default();
    for (n, &(key, distance, via, obstacle, vertex)) in near.iter().enumerate() {
        if n > 0 && near[n - 1].0 == key {
            continue;
        }
        found.key.push(key);
        found.via.push(via);
        found.obstacle.push(obstacle);
        found.distance.push(distance);
        found.vertex.push(vertex);
    }
    found
}

/// The searches a `SightList` keeps.
const LISTS_KEPT: usize = 2;

/// The (via, edge) pairs `ViaSight::obstacle_distances_listed` measures,
/// kept between its calls as `seen::EdgeList` keeps a check's: searched
/// with `skin` to spare, they hold every pair within reach while no vertex
/// has moved farther than `skin` since.
#[derive(Clone, Debug)]
pub struct SightList {
    skin: f64,
    found: Vec<SightFound>,
}

#[derive(Clone, Debug)]
struct SightFound {
    a: Vec<V2>,
    b: Vec<V2>,
    reach: f64,
    pairs: (Vec<usize>, Vec<usize>, Vec<f64>),
}

impl SightList {
    /// An empty list that searches with `skin` mm to spare.
    pub fn new(skin: f64) -> Self {
        Self {
            skin,
            found: Vec::with_capacity(LISTS_KEPT),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Random;

    #[test]
    fn a_listed_sight_answers_as_a_search_within_its_skin_and_past_it() {
        const MEMBERS: usize = 8;
        const VERTICES: usize = 6;
        const VIAS: usize = 20;
        const SKIN: f64 = 0.05;
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        // Each via sees most members and vias, at its own distances.
        let (mut rings, mut apart) = (vec![Vec::new(); VIAS], vec![Vec::new(); VIAS]);
        for k in 0..VIAS {
            for j in 0..MEMBERS {
                if random.below(4) != 0 {
                    rings[k].push((j, random.uniform(0.2, 0.5)));
                }
            }
            for u in (0..VIAS).filter(|&u| u != k) {
                if random.below(4) != 0 {
                    apart[k].push((u, random.uniform(0.3, 0.6)));
                }
            }
        }
        let sight = ViaSight::new(&rings, &apart, MEMBERS);
        let mut members: Vec<Vec<V2>> = (0..MEMBERS)
            .map(|_| {
                let mut at = random.point(3.0);
                (0..VERTICES)
                    .map(|_| {
                        at = at + V2::new(random.uniform(-0.6, 0.6), random.uniform(-0.6, 0.6));
                        at
                    })
                    .collect()
            })
            .collect();
        let mut positions: Vec<V2> = (0..VIAS).map(|_| random.point(3.0)).collect();
        let mut list = SightList::new(SKIN);
        let (mut inside, mut reused) = (0, 0);
        // Steps within the skin of where the list searched, and some past
        // it, away from the last search and back to an earlier one.
        for step in 0..200 {
            let size = if step % 5 == 4 {
                4.0 * SKIN
            } else {
                SKIN / 2.0
            };
            let mut jitter =
                |p: V2| p + V2::new(random.uniform(-size, size), random.uniform(-size, size));
            let moved: Vec<Vec<V2>> = members
                .iter()
                .map(|m| m.iter().map(|&p| jitter(p)).collect())
                .collect();
            let at: Vec<V2> = positions.iter().map(|&p| jitter(p)).collect();
            let polylines: Vec<&[V2]> = moved.iter().map(Vec::as_slice).collect();
            for below in [-1e-6, 0.3] {
                let listed = sight.obstacle_distances_listed(&mut list, &polylines, &at, below);
                assert_eq!(listed, sight.obstacle_distances(&polylines, &at, below));
                inside += listed.key.len();
            }
            reused += usize::from(list.found[0].b[list.found[0].b.len() - 1] != at[VIAS - 1]);
            if step % 10 != 9 {
                (members, positions) = (moved, at);
            }
        }
        assert!(inside > 0);
        assert!(reused > 50);
    }

    #[test]
    fn a_via_sees_the_members_and_vias_it_names_and_not_itself() {
        // Via 0 sees member 0 at 0.4 and via 1 at 0.6; via 1 sees nothing.
        let sight = ViaSight::new(&[vec![(0, 0.4)], vec![]], &[vec![(1, 0.6)], vec![]], 2);
        let line = [V2::new(-1.0, 1.0), V2::new(1.0, 1.0)];
        let other = [V2::new(-1.0, -1.0), V2::new(1.0, -1.0)];
        let polylines: [&[V2]; 2] = [&line, &other];
        let positions = [V2::new(0.0, 0.0), V2::new(2.0, 0.0)];
        let distances = sight.distances(&polylines, &positions, 10.0);
        assert_eq!(distances[0], 0.6);
        assert_eq!(distances[1], f64::INFINITY);
        let near = sight.obstacle_distances(&polylines, &positions, 10.0);
        assert_eq!(near.via, vec![0, 0]);
        // Member 0, then via 1 numbered after the two members.
        assert_eq!(near.obstacle, vec![0, 3]);
        assert_eq!(near.distance, vec![0.6, 2.0 - 0.6]);
    }
}
