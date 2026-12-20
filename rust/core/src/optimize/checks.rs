//! What a burst checks: the checks compare a point of the burst with where
//! it started. A burst's line searches take no trial that enters a
//! clearance anew or deeper (`Check::clearance_entered`, `burst::ClearanceEntered`), which names
//! the coordinates to move back as the revert would; after L-BFGS the
//! checks move back what they reject (`Check::revert`): for a burst run
//! so, a section newly bent below its limit, which is no clearance and
//! which the line search takes.
//!
//! An edge that starts clear of static copper and ends crossing it moves
//! its free ends back to the burst's start, and the check repeats, as
//! moving one member's vertex back can put another member's moved edge
//! across it; moved back whole, every member is at its start, clear
//! (`Check::revert`). A junction moves back when any of its branches'
//! edges at it does. The other members are judged track by track and via
//! by via (`seen::EdgesClear::obstacle`): an edge that ends across one it
//! did not cross at the start, or that takes its member deeper inside one
//! than the member's deepest edge was there at the start
//! (`seen::EdgesClear::depth`), moves back with the edge or via it
//! entered, so that an edge across one member is still kept out of the
//! others. Depth is judged by member, not by edge: an edge that takes over
//! part of its neighbour, as a vertex sliding along inside a clearance
//! does, leaves the member's copper and its deepest point where they were,
//! and an edge other than the deepest going deeper while the deepest stays
//! so does not worsen the clearance. An edge across a centreline is as
//! deep inside it as an edge can be, so its depth does not show it sliding
//! along that track; the track's edges it newly enters do. The violation
//! guard on the best state counts the rest (`state`).
//!
//! The edge checks against the other members, and the vias' distances to
//! the members and each other, test the pairs lists kept for the burst
//! give (`seen::EdgeList`, `vias::sight::SightList`, GUARD_SKIN), which
//! answer as a search would: the line search checks every trial and the
//! probe after each rejection, and searching each afresh cost more than
//! the energy.
//!
//! A section moves as its centreline and is seen as its two tracks, which
//! the others' edge checks see where the burst leaves them; its own edges
//! are checked as the pair's outer extent. A burst also moves back what
//! `polylines::SelfCheck` finds on a section: an edge newly bent below its
//! limit.
//!
//! A moving via is a member whose one vertex is its centre, inflated by
//! `via_chain_inflation` against a member of another net and seen by it
//! so, and against another via by `via_via_inflation`, hole-to-hole alone
//! for one of its net. The chain ends it carries move with it, and their
//! edges are checked as any. The copper of other nets is judged obstacle by
//! obstacle, by the via's nearest distance to each: each obstacle of its
//! static copper, connected copper of one net on one layer as one, each
//! member and each via. A via that ends inside its clearance of one it
//! started the burst clear of, or deeper inside one than it started, moves
//! back with the ends it carries, so that a via inside one is still kept
//! out of the others. What only stops it is judged the same way, obstacle
//! by obstacle of each part: outside where its zones, taken together on
//! each layer where one reaches the via's ring, connect it at the next
//! refill, its own net's stops, and each moving via of its net. On the
//! zones' layers its inflation also holds the zone's clearance and margin,
//! against static copper and members alike, so that the refill reaches the
//! via wherever the others move. The chains a via carries are of its net,
//! so it does not see them, nor they it.
//!
//! A rigid member is judged as any member, edge by edge, and the chain
//! ends a body carries as any chain's; what moves back of a body's points
//! moves the whole body back, its translation and its turn
//! (`problem::Layout::variables_back`). What only stops a rigid member
//! (`members::Rigid::stops`), the outside of where the zones of its net
//! connect it, is judged both ways: an edge as its static copper is, and
//! each vertex as a moving via's centre is, obstacle by obstacle, by its
//! distance to each (`state::Shared::stopped_deeper`), so that a vertex
//! that starts outside a zone goes no further out, and none goes newly
//! out.
//!
//! A rigid member's ring sees only copper near its edge, so a burst that
//! ends with a point wholly inside a moving outline (`outlines::holdings`)
//! that the outline did not hold at the burst's start, or holds deeper
//! than it did, moves both back as a crossing does: the body, and the
//! member's vertex or the via that holds the point. A static point moves
//! the body back alone. A via of the outline's net that its outline may
//! not cover is such a point by how far its ring reaches into the pad's
//! copper, held to how deep it started the run, not the burst
//! (`outlines::PadStops::start`), as the pads' stop terms hold it, so that
//! it may leave the pad it starts in and come back no deeper.
//!
//! A crossing between two members, a via and a member or two vias moves
//! back both sides: a member or via that a via newly or more deeply enters
//! moves back too, the member's edge nearest the via, and a member's edge
//! or a moving via whose copper a member's edge newly or more deeply enters
//! moves back with that edge. A crossing whose moving sides are all back
//! already, as some that start inside something can be, moves the whole
//! burst back.

use std::sync::{Arc, Mutex, PoisonError};

use super::outlines::Held;
use super::problem::Layout;
use super::state::Shared;
use super::{DEEPER_ROUND_OFF, INSIDE_TOLERANCE, Settings};
use crate::geometry::V2;
use crate::numeric::minimum;
use crate::polylines::SelfCheck;
use crate::seen::{EdgeList, EdgesClear, Seen};
use crate::vias::free::{FreeDistances, StaticFree, newly_inside};
use crate::vias::sight::SightList;

/// What one check of a burst found: per member, its edges that newly
/// crossed; per via, the edges at the ends it carries that newly crossed,
/// and the times it ended newly or deeper inside its clearance. A crossing
/// is counted on the side that found it, once, though both sides move
/// back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Round {
    pub members: Vec<usize>,
    pub vias: Vec<usize>,
}

/// What a member's edges cross: each (edge, obstacle) pair as one number,
/// the obstacles numbered below the stride, ascending, and the member's
/// depth at its deepest edge in each obstacle it crosses, by obstacle.
///
/// Only the obstacles crossed are kept: a via's obstacle is numbered past
/// every vertex of the problem, so a table over the stride would hold one
/// entry per vertex for every member.
#[derive(Clone, Debug)]
struct Crossed {
    key: Vec<usize>,
    deepest: Vec<(usize, f64)>,
}

impl Crossed {
    fn of(edges: &EdgesClear, stride: usize) -> Self {
        let mut by_obstacle: Vec<(usize, f64)> = edges
            .obstacle
            .iter()
            .copied()
            .zip(edges.depth.iter().copied())
            .collect();
        // Stable, so each obstacle's depths fold in the edges' order.
        by_obstacle.sort_by_key(|&(o, _)| o);
        let mut deepest: Vec<(usize, f64)> = Vec::new();
        for (o, d) in by_obstacle {
            match deepest.last_mut() {
                Some((last, depth)) if *last == o => *depth = minimum(*depth, d),
                _ => deepest.push((o, minimum(f64::INFINITY, d))),
            }
        }
        let mut key: Vec<usize> = edges
            .edge
            .iter()
            .zip(&edges.obstacle)
            .map(|(&e, &o)| e * stride + o)
            .collect();
        key.sort_unstable();
        Self { key, deepest }
    }

    /// Which crossing pieces of `edges` cross for their edge an obstacle it
    /// did not cross here, or take the member deeper inside one than its
    /// deepest edge was here, beyond round-off.
    ///
    /// An edge newly across an obstacle is new copper inside it even where
    /// the member is deeper elsewhere, so it is judged by edge; depth is
    /// judged by member, since an edge taking over part of its neighbour,
    /// such as a vertex sliding along inside a clearance, leaves the copper
    /// and its deepest point where they were.
    fn new_or_deeper(&self, edges: &EdgesClear, stride: usize) -> Vec<bool> {
        edges
            .edge
            .iter()
            .zip(&edges.obstacle)
            .zip(&edges.depth)
            .map(|((&e, &o), &d)| {
                let new = self.key.binary_search(&(e * stride + o)).is_err();
                let deepest = self
                    .deepest
                    .binary_search_by_key(&o, |&(obstacle, _)| obstacle)
                    .map_or(f64::INFINITY, |at| self.deepest[at].1);
                let deeper = d < minimum(deepest - DEEPER_ROUND_OFF, -INSIDE_TOLERANCE);
                new || deeper
            })
            .collect()
    }
}

/// How far, mm, the checks' edges and what they see may move from where
/// their pairs were last searched before they are searched again.
const GUARD_SKIN: f64 = 0.05;

fn refs(polylines: &[Vec<V2>]) -> Vec<&[V2]> {
    polylines.iter().map(Vec::as_slice).collect()
}

/// What `Check::crossings` judges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judged {
    /// Only the clearances: a section newly bent below its limit counts
    /// for nothing.
    Clearances,
    /// The clearances and the sections' bends.
    Everything,
}

/// The checks of one burst, measured at its start.
pub struct Check {
    shared: Arc<Shared>,
    layout: Layout,
    seen: Arc<Seen>,
    static_before: Vec<Vec<bool>>,
    /// Per member, which of its edges are clear of what only stops it,
    /// None for one nothing stops.
    stops_before: Vec<Option<Vec<bool>>>,
    /// Each stopped vertex of a rigid member at the burst's start
    /// (`state::Shared::vertex_stops`).
    vertices_before: StaticFree,
    crossed_before: Vec<Crossed>,
    stride: usize,
    member_of: Vec<usize>,
    vertex_of: Vec<usize>,
    self_checks: Vec<Option<SelfCheck>>,
    free_before: FreeDistances,
    stopped_before: FreeDistances,
    /// What each outline holds at the burst's start, each by its outline,
    /// ascending, and how deep (`outlines::holdings`).
    held_before: Vec<((usize, Held), f64)>,
    vias_from: usize,
    /// The burst's start, flat.
    start: Vec<f64>,
    /// The pairs the edge checks against the others test.
    listed: Mutex<EdgeList>,
    /// What the vias see of the members and each other, for their free
    /// distances and for their stops'.
    sighted: Mutex<[SightList; 2]>,
    /// The first round a check found, which the burst counts.
    pub found: Option<Round>,
}

impl Check {
    /// The checks of a burst of the problem `shared` from `starts` and the
    /// vias at `positions`, laid out as `layout`, which starts at `start`;
    /// `seen` is what the members see at `starts`.
    pub fn new(
        shared: Arc<Shared>,
        layout: Layout,
        seen: Arc<Seen>,
        starts: &[Vec<V2>],
        positions: &[V2],
        start: Vec<f64>,
    ) -> Self {
        let members = &shared.setup.energy.members.members;
        let flat_start = shared.flat(starts, positions);
        let static_before = members
            .iter()
            .zip(starts)
            .map(|(m, s)| m.field.segments_clear(&s[..s.len() - 1], &s[1..], 0.0))
            .collect();
        let stops_before = members
            .iter()
            .zip(starts)
            .map(|(m, s)| {
                m.stops()
                    .map(|f| f.segments_clear(&s[..s.len() - 1], &s[1..], 0.0))
            })
            .collect();
        let vertices_before = shared.vertex_stops(starts, -INSIDE_TOLERANCE);
        let mut listed = EdgeList::new(GUARD_SKIN);
        let others_before =
            seen.segments_clear_listed(&mut listed, &refs(starts), &flat_start, 0.0);
        let stride = seen.obstacle().iter().max().map_or(0, |&o| o + 1);
        let crossed_before = others_before
            .iter()
            .map(|edges| Crossed::of(edges, stride))
            .collect();
        let (member_of, vertex_of) = shared.shown_vertices(starts);
        let self_checks = shared
            .setup
            .energy
            .members
            .members
            .iter()
            .zip(starts)
            .map(|(m, s)| m.bend_limit().map(|limit| SelfCheck::of(s, limit)))
            .collect();
        let [mut free, mut stopped] = [SightList::new(GUARD_SKIN), SightList::new(GUARD_SKIN)];
        let free_before =
            shared.via_distances_listed(starts, positions, -INSIDE_TOLERANCE, Some(&mut free));
        let stopped_before =
            shared.stop_distances_listed(starts, positions, -INSIDE_TOLERANCE, Some(&mut stopped));
        // A via of an outline's net is held to where it started the run,
        // as the pads' stop terms hold it.
        let mut held_before: Vec<((usize, Held), f64)> = shared
            .holdings(starts, &flat_start, positions, INSIDE_TOLERANCE)
            .into_iter()
            .filter(|h| !h.held.of_its_net())
            .map(|h| ((h.outline, h.held), h.depth))
            .chain(
                shared
                    .pad_stops
                    .iter()
                    .flat_map(|stops| stops.start().iter().copied()),
            )
            .collect();
        held_before.sort_unstable_by_key(|&(key, _)| key);
        let vias_from = flat_start.len() - 2 * positions.len();
        Self {
            shared,
            layout,
            seen,
            static_before,
            stops_before,
            vertices_before,
            crossed_before,
            stride,
            member_of,
            vertex_of,
            self_checks,
            free_before,
            stopped_before,
            held_before,
            vias_from,
            start,
            listed: Mutex::new(listed),
            sighted: Mutex::new([free, stopped]),
            found: None,
        }
    }

    pub fn settings(&self) -> &Settings {
        self.shared.settings()
    }

    /// The burst's start, flat.
    pub fn start(&self) -> &[f64] {
        &self.start
    }

    /// What `Round` counts at `x`, and the coordinates of the variables to
    /// move back. A crossing between two members, a via and a member or
    /// two vias moves back what both its sides can move, judged as
    /// `judged` says.
    pub fn crossings(&self, x: &[f64], judged: Judged) -> (Round, Vec<bool>) {
        let clearances = judged == Judged::Clearances;
        let shared = &self.shared;
        let layout = &self.layout;
        let index = &layout.index;
        let members = &shared.setup.energy.members.members;
        let (polylines, centres) = layout.unflatten(x);
        let flat = shared.flat(&polylines, &centres);
        let mut back = vec![false; layout.slots];
        let mut counts = Vec::with_capacity(polylines.len());
        let mut via_counts = vec![0; centres.len()];
        let others = self.seen.segments_clear_listed(
            &mut self.listed.lock().unwrap_or_else(PoisonError::into_inner),
            &refs(&polylines),
            &flat,
            0.0,
        );
        let move_edge = |back: &mut [bool], member: usize, vertex: usize| {
            for i in index[member].iter().skip(vertex).take(2).flatten() {
                back[*i] = true;
            }
        };
        for (i, points) in polylines.iter().enumerate() {
            let edges = &others[i];
            let new = self.crossed_before[i].new_or_deeper(edges, self.stride);
            let mut crossing = vec![false; points.len() - 1];
            for (k, &n) in new.iter().enumerate() {
                if n {
                    crossing[edges.edge[k]] = true;
                }
            }
            let now_clear =
                members[i]
                    .field
                    .segments_clear(&points[..points.len() - 1], &points[1..], 0.0);
            for ((c, &before), &clear) in crossing
                .iter_mut()
                .zip(&self.static_before[i])
                .zip(&now_clear)
            {
                *c |= before && !clear;
            }
            if let (Some(stops), Some(stops_before)) = (members[i].stops(), &self.stops_before[i]) {
                let now_clear =
                    stops.segments_clear(&points[..points.len() - 1], &points[1..], 0.0);
                for ((c, &before), &clear) in crossing.iter_mut().zip(stops_before).zip(&now_clear)
                {
                    *c |= before && !clear;
                }
            }
            for (k, &n) in new.iter().enumerate() {
                if !n {
                    continue;
                }
                let entered = edges.vertex[k];
                // A via's piece is its first vertex in `flat`.
                if entered >= self.vias_from {
                    back[layout.via_index[(entered - self.vias_from) / 2]] = true;
                } else {
                    move_edge(&mut back, self.member_of[entered], self.vertex_of[entered]);
                }
            }
            let mut ends = vec![false; points.len()];
            for (k, &c) in crossing.iter().enumerate() {
                if c {
                    ends[k] = true;
                    ends[k + 1] = true;
                }
            }
            for &(k, end) in &shared.carried_by[i] {
                via_counts[k] += usize::from(ends[end.of(points.len())]);
            }
            let mut rejected = crossing.iter().filter(|&&c| c).count();
            if !clearances && let Some(check) = &self.self_checks[i] {
                let (own, more) = check.check(points);
                for (e, o) in ends.iter_mut().zip(own) {
                    *e |= o;
                }
                rejected += more;
            }
            counts.push(rejected);
            for (&e, v) in ends.iter().zip(&index[i]) {
                if let (true, Some(v)) = (e, v) {
                    back[*v] = true;
                }
            }
        }
        let mut entering = vec![false; centres.len()];
        let (free_now, stopped_now) = {
            let mut sighted = self.sighted.lock().unwrap_or_else(PoisonError::into_inner);
            let [free, stopped] = &mut *sighted;
            (
                shared.via_distances_listed(&polylines, &centres, -INSIDE_TOLERANCE, Some(free)),
                shared.stop_distances_listed(
                    &polylines,
                    &centres,
                    -INSIDE_TOLERANCE,
                    Some(stopped),
                ),
            )
        };
        for (now, before) in [
            (free_now, &self.free_before),
            (stopped_now, &self.stopped_before),
        ] {
            let (fixed, inside) = newly_inside(&now, before, INSIDE_TOLERANCE, DEEPER_ROUND_OFF);
            let judged = &now.by_obstacle;
            for (k, &f) in inside.iter().enumerate() {
                if !f {
                    continue;
                }
                let obstacle = judged.obstacle[k];
                if obstacle < members.len() {
                    move_edge(&mut back, obstacle, judged.vertex[k]);
                } else {
                    back[layout.via_index[obstacle - members.len()]] = true;
                }
                entering[judged.via[k]] = true;
            }
            for (k, &f) in fixed.iter().enumerate() {
                if f {
                    entering[now.fixed.via[k]] = true;
                }
            }
        }
        for (k, &e) in entering.iter().enumerate() {
            if e {
                back[layout.via_index[k]] = true;
                via_counts[k] += 1;
            }
        }
        let vertices = shared.vertex_stops(&polylines, -INSIDE_TOLERANCE);
        for (i, k) in shared.stopped_deeper(&vertices, &self.vertices_before) {
            for v in index[i].iter().skip(k).take(1).flatten() {
                back[*v] = true;
            }
            counts[i] += 1;
        }
        for h in shared.holdings(&polylines, &flat, &centres, INSIDE_TOLERANCE) {
            let before = self
                .held_before
                .binary_search_by_key(&(h.outline, h.held), |&(key, _)| key)
                .map_or(f64::INFINITY, |at| self.held_before[at].1);
            if h.depth >= before - DEEPER_ROUND_OFF {
                continue;
            }
            let ring = shared.outlines[h.outline].rings[0];
            // Any point of the outline moves its whole body back.
            for v in index[ring].iter().take(1).flatten() {
                back[*v] = true;
            }
            match h.held {
                Held::Shown(v) => {
                    let (member, vertex) = (self.member_of[v], self.vertex_of[v]);
                    for i in index[member].iter().skip(vertex).take(1).flatten() {
                        back[*i] = true;
                    }
                }
                Held::Via(k) | Held::OwnVia { via: k, .. } => back[layout.via_index[k]] = true,
                Held::Static { .. } | Held::StillVia { .. } => {}
            }
            counts[ring] += 1;
        }
        let back = layout.variables_back(back);
        (
            Round {
                members: counts,
                vias: via_counts,
            },
            back.into_iter().flat_map(|b| [b, b]).collect(),
        )
    }

    /// None where `x` enters no clearance anew nor deeper (`crossings`, its
    /// clearances only), as the burst's line search takes only such points
    /// (`burst::ClearanceEntered`); else the coordinates to move back for what
    /// enters. A section bent below its limit is no clearance: the line
    /// search takes it, the energy's hinge pushes it back, and the revert
    /// after the burst moves back what it did not.
    pub fn clearance_entered(&self, x: &[f64]) -> Option<Vec<bool>> {
        let (round, back) = self.crossings(x, Judged::Clearances);
        let clear = round.members.iter().chain(&round.vias).all(|&c| c == 0);
        (!clear).then_some(back)
    }

    /// Moves coordinates of `candidate` back to the burst's start, in
    /// place, until the crossings find no edge newly crossing an obstacle
    /// (`revert_until_clear`), and keeps the first round found.
    pub fn revert(&mut self, candidate: &mut [f64]) -> Reverted {
        let start = std::mem::take(&mut self.start);
        let reverted = revert_until_clear(candidate, &start, |x| {
            let (round, back) = self.crossings(x, Judged::Everything);
            let count = round.members.iter().sum::<usize>() + round.vias.iter().sum::<usize>();
            if self.found.is_none() {
                self.found = Some(round);
            }
            (count, back)
        });
        self.start = start;
        reverted
    }
}

/// What `revert_until_clear` did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reverted {
    /// The coordinates it moved back.
    pub mask: Vec<bool>,
    /// The crossings in the candidate as given.
    pub crossings: usize,
    /// Whether a crossing named nothing more to move back, so that it
    /// moved the whole candidate back.
    pub fell_back: bool,
}

/// Moves coordinates of `candidate` back to `start`, in place, until
/// `crossings` finds no edge newly crossing an obstacle. `crossings` gives
/// the number of crossings and the coordinates to move back for them.
/// Moving back can make a neighbouring edge cross, hence the loop; it ends
/// because the start, judged against itself, crosses nothing. A crossing
/// whose moving coordinates are all back already moves the whole candidate
/// back.
pub fn revert_until_clear(
    candidate: &mut [f64],
    start: &[f64],
    mut crossings: impl FnMut(&[f64]) -> (usize, Vec<bool>),
) -> Reverted {
    let mut mask = vec![false; candidate.len()];
    let mut initial = None;
    let mut fell_back = false;
    loop {
        let (count, mut back) = crossings(candidate);
        let initial = *initial.get_or_insert(count);
        if count == 0 {
            return Reverted {
                mask,
                crossings: initial,
                fell_back,
            };
        }
        for (b, &r) in back.iter_mut().zip(&mask) {
            *b &= !r;
        }
        if !back.iter().any(|&b| b) {
            // A crossing whose moving coordinates are all back already, so
            // that what crosses does not move back. Moving everything back
            // ends the loop, as the start crosses nothing.
            fell_back = true;
            back = mask.iter().map(|&r| !r).collect();
        }
        for (k, &b) in back.iter().enumerate() {
            if b {
                candidate[k] = start[k];
                mask[k] = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crossing(edge: &[usize], obstacle: &[usize], depth: &[f64]) -> EdgesClear {
        EdgesClear {
            clear: vec![false; edge.len()],
            edge: edge.to_vec(),
            vertex: edge.to_vec(),
            obstacle: obstacle.to_vec(),
            depth: depth.to_vec(),
        }
    }

    #[test]
    fn crossings_are_judged_by_obstacle_however_high_its_number() {
        // A via's obstacle is numbered past every vertex of the problem, so
        // the numbers run far above the obstacles one member crosses. A
        // table over this many could not be allocated; the keys of two
        // edges still fit.
        const STRIDE: usize = usize::MAX / 4;
        let far = STRIDE - 1;
        let before = Crossed::of(
            &crossing(&[0, 1, 1], &[far, far, 2], &[-0.1, -0.3, -0.2]),
            STRIDE,
        );
        let after = crossing(
            &[0, 1, 1, 0, 1],
            &[far, far, 2, 2, 5],
            &[-0.3, -0.31, -0.2, -0.1, -0.1],
        );
        // Only deeper than the member's deepest edge in `far`, an edge
        // newly across 2 and a newly crossed obstacle count.
        assert_eq!(
            before.new_or_deeper(&after, STRIDE),
            vec![false, true, false, true, true]
        );
    }

    #[test]
    fn crossings_naming_nothing_to_move_back_move_all_back() {
        let start = vec![0.0; 4];
        let mut candidate = vec![1.0; 4];
        // Crosses until coordinate 3 is back, but names only coordinate 0.
        let reverted = revert_until_clear(&mut candidate, &start, |x| {
            if x[3] == 0.0 {
                (0, vec![false; 4])
            } else {
                (2, vec![true, false, false, false])
            }
        });
        assert_eq!(reverted.crossings, 2);
        assert!(reverted.fell_back);
        assert_eq!(reverted.mask, vec![true; 4]);
        assert_eq!(candidate, start);
    }

    #[test]
    fn moving_back_what_crosses_ends_once_nothing_does() {
        let start = vec![0.0, 0.0];
        let mut candidate = vec![1.0, 2.0];
        let reverted = revert_until_clear(&mut candidate, &start, |x| {
            if x[1] == 0.0 {
                (0, vec![false, false])
            } else {
                (1, vec![false, true])
            }
        });
        assert_eq!(reverted.mask, vec![false, true]);
        assert!(!reverted.fell_back);
        assert_eq!(candidate, vec![1.0, 0.0]);
    }
}
