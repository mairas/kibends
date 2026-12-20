//! What the members of a problem see of each other, searched for all of
//! them at once.
//!
//! A member sees the edges the others show (`members::Member::shown`) by a
//! rule with sparse exceptions (`Seen`). By the rule it sees every edge, on
//! its layer, of a track of a net it does not ignore, inflated by the
//! distance the two kinds keep, a kind being a width and a clearance
//! (`Seen::table`), where the two kinds keep any, but none of a rigid
//! member of its own body. A chain
//! ignores its own net and the other net of its diff pair, a coupled
//! section its two nets, and a rigid member whose diff pair keeps a gap
//! narrower than the clearance (`members::Rigid::pair`) the other net of
//! that diff pair, which it sees only by exceptions. The exceptions are
//! edges, each inflated by its own amount (`Pieces`): a member sees the
//! vias near it with their rings, the edges of rigid members the rule by
//! net would not show it, and, for such a rigid member, the tracks of the
//! other net of its diff pair at that gap (`members::Members::seen`).
//!
//! Every question about what the members see, the smooth distance from a
//! point for the energy, each track and each via an obstacle
//! (`field::smooth::smooth_minimum`), how far a point lies from the
//! nearest piece for the checks, or whether a segment enters one, is
//! answered for all members of a layer with one tree over the edges they
//! see: each pair of a point and an edge stands for the pieces of that edge
//! the point's member sees, by the rule or its exceptions. The pairs within
//! reach are those a tree over the member's own pieces would find,
//! measured the same way, so the answers are the same as a field of each
//! member's own pieces gives. Pairs beyond them change no answer
//! (`field::pairs::smooth_of_pairs`), so a search that lists more or fewer
//! of those, or a neighbour list, answers bit for bit alike. A distance
//! wanted however far is found
//! beyond that tree from fields that hold only what a member sees
//! (`Seen::distances`), so that many edges a member does not see, such as
//! its own net's, cost nothing.
//!
//! What the members and moving vias see of static copper is searched once
//! per asker and kept between evaluations (`neighbours::StaticList`), as
//! `neighbours::NeighbourList` keeps what the members see of each other.
//! A burst's checks keep the (edge, piece) pairs they test the same way
//! (`EdgeList`): searched with a skin to spare, the last two searches are
//! reused while nothing has moved past the skin, so that a line search's
//! trials and the probes near its start, which alternate, each find
//! theirs. A listed pair that no longer comes near tests clear, so the
//! answers are a search's bit for bit.

use std::collections::HashMap;
use std::ops::Range;

use rayon::prelude::*;

use crate::field::DEGENERATE_DISTANCE;
use crate::field::pairs::{
    SegmentTree, SmoothAnswer, nearest_of_pairs, pair_depths, pairs_inside, smooth_of_pairs,
};
use crate::field::smooth::{SMOOTH_REACH, smooth_reach};
use crate::geometry::{V2, offset};
use crate::neighbours::{NeighbourList, moved};
use crate::numeric::maximum;
use crate::parallel::{CHUNK, chunks};

/// The trees are searched a little beyond the limits, so that rounding in
/// a sum of them drops no pair that the exact distance keeps.
pub(crate) const ROUND_OFF: f64 = 1e-9;

/// A track a member shows the others.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    /// Its first vertex, numbered across what every member shows, one
    /// after another, then two for each via (`members::Members::shown_flat`).
    pub first: usize,
    pub vertices: usize,
    pub layer: String,
    /// Its net, numbered.
    pub net: usize,
    /// Its width and clearance, numbered as `Seen::table` takes them.
    pub kind: usize,
    /// The body whose rigid member shows it, None for a chain's or a
    /// section's.
    pub body: Option<usize>,
}

/// A member as it sees the others.
#[derive(Clone, Debug, PartialEq)]
pub struct Viewer {
    pub layer: String,
    pub net: usize,
    pub kind: usize,
    /// The nets besides its own whose tracks the rule by net does not show
    /// it: the other net of a chain's diff pair, a section's two, and the
    /// other net of a rigid member's pair, whose tracks it sees only
    /// through its exceptions, at the pair's gap. Its own tracks are of its
    /// net or of these.
    pub exempt: Vec<usize>,
    /// The body it is a rigid member of, whose tracks it does not see;
    /// None for a chain or a section.
    pub body: Option<usize>,
}

/// Edges, each inflated by its own amount.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pieces {
    /// Each piece's edge's first vertex, numbered as `Track::first`.
    pub vertex: Vec<usize>,
    pub inflation: Vec<f64>,
}

/// (point, piece) pairs, and the inflation each pair's member sees its
/// piece with.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pairs {
    pub point: Vec<usize>,
    pub piece: Vec<usize>,
    pub inflation: Vec<f64>,
}

impl Pairs {
    fn push(&mut self, point: usize, piece: usize, inflation: f64) {
        self.point.push(point);
        self.piece.push(piece);
        self.inflation.push(inflation);
    }

    pub fn len(&self) -> usize {
        self.point.len()
    }

    pub fn is_empty(&self) -> bool {
        self.point.is_empty()
    }

    /// `parts` one after another.
    fn joined(parts: Vec<Pairs>) -> Pairs {
        let total = parts.iter().map(Pairs::len).sum();
        let mut pairs = Pairs {
            point: Vec::with_capacity(total),
            piece: Vec::with_capacity(total),
            inflation: Vec::with_capacity(total),
        };
        for part in parts {
            pairs.point.extend(part.point);
            pairs.piece.extend(part.piece);
            pairs.inflation.extend(part.inflation);
        }
        pairs
    }
}

/// Whether each edge of a member stays out of the pieces it sees, and what
/// those that do not enter: per (edge, piece) pair, the edge, the first
/// vertex of the piece's edge, numbered as `Track::first`, so that a via's
/// is its first vertex in what the members show, the piece's obstacle, its
/// track or its via (`Seen::obstacle`), and how deep the edge is inside the
/// piece (`field::pairs::pair_depths`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgesClear {
    pub clear: Vec<bool>,
    pub edge: Vec<usize>,
    pub vertex: Vec<usize>,
    pub obstacle: Vec<usize>,
    pub depth: Vec<f64>,
}

/// The members on one layer, the edges they see and what decides which
/// pieces of them each sees.
#[derive(Clone, Debug)]
pub(crate) struct SeenLayer {
    pub(crate) members: Vec<usize>,
    /// Each edge some member sees, by its first vertex, ascending.
    pub(crate) edges: Vec<usize>,
    /// Each edge's piece covering all of it, by its index in `Seen`.
    whole: Vec<usize>,
    /// Each edge's track's net, kind and body, None for a via.
    net: Vec<Option<usize>>,
    kind: Vec<Option<usize>>,
    body: Vec<Option<usize>>,
    /// Per member, its net, its kind, the nets besides its own whose
    /// tracks it does not see, and its body.
    viewer_net: Vec<usize>,
    viewer_kind: Vec<usize>,
    exempt: Vec<Vec<usize>>,
    viewer_body: Vec<Option<usize>>,
    /// The members' exceptions, each at member * edges + the position of
    /// its edge, ascending, each one's piece by its index in `Seen` and its
    /// inflation.
    slot: Vec<usize>,
    piece: Vec<usize>,
    inflation: Vec<f64>,
}

/// What each member of a problem sees of the others at one set of shapes,
/// and one search per layer that answers every member on it.
#[derive(Clone, Debug)]
pub struct Seen {
    /// How far apart two kinds keep, None where the rule keeps them none,
    /// as two walls of holes on a layer that does not count holes
    /// (`members::Wall`).
    table: Vec<Vec<Option<f64>>>,
    /// Each member's largest inflation.
    within: Vec<f64>,
    pub(crate) layers: Vec<SeenLayer>,
    /// Each piece's edge's first vertex, numbered as `Track::first`.
    vertex: Vec<usize>,
    /// Each piece's obstacle for the smooth minimum: its track, or its via.
    obstacle: Vec<usize>,
}

/// The `queries` of `members` one after another, each one's member by its
/// place among them, and where each member's lie.
fn gathered(queries: &[&[V2]], members: &[usize]) -> (Vec<V2>, Vec<usize>, Vec<(usize, usize)>) {
    let mut points = Vec::new();
    let mut owner = Vec::new();
    let mut bounds = Vec::with_capacity(members.len());
    for (place, &i) in members.iter().enumerate() {
        let first = points.len();
        points.extend_from_slice(queries[i]);
        owner.extend(std::iter::repeat_n(place, queries[i].len()));
        bounds.push((first, points.len()));
    }
    (points, owner, bounds)
}

/// Each polyline's edges' starts and ends.
fn edge_ends<'a>(polylines: &[&'a [V2]]) -> (Vec<&'a [V2]>, Vec<&'a [V2]>) {
    let starts = polylines
        .iter()
        .map(|p| &p[..p.len().saturating_sub(1)])
        .collect();
    let ends = polylines
        .iter()
        .map(|p| p.get(1..).unwrap_or(&[]))
        .collect();
    (starts, ends)
}

/// The searches an `EdgeList` keeps.
const LISTS_KEPT: usize = 2;

/// The (edge, piece) pairs `Seen::segments_clear_listed` tests, kept
/// between its calls: searched at some shapes with `skin` to spare, they
/// hold every pair that may enter while no vertex has moved farther than
/// `skin` since, as a segment between two moved ends lies within the
/// farther move of where it was.
#[derive(Clone, Debug)]
pub struct EdgeList {
    skin: f64,
    found: Vec<EdgesFound>,
}

#[derive(Clone, Debug)]
struct EdgesFound {
    points: Vec<V2>,
    flat: Vec<V2>,
    tolerance: f64,
    pairs: Vec<Pairs>,
}

impl EdgeList {
    /// An empty list that searches with `skin` mm to spare.
    pub fn new(skin: f64) -> Self {
        Self {
            skin,
            found: Vec::with_capacity(LISTS_KEPT),
        }
    }
}

/// The largest of `values`, NaN if any is, as numpy's `max` takes it;
/// `empty` if there are none.
fn largest(values: impl IntoIterator<Item = f64>, empty: f64) -> f64 {
    let mut values = values.into_iter();
    values
        .next()
        .map_or(empty, |first| values.fold(first, maximum))
}

impl Seen {
    /// The members as `viewers` and their `exceptions`, in order, seeing
    /// the `tracks`, two tracks of kinds k and l of two nets kept
    /// table[k][l] apart, or not seen by the rule where that is None.
    pub fn new(
        tracks: &[Track],
        viewers: &[Viewer],
        table: Vec<Vec<Option<f64>>>,
        exceptions: &[Pieces],
    ) -> Self {
        let size = tracks
            .iter()
            .map(|t| t.first + t.vertices)
            .chain(
                exceptions
                    .iter()
                    .filter_map(|p| p.vertex.iter().max().map(|v| v + 2)),
            )
            .max()
            .unwrap_or(0);
        let mut net: Vec<Option<usize>> = vec![None; size];
        let mut kind: Vec<Option<usize>> = vec![None; size];
        let mut body: Vec<Option<usize>> = vec![None; size];
        // A vertex of no track is a via's first, an obstacle of its own.
        let mut obstacle: Vec<usize> = (0..size).map(|v| tracks.len() + v).collect();
        for (k, t) in tracks.iter().enumerate() {
            let edges = t.first..t.first + t.vertices.saturating_sub(1);
            net[edges.clone()].fill(Some(t.net));
            kind[edges.clone()].fill(Some(t.kind));
            body[edges].fill(t.body);
            obstacle[t.first..t.first + t.vertices].fill(k);
        }
        let mut within = vec![0.0; viewers.len()];
        let mut vertex: Vec<usize> = Vec::new();
        let mut layer_order: Vec<String> = Vec::new();
        let mut on: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, viewer) in viewers.iter().enumerate() {
            if !on.contains_key(viewer.layer.as_str()) {
                layer_order.push(viewer.layer.clone());
            }
            on.entry(viewer.layer.as_str()).or_default().push(i);
        }
        let mut layers = Vec::with_capacity(layer_order.len());
        let mut pieces = 0;
        for layer in &layer_order {
            let members = on[layer.as_str()].clone();
            let shown: Vec<&Track> = tracks.iter().filter(|t| &t.layer == layer).collect();
            let mut blocked: HashMap<usize, usize> = HashMap::new();
            for &i in &members {
                let v = &viewers[i];
                let mut nets = vec![v.net];
                for &n in &v.exempt {
                    if !nets.contains(&n) {
                        nets.push(n);
                    }
                }
                for n in nets {
                    *blocked.entry(n).or_default() += 1;
                }
            }
            let ex_vertex: Vec<usize> = members
                .iter()
                .flat_map(|&i| exceptions[i].vertex.iter().copied())
                .collect();
            let mut edges = ex_vertex.clone();
            for t in &shown {
                if blocked.get(&t.net).copied().unwrap_or(0) < members.len() {
                    edges.extend(t.first..t.first + t.vertices.saturating_sub(1));
                }
            }
            edges.sort_unstable();
            edges.dedup();
            let count = edges.len();
            let mut slots: Vec<(usize, usize, f64)> = Vec::with_capacity(ex_vertex.len());
            for (place, &i) in members.iter().enumerate() {
                for (&v, &inflation) in exceptions[i].vertex.iter().zip(&exceptions[i].inflation) {
                    let at = edges.partition_point(|&e| e < v);
                    let piece = pieces + count + slots.len();
                    slots.push((place * count + at, piece, inflation));
                }
            }
            slots.sort_by_key(|&(slot, _, _)| slot);
            vertex.extend_from_slice(&edges);
            vertex.extend_from_slice(&ex_vertex);
            let mut nets_of: Vec<(usize, Vec<usize>)> = Vec::new();
            for t in &shown {
                match nets_of.iter_mut().find(|(k, _)| *k == t.kind) {
                    Some((_, nets)) => {
                        if !nets.contains(&t.net) {
                            nets.push(t.net);
                        }
                    }
                    None => nets_of.push((t.kind, vec![t.net])),
                }
            }
            for &i in &members {
                let v = &viewers[i];
                let excluded = |n: usize| n == v.net || v.exempt.contains(&n);
                let mut widest = 0.0f64;
                for (k, nets) in &nets_of {
                    if nets.iter().any(|&n| !excluded(n))
                        && let Some(apart) = table[v.kind][*k]
                    {
                        widest = python_max(widest, apart);
                    }
                }
                let own = largest(exceptions[i].inflation.iter().copied(), 0.0);
                within[i] = python_max(widest, maximum(own, 0.0));
            }
            layers.push(SeenLayer {
                whole: (pieces..pieces + count).collect(),
                net: edges.iter().map(|&e| net[e]).collect(),
                kind: edges.iter().map(|&e| kind[e]).collect(),
                body: edges.iter().map(|&e| body[e]).collect(),
                viewer_net: members.iter().map(|&i| viewers[i].net).collect(),
                viewer_kind: members.iter().map(|&i| viewers[i].kind).collect(),
                exempt: members.iter().map(|&i| viewers[i].exempt.clone()).collect(),
                viewer_body: members.iter().map(|&i| viewers[i].body).collect(),
                slot: slots.iter().map(|s| s.0).collect(),
                piece: slots.iter().map(|s| s.1).collect(),
                inflation: slots.iter().map(|s| s.2).collect(),
                edges,
                members,
            });
            pieces += count + ex_vertex.len();
        }
        let obstacle = vertex.iter().map(|&v| obstacle[v]).collect();
        Seen {
            table,
            within,
            layers,
            vertex,
            obstacle,
        }
    }

    /// How many layers its members are on.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// How many members it was made for.
    pub fn member_count(&self) -> usize {
        self.within.len()
    }

    /// Each piece's edge's first vertex, numbered as `Track::first`.
    pub fn vertex(&self) -> &[usize] {
        &self.vertex
    }

    /// Each piece's obstacle for the smooth minimum: its track, or its via.
    pub fn obstacle(&self) -> &[usize] {
        &self.obstacle
    }

    /// Where piece `p` starts and the way to its end, with what the
    /// members show at `flat`.
    fn shape(&self, flat: &[V2], p: usize) -> (V2, V2) {
        let a = flat[self.vertex[p]];
        let b = a + (flat[self.vertex[p] + 1] - a);
        (a, b - a)
    }

    fn shapes(&self, flat: &[V2], pieces: &[usize]) -> (Vec<V2>, Vec<V2>) {
        pieces.iter().map(|&p| self.shape(flat, p)).unzip()
    }

    /// How far from a point of each member of `layer` the smooth search
    /// with `reach` looks at what the member sees, its largest inflation
    /// included: the same for the search and the neighbour list, so that
    /// both give the same answers.
    fn smooth_limit(&self, layer: &SeenLayer, reach: f64) -> Vec<f64> {
        layer
            .members
            .iter()
            .map(|&i| smooth_reach(reach) + self.within[i])
            .collect()
    }

    /// (point, piece) pairs of `layer`, among them every piece within
    /// `radius` of a point that the point's member, by its place on the
    /// layer in `owner`, sees, and each pair's inflation; by point.
    fn pairs(
        &self,
        layer: &SeenLayer,
        points: &[V2],
        owner: &[usize],
        flat: &[V2],
        radius: f64,
    ) -> Pairs {
        if layer.edges.is_empty() || points.is_empty() {
            return Pairs::default();
        }
        let tree = self.tree(layer, flat);
        let visit = |near: &mut Vec<(usize, f64)>, pairs: &mut Pairs, p: usize, edges: &[usize]| {
            near.clear();
            for &e in edges {
                self.expand(layer, owner[p], e, |piece, inflation| {
                    near.push((piece, inflation));
                });
            }
            for &(piece, inflation) in near.iter() {
                pairs.push(p, piece, inflation);
            }
        };
        let radius = vec![radius + ROUND_OFF; layer.members.len()];
        near_pairs(&tree, points, points, owner, &radius, visit)
    }

    /// The smooth distance at each of `points` of a layer, each of the
    /// member `owner` gives, over `pairs`, ordered as `smooth_of_pairs`
    /// takes them, each looked at within `limit` of its member; each
    /// answer's edge is its pair's index. Each point's answer depends on
    /// its pairs alone, so the points are measured in chunks of CHUNK.
    fn smooth_of_layer(
        &self,
        points: &[V2],
        owner: &[usize],
        pairs: &Pairs,
        limit: &[f64],
        flat: &[V2],
    ) -> SmoothAnswer {
        let chunks: Vec<(Range<usize>, Range<usize>, SmoothAnswer)> = chunks(points.len())
            .into_par_iter()
            .map(|r| {
                let low = pairs.point.partition_point(|&p| p < r.start);
                let high = pairs.point.partition_point(|&p| p < r.end);
                let point = &pairs.point[low..high];
                let pieces = &pairs.piece[low..high];
                let (starts, along) = self.shapes(flat, pieces);
                let per_pair: Vec<f64> = point.iter().map(|&p| limit[owner[p]]).collect();
                let obstacle: Vec<usize> = pieces.iter().map(|&p| self.obstacle[p]).collect();
                let local: Vec<usize> = point.iter().map(|&p| p - r.start).collect();
                let found = smooth_of_pairs(
                    &points[r.clone()],
                    &local,
                    &starts,
                    &along,
                    &pairs.inflation[low..high],
                    &per_pair,
                    &obstacle,
                );
                (r, low..high, found)
            })
            .collect();
        let mut found = SmoothAnswer::default();
        for (r, pairs, part) in chunks {
            found.distance.extend(part.distance);
            found.gradient.extend(part.gradient);
            found.point.extend(part.point.iter().map(|p| p + r.start));
            found.edge.extend(part.edge.iter().map(|e| e + pairs.start));
            found.share.extend(part.share);
            found.direction.extend(part.direction);
            found.vertex.extend(part.vertex);
        }
        found
    }

    /// A tree over the edges `layer`'s members see, at `flat`.
    fn tree(&self, layer: &SeenLayer, flat: &[V2]) -> SegmentTree {
        let starts: Vec<V2> = layer.edges.iter().map(|&v| flat[v]).collect();
        let ends: Vec<V2> = layer.edges.iter().map(|&v| flat[v + 1]).collect();
        SegmentTree::new(&starts, &ends)
    }

    /// Each piece of `layer`'s edge `e` that its member `member` sees, by
    /// the rule or its exceptions, with its inflation.
    fn expand(
        &self,
        layer: &SeenLayer,
        member: usize,
        e: usize,
        mut found: impl FnMut(usize, f64),
    ) {
        let own_body = layer.body[e].is_some() && layer.body[e] == layer.viewer_body[member];
        let ruled = match (layer.kind[e], layer.net[e]) {
            (Some(kind), Some(net))
                if net != layer.viewer_net[member]
                    && !layer.exempt[member].contains(&net)
                    && !own_body =>
            {
                self.table[layer.viewer_kind[member]][kind]
            }
            _ => None,
        };
        if let Some(inflation) = ruled {
            found(layer.whole[e], inflation);
            return;
        }
        let slot = member * layer.edges.len() + e;
        let low = layer.slot.partition_point(|&s| s < slot);
        let high = layer.slot.partition_point(|&s| s <= slot);
        for j in low..high {
            found(layer.piece[j], layer.inflation[j]);
        }
    }

    /// Per member, the smooth distance from each of its `queries` to the
    /// pieces it sees, each track and each via an obstacle, and what
    /// answers it, as a chain field of the member's own pieces with `reach`
    /// gives it at `flat`; each answer's point is by its place among the
    /// member's queries and its edge is the piece's index. With `listed`,
    /// each layer looks only at the pairs it lists; without, at the pairs
    /// that can answer here (`searched`). Either answers bit for bit as a
    /// search over every piece within reach: the terms of the others are
    /// exactly zero, and they join no two pieces that are listed
    /// (`field::pairs::smooth_of_pairs`). That holds because every piece of
    /// one obstacle is inflated alike here (one kind per track, each via a
    /// piece of its own).
    pub fn smooth_answers(
        &self,
        queries: &[&[V2]],
        flat: &[V2],
        reach: f64,
        mut listed: Option<&mut NeighbourList>,
    ) -> Vec<SmoothAnswer> {
        let mut answers: Vec<SmoothAnswer> = (0..self.within.len())
            .map(|_| SmoothAnswer::default())
            .collect();
        for (n, layer) in self.layers.iter().enumerate() {
            let (points, owner, bounds) = gathered(queries, &layer.members);
            let limit = self.smooth_limit(layer, reach);
            let searched;
            let pairs = match listed.as_deref_mut() {
                Some(list) => list.pairs(self, n, &points, &owner, flat),
                None => {
                    searched = self.searched(n, &points, &owner, flat, reach);
                    &searched
                }
            };
            let found = self.smooth_of_layer(&points, &owner, pairs, &limit, flat);
            for (&i, &(first, last)) in layer.members.iter().zip(&bounds) {
                let low = found.point.partition_point(|&p| p < first);
                let high = found.point.partition_point(|&p| p < last);
                answers[i] = SmoothAnswer {
                    distance: found.distance[first..last].to_vec(),
                    gradient: found.gradient[first..last].to_vec(),
                    point: found.point[low..high].iter().map(|p| p - first).collect(),
                    edge: found.edge[low..high]
                        .iter()
                        .map(|&e| pairs.piece[e])
                        .collect(),
                    share: found.share[low..high].to_vec(),
                    direction: found.direction[low..high].to_vec(),
                    vertex: found.vertex[low..high].to_vec(),
                };
            }
        }
        answers
    }

    /// Per member, the signed distance from each of its `queries` to the
    /// nearest piece it sees, as a chain field of the member's own pieces
    /// gives it, +inf where it sees none. `below` is the threshold the
    /// caller compares the distances against: below it they are exact,
    /// elsewhere at least `below`. `flat` is what the members show at the
    /// shapes this was built at, with the vias where the caller holds them.
    ///
    /// One search within the members' largest inflation plus `below`
    /// answers every point whose nearest piece lies within it.
    pub fn distances(&self, queries: &[&[V2]], flat: &[V2], below: f64) -> Vec<Vec<f64>> {
        let mut answers = vec![Vec::new(); self.within.len()];
        for layer in &self.layers {
            let (points, owner, bounds) = gathered(queries, &layer.members);
            let mut distance = vec![f64::INFINITY; points.len()];
            let widest = largest(layer.members.iter().map(|&i| self.within[i]), 0.0);
            let radius = widest + below;
            if !layer.edges.is_empty() && widest > 0.0 && radius >= 0.0 {
                let pairs = self.pairs(layer, &points, &owner, flat, radius);
                let (starts, along) = self.shapes(flat, &pairs.piece);
                distance = nearest_of_pairs(
                    &points,
                    &pairs.point,
                    &starts,
                    &along,
                    &pairs.inflation,
                    &vec![radius; pairs.len()],
                )
                .distance;
            }
            for (&i, &(first, last)) in layer.members.iter().zip(&bounds) {
                answers[i] = distance[first..last].to_vec();
            }
        }
        answers
    }

    /// Per member at `polylines`, whether each of its edges stays out of
    /// the pieces it sees at `flat`, as a chain field of the member's own
    /// pieces with `tolerance` gives it, and what each edge that does not
    /// enters. Each edge is tested against the pieces `edge_pairs` lists
    /// near it, within its own member's reach.
    pub fn segments_clear(
        &self,
        polylines: &[&[V2]],
        flat: &[V2],
        tolerance: f64,
    ) -> Vec<EdgesClear> {
        let pairs = self.all_edge_pairs(polylines, flat, tolerance, 0.0);
        self.segments_clear_of(polylines, flat, tolerance, &pairs)
    }

    /// `segments_clear`, its pairs taken from `list` while no vertex of
    /// `polylines` nor of `flat` has moved farther than the list's skin
    /// since it searched, else searched again into it here. A listed pair
    /// that no longer comes near is tested and found clear, so the answers
    /// are those of `segments_clear` bit for bit.
    pub fn segments_clear_listed(
        &self,
        list: &mut EdgeList,
        polylines: &[&[V2]],
        flat: &[V2],
        tolerance: f64,
    ) -> Vec<EdgesClear> {
        let points: Vec<V2> = polylines.iter().flat_map(|p| p.iter().copied()).collect();
        let finite = points
            .iter()
            .chain(flat)
            .all(|p| p.x.is_finite() && p.y.is_finite());
        if !finite {
            return self.segments_clear(polylines, flat, tolerance);
        }
        let near = |found: &EdgesFound| {
            found.tolerance == tolerance
                && found.points.len() == points.len()
                && found.flat.len() == flat.len()
                && moved(&points, &found.points) <= list.skin
                && moved(flat, &found.flat) <= list.skin
        };
        let at = match list.found.iter().position(near) {
            Some(at) => at,
            None => {
                if list.found.len() == LISTS_KEPT {
                    list.found.pop();
                }
                list.found.insert(
                    0,
                    EdgesFound {
                        pairs: self.all_edge_pairs(polylines, flat, tolerance, list.skin),
                        points,
                        flat: flat.to_vec(),
                        tolerance,
                    },
                );
                0
            }
        };
        // The last used first, so that the least recently used goes.
        list.found[..=at].rotate_right(1);
        let pairs = &list.found[0].pairs;
        self.segments_clear_of(polylines, flat, tolerance, pairs)
    }

    /// Each layer's `edge_pairs` at `polylines` and `flat`, searched with
    /// `spare` more on each side.
    fn all_edge_pairs(
        &self,
        polylines: &[&[V2]],
        flat: &[V2],
        tolerance: f64,
        spare: f64,
    ) -> Vec<Pairs> {
        let (starts_of, ends_of) = edge_ends(polylines);
        self.layers
            .iter()
            .map(|layer| {
                let (a, owner, _) = gathered(&starts_of, &layer.members);
                let (b, _, _) = gathered(&ends_of, &layer.members);
                self.edge_pairs(layer, &a, &b, &owner, flat, tolerance, spare)
            })
            .collect()
    }

    /// `segments_clear` over each layer's `pairs`, among them every pair
    /// that enters.
    fn segments_clear_of(
        &self,
        polylines: &[&[V2]],
        flat: &[V2],
        tolerance: f64,
        pairs: &[Pairs],
    ) -> Vec<EdgesClear> {
        let mut answers = vec![EdgesClear::default(); self.within.len()];
        let (starts_of, ends_of) = edge_ends(polylines);
        for (layer, pairs) in self.layers.iter().zip(pairs) {
            let (a, _, bounds) = gathered(&starts_of, &layer.members);
            let (b, _, _) = gathered(&ends_of, &layer.members);
            let mut crossing = vec![false; a.len()];
            let mut found = EdgesClear::default();
            if !pairs.is_empty() {
                let (starts, along) = self.shapes(flat, &pairs.piece);
                let segment_a: Vec<V2> = pairs.point.iter().map(|&s| a[s]).collect();
                let segment_ab: Vec<V2> = pairs.point.iter().map(|&s| b[s] - a[s]).collect();
                let inside = pairs_inside(
                    &segment_a,
                    &segment_ab,
                    &starts,
                    &along,
                    &pairs.inflation,
                    tolerance,
                );
                // The pairs come by segment, so those taken stay in order.
                let taken: Vec<usize> = (0..pairs.len()).filter(|&k| inside[k]).collect();
                let depth = pair_depths(
                    &taken.iter().map(|&k| segment_a[k]).collect::<Vec<_>>(),
                    &taken.iter().map(|&k| segment_ab[k]).collect::<Vec<_>>(),
                    &taken.iter().map(|&k| starts[k]).collect::<Vec<_>>(),
                    &taken.iter().map(|&k| along[k]).collect::<Vec<_>>(),
                    &taken
                        .iter()
                        .map(|&k| pairs.inflation[k])
                        .collect::<Vec<_>>(),
                );
                for &k in &taken {
                    let entered = pairs.piece[k];
                    found.edge.push(pairs.point[k]);
                    found.vertex.push(self.vertex[entered]);
                    found.obstacle.push(self.obstacle[entered]);
                    crossing[pairs.point[k]] = true;
                }
                found.depth = depth;
            }
            for (&i, &(first, last)) in layer.members.iter().zip(&bounds) {
                let low = found.edge.partition_point(|&s| s < first);
                let high = found.edge.partition_point(|&s| s < last);
                answers[i] = EdgesClear {
                    clear: crossing[first..last].iter().map(|c| !c).collect(),
                    edge: found.edge[low..high].iter().map(|s| s - first).collect(),
                    vertex: found.vertex[low..high].to_vec(),
                    obstacle: found.obstacle[low..high].to_vec(),
                    depth: found.depth[low..high].to_vec(),
                };
            }
        }
        answers
    }

    /// (edge, piece) pairs of `layer`, among them every pair whose edge,
    /// from a[k] to b[k], of the member `owner` gives by its place on the
    /// layer, may come within the piece's inflation less `tolerance` of a
    /// piece the member sees, and each pair's inflation; by edge, then by
    /// the piece's edge as the layer lists them. With `spare`, among them
    /// too every pair that may so come within it once the edge's ends and
    /// the piece's have each moved by up to `spare`.
    ///
    /// Each member's largest inflation bounds every inflation it sees a
    /// piece with, so its edges are searched whole, by the boxes around
    /// both their ends, within that less `tolerance`; a member that keeps
    /// no more than `tolerance` enters nothing and searches nowhere.
    #[allow(clippy::too_many_arguments)]
    fn edge_pairs(
        &self,
        layer: &SeenLayer,
        a: &[V2],
        b: &[V2],
        owner: &[usize],
        flat: &[V2],
        tolerance: f64,
        spare: f64,
    ) -> Pairs {
        let radius: Vec<f64> = layer
            .members
            .iter()
            .map(|&i| match self.within[i] - tolerance {
                reach if reach > 0.0 => reach + ROUND_OFF + 2.0 * spare,
                _ => f64::NEG_INFINITY,
            })
            .collect();
        if layer.edges.is_empty() || a.is_empty() || !radius.iter().any(|&r| r > 0.0) {
            return Pairs::default();
        }
        let tree = self.tree(layer, flat);
        near_pairs(&tree, a, b, owner, &radius, |(), pairs, k, edges| {
            for &e in edges {
                self.expand(layer, owner[k], e, |piece, inflation| {
                    pairs.push(k, piece, inflation);
                });
            }
        })
    }

    /// The (point, piece) pairs of layer n with which `smooth_answers`
    /// with `reach` and no list answers its members' quadrature points
    /// `points`, each of the member `owner` gives by its place on the
    /// layer, at `flat`: those that can answer here, with no skin.
    pub(crate) fn searched(
        &self,
        n: usize,
        points: &[V2],
        owner: &[usize],
        flat: &[V2],
        reach: f64,
    ) -> Pairs {
        self.candidates(n, points, owner, flat, reach, 0.0)
    }

    /// The (point, piece) pairs of layer n, with its members' quadrature
    /// points `points`, each of the member `owner` gives by its place on
    /// the layer, that `smooth_answers` with `reach` can answer a point
    /// with once the distance from each point to each piece has changed by
    /// at most `slack`, mm (`field::pairs::candidate_pairs`), and each
    /// pair's inflation, in the order `smooth_answers` takes them. Each
    /// member's points are searched within its own limit plus `slack`.
    pub(crate) fn candidates(
        &self,
        n: usize,
        points: &[V2],
        owner: &[usize],
        flat: &[V2],
        reach: f64,
        slack: f64,
    ) -> Pairs {
        let layer = &self.layers[n];
        let within = self.smooth_limit(layer, reach);
        if layer.edges.is_empty() || points.is_empty() {
            return Pairs::default();
        }
        // Each member's limit bounds every distance it keeps a pair at.
        let radius: Vec<f64> = within.iter().map(|&w| w + slack + ROUND_OFF).collect();
        let tree = self.tree(layer, flat);
        // Each point's pieces in reach: piece, inflation, distance.
        let visit =
            |near: &mut Vec<(usize, f64, f64)>, pairs: &mut Pairs, p: usize, edges: &[usize]| {
                near.clear();
                let q = points[p];
                let member = owner[p];
                for &e in edges {
                    self.expand(layer, member, e, |piece, inflation| {
                        let (start, along) = self.shape(flat, piece);
                        near.push((piece, inflation, offset(q, start, along).hypot()));
                    });
                }
                let limit = within[member];
                // Only obstacles within SMOOTH_REACH of the nearest answer a
                // point. A piece that stays within reach however its distance
                // changes bounds how far away the nearest is, and one that
                // cannot come within SMOOTH_REACH of the bound never answers
                // (`field::pairs::candidate_pairs`).
                let mut bound = f64::INFINITY;
                for &(_, inflation, raw) in near.iter() {
                    if raw + slack <= limit {
                        bound = bound.min(raw - inflation + slack);
                    }
                }
                near.retain(|&(_, inflation, raw)| {
                    raw <= limit + slack + 2.0 * DEGENERATE_DISTANCE
                        && raw - inflation - slack
                            <= bound + SMOOTH_REACH + 2.0 * DEGENERATE_DISTANCE
                });
                near.sort_unstable_by_key(|&(piece, _, _)| (self.obstacle[piece], piece));
                for &(piece, inflation, _) in near.iter() {
                    pairs.push(p, piece, inflation);
                }
            };
        near_pairs(&tree, points, points, owner, &radius, visit)
    }
}

/// How many consecutive points of a member one tree query answers.
const RUN: usize = 8;

/// For each query k in order, the segment from starts[k] to ends[k], a
/// point where the two are one, the edges of `tree`, ascending, among them
/// every one within its member's radius of it, and maybe others farther.
/// Each query's member is its place on the layer in `owner`, and its
/// radius `radius` at that place. One tree query answers a run of
/// consecutive queries of one member, with the edges whose boxes meet the
/// box around all of the run's ends grown by the member's radius; none
/// for a negative radius. Callers measure every edge they get, so the
/// farther ones change no answer; along a polyline the queries of a run
/// lie close together, and the tree queries are what a search costs most.
fn each_near(
    tree: &SegmentTree,
    starts: &[V2],
    ends: &[V2],
    owner: &[usize],
    radius: &[f64],
    mut visit: impl FnMut(usize, &[usize]),
) {
    let mut first = 0;
    while first < starts.len() {
        let last = run_end(owner, first);
        let (mut low, mut high) = (starts[first], starts[first]);
        for &p in starts[first..last].iter().chain(&ends[first..last]) {
            low = V2::new(low.x.min(p.x), low.y.min(p.y));
            high = V2::new(high.x.max(p.x), high.y.max(p.y));
        }
        let edges = tree.near_box(low, high, radius[owner[first]] + ROUND_OFF);
        for p in first..last {
            visit(p, &edges);
        }
        first = last;
    }
}

/// Where the run of `each_near` that starts at `first` ends.
fn run_end(owner: &[usize], first: usize) -> usize {
    let mut last = first + 1;
    while last < owner.len() && last - first < RUN && owner[last] == owner[first] {
        last += 1;
    }
    last
}

/// The pairs `visit` finds for each query, from starts[k] to ends[k], from
/// the edges `each_near` gives it within its member's `radius`, in the
/// order of the queries. The queries are searched in chunks of about
/// CHUNK, each ending where a run ends, so that each finds the runs a
/// search of all of them would; each chunk keeps its own scratch `S`.
fn near_pairs<S: Default>(
    tree: &SegmentTree,
    starts: &[V2],
    ends: &[V2],
    owner: &[usize],
    radius: &[f64],
    visit: impl Fn(&mut S, &mut Pairs, usize, &[usize]) + Sync,
) -> Pairs {
    let mut ranges = Vec::new();
    let mut first = 0;
    while first < starts.len() {
        let mut last = first;
        while last < starts.len() && last - first < CHUNK {
            last = run_end(owner, last);
        }
        ranges.push(first..last);
        first = last;
    }
    let parts = ranges
        .into_par_iter()
        .map(|r| {
            let mut scratch = S::default();
            let mut pairs = Pairs::default();
            each_near(
                tree,
                &starts[r.clone()],
                &ends[r.clone()],
                &owner[r.clone()],
                radius,
                |p, edges| visit(&mut scratch, &mut pairs, r.start + p, edges),
            );
            pairs
        })
        .collect();
    Pairs::joined(parts)
}

/// Python's `max(a, b)`: `b` only if it is greater.
fn python_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::segment_gap;
    use crate::testing::Random;

    /// Two straight tracks on one layer, of nets 0 and 1 and one kind, each
    /// a member seeing the other at `apart`.
    fn two_tracks(apart: f64) -> (Seen, Vec<V2>) {
        let tracks = [
            Track {
                first: 0,
                vertices: 3,
                layer: "F".into(),
                net: 0,
                kind: 0,
                body: None,
            },
            Track {
                first: 3,
                vertices: 3,
                layer: "F".into(),
                net: 1,
                kind: 0,
                body: None,
            },
        ];
        let viewers = [
            Viewer {
                layer: "F".into(),
                net: 0,
                kind: 0,
                exempt: vec![],
                body: None,
            },
            Viewer {
                layer: "F".into(),
                net: 1,
                kind: 0,
                exempt: vec![],
                body: None,
            },
        ];
        let seen = Seen::new(
            &tracks,
            &viewers,
            vec![vec![Some(0.3)]],
            &[Pieces::default(), Pieces::default()],
        );
        let flat = vec![
            V2::new(0.0, 0.0),
            V2::new(1.0, 0.0),
            V2::new(2.0, 0.0),
            V2::new(0.0, apart),
            V2::new(1.0, apart),
            V2::new(2.0, apart),
        ];
        (seen, flat)
    }

    #[test]
    fn a_member_sees_the_other_net_and_not_its_own() {
        let (seen, flat) = two_tracks(1.0);
        let queries: [&[V2]; 2] = [&[V2::new(1.0, 0.0)], &[V2::new(1.0, 1.0)]];
        let distances = seen.distances(&queries, &flat, 10.0);
        assert_eq!(distances, vec![vec![0.7], vec![0.7]]);
    }

    #[test]
    fn copper_of_one_net_does_not_interact() {
        let tracks = [
            Track {
                first: 0,
                vertices: 2,
                layer: "F".into(),
                net: 0,
                kind: 0,
                body: None,
            },
            Track {
                first: 2,
                vertices: 2,
                layer: "F".into(),
                net: 0,
                kind: 0,
                body: None,
            },
        ];
        let viewer = Viewer {
            layer: "F".into(),
            net: 0,
            kind: 0,
            exempt: vec![],
            body: None,
        };
        let seen = Seen::new(
            &tracks,
            &[viewer.clone(), viewer],
            vec![vec![Some(0.3)]],
            &[Pieces::default(), Pieces::default()],
        );
        let flat = [
            V2::new(0.0, 0.0),
            V2::new(1.0, 0.0),
            V2::new(0.0, 0.1),
            V2::new(1.0, 0.1),
        ];
        let queries: [&[V2]; 2] = [&flat[..2], &flat[2..]];
        assert_eq!(
            seen.distances(&queries, &flat, 10.0),
            vec![vec![f64::INFINITY; 2]; 2]
        );
        let clear = seen.segments_clear(&queries, &flat, 0.0);
        assert!(clear.iter().all(|c| c.clear.iter().all(|&c| c)));
    }

    #[test]
    fn an_exempt_net_is_not_seen() {
        let (_, flat) = two_tracks(1.0);
        let seen = Seen::new(
            &[
                Track {
                    first: 0,
                    vertices: 3,
                    layer: "F".into(),
                    net: 0,
                    kind: 0,
                    body: None,
                },
                Track {
                    first: 3,
                    vertices: 3,
                    layer: "F".into(),
                    net: 1,
                    kind: 0,
                    body: None,
                },
            ],
            &[
                Viewer {
                    layer: "F".into(),
                    net: 0,
                    kind: 0,
                    exempt: vec![1],
                    body: None,
                },
                Viewer {
                    layer: "F".into(),
                    net: 1,
                    kind: 0,
                    exempt: vec![],
                    body: None,
                },
            ],
            vec![vec![Some(0.3)]],
            &[Pieces::default(), Pieces::default()],
        );
        let queries: [&[V2]; 2] = [&[V2::new(1.0, 0.0)], &[V2::new(1.0, 1.0)]];
        assert_eq!(
            seen.distances(&queries, &flat, 10.0),
            vec![vec![f64::INFINITY], vec![0.7]]
        );
    }

    #[test]
    fn a_crossing_edge_is_inside_by_the_whole_inflation() {
        let (seen, mut flat) = two_tracks(1.0);
        // The second track dips across the first.
        flat[4] = V2::new(1.0, -1.0);
        let polylines: [&[V2]; 2] = [&flat[..3], &flat[3..]];
        let clear = seen.segments_clear(&polylines, &flat, 0.0);
        assert_eq!(clear[1].clear, vec![false, false]);
        // Each edge crosses the track's edge below it, and keeps clear of
        // the other.
        assert_eq!(clear[1].edge, vec![0, 1]);
        assert_eq!(clear[1].vertex, vec![0, 1]);
        assert_eq!(clear[1].obstacle, vec![0; 2]);
        assert!(clear[1].depth.iter().any(|&d| d == -0.3));
    }

    #[test]
    fn a_via_exception_is_seen_with_its_own_inflation() {
        let tracks = [Track {
            first: 0,
            vertices: 2,
            layer: "F".into(),
            net: 0,
            kind: 0,
            body: None,
        }];
        let viewers = [Viewer {
            layer: "F".into(),
            net: 0,
            kind: 0,
            exempt: vec![],
            body: None,
        }];
        let ring = Pieces {
            vertex: vec![2],
            inflation: vec![0.4],
        };
        let seen = Seen::new(&tracks, &viewers, vec![vec![Some(0.3)]], &[ring]);
        let flat = [
            V2::new(0.0, 0.0),
            V2::new(1.0, 0.0),
            V2::new(0.5, 1.0),
            V2::new(0.5, 1.0),
        ];
        let queries: [&[V2]; 1] = [&flat[..2]];
        let answers = seen.smooth_answers(&queries, &flat, 1.0, None);
        let expected = (0.5f64.powi(2) + 1.0).sqrt() - 0.4;
        assert_eq!(answers[0].distance, vec![expected, expected]);
        // The member's own net's track is no edge it sees; the via is an
        // obstacle numbered after the one track, by its vertex.
        assert_eq!(seen.obstacle(), &[3, 3]);
    }

    /// Members on one layer, each showing its segment of `shapes` as one
    /// track of its net and kind, and seeing the others by `table`; with
    /// what they show, member i's segment at 2i and 2i + 1.
    fn showing(
        table: Vec<Vec<Option<f64>>>,
        shapes: &[([V2; 2], usize, usize)],
    ) -> (Seen, Vec<V2>) {
        let mut tracks = Vec::new();
        let mut viewers = Vec::new();
        let mut flat = Vec::new();
        for &(segment, net, kind) in shapes {
            tracks.push(Track {
                first: flat.len(),
                vertices: 2,
                layer: "F".into(),
                net,
                kind,
                body: None,
            });
            viewers.push(Viewer {
                layer: "F".into(),
                net,
                kind,
                exempt: vec![],
                body: None,
            });
            flat.extend_from_slice(&segment);
        }
        let exceptions = vec![Pieces::default(); shapes.len()];
        (Seen::new(&tracks, &viewers, table, &exceptions), flat)
    }

    /// Each member's segment in what `showing` made.
    fn segments_of(flat: &[V2]) -> Vec<&[V2]> {
        flat.chunks(2).collect()
    }

    /// The (edge, piece) pairs `segments_clear` searches on the one layer
    /// of what `showing` made, each edge by its member.
    fn edge_pairs_of(seen: &Seen, flat: &[V2], tolerance: f64) -> Vec<(usize, usize)> {
        let layer = &seen.layers[0];
        let a: Vec<V2> = flat.iter().copied().step_by(2).collect();
        let b: Vec<V2> = flat.iter().copied().skip(1).step_by(2).collect();
        let owner: Vec<usize> = (0..a.len()).collect();
        let pairs = seen.edge_pairs(layer, &a, &b, &owner, flat, tolerance, 0.0);
        pairs.point.into_iter().zip(pairs.piece).collect()
    }

    fn line(a: (f64, f64), b: (f64, f64)) -> [V2; 2] {
        [V2::new(a.0, a.1), V2::new(b.0, b.1)]
    }

    /// What `segments_clear` gives one edge that enters one piece.
    fn entering(vertex: usize, obstacle: usize, depth: f64) -> EdgesClear {
        EdgesClear {
            clear: vec![false],
            edge: vec![0],
            vertex: vec![vertex],
            obstacle: vec![obstacle],
            depth: vec![depth],
        }
    }

    #[test]
    fn a_short_edge_far_from_a_long_one_lists_only_what_is_near_it() {
        let (seen, flat) = showing(
            vec![vec![Some(0.3)]],
            &[
                (line((0.0, 0.0), (30.0, 0.0)), 0, 0),
                (line((15.0, 10.0), (15.0, 9.0)), 1, 0),
                (line((14.0, 9.5), (16.0, 9.5)), 2, 0),
            ],
        );
        // The short edge and the piece list each other, and nothing within
        // the long edge's half length of them.
        assert_eq!(edge_pairs_of(&seen, &flat, 0.0), vec![(1, 2), (2, 1)]);
        let clear = seen.segments_clear(&segments_of(&flat), &flat, 0.0);
        assert_eq!(clear[0].clear, vec![true]);
        assert!(clear[0].edge.is_empty());
        assert_eq!(clear[1], entering(4, 2, -0.3));
        assert_eq!(clear[2], entering(2, 1, -0.3));
    }

    #[test]
    fn a_listed_check_answers_as_a_search_within_its_skin_and_past_it() {
        const TRACKS: usize = 30;
        const VERTICES: usize = 5;
        const SKIN: f64 = 0.05;
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        let tracks: Vec<Track> = (0..TRACKS)
            .map(|k| Track {
                first: k * VERTICES,
                vertices: VERTICES,
                layer: "F".into(),
                net: k,
                kind: k % 2,
                body: None,
            })
            .collect();
        let viewers: Vec<Viewer> = tracks
            .iter()
            .map(|t| Viewer {
                layer: "F".into(),
                net: t.net,
                kind: t.kind,
                exempt: vec![],
                body: None,
            })
            .collect();
        let seen = Seen::new(
            &tracks,
            &viewers,
            vec![vec![Some(0.2), Some(0.3)], vec![Some(0.3), Some(0.45)]],
            &vec![Pieces::default(); TRACKS],
        );
        let mut flat = Vec::new();
        for _ in 0..TRACKS {
            let mut at = random.point(4.0);
            for _ in 0..VERTICES {
                flat.push(at);
                at = at + V2::new(random.uniform(-0.6, 0.6), random.uniform(-0.6, 0.6));
            }
        }
        let mut list = EdgeList::new(SKIN);
        let (mut crossing, mut reused) = (0, 0);
        // Steps within the skin of where the list searched, and some past
        // it, away from the last search and back to an earlier one.
        for step in 0..40 {
            let size = if step % 5 == 4 {
                4.0 * SKIN
            } else {
                SKIN / 3.0
            };
            let moved: Vec<V2> = flat
                .iter()
                .map(|&p| p + V2::new(random.uniform(-size, size), random.uniform(-size, size)))
                .collect();
            let queries: Vec<&[V2]> = moved.chunks(VERTICES).collect();
            let answers = seen.segments_clear_listed(&mut list, &queries, &moved, 0.0);
            assert_eq!(answers, seen.segments_clear(&queries, &moved, 0.0));
            crossing += answers.iter().filter(|a| !a.edge.is_empty()).count();
            reused += usize::from(list.found[0].flat != moved);
            if step % 10 != 9 {
                flat = moved;
            }
        }
        assert!(crossing > 0);
        assert!(reused > 20);
    }

    /// Four members on one layer: two of kind 1, which keep 2 mm from each
    /// other, one far off and one 1 mm from an edge of kind 0 that another
    /// of kind 0 crosses; kind 0 keeps 0.2 mm from either kind.
    fn wide_and_narrow() -> (Seen, Vec<V2>) {
        showing(
            vec![vec![Some(0.2), Some(0.2)], vec![Some(0.2), Some(2.0)]],
            &[
                (line((0.0, 10.0), (1.0, 10.0)), 0, 1),
                (line((0.0, 1.0), (1.0, 1.0)), 1, 1),
                (line((0.0, 0.0), (1.0, 0.0)), 2, 0),
                (line((0.5, -0.5), (0.5, 0.5)), 3, 0),
            ],
        )
    }

    #[test]
    fn a_narrow_member_lists_only_what_is_within_its_own_reach() {
        let (seen, flat) = wide_and_narrow();
        // The wide member near the narrow ones lists both; the narrow ones
        // list each other, not the wide one 1 mm away.
        assert_eq!(
            edge_pairs_of(&seen, &flat, 0.0),
            vec![(1, 2), (1, 3), (2, 3), (3, 2)]
        );
        let clear = seen.segments_clear(&segments_of(&flat), &flat, 0.0);
        assert_eq!(clear[0].clear, vec![true]);
        assert_eq!(clear[1].clear, vec![true]);
        assert_eq!(clear[2], entering(6, 3, -0.2));
        assert_eq!(clear[3], entering(4, 2, -0.2));
    }

    #[test]
    fn a_narrow_member_gets_the_candidates_of_its_own_limit() {
        let (seen, flat) = wide_and_narrow();
        // Within its limit, 0.35 mm, the narrow member's point sees only the
        // edge crossing its own; the wide one 1 mm away is no candidate.
        let pairs = seen.candidates(0, &[V2::new(0.2, 0.0)], &[2], &flat, 0.1, 0.0);
        assert_eq!(
            pairs,
            Pairs {
                point: vec![0],
                piece: vec![3],
                inflation: vec![0.2],
            }
        );
    }

    #[test]
    fn a_member_that_keeps_no_more_than_the_tolerance_searches_nothing() {
        let (seen, flat) = wide_and_narrow();
        // The narrow members keep 0.2 mm and the tolerance is 0.25 mm: they
        // cross each other, yet neither lists anything, and all are clear.
        assert_eq!(edge_pairs_of(&seen, &flat, 0.25), vec![(1, 2), (1, 3)]);
        let clear = seen.segments_clear(&segments_of(&flat), &flat, 0.25);
        assert!(clear.iter().all(|c| c.clear == [true] && c.edge.is_empty()));
    }

    #[test]
    fn a_long_edge_reports_what_it_crosses_near_its_middle_and_its_end() {
        let (seen, flat) = showing(
            vec![vec![Some(0.3)]],
            &[
                (line((0.0, 0.0), (30.0, 0.0)), 0, 0),
                (line((15.0, -0.5), (15.0, 0.5)), 1, 0),
                (line((29.5, -0.5), (29.5, 0.5)), 2, 0),
            ],
        );
        assert_eq!(
            edge_pairs_of(&seen, &flat, 0.0),
            vec![(0, 1), (0, 2), (1, 0), (2, 0)]
        );
        let clear = seen.segments_clear(&segments_of(&flat), &flat, 0.0);
        assert_eq!(
            clear[0],
            EdgesClear {
                clear: vec![false],
                edge: vec![0, 0],
                vertex: vec![2, 4],
                obstacle: vec![1, 2],
                depth: vec![-0.3, -0.3],
            }
        );
        assert_eq!(clear[1], entering(0, 0, -0.3));
        assert_eq!(clear[2], entering(0, 0, -0.3));
    }

    /// What `each_near` gives each of `points`, all of one member.
    fn near_each(tree: &SegmentTree, points: &[V2], radius: f64) -> Vec<Vec<usize>> {
        let owner = vec![0; points.len()];
        let mut found = vec![Vec::new(); points.len()];
        each_near(tree, points, points, &owner, &[radius], |p, edges| {
            found[p] = edges.to_vec();
        });
        found
    }

    #[test]
    fn each_member_is_searched_within_its_own_radius() {
        let at = V2::new(0.5, 0.0);
        let tree = SegmentTree::new(&[V2::new(0.0, 1.0)], &[V2::new(1.0, 1.0)]);
        let mut found = Vec::new();
        each_near(
            &tree,
            &[at, at],
            &[at, at],
            &[0, 1],
            &[0.2, 2.0],
            |p, edges| {
                found.push((p, edges.to_vec()));
            },
        );
        assert_eq!(found, vec![(0, vec![]), (1, vec![0])]);
    }

    #[test]
    fn each_member_is_searched_within_its_own_radius_over_many_chunks() {
        // Member 0's queries fill three chunks of runs; member 1's one query
        // comes after them. The edge lies 1 mm from every query.
        let many = 2 * CHUNK + RUN;
        let at = V2::new(0.5, 0.0);
        let points = vec![at; many + 1];
        let mut owner = vec![0; many];
        owner.push(1);
        let tree = SegmentTree::new(&[V2::new(0.0, 1.0)], &[V2::new(1.0, 1.0)]);
        let found = near_pairs(
            &tree,
            &points,
            &points,
            &owner,
            &[2.0, 0.2],
            |_: &mut (), pairs, p, edges| {
                for &edge in edges {
                    pairs.push(p, edge, 0.0);
                }
            },
        );
        assert_eq!(found.point, (0..many).collect::<Vec<_>>());
        assert_eq!(found.piece, vec![0; many]);
    }

    /// Checks that the search without a list answers the points of the
    /// members of `seen`'s only layer at `queries` bit for bit as pairs
    /// with every piece within reach do; how many pairs it spares.
    fn spared_by_search(seen: &Seen, queries: &[&[V2]], flat: &[V2], reach: f64) -> usize {
        let layer = &seen.layers[0];
        let (points, owner, _) = gathered(queries, &layer.members);
        let limit = seen.smooth_limit(layer, reach);
        let everything = {
            let radius = largest(limit.iter().copied(), f64::NEG_INFINITY);
            let unordered = seen.pairs(layer, &points, &owner, flat, radius);
            let mut order: Vec<usize> = (0..unordered.len()).collect();
            order.sort_by_key(|&k| {
                let piece = unordered.piece[k];
                (unordered.point[k], seen.obstacle[piece], piece)
            });
            let mut pairs = Pairs::default();
            for k in order {
                pairs.push(
                    unordered.point[k],
                    unordered.piece[k],
                    unordered.inflation[k],
                );
            }
            pairs
        };
        let searched = seen.searched(0, &points, &owner, flat, reach);
        let answer = |pairs: &Pairs| {
            let mut found = seen.smooth_of_layer(&points, &owner, pairs, &limit, flat);
            found.edge = found.edge.iter().map(|&e| pairs.piece[e]).collect();
            found
        };
        assert_eq!(answer(&searched), answer(&everything));
        everything.len() - searched.len()
    }

    /// Tracks of nets 0, 1, ... and kind 0 on one layer, of `vertices`
    /// each, every one a member, two of them kept `apart`.
    fn tracks_of(vertices: &[usize], apart: f64) -> Seen {
        let mut first = 0;
        let tracks: Vec<Track> = vertices
            .iter()
            .enumerate()
            .map(|(net, &n)| {
                first += n;
                Track {
                    first: first - n,
                    vertices: n,
                    layer: "F".into(),
                    net,
                    kind: 0,
                    body: None,
                }
            })
            .collect();
        let viewers: Vec<Viewer> = tracks
            .iter()
            .map(|t| Viewer {
                layer: "F".into(),
                net: t.net,
                kind: t.kind,
                exempt: vec![],
                body: None,
            })
            .collect();
        Seen::new(
            &tracks,
            &viewers,
            vec![vec![Some(apart)]],
            &vec![Pieces::default(); tracks.len()],
        )
    }

    #[test]
    fn a_search_answers_as_one_over_every_piece_within_reach() {
        const TRACKS: usize = 40;
        const VERTICES: usize = 6;
        const REACH: f64 = 1.0;
        // One track in REPEATING repeats one of its vertices, a zero-length
        // piece.
        const REPEATING: usize = 2;
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        // Tracks of two kinds crowded into a small box, so that most points
        // have pieces within reach far behind their nearest.
        let tracks: Vec<Track> = (0..TRACKS)
            .map(|k| Track {
                first: k * VERTICES,
                vertices: VERTICES,
                layer: "F".into(),
                net: k,
                kind: k % 2,
                body: None,
            })
            .collect();
        let viewers: Vec<Viewer> = tracks
            .iter()
            .map(|t| Viewer {
                layer: "F".into(),
                net: t.net,
                kind: t.kind,
                exempt: vec![],
                body: None,
            })
            .collect();
        let seen = Seen::new(
            &tracks,
            &viewers,
            vec![vec![Some(0.2), Some(0.3)], vec![Some(0.3), Some(0.45)]],
            &vec![Pieces::default(); TRACKS],
        );
        let mut flat = Vec::new();
        for _ in 0..TRACKS {
            let mut at = random.point(4.0);
            let repeats = random.below(REPEATING) == 0;
            let repeated = 1 + random.below(VERTICES - 2);
            for v in 0..VERTICES {
                flat.push(at);
                if !(repeats && v + 1 == repeated) {
                    at = at + V2::new(random.uniform(-0.6, 0.6), random.uniform(-0.6, 0.6));
                }
            }
        }
        assert!(flat.windows(2).any(|w| w[0] == w[1]));
        let queries: Vec<&[V2]> = flat.chunks(VERTICES).collect();
        assert!(spared_by_search(&seen, &queries, &flat, REACH) > 0);
    }

    #[test]
    fn a_far_zero_length_piece_between_two_in_reach_does_not_part_them() {
        const REACH: f64 = 1.0;
        const APART: f64 = 0.2;
        let seen = tracks_of(&[2, 6], APART);
        // The repeated vertex lies just past the limit from the first
        // track's point at the origin, the pieces either side of it within.
        let repeated = V2::new(1.2501, 0.0);
        let flat = vec![
            V2::new(0.0, 0.0),
            V2::new(0.02, 0.0),
            V2::new(1.201, -0.5),
            V2::new(1.201, -0.05),
            repeated,
            repeated,
            V2::new(1.201, 0.05),
            V2::new(1.201, 0.5),
        ];
        let queries: Vec<&[V2]> = vec![&flat[..2], &flat[2..]];
        assert!(spared_by_search(&seen, &queries, &flat, REACH) > 0);
        let answers = seen.smooth_answers(&queries, &flat, REACH, None);
        assert!(answers[0].distance[0] < REACH);
    }

    #[test]
    fn a_search_lists_the_pieces_within_the_energys_reach_and_no_farther() {
        const REACH: f64 = 1.0;
        const APART: f64 = 0.2;
        let seen = tracks_of(&[2, 2, 2], APART);
        let layer = &seen.layers[0];
        let edge = seen.smooth_limit(layer, REACH)[0] + 2.0 * DEGENERATE_DISTANCE;
        let (inside, past) = (edge - ROUND_OFF, edge + ROUND_OFF);
        // The first track is a point at the origin; the others cross its
        // line, one just within the limit, one just past it.
        let flat = vec![
            V2::new(0.0, 0.0),
            V2::new(0.0, 0.0),
            V2::new(inside, -1.0),
            V2::new(inside, 1.0),
            V2::new(-past, -1.0),
            V2::new(-past, 1.0),
        ];
        let queries: Vec<&[V2]> = vec![&flat[..1], &[], &[]];
        let (points, owner, _) = gathered(&queries, &layer.members);
        let listed = seen.searched(0, &points, &owner, &flat, REACH);
        assert_eq!(listed.point, vec![0]);
        assert_eq!(seen.obstacle[listed.piece[0]], 1);
    }

    #[test]
    fn each_near_lists_every_edge_within_the_radius_ascending_on_random_runs() {
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        let tree_starts: Vec<V2> = (0..300).map(|_| random.point(20.0)).collect();
        let tree_ends: Vec<V2> = tree_starts
            .iter()
            .map(|&a| {
                let length = random.uniform(0.0, 1.0);
                a + length * length * length * V2::new(random.uniform(-15.0, 15.0), 0.0)
                    + V2::new(random.uniform(-1.0, 1.0), random.uniform(-3.0, 3.0))
            })
            .collect();
        let tree = SegmentTree::new(&tree_starts, &tree_ends);
        // Each member is a random walk of slanted segments, one after another.
        let members = 30;
        let radius: Vec<f64> = (0..members).map(|_| random.uniform(0.0, 2.0)).collect();
        let (mut starts, mut ends, mut owner) = (Vec::new(), Vec::new(), Vec::new());
        for member in 0..members {
            let mut at = random.point(20.0);
            for _ in 0..random.uniform(1.0, 20.0) as usize {
                let next = at + V2::new(random.uniform(-2.0, 2.0), random.uniform(-2.0, 2.0));
                starts.push(at);
                ends.push(next);
                owner.push(member);
                at = next;
            }
        }
        let mut found = vec![Vec::new(); starts.len()];
        each_near(&tree, &starts, &ends, &owner, &radius, |p, edges| {
            found[p] = edges.to_vec();
        });
        for (p, edges) in found.iter().enumerate() {
            assert!(edges.windows(2).all(|w| w[0] < w[1]));
            for k in 0..tree_starts.len() {
                let gap = segment_gap(
                    starts[p],
                    ends[p] - starts[p],
                    tree_starts[k],
                    tree_ends[k] - tree_starts[k],
                );
                if gap <= radius[owner[p]] {
                    assert!(edges.contains(&k), "edge {k} missing at query {p}");
                }
            }
        }
    }

    #[test]
    fn a_run_of_segments_gets_every_edge_near_either_end() {
        // The run's queries end 10 mm from where they start, by an edge.
        let starts = [V2::new(0.0, 0.0), V2::new(0.0, 1.0)];
        let ends = [V2::new(10.0, 0.0), V2::new(10.0, 1.0)];
        let tree = SegmentTree::new(&[V2::new(10.5, 0.5)], &[V2::new(11.0, 0.5)]);
        let mut found = Vec::new();
        each_near(&tree, &starts, &ends, &[0, 0], &[0.6], |p, edges| {
            found.push((p, edges.to_vec()));
        });
        assert_eq!(found, vec![(0, vec![0]), (1, vec![0])]);
    }

    #[test]
    fn a_run_spread_along_a_line_gets_every_edge_near_any_of_its_points() {
        let points: Vec<V2> = (0..8).map(|k| V2::new(f64::from(k), 0.0)).collect();
        let tree = SegmentTree::new(
            &[V2::new(-0.5, -0.5), V2::new(7.0, 0.5), V2::new(3.0, 5.0)],
            &[V2::new(-0.5, 0.5), V2::new(7.5, 0.5), V2::new(4.0, 5.0)],
        );
        for edges in near_each(&tree, &points, 0.6) {
            assert_eq!(edges, vec![0, 1]);
        }
    }

    #[test]
    fn a_long_edge_far_from_a_run_is_not_near_it() {
        let points: Vec<V2> = (0..4).map(|k| V2::new(14.0 + f64::from(k), 10.0)).collect();
        let tree = SegmentTree::new(
            &[V2::new(0.0, 0.0), V2::new(14.0, 9.0)],
            &[V2::new(30.0, 0.0), V2::new(16.0, 9.0)],
        );
        for edges in near_each(&tree, &points, 1.5) {
            assert_eq!(edges, vec![1]);
        }
    }
}
