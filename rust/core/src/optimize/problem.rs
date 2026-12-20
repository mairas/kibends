//! The energy of one optimization problem: every member's terms, what the
//! members see of each other, the moving vias' own terms and the pairwise
//! via term, as one function of the problem's variables with its gradient.
//! A rigid member, a ring of a moving footprint's copper, has the terms
//! `members` gives it: its obstacle term and its stops' hinge, no length.
//!
//! A moving via's own obstacle terms are its ring's, standing for a track
//! as long as it is wide, and there are two of them, each taking the
//! smooth minimum over what it covers. The first, the full integrand,
//! covers the via's static field over every layer it spans, the members of
//! other nets near it on those layers and the vias of other nets it does
//! not pair with (`repel`). The second, the clearance hinge alone, which
//! limits without repelling, covers what only stops the via: the outside
//! of its zones' regions and the fabrication rules that hold within its
//! net, and the moving vias of its net, held hole to hole (`stop`). Unless
//! Allow via in pad, the pads of its net that move hold it by the pads'
//! stop terms (`own_pads`), below. Each term's gradient
//! also reaches every edge or via that answers it, by its share
//! (`members::pull_answers`). The pairs of ground vias are the pairwise
//! term's (`vias::pairs::ViaPairs`), whose push on a pad its footprint
//! carries reaches the points of the pad's hole's wall.
//!
//! Every member's terms and every moving via's are multiplied by its
//! weight, 1 unless the problem is weighed by width (`Problem::
//! weigh_by_width`): a member's by its weight width over the problem's
//! narrowest, its track width or, for a stub to a via's centre or a pad's
//! anchor, the width of the track it hangs off
//! (`members::Member::weight_width`), and a via's own terms and their pull
//! on what answers them by the largest weight of the members whose ends it
//! carries. A rigid member, of no width, is left out of the narrowest, and
//! weighs as the heaviest member whose ends its body carries, 1 if it
//! carries none. The pairwise term takes, for two moving vias,
//! the mean of their weights, and for a moving via and a via or pad
//! standing still, the moving via's.
//!
//! A burst's objective (`Objective`) takes the problem's variables, lays
//! them out into the members' polylines and the vias' centres (`Layout`),
//! a rigid body's points by its pose (`Body`), and keeps what it searched
//! between evaluations (`Lookups`); a body's gradient is the force on its
//! points and their torque about its pivot (`Layout::gradient`). Each
//! evaluation counts in `stats`. It adds to the problem's energy the stop
//! terms between the pads of moving bodies and the vias of their nets, the
//! clearance hinge alone, its wall at touching (`outlines::PadStops`); a
//! problem without bodies has none, and its energy is the problem's to the
//! bit.

use std::sync::Arc;

use crate::energy::EnergyParams;
use crate::energy::integrands::{Curvature, Integrand};
use crate::energy::quadrature::point_stiffness;
use crate::field::Field;
use crate::field::smooth::combine_fields;
use crate::geometry::V2;
use crate::members::{Energy, Members, pull_answers};
use crate::neighbours::{NeighbourList, StaticList};
use crate::numeric::{exact_sum, maximum, minimum};
use crate::seen::Seen;
use crate::stats;
use crate::vias::pairs::ViaPairs;
use crate::vias::sight::{ViaSight, ViaSmooth};

use super::outlines::PadStops;

/// A moving via of a problem: its diameter, which weighs its terms, its
/// static field and what only stops it.
#[derive(Clone)]
pub struct ProblemVia {
    pub diameter: f64,
    pub field: Arc<dyn Field>,
    pub stops: Option<Arc<dyn Field>>,
    /// What its own terms are multiplied by on top of its diameter: 1, or
    /// weighed by width the largest weight of the members whose ends it
    /// carries (`Problem::weigh_by_width`).
    pub weight: f64,
}

/// What one objective's evaluations search through: the members' pairs
/// with each other, and the static fields of the members and of the
/// moving vias, those of each via term one after another.
#[derive(Clone)]
pub struct Lookups {
    pub neighbours: NeighbourList,
    pub members: StaticList,
    pub vias: StaticList,
}

/// What one via term sees of each moving via.
struct ViaField {
    /// What its sight finds.
    near: ViaSmooth,
    /// The smooth distance over that and the term's static field, and its
    /// gradient.
    distance: Vec<f64>,
    direction: Vec<V2>,
    /// The sight's share of it.
    seen_share: Vec<f64>,
}

/// The members, moving vias and terms of one problem.
pub struct Problem {
    pub members: Members,
    /// Per via, the members it sees and that see it, and how far their
    /// centrelines keep from its centre.
    pub rings: Vec<Vec<(usize, f64)>>,
    pub vias: Vec<ProblemVia>,
    /// What the vias' full terms see of the members and of each other.
    pub repel: ViaSight,
    /// What the vias' stops see of each other.
    pub stop: ViaSight,
    /// Per via, the rigid members of its net's pads on a layer it reaches,
    /// and its radius: its ring may not newly overlap any of those pads,
    /// each judged apart with its rings (`members::Rigid::pad`), nor
    /// overlap one deeper; none with Allow via in pad. The pads' stop
    /// terms hold them (`outlines::PadStops`), and the checks judge them by
    /// area (`outlines`).
    pub own_pads: Vec<Vec<(usize, f64)>>,
    /// The pairwise term, None without a pair, so that the energy is the
    /// one without ground vias term for term.
    pub pairs: Option<Arc<ViaPairs>>,
    pub params: EnergyParams,
}

fn refs(polylines: &[Vec<V2>]) -> Vec<&[V2]> {
    polylines.iter().map(Vec::as_slice).collect()
}

impl Problem {
    /// Weigh each member but a rigid one by its weight width (`members::
    /// Member::weight_width`) over the narrowest such member's; each moving
    /// via by the largest weight of the members whose ends `carried` lists
    /// for it, and each rigid member by the largest weight of the members
    /// whose ends its body carries, listed by body in `bodies`, 1 for one
    /// that carries none. A rigid member has no width, and is left out of
    /// the narrowest. A problem of one width keeps every weight 1, and so
    /// its energy to the bit; so does one whose narrowest width is not
    /// positive, which has no ratio to take.
    pub fn weigh_by_width(&mut self, carried: &[Vec<usize>], bodies: &[Vec<usize>]) {
        let members = &mut self.members.members;
        let narrowest = members
            .iter()
            .filter(|m| m.rigid.is_none())
            .map(|m| m.weight_width())
            .fold(f64::INFINITY, minimum);
        if narrowest.is_nan() || narrowest <= 0.0 {
            return;
        }
        for member in members.iter_mut().filter(|m| m.rigid.is_none()) {
            member.weight = member.weight_width() / narrowest;
        }
        let heaviest = |members: &[crate::members::Member], ends: &[usize]| {
            ends.iter().map(|&i| members[i].weight).fold(1.0, maximum)
        };
        for i in 0..members.len() {
            if let Some(body) = members[i].rigid.as_ref().map(|r| r.body) {
                members[i].weight = heaviest(members, &bodies[body]);
            }
        }
        for (via, ends) in self.vias.iter_mut().zip(carried) {
            via.weight = heaviest(members, ends);
        }
    }

    /// The summed weights of the members `free` and of every moving via,
    /// which the stall rule's energy side allows a tolerance for each unit
    /// of (`optimize::stalled`).
    pub fn stall_weight(&self, free: &[usize]) -> f64 {
        let members: f64 = free.iter().map(|&i| self.members.members[i].weight).sum();
        let vias: f64 = self.vias.iter().map(|v| v.weight).sum();
        members + vias
    }

    /// What each member sees of the others and of the vias with the members
    /// at `polylines`.
    pub fn seen(&self, polylines: &[&[V2]]) -> Seen {
        self.members.seen(polylines, &self.rings)
    }

    /// The lists for the evaluations of one objective, made for `seen`.
    pub fn lookups(&self, seen: &Seen) -> Lookups {
        let reach = self.members.reach(&self.params);
        Lookups {
            neighbours: NeighbourList::new(seen, reach),
            members: self.members.static_list(reach, true),
            vias: self.via_static_list(true),
        }
    }

    /// The moving vias' static fields, those of each via term one after
    /// another.
    fn via_static_list(&self, listed: bool) -> StaticList {
        let fields = self
            .vias
            .iter()
            .map(|v| Some(v.field.clone()))
            .chain(self.vias.iter().map(|v| v.stops.clone()))
            .collect();
        StaticList::new(fields, self.params.obstacle_reach(), listed)
    }

    /// The two via terms: what each sees and its integrand.
    fn via_parts(&self) -> [(&ViaSight, Integrand); 2] {
        [
            (&self.repel, Integrand::obstacle(&self.params)),
            (&self.stop, Integrand::hinge(&self.params)),
        ]
    }

    /// The problem's energy with the members at `polylines` and the vias at
    /// `positions`, what each member sees of the others as `seen` gives it,
    /// and its gradient at every vertex and every via's centre: the members'
    /// terms with the vertices of `masks` zeroed, then the vias' own terms
    /// and the pairwise term.
    /// With `lookups`, made for `seen`, the searches come from them, by
    /// default each its own. Err with the members' value if it is not
    /// finite.
    #[allow(clippy::too_many_arguments)]
    pub fn total(
        &self,
        polylines: &[&[V2]],
        positions: &[V2],
        masks: &[&[bool]],
        seen: &Seen,
        lookups: Option<&mut Lookups>,
    ) -> Result<Energy, f64> {
        let (neighbours, members, vias) = match lookups {
            Some(l) => (
                Some(&mut l.neighbours),
                Some(&mut l.members),
                Some(&mut l.vias),
            ),
            None => (None, None, None),
        };
        let Energy {
            value,
            mut gradients,
            via_gradients,
        } = self.members.energy(
            polylines,
            masks,
            &self.params,
            seen,
            positions,
            neighbours,
            members,
        )?;
        let own = self.via_energy(polylines, positions, vias);
        for (g, pull) in gradients.iter_mut().zip(&own.gradients) {
            for (a, &b) in g.iter_mut().zip(pull) {
                *a = *a + b;
            }
        }
        let mut own_value = own.value;
        let mut own_gradients = own.via_gradients;
        if let Some(pairs) = &self.pairs {
            let weights: Vec<f64> = self.vias.iter().map(|v| v.weight).collect();
            let (paired, paired_gradients, carriers) =
                pairs.weighted_energy(polylines, positions, &weights);
            own_value += paired;
            for (a, b) in own_gradients.iter_mut().zip(paired_gradients) {
                *a = *a + b;
            }
            for (i, pushes) in carriers {
                for (a, b) in gradients[i].iter_mut().zip(pushes) {
                    *a = *a + b;
                }
            }
        }
        Ok(Energy {
            value: value + own_value,
            gradients,
            via_gradients: via_gradients
                .iter()
                .zip(&own_gradients)
                .map(|(&a, &b)| a + b)
                .collect(),
        })
    }

    /// The smooth distance and its gradient of each moving via to what the
    /// static field of each via term gives of it, from `statics`, made by
    /// `lookups`, by default from one search each.
    fn via_statics(
        &self,
        positions: &[V2],
        statics: Option<&mut StaticList>,
    ) -> Vec<(Vec<f64>, Vec<V2>)> {
        let mut own;
        let statics = match statics {
            Some(s) => s,
            None => {
                own = self.via_static_list(false);
                &mut own
            }
        };
        let rows: Vec<&[V2]> = (0..2).flat_map(|_| positions.chunks(1)).collect();
        let answers = statics.smooth(&rows);
        let count = positions.len();
        (0..2)
            .map(|part| {
                answers[part * count..(part + 1) * count]
                    .iter()
                    .map(|(d, g)| (d[0], g[0]))
                    .unzip()
            })
            .collect()
    }

    /// What each via term sees of each moving via.
    fn via_fields(
        &self,
        polylines: &[&[V2]],
        positions: &[V2],
        statics: Option<&mut StaticList>,
    ) -> Vec<ViaField> {
        let reach = self.params.obstacle_reach();
        let statics = self.via_statics(positions, statics);
        self.via_parts()
            .iter()
            .zip(statics)
            .map(|((sight, _), (fixed, toward))| {
                let near = sight.smooth_answers(polylines, positions, reach);
                let (distance, shares) = combine_fields(&[&fixed, &near.distance]);
                let direction = toward
                    .iter()
                    .zip(&near.gradient)
                    .zip(shares[0].iter().zip(&shares[1]))
                    .map(|((g, h), (&s, &t))| V2::new(s * g.x + t * h.x, s * g.y + t * h.y))
                    .collect();
                let seen_share = shares.into_iter().nth(1).unwrap_or_default();
                ViaField {
                    near,
                    distance,
                    direction,
                    seen_share,
                }
            })
            .collect()
    }

    /// The moving vias' own obstacle terms, each via's ring standing for a
    /// track as long as it is wide, and their gradient at every vertex and
    /// at every via's centre. Where a member's edge or another via answers
    /// a via, the gradient also pulls on it. `statics` is as for
    /// `via_statics`.
    pub fn via_energy(
        &self,
        polylines: &[&[V2]],
        positions: &[V2],
        statics: Option<&mut StaticList>,
    ) -> Energy {
        let mut gradients: Vec<Vec<V2>> = polylines
            .iter()
            .map(|p| vec![V2::default(); p.len()])
            .collect();
        let mut via_gradients = vec![V2::default(); self.vias.len()];
        if self.vias.is_empty() {
            return Energy {
                value: 0.0,
                gradients,
                via_gradients,
            };
        }
        let mut value = 0.0;
        for ((_, integrand), field) in self
            .via_parts()
            .iter()
            .zip(self.via_fields(polylines, positions, statics))
        {
            let mut terms = Vec::with_capacity(self.vias.len());
            let mut weighted = Vec::with_capacity(self.vias.len());
            for (via, &d) in self.vias.iter().zip(&field.distance) {
                let (term, slope) = integrand.at(d);
                let weight = via.weight * via.diameter;
                terms.push(weight * term);
                weighted.push(weight * slope);
            }
            // numpy left this dot product to its BLAS, whose order no
            // platform shares; rounded once, it is the same everywhere.
            value += exact_sum(terms);
            for ((g, &w), &d) in via_gradients
                .iter_mut()
                .zip(&weighted)
                .zip(&field.direction)
            {
                *g = *g + V2::new(w * d.x, w * d.y);
            }
            let pull: Vec<f64> = weighted
                .iter()
                .zip(&field.seen_share)
                .map(|(&w, &s)| w * s)
                .collect();
            pull_answers(
                &field.near,
                &pull,
                positions,
                &mut gradients,
                &mut via_gradients,
            );
        }
        Energy {
            value,
            gradients,
            via_gradients,
        }
    }

    /// Each moving via's stiffness under the first of its own terms, the
    /// obstacle term over what it repels, weighed as it is: the larger over
    /// x and y of its `point_stiffness`. The second, the hinge over what
    /// only stops it, is left out (`layout`). `statics` is as for `via_statics`.
    pub fn via_stiffness(
        &self,
        polylines: &[&[V2]],
        positions: &[V2],
        statics: Option<&mut StaticList>,
    ) -> Vec<f64> {
        if self.vias.is_empty() {
            return Vec::new();
        }
        let (_, integrand) = &self.via_parts()[0];
        let curvature = Curvature::obstacle(&self.params);
        let field = &self.via_fields(polylines, positions, statics)[0];
        self.vias
            .iter()
            .enumerate()
            .map(|(k, via)| {
                let s =
                    point_stiffness(field.distance[k], field.direction[k], integrand, &curvature);
                let weight = via.weight * via.diameter;
                maximum(weight * s.x, weight * s.y)
            })
            .collect()
    }

    /// Per member, each vertex's stiffness under its obstacle term
    /// (`members::Members::stiffness`), and each via's under its obstacle
    /// term (`via_stiffness`), at `polylines` and `positions`, searched through
    /// `lookups` as `total` searches.
    pub fn stiffness(
        &self,
        polylines: &[&[V2]],
        positions: &[V2],
        seen: &Seen,
        lookups: Option<&mut Lookups>,
    ) -> (Vec<Vec<f64>>, Vec<f64>) {
        let (neighbours, members, vias) = match lookups {
            Some(l) => (
                Some(&mut l.neighbours),
                Some(&mut l.members),
                Some(&mut l.vias),
            ),
            None => (None, None, None),
        };
        let per_member = self.members.stiffness(
            polylines,
            &self.params,
            seen,
            positions,
            neighbours,
            members,
        );
        (per_member, self.via_stiffness(polylines, positions, vias))
    }
}

/// How a burst's variables make the members' polylines and the vias'
/// centres: each via's centre is a variable, and an end it carries is that
/// variable plus the end's offset. Each point a body carries, a vertex of
/// a rigid member or a chain end, is a slot past the variables, which the
/// body's pose sets (`Body`); `index` names slots as it names variables.
#[derive(Clone, Debug)]
pub struct Layout {
    pub starts: Vec<Vec<V2>>,
    /// Per member, each vertex's variable or slot, None where it stays.
    pub index: Vec<Vec<Option<usize>>>,
    /// Per member, each vertex's offset from its variable.
    pub offsets: Vec<Vec<V2>>,
    /// Each via's variable.
    pub via_index: Vec<usize>,
    /// How many variables there are.
    pub count: usize,
    /// How many variables and slots there are.
    pub slots: usize,
    /// The rigid bodies whose poses set their slots.
    pub bodies: Vec<Body>,
}

/// A rigid body, a footprint's copper and the chain ends it carries: its
/// pose, a translation from the burst's start and a rotation about its pivot,
/// the centroid of its rigid members' vertices there, sets each of its
/// points, the slots from `first` on. The rotation's variable
/// is its angle times `radius`, so that it is in millimetres as the others
/// are. A point is its start moved by the translation and by what the rotation
/// moves its offset from the pivot, so that the identity pose leaves every
/// point where it started to the bit.
#[derive(Clone, Debug)]
pub struct Body {
    pub translation: usize,
    pub rotation: usize,
    pub radius: f64,
    /// Its first slot.
    pub first: usize,
    /// Each of its points at the burst's start, in the order of its slots.
    pub starts: Vec<V2>,
    /// Each of its points' offset from its pivot at the burst's start.
    pub offsets: Vec<V2>,
    /// Whether it rotates; one that does not only translates.
    pub rotates: bool,
}

impl Body {
    fn angle(&self, x: &[f64]) -> f64 {
        x[2 * self.rotation] / self.radius
    }

    /// Its slots.
    pub fn slots(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.offsets.len()
    }
}

fn rotated(v: V2, angle: f64) -> V2 {
    let (s, c) = libm::sincos(angle);
    V2::new(c * v.x - s * v.y, s * v.x + c * v.y)
}

impl Layout {
    /// Each variable's point at `x`, then each slot's, where its body's
    /// pose puts it.
    fn points(&self, x: &[f64]) -> Vec<V2> {
        let mut points: Vec<V2> = x
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[a, b]| V2::new(a, b))
            .collect();
        for body in &self.bodies {
            let shift = points[body.translation];
            let angle = body.angle(x);
            points.extend(
                body.starts
                    .iter()
                    .zip(&body.offsets)
                    .map(|(&p, &o)| p + (shift + (rotated(o, angle) - o))),
            );
        }
        points
    }

    /// Per variable, whether it moves back, from `back` per variable and
    /// slot: a body moves back, translation and rotation, if any of its slots
    /// does.
    pub fn variables_back(&self, mut back: Vec<bool>) -> Vec<bool> {
        for body in &self.bodies {
            if back[body.slots()].iter().any(|&b| b) {
                back[body.translation] = true;
                back[body.rotation] = true;
            }
        }
        back.truncate(self.count);
        back
    }

    /// The members' polylines and the vias' centres at `x`, flat.
    pub fn unflatten(&self, x: &[f64]) -> (Vec<Vec<V2>>, Vec<V2>) {
        let points = self.points(x);
        let at = |i: usize| points[i];
        let polylines = self
            .starts
            .iter()
            .zip(&self.index)
            .zip(&self.offsets)
            .map(|((start, index), offset)| {
                start
                    .iter()
                    .zip(index)
                    .zip(offset)
                    .map(|((&p, i), &o)| i.map_or(p, |i| at(i) + o))
                    .collect()
            })
            .collect();
        let positions = self.via_index.iter().map(|&v| at(v)).collect();
        (polylines, positions)
    }

    /// The gradient by the variables, flat, from that at every vertex and
    /// at every via's centre: a body's, the force on its points and their
    /// torque about its pivot, per unit of its rotation's variable.
    pub fn gradient(&self, x: &[f64], gradients: &[Vec<V2>], via_gradients: &[V2]) -> Vec<f64> {
        let mut gradient = vec![V2::default(); self.slots];
        for (g, index) in gradients.iter().zip(&self.index) {
            for (&g, i) in g.iter().zip(index) {
                if let Some(i) = *i {
                    gradient[i] = gradient[i] + g;
                }
            }
        }
        for (&v, &g) in self.via_index.iter().zip(via_gradients) {
            gradient[v] = gradient[v] + g;
        }
        for body in &self.bodies {
            let angle = body.angle(x);
            let mut force = V2::default();
            let mut torque = 0.0;
            for (&g, &offset) in gradient[body.slots()].iter().zip(&body.offsets) {
                let arm = rotated(offset, angle);
                force = force + g;
                torque += g.y * arm.x - g.x * arm.y;
            }
            gradient[body.translation] = force;
            gradient[body.rotation] = if body.rotates {
                V2::new(torque / body.radius, 0.0)
            } else {
                V2::default()
            };
        }
        gradient.truncate(self.count);
        gradient.into_iter().flat_map(|g| [g.x, g.y]).collect()
    }
}

/// A burst's energy as a function of its layout's variables, with what each
/// member sees of the others as `seen` and its energy masks.
pub struct Objective {
    pub problem: Arc<Problem>,
    pub seen: Arc<Seen>,
    pub layout: Layout,
    pub masks: Vec<Vec<bool>>,
    /// The stop terms between moving pads and the vias of their nets,
    /// None without any.
    pub pad_stops: Option<Arc<PadStops>>,
}

impl Objective {
    /// The energy at `x` and its gradient by the variables, searching
    /// through `lookups`; Err with the members' value if it is not finite.
    pub fn evaluate(
        &self,
        x: &[f64],
        lookups: Option<&mut Lookups>,
    ) -> Result<(f64, Vec<f64>), f64> {
        stats::evaluated();
        let (polylines, positions) = self.layout.unflatten(x);
        let masks: Vec<&[bool]> = self.masks.iter().map(Vec::as_slice).collect();
        let lines = refs(&polylines);
        let mut energy = self
            .problem
            .total(&lines, &positions, &masks, &self.seen, lookups)?;
        if let Some(stops) = &self.pad_stops {
            stops.add_to(&lines, &positions, &mut energy);
        }
        Ok((
            energy.value,
            self.layout
                .gradient(x, &energy.gradients, &energy.via_gradients),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::energy::DEFAULT_ATTRACTION_RANGE;
    use crate::members::{Bend, Member, Section, Trace};
    use crate::pair_blocks::{PairOffset, Pins};
    use crate::rules::{HOLE_CLEARANCE, HOLE_TO_HOLE, HoleRules, Span, Via};
    use crate::testing::{Disc, FreeSpace};
    use crate::vias::pairs::{PairPad, PairVia};

    const WIDE: f64 = 1.5;
    const THIN: f64 = 0.2;
    /// The section's outer extent, which its own `width` holds.
    const EXTENT: f64 = 0.6;
    const FD_STEP: f64 = 1e-6;
    const GRADIENT_RTOL: f64 = 1e-5;
    /// Relative round-off between weighing a sum and summing weighed terms.
    const ROUND_OFF: f64 = 1e-12;

    fn params() -> EnergyParams {
        EnergyParams {
            repulsion: 0.5,
            falloff_range: 1.0,
            clearance_weight: 10.0,
            standoff: 0.05,
            points_per_edge: 3,
            attraction: 0.25,
            attraction_range: DEFAULT_ATTRACTION_RANGE,
        }
    }

    fn trace(net: &str, width: f64) -> Trace {
        Trace {
            net: net.into(),
            width,
            clearance: 0.2,
        }
    }

    fn chain(net: &str, width: f64, field: Arc<dyn Field>) -> Member {
        Member {
            falloff_range: None,
            layer: "F.Cu".into(),
            viewer: trace(net, width),
            ignored: vec![net.into()],
            shown: vec![trace(net, width)],
            field,
            width,
            section: None,
            weighs_as: None,
            weight: 1.0,
            rigid: None,
        }
    }

    /// A moving, hinged section of tracks `track` wide.
    fn section(track: f64) -> Member {
        let none = Pins {
            a_at: vec![],
            a: vec![],
            b_at: vec![],
            b: vec![],
        };
        Member {
            falloff_range: None,
            layer: "F.Cu".into(),
            viewer: trace("D_P & D_N", EXTENT),
            ignored: vec!["D_P".into(), "D_N".into()],
            shown: vec![trace("D_P", track), trace("D_N", track)],
            field: Arc::new(FreeSpace),
            width: EXTENT,
            section: Some(Section {
                offset: PairOffset {
                    gap: 0.2,
                    width: track,
                    a_on_right: true,
                    held: false,
                    pins: none,
                    a: vec![],
                    b: vec![],
                },
                bend: Some(Bend {
                    limit: 0.5,
                    spacing: 0.3,
                }),
                hinged: true,
            }),
            weighs_as: None,
            weight: 1.0,
            rigid: None,
        }
    }

    fn pair_via(id: &str, net: &str, ground: bool) -> PairVia {
        PairVia {
            via: Via {
                id: id.into(),
                net: net.into(),
                position: V2::default(),
                diameter: 0.6,
                drill: 0.3,
                span: Span { low: 0, high: 2 },
            },
            ground,
            spreads: ground,
            clearance: 0.2,
            zones: vec![],
        }
    }

    fn problem_via(field: Arc<dyn Field>) -> ProblemVia {
        ProblemVia {
            diameter: 0.6,
            field,
            stops: None,
            weight: 1.0,
        }
    }

    /// A chain of net P around a post, a thin one of net S above it, and a
    /// section bent below its limit
    /// above both, all on one layer; via 0 of net P, which carries the
    /// first chain's end, and via 1, a ground via carrying nothing, which
    /// pair with each other, via 0 also with a ground pad.
    struct Mixed {
        problem: Problem,
        polylines: Vec<Vec<V2>>,
        positions: Vec<V2>,
        masks: Vec<Vec<bool>>,
        carried: Vec<Vec<usize>>,
    }

    /// `Mixed` with the first chain `wide` mm wide.
    fn mixed(wide: f64) -> Mixed {
        let post: Arc<dyn Field> = Arc::new(Disc {
            cx: 2.0,
            cy: -1.0,
            radius: 0.5,
        });
        let members = vec![
            chain("P", wide, post.clone()),
            chain("S", THIN, post),
            section(THIN),
        ];
        let polylines = vec![
            vec![
                V2::new(0.0, 0.0),
                V2::new(1.0, -0.2),
                V2::new(2.0, -0.3),
                V2::new(3.0, -0.2),
                V2::new(4.0, 0.0),
            ],
            vec![
                V2::new(0.0, 1.3),
                V2::new(0.5, 1.47),
                V2::new(1.5, 1.4),
                V2::new(2.5, 1.35),
                V2::new(4.0, 1.3),
            ],
            vec![
                V2::new(0.0, 3.0),
                V2::new(0.3, 3.0),
                V2::new(0.6, 3.0),
                V2::new(0.812, 3.212),
                V2::new(0.812, 3.512),
                V2::new(0.812, 3.812),
            ],
        ];
        let masks = polylines
            .iter()
            .map(|p| (0..p.len()).map(|k| k == 0 || k + 1 == p.len()).collect())
            .collect();
        let rings = vec![vec![(1, 0.5), (2, 0.6)], vec![(0, 1.1), (1, 0.6), (2, 0.7)]];
        let apart = [HashMap::from([(1, 0.8)]), HashMap::from([(0, 0.8)])];
        let pads = vec![PairPad {
            position: V2::new(3.5, -1.5),
            drill: 0.8,
            slot: V2::default(),
            net: "GND".into(),
            ground: true,
            clearance: 0.2,
            carrier: None,
        }];
        let pairs = ViaPairs::new(
            vec![pair_via("v", "P", false), pair_via("g", "GND", true)],
            &apart,
            vec![],
            pads,
            &params(),
            HoleRules {
                hole_clearance: HOLE_CLEARANCE,
                hole_to_hole: HOLE_TO_HOLE,
            },
        );
        let none = vec![vec![], vec![]];
        let problem = Problem {
            members: Members::new(members),
            rings: rings.clone(),
            vias: vec![
                problem_via(Arc::new(Disc {
                    cx: 5.5,
                    cy: 0.0,
                    radius: 0.4,
                })),
                problem_via(Arc::new(Disc {
                    cx: 6.0,
                    cy: 3.0,
                    radius: 0.3,
                })),
            ],
            repel: ViaSight::new(&rings, &none, 3),
            stop: ViaSight::new(&none, &none, 3),
            own_pads: none.clone(),
            pairs: Some(Arc::new(pairs)),
            params: params(),
        };
        Mixed {
            problem,
            polylines,
            positions: vec![V2::new(4.3, 0.3), V2::new(5.0, 2.0)],
            masks,
            carried: vec![vec![0], vec![]],
        }
    }

    impl Mixed {
        fn weighed(mut self) -> Self {
            self.problem.weigh_by_width(&self.carried, &[]);
            self
        }

        fn seen(&self) -> Seen {
            self.problem.seen(&refs(&self.polylines))
        }

        fn total_at(&self, polylines: &[Vec<V2>], positions: &[V2], seen: &Seen) -> Energy {
            let masks: Vec<&[bool]> = self.masks.iter().map(Vec::as_slice).collect();
            self.problem
                .total(&refs(polylines), positions, &masks, seen, None)
                .expect("finite")
        }

        fn total(&self) -> Energy {
            self.total_at(&self.polylines, &self.positions, &self.seen())
        }

        fn stiffness(&self) -> (Vec<Vec<f64>>, Vec<f64>) {
            self.problem
                .stiffness(&refs(&self.polylines), &self.positions, &self.seen(), None)
        }

        fn weights(&self) -> (Vec<f64>, Vec<f64>) {
            (
                self.problem
                    .members
                    .members
                    .iter()
                    .map(|m| m.weight)
                    .collect(),
                self.problem.vias.iter().map(|v| v.weight).collect(),
            )
        }
    }

    #[test]
    fn members_weigh_their_track_width_over_the_narrowest_and_vias_what_they_carry() {
        let (members, vias) = mixed(WIDE).weighed().weights();
        // The section weighs its tracks' width, not its outer extent.
        assert_eq!(members, vec![WIDE / THIN, 1.0, 1.0]);
        // Via 0 carries the wide chain's end; via 1 carries none.
        assert_eq!(vias, vec![WIDE / THIN, 1.0]);
    }

    #[test]
    fn a_via_carrying_several_members_weighs_the_widest() {
        let mut given = mixed(WIDE);
        given.carried = vec![vec![1, 0, 2], vec![1]];
        let (_, vias) = given.weighed().weights();
        assert_eq!(vias, vec![WIDE / THIN, 1.0]);
    }

    #[test]
    fn a_member_that_weighs_as_another_width_weighs_that_width() {
        let mut given = mixed(WIDE);
        // A stub narrower than every track, hanging off the wide one.
        let stub = &mut given.problem.members.members[1];
        stub.width = THIN / 2.0;
        stub.weighs_as = Some(WIDE);
        let (members, _) = given.weighed().weights();
        assert_eq!(members, vec![WIDE / THIN, WIDE / THIN, 1.0]);
    }

    #[test]
    fn a_rigid_member_weighs_as_the_heaviest_chain_its_body_carries_and_sets_no_width() {
        let mut given = mixed(WIDE);
        let mut outline = chain("P", 0.0, Arc::new(FreeSpace));
        outline.rigid = Some(crate::members::Rigid {
            body: 0,
            pad: None,
            pair: None,
            stops: None,
            own_net: None,
            wall: None,
        });
        let members = &mut given.problem.members.members;
        members.push(outline.clone());
        members.push(Member {
            rigid: Some(crate::members::Rigid {
                body: 1,
                pad: None,
                pair: None,
                stops: None,
                own_net: None,
                wall: None,
            }),
            ..outline
        });
        given
            .problem
            .weigh_by_width(&given.carried, &[vec![1, 0], vec![]]);
        let (members, vias) = given.weights();
        assert_eq!(members, vec![WIDE / THIN, 1.0, 1.0, WIDE / THIN, 1.0]);
        assert_eq!(vias, vec![WIDE / THIN, 1.0]);
    }

    #[test]
    fn without_a_positive_width_every_weight_stays_one() {
        let mut given = mixed(WIDE);
        given.problem.members.members[1].width = 0.0;
        let (members, vias) = given.weighed().weights();
        assert_eq!(members, vec![1.0; 3]);
        assert_eq!(vias, vec![1.0; 2]);
    }

    fn bits(energy: &Energy) -> Vec<u64> {
        let mut bits = vec![energy.value.to_bits()];
        for g in energy
            .gradients
            .iter()
            .flatten()
            .chain(&energy.via_gradients)
        {
            bits.extend([g.x.to_bits(), g.y.to_bits()]);
        }
        bits
    }

    #[test]
    fn the_lookups_list_copper_out_to_a_member_s_longer_own_range() {
        // 0.5 mm past their 0.4 mm clearance: beyond the run's 0.3 mm range
        // and the list's skin, within P's own 1 mm.
        let mut own = chain("P", THIN, Arc::new(FreeSpace));
        own.falloff_range = Some(1.0);
        let none: Vec<Vec<(usize, f64)>> = vec![];
        let problem = Problem {
            members: Members::new(vec![own, chain("S", THIN, Arc::new(FreeSpace))]),
            rings: vec![],
            vias: vec![],
            repel: ViaSight::new(&none, &none, 2),
            stop: ViaSight::new(&none, &none, 2),
            own_pads: vec![],
            pairs: None,
            params: EnergyParams {
                falloff_range: 0.3,
                ..params()
            },
        };
        let line = |y: f64| -> Vec<V2> { (0..5).map(|x| V2::new(f64::from(x) * 0.5, y)).collect() };
        let polylines = [line(0.0), line(0.9)];
        let mask = [true, false, false, false, true];
        let masks: [&[bool]; 2] = [&mask, &mask];
        let seen = problem.seen(&refs(&polylines));
        let mut lookups = problem.lookups(&seen);
        let energy = problem
            .total(&refs(&polylines), &[], &masks, &seen, Some(&mut lookups))
            .expect("finite");
        let length = 4.0;
        assert!(energy.value > length, "{}", energy.value);
    }

    #[test]
    fn a_problem_of_one_width_weighs_the_same_to_the_bit() {
        let plain = mixed(THIN);
        let weighed = mixed(THIN).weighed();
        let (members, vias) = weighed.weights();
        assert_eq!(members, vec![1.0; 3]);
        assert_eq!(vias, vec![1.0; 2]);
        assert_eq!(bits(&weighed.total()), bits(&plain.total()));
        assert_eq!(weighed.stiffness(), plain.stiffness());
    }

    /// The total's gradient at every free vertex and via of `given`
    /// matches its central differences.
    fn assert_total_gradient_matches(given: &Mixed) {
        let seen = given.seen();
        let energy = given.total_at(&given.polylines, &given.positions, &seen);
        // The central difference along `by` of moving vertex v of member i,
        // or with i None, via v.
        let central = |i: Option<usize>, v: usize, by: V2| {
            let at = |sign: f64| {
                let mut polylines = given.polylines.clone();
                let mut positions = given.positions.clone();
                let point = match i {
                    Some(i) => &mut polylines[i][v],
                    None => &mut positions[v],
                };
                *point = *point + V2::new(sign * by.x, sign * by.y);
                given.total_at(&polylines, &positions, &seen).value
            };
            (at(1.0) - at(-1.0)) / (2.0 * FD_STEP)
        };
        let numeric = |i: Option<usize>, v: usize| {
            V2::new(
                central(i, v, V2::new(FD_STEP, 0.0)),
                central(i, v, V2::new(0.0, FD_STEP)),
            )
        };
        let mut pairs = Vec::new();
        for (i, mask) in given.masks.iter().enumerate() {
            for (v, &fixed) in mask.iter().enumerate() {
                if !fixed {
                    pairs.push((energy.gradients[i][v], numeric(Some(i), v)));
                }
            }
        }
        for (k, &g) in energy.via_gradients.iter().enumerate() {
            pairs.push((g, numeric(None, k)));
        }
        let error: f64 = pairs
            .iter()
            .map(|(a, n)| (a.x - n.x).powi(2) + (a.y - n.y).powi(2))
            .sum();
        let size: f64 = pairs.iter().map(|(_, n)| n.x.powi(2) + n.y.powi(2)).sum();
        assert!(size > 0.0);
        assert!(
            error.sqrt() < GRADIENT_RTOL * size.sqrt(),
            "gradient off by {} of {}",
            error.sqrt(),
            size.sqrt()
        );
    }

    #[test]
    fn weighed_by_width_the_total_s_gradient_matches_central_differences() {
        assert_total_gradient_matches(&mixed(WIDE).weighed());
    }

    #[test]
    fn within_the_standoff_the_total_s_gradient_matches_central_differences() {
        let mut given = mixed(THIN);
        let standoff = given.problem.params.standoff;
        // The post's boundary lies 0.5 mm from its centre at (2, -1), and
        // the vias keep 0.8 mm between their centres.
        given.polylines[0][2] = V2::new(2.0, -1.0 + 0.5 + standoff / 2.0);
        given.positions[1] = given.positions[0] + V2::new(0.0, 0.8 + standoff / 2.0);
        assert_total_gradient_matches(&given);
    }

    #[test]
    fn one_weight_for_every_member_and_via_multiplies_every_term() {
        let plain = mixed(WIDE);
        let mut tripled = mixed(WIDE);
        for member in &mut tripled.problem.members.members {
            member.weight = 3.0;
        }
        for via in &mut tripled.problem.vias {
            via.weight = 3.0;
        }
        let (want, got) = (plain.total(), tripled.total());
        assert!((got.value - 3.0 * want.value).abs() <= ROUND_OFF * got.value.abs());
        let all = |e: &Energy| -> Vec<V2> {
            e.gradients
                .iter()
                .flatten()
                .chain(&e.via_gradients)
                .copied()
                .collect()
        };
        let size: f64 = all(&got).iter().map(|g| g.norm()).fold(0.0, maximum);
        for (g, w) in all(&got).iter().zip(all(&want)) {
            assert!((*g - V2::new(3.0 * w.x, 3.0 * w.y)).norm() <= ROUND_OFF * size);
        }
    }

    #[test]
    fn a_weighed_member_s_stiffness_is_its_weight_times_its_own() {
        let plain = mixed(WIDE);
        let weighed = mixed(WIDE).weighed();
        let (members, vias) = weighed.weights();
        let (plain_members, plain_vias) = plain.stiffness();
        let (weighed_members, weighed_vias) = weighed.stiffness();
        for ((w, own), got) in members.iter().zip(&plain_members).zip(&weighed_members) {
            let expected: Vec<f64> = own.iter().map(|s| w * s).collect();
            assert_eq!(got, &expected);
        }
        assert!(plain_members[0].iter().any(|&s| s > 0.0));
        for ((w, own), got) in vias.iter().zip(&plain_vias).zip(&weighed_vias) {
            assert!((got - w * own).abs() <= ROUND_OFF * got.abs());
        }
        assert!(plain_vias[0] > 0.0);
    }

    #[test]
    fn the_stall_weight_sums_the_free_members_and_every_via() {
        let weighed = mixed(WIDE).weighed().problem;
        let wide = WIDE / THIN;
        assert_eq!(weighed.stall_weight(&[0, 1]), (wide + 1.0) + (wide + 1.0));
        assert_eq!(weighed.stall_weight(&[1, 2]), 2.0 + (wide + 1.0));
        assert_eq!(mixed(WIDE).problem.stall_weight(&[0, 1, 2]), 5.0);
    }
    /// A closed `w` by `h` rectangle centred on `at`.
    fn outline(at: V2, w: f64, h: f64) -> Vec<V2> {
        [
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
        ]
        .iter()
        .map(|&(x, y)| at + V2::new(x * w / 2.0, y * h / 2.0))
        .collect()
    }

    #[test]
    fn a_body_s_pose_gradient_matches_central_differences() {
        pose_gradient_matches_central_differences(None);
    }

    #[test]
    fn a_body_s_pose_gradient_with_a_stop_matches_central_differences() {
        // Pad P's top edge, near 0.15 at the pose measured, reaches into
        // the stop, the hinge's linear part, and its sides within the
        // standoff of it.
        let stop: Arc<dyn Field> = Arc::new(Disc {
            cx: -0.8,
            cy: 0.2,
            radius: 0.15,
        });
        let stopped = pose_gradient_matches_central_differences(Some(stop));
        assert!(stopped > pose_gradient_matches_central_differences(None) + 0.1);
    }

    #[test]
    fn a_carried_pad_s_pair_term_reaches_its_body_s_pose() {
        // A body of a ground pad and its slotted hole's wall, which carries
        // the pad in the pairwise term, and a signal via the pad draws.
        use super::super::layout::{BodyParts, layout, start_of};
        use crate::members::{Rigid, Wall};
        use crate::vias::pairs::Carrier;
        let far: Arc<dyn Field> = Arc::new(Disc {
            cx: 50.0,
            cy: 50.0,
            radius: 0.1,
        });
        let rigid = |wall: Option<Wall>| Member {
            rigid: Some(Rigid {
                body: 0,
                pad: None,
                pair: None,
                stops: None,
                own_net: None,
                wall,
            }),
            ..chain("GND", 0.0, far.clone())
        };
        let wall = Wall {
            plated: true,
            hole_to_hole: Some(HOLE_TO_HOLE),
        };
        let polylines = vec![
            outline(V2::new(1.0, 0.0), 1.6, 1.0),
            outline(V2::new(1.0, 0.0), 1.0, 0.6),
        ];
        let pad = PairPad {
            position: V2::new(1.0, 0.05),
            drill: 0.5,
            slot: V2::new(0.2, 0.0),
            net: "GND".into(),
            ground: true,
            clearance: 0.2,
            carrier: Some(Carrier::new(1, &polylines[1])),
        };
        let pairs = ViaPairs::new(
            vec![pair_via("s", "SIG", false)],
            &[HashMap::new()],
            vec![],
            vec![pad],
            &EnergyParams {
                attraction: 0.25,
                ..params()
            },
            HoleRules {
                hole_clearance: HOLE_CLEARANCE,
                hole_to_hole: HOLE_TO_HOLE,
            },
        );
        let none = vec![vec![]];
        let problem = Problem {
            members: Members::new(vec![rigid(None), rigid(Some(wall))]),
            rings: none.clone(),
            vias: vec![problem_via(far.clone())],
            repel: ViaSight::new(&none, &none, 2),
            stop: ViaSight::new(&none, &none, 2),
            own_pads: none.clone(),
            pairs: Some(Arc::new(pairs)),
            params: params(),
        };
        let masks = vec![vec![true; 5], vec![true; 5]];
        let bodies = [BodyParts {
            members: vec![0, 1],
            ends: vec![],
            rotates: true,
        }];
        let layout = layout(polylines.clone(), &masks, &[], &[vec![]], &bodies);
        let seen = problem.seen(&refs(&polylines));
        let objective = Objective {
            problem: Arc::new(problem),
            seen: Arc::new(seen),
            layout,
            masks: vec![vec![false; 5], vec![false; 5]],
            pad_stops: None,
        };
        let body = &objective.layout.bodies[0];
        let mut x = start_of(&objective.layout, &[V2::new(0.4, 1.4)]);
        x[2 * body.translation] = 0.05;
        x[2 * body.rotation] = 0.3;
        let value = |x: &[f64]| objective.evaluate(x, None).expect("finite").0;
        let (_, gradient) = objective.evaluate(&x, None).expect("finite");
        let numeric: Vec<f64> = (0..x.len())
            .map(|n| {
                let at = |d: f64| {
                    let mut y = x.clone();
                    y[n] += d;
                    value(&y)
                };
                (at(FD_STEP) - at(-FD_STEP)) / (2.0 * FD_STEP)
            })
            .collect();
        for n in [
            2 * body.translation,
            2 * body.translation + 1,
            2 * body.rotation,
        ] {
            assert!(numeric[n].abs() > 1e-4, "{n}: {numeric:?}");
        }
        for (n, (a, b)) in gradient.iter().zip(&numeric).enumerate() {
            assert!(
                (a - b).abs() < GRADIENT_RTOL * b.abs().max(1e-3),
                "{n}: {a} against {b}"
            );
        }
    }

    /// The pose gradient of a body of two pads, pad P stopped by `stops`,
    /// carrying a chain, beside a chain of another net, against central
    /// differences; and the energy where it is measured.
    fn pose_gradient_matches_central_differences(stops: Option<Arc<dyn Field>>) -> f64 {
        use super::super::End;
        use super::super::layout::{BodyParts, layout, start_of};
        use crate::members::Rigid;
        let post: Arc<dyn Field> = Arc::new(Disc {
            cx: 0.0,
            cy: 1.2,
            radius: 0.3,
        });
        let pad = |net: &str, stops: Option<Arc<dyn Field>>| Member {
            rigid: Some(Rigid {
                body: 0,
                pad: None,
                pair: None,
                stops,
                own_net: None,
                wall: None,
            }),
            ..chain(net, 0.0, post.clone())
        };
        let problem = Problem {
            members: Members::new(vec![
                pad("P", stops),
                pad("Q", None),
                chain("P", THIN, post.clone()),
                chain("S", THIN, post.clone()),
            ]),
            rings: vec![],
            vias: vec![],
            repel: ViaSight::new(&[], &[], 4),
            stop: ViaSight::new(&[], &[], 4),
            own_pads: vec![],
            pairs: None,
            params: params(),
        };
        // Two pads of one body, the chain out of pad P's connection point,
        // which the body carries, and a chain of another net passing under.
        let polylines = vec![
            outline(V2::new(-0.8, 0.0), 0.6, 0.5),
            outline(V2::new(0.8, 0.0), 0.6, 0.5),
            vec![V2::new(-0.8, 0.0), V2::new(-1.5, 0.6), V2::new(-2.5, 0.8)],
            vec![V2::new(-2.0, -0.9), V2::new(0.0, -1.0), V2::new(2.0, -0.9)],
        ];
        let masks = vec![
            vec![true; 5],
            vec![true; 5],
            vec![true, false, true],
            vec![true, false, true],
        ];
        let bodies = [BodyParts {
            members: vec![0, 1],
            ends: vec![(2, End::First)],
            rotates: true,
        }];
        let layout = layout(polylines.clone(), &masks, &[], &[], &bodies);
        let energy_masks = vec![
            vec![false; 5],
            vec![false; 5],
            vec![false, false, true],
            vec![true, false, true],
        ];
        let seen = problem.seen(&refs(&polylines));
        let objective = Objective {
            problem: Arc::new(problem),
            seen: Arc::new(seen),
            layout,
            masks: energy_masks,
            pad_stops: None,
        };
        let body = &objective.layout.bodies[0];
        let mut x = start_of(&objective.layout, &[]);
        x[2 * body.translation] = 0.05;
        x[2 * body.translation + 1] = -0.03;
        x[2 * body.rotation] = 0.1;
        let value = |x: &[f64]| objective.evaluate(x, None).expect("finite").0;
        let (energy, gradient) = objective.evaluate(&x, None).expect("finite");
        let numeric: Vec<f64> = (0..x.len())
            .map(|n| {
                let at = |d: f64| {
                    let mut y = x.clone();
                    y[n] += d;
                    value(&y)
                };
                (at(FD_STEP) - at(-FD_STEP)) / (2.0 * FD_STEP)
            })
            .collect();
        let error: f64 = gradient
            .iter()
            .zip(&numeric)
            .map(|(a, n)| (a - n).powi(2))
            .sum();
        let size: f64 = numeric.iter().map(|n| n.powi(2)).sum();
        assert!(numeric[2 * body.rotation].abs() > 0.0);
        assert!(
            error.sqrt() < GRADIENT_RTOL * size.sqrt(),
            "gradient off by {} of {}: {gradient:?} against {numeric:?}",
            error.sqrt(),
            size.sqrt()
        );
        energy
    }
}
