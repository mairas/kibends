//! A burst's variables and their scale.
//!
//! Each free vertex of a member is a variable, the loose ends of a
//! junction's branches share one, and each moving via's centre is one; an
//! end a via carries is the via's variable plus the end's offset
//! (`problem::Layout`). A rigid body is two variables, its translation and
//! its rotation about the centroid of its rigid members' vertices, the rotation's
//! as its angle times the body's radius, the farthest of those vertices
//! from the centroid, so that it is in millimetres too
//! (`MIN_BODY_RADIUS`). Its points, every vertex of its rigid members and
//! the chain ends it carries, are slots its pose sets; their gradient is
//! its force and torque. Each burst derives the body afresh from where its
//! points are, so no pose is kept between bursts.
//!
//! A burst scales each variable by 1/sqrt of its stiffness at the burst's
//! start, relative to that of a vertex between two edges of its level's
//! spacing in free space, and never above 1 (`scale`). L-BFGS builds one curvature
//! model for the whole problem: unscaled, it fits the stiffest members,
//! such as tracks pressed together at clearance, and a far chain that could
//! settle in a few bursts moves 3 to 10 times less per burst
//! (https://github.com/mairas/kibends/issues/170). The stiffness is the
//! diagonal second derivative of the energy, the larger over x and y, from
//! the length term (`length_stiffness`), each member's obstacle term at its
//! own quadrature points (`members::Members::stiffness`) and each moving
//! via's obstacle term (`problem::Problem::via_stiffness`), each times the
//! weight the energy gives it (`problem::Problem::weigh_by_width`), without
//! the distance field's own curvature (`energy::edge_curvature`); a body's
//! translation sums its points', its rotation each times the square of its arm
//! over the radius, and a rigid member's length, which its body's motion
//! does not change, adds none. It leaves out the pull of a member's
//! obstacle term on another member's edges, the pairwise via term, and the
//! limits: a section's bend-radius hinge and what only stops a via (its
//! zones' outside, its own net's stops and the moving vias of its net) or
//! a rigid member (`members::Rigid::stops`). Within its standoff a limit
//! is stiff toward it alone, and the one scale of a variable's two
//! coordinates, from the larger, would freeze the moves along it: two vias
//! of one net held hole to hole, which round a corner by moving together,
//! barely moved in a burst among many other variables
//! (https://github.com/mairas/kibends/issues/260). Left out of the scale,
//! stops still hold what they stop: the line searches take no trial that
//! enters one anew or deeper (`checks`).

use crate::energy::MIN_EDGE_LENGTH;
use crate::geometry::V2;
use crate::numeric::maximum;

use super::End;
use super::problem::{Body, Layout};

/// A variable with this many edges of the spacing at its vertex, and
/// nothing else, scales by 1: a vertex inside a chain laid out at the
/// spacing in free space. One beside a shorter edge, which laying out
/// leaves where a chain bends, is stiffer and scales below 1.
pub const REFERENCE_EDGES: f64 = 2.0;

/// Per member, each vertex's variable, None where it is fixed, with the
/// ends of each of `groups` sharing one; and how many variables there are.
pub fn variables(
    masks: &[Vec<bool>],
    groups: &[Vec<(usize, End)>],
) -> (Vec<Vec<Option<usize>>>, usize) {
    let mut index: Vec<Vec<Option<usize>>> = masks.iter().map(|m| vec![None; m.len()]).collect();
    let mut count = 0;
    for group in groups {
        for &(i, end) in group {
            let at = end.of(index[i].len());
            index[i][at] = Some(count);
        }
        count += 1;
    }
    for (row, mask) in index.iter_mut().zip(masks) {
        for (i, &fixed) in row.iter_mut().zip(mask) {
            if !fixed && i.is_none() {
                *i = Some(count);
                count += 1;
            }
        }
    }
    (index, count)
}

/// What a rigid body carries (`problem::Body`): its rigid members, every
/// vertex of each, and the chain ends it carries; and whether it rotates. It
/// holds at least one rigid member.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BodyParts {
    pub members: Vec<usize>,
    pub ends: Vec<(usize, End)>,
    pub rotates: bool,
}

/// The layout of a burst from `starts`, with the vias carrying the
/// `carried` ends, per via the member, its end and the end's offset from
/// the via's centre, and each of `bodies` carrying its parts' points as
/// one rigid body about the centroid of its rigid members' vertices at
/// `starts`.
pub fn layout(
    starts: Vec<Vec<V2>>,
    masks: &[Vec<bool>],
    groups: &[Vec<(usize, End)>],
    carried: &[Vec<(usize, End, V2)>],
    bodies: &[BodyParts],
) -> Layout {
    let (mut index, mut count) = variables(masks, groups);
    let mut offsets: Vec<Vec<V2>> = starts
        .iter()
        .map(|s| vec![V2::default(); s.len()])
        .collect();
    let via_index: Vec<usize> = (count..count + carried.len()).collect();
    for (&k, ends) in via_index.iter().zip(carried) {
        for &(i, end, offset) in ends {
            let at = end.of(index[i].len());
            index[i][at] = Some(k);
            offsets[i][at] = offset;
        }
    }
    count += carried.len();
    let mut slots = count + 2 * bodies.len();
    let bodies = bodies
        .iter()
        .enumerate()
        .map(|(b, parts)| {
            let rigid: Vec<V2> = parts
                .members
                .iter()
                .flat_map(|&i| starts[i].iter().copied())
                .collect();
            let pivot =
                (1.0 / rigid.len() as f64) * rigid.iter().fold(V2::default(), |sum, &p| sum + p);
            let radius = rigid
                .iter()
                .fold(MIN_BODY_RADIUS, |r, &p| maximum(r, (p - pivot).norm()));
            let mut points: Vec<(usize, usize)> = parts
                .members
                .iter()
                .flat_map(|&i| (0..starts[i].len()).map(move |v| (i, v)))
                .collect();
            points.extend(
                parts
                    .ends
                    .iter()
                    .map(|&(i, end)| (i, end.of(starts[i].len()))),
            );
            let first = slots;
            for &(i, v) in &points {
                index[i][v] = Some(slots);
                offsets[i][v] = V2::default();
                slots += 1;
            }
            let at: Vec<V2> = points.iter().map(|&(i, v)| starts[i][v]).collect();
            Body {
                translation: count + 2 * b,
                rotation: count + 2 * b + 1,
                radius,
                first,
                offsets: at.iter().map(|&p| p - pivot).collect(),
                starts: at,
                rotates: parts.rotates,
            }
        })
        .collect::<Vec<_>>();
    count += 2 * bodies.len();
    Layout {
        starts,
        index,
        offsets,
        via_index,
        count,
        slots,
        bodies,
    }
}

/// The least radius a body's rotation is scaled by, mm, so that a body whose
/// rigid vertices all lie on its pivot still has a finite rotation variable.
pub const MIN_BODY_RADIUS: f64 = 0.01;

/// The flat start of `layout`'s variables with the vias at `positions`:
/// each vertex's start less its offset, then each via's centre; each
/// body's pose is the identity.
pub fn start_of(layout: &Layout, positions: &[V2]) -> Vec<f64> {
    let mut x = vec![V2::default(); layout.count];
    for ((start, index), offset) in layout.starts.iter().zip(&layout.index).zip(&layout.offsets) {
        for ((&p, i), &o) in start.iter().zip(index).zip(offset) {
            if let Some(i) = *i
                && i < layout.count
            {
                x[i] = p - o;
            }
        }
    }
    for (&v, &at) in layout.via_index.iter().zip(positions) {
        x[v] = at;
    }
    x.into_iter().flat_map(|p| [p.x, p.y]).collect()
}

/// Each of `layout`'s variables' and slots' stiffness under the length
/// term at its start: Σ w/l over the edges at the vertices it moves, w the
/// weight of the member the edge is of, from `weights`.
pub fn length_stiffness(layout: &Layout, weights: &[f64]) -> Vec<f64> {
    let mut stiffness = vec![0.0; layout.slots];
    for ((points, index), &weight) in layout.starts.iter().zip(&layout.index).zip(weights) {
        let inverse: Vec<f64> = points
            .windows(2)
            .map(|w| weight * (1.0 / maximum((w[1] - w[0]).norm(), MIN_EDGE_LENGTH)))
            .collect();
        for side in 0..2 {
            for (k, &inv) in inverse.iter().enumerate() {
                if let Some(i) = index[k + side] {
                    stiffness[i] += inv;
                }
            }
        }
    }
    stiffness
}

/// Each flat coordinate's scale for a burst: 1/sqrt of its variable's
/// `stiffness` relative to a free chain vertex's between edges of the
/// `spacing`, so that L-BFGS sees the variables about equally stiff. No
/// variable scales above 1: a via carrying no ends has no length
/// stiffness, and its curvature in free space, near 0, would scale it by
/// tens and throw it across obstacles.
pub fn scale(stiffness: &[f64], spacing: f64) -> Vec<f64> {
    let reference = REFERENCE_EDGES / spacing;
    stiffness
        .iter()
        .flat_map(|&s| {
            let k = (reference / maximum(s, reference)).sqrt();
            [k, k]
        })
        .collect()
}

/// For each of a problem's `count` members, then each of its vias, the
/// unit it goes back with: a junction's branches share their loose end, a
/// via carries the ends of its chains, and a body its rigid members and
/// the chains whose ends it carries, so that a chain between two bodies
/// joins them. A unit is known by one of its own.
pub fn units(
    count: usize,
    groups: &[Vec<(usize, End)>],
    carried: &[Vec<(usize, End, V2)>],
    bodies: &[BodyParts],
) -> Vec<usize> {
    let mut root: Vec<usize> = (0..count + carried.len()).collect();
    fn find(root: &[usize], mut n: usize) -> usize {
        while root[n] != n {
            n = root[n];
        }
        n
    }
    fn join(root: &mut [usize], a: usize, b: usize) {
        let (a, b) = (find(root, a), find(root, b));
        root[a] = b;
    }
    for group in groups {
        for pair in group.windows(2) {
            join(&mut root, pair[0].0, pair[1].0);
        }
    }
    for (k, ends) in carried.iter().enumerate() {
        for &(i, _, _) in ends {
            join(&mut root, count + k, i);
        }
    }
    for parts in bodies {
        let mut members = parts
            .members
            .iter()
            .chain(parts.ends.iter().map(|(i, _)| i));
        if let Some(&first) = members.next() {
            for &i in members {
                join(&mut root, first, i);
            }
        }
    }
    (0..root.len()).map(|n| find(&root, n)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_junction_s_ends_share_a_variable_and_a_via_carries_its_ends() {
        let masks = vec![vec![true, false, false], vec![false, false, true]];
        let groups = vec![vec![(0, End::Last), (1, End::First)]];
        let carried = vec![vec![(0, End::First, V2::new(0.1, 0.0))]];
        let starts = vec![
            vec![V2::new(0.0, 0.0), V2::new(1.0, 0.0), V2::new(2.0, 0.0)],
            vec![V2::new(2.0, 0.0), V2::new(3.0, 0.0), V2::new(4.0, 0.0)],
        ];
        let layout = layout(starts, &masks, &groups, &carried, &[]);
        assert_eq!(layout.index[0], vec![Some(3), Some(1), Some(0)]);
        assert_eq!(layout.index[1], vec![Some(0), Some(2), None]);
        assert_eq!(layout.count, 4);
        let x = start_of(&layout, &[V2::new(-0.1, 0.0)]);
        assert_eq!(x, vec![2.0, 0.0, 1.0, 0.0, 3.0, 0.0, -0.1, 0.0]);
        let (polylines, positions) = layout.unflatten(&x);
        assert_eq!(polylines[0][0], V2::new(0.0, 0.0));
        assert_eq!(positions, vec![V2::new(-0.1, 0.0)]);
    }

    #[test]
    fn a_free_vertex_between_edges_of_the_spacing_scales_by_one() {
        let starts = vec![vec![
            V2::new(0.0, 0.0),
            V2::new(0.1, 0.0),
            V2::new(0.2, 0.0),
        ]];
        let layout = layout(starts, &[vec![true, false, true]], &[], &[], &[]);
        let reference = REFERENCE_EDGES / 0.1;
        assert_eq!(length_stiffness(&layout, &[1.0]), vec![reference]);
        // Stiffer scales down, and nothing scales above 1.
        assert_eq!(
            scale(&[0.0, reference, 4.0 * reference], 0.1),
            vec![1.0, 1.0, 1.0, 1.0, 0.5, 0.5]
        );
    }

    #[test]
    fn the_length_stiffness_of_a_shared_end_takes_each_member_s_weight() {
        let starts = vec![
            vec![V2::new(0.0, 0.0), V2::new(0.1, 0.0)],
            vec![V2::new(0.1, 0.0), V2::new(0.3, 0.0)],
        ];
        let groups = vec![vec![(0, End::Last), (1, End::First)]];
        let masks = [vec![true, false], vec![false, true]];
        let layout = layout(starts, &masks, &groups, &[], &[]);
        assert_eq!(layout.count, 1);
        // Weights 4 and 2 over edges of 0.1 and 0.2 mm.
        let stiffness = length_stiffness(&layout, &[4.0, 2.0])[0];
        assert!((stiffness - (4.0 / 0.1 + 2.0 / 0.2)).abs() < 1e-12);
        assert!(
            (length_stiffness(&layout, &[1.0, 1.0])[0] - (1.0 / 0.1 + 1.0 / 0.2)).abs() < 1e-12
        );
    }

    #[test]
    fn a_via_and_the_branches_it_joins_go_back_as_one() {
        let groups = vec![vec![(0, End::Last), (1, End::First)]];
        let carried = vec![vec![(2, End::First, V2::default())]];
        let unit = units(4, &groups, &carried, &[]);
        assert_eq!(unit[0], unit[1]);
        assert_eq!(unit[2], unit[4]);
        assert_ne!(unit[0], unit[2]);
        assert_eq!(unit[3], 3);
    }

    /// Springs pulling every vertex of `polylines` to (1, -2) plus its
    /// index along its member, and their energy's gradient.
    fn springs(polylines: &[Vec<V2>]) -> (f64, Vec<Vec<V2>>) {
        let mut value = 0.0;
        let gradients = polylines
            .iter()
            .map(|points| {
                points
                    .iter()
                    .enumerate()
                    .map(|(v, &p)| {
                        let pull = p - V2::new(1.0 + v as f64, -2.0);
                        value += pull.dot(pull);
                        2.0 * pull
                    })
                    .collect()
            })
            .collect();
        (value, gradients)
    }

    /// A closed rectangle `w` by `h` with its lower left corner at `at`.
    fn rectangle(at: V2, w: f64, h: f64) -> Vec<V2> {
        [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h), (0.0, 0.0)]
            .iter()
            .map(|&(x, y)| at + V2::new(x, y))
            .collect()
    }

    /// Two pads of one body, a chain from the first pad out to (3, 2)
    /// whose first end the body carries, and a free chain whose last end
    /// a via carries.
    fn body_layout(rotates: bool) -> Layout {
        let starts = vec![
            rectangle(V2::new(-1.2, -0.4), 0.8, 0.8),
            rectangle(V2::new(0.4, -0.4), 0.8, 0.8),
            vec![V2::new(-0.8, 0.0), V2::new(1.0, 1.5), V2::new(3.0, 2.0)],
            vec![V2::new(4.0, 0.0), V2::new(5.0, 0.5), V2::new(6.0, 0.0)],
        ];
        let masks = vec![
            vec![true; 5],
            vec![true; 5],
            vec![true, false, true],
            vec![true, false, true],
        ];
        let carried = vec![vec![(3, End::Last, V2::new(0.1, 0.0))]];
        let bodies = [BodyParts {
            members: vec![0, 1],
            ends: vec![(2, End::First)],
            rotates,
        }];
        layout(starts, &masks, &[], &carried, &bodies)
    }

    /// Every vertex `layout` moves at `x`, its own and its bodies'.
    fn moved(layout: &Layout, x: &[f64]) -> Vec<V2> {
        let (polylines, _) = layout.unflatten(x);
        let mut out = Vec::new();
        for (points, index) in polylines.iter().zip(&layout.index) {
            for (&p, i) in points.iter().zip(index) {
                if i.is_some_and(|i| i >= layout.count) {
                    out.push(p);
                }
            }
        }
        out
    }

    /// `layout`'s start with its first body translated by (0.3, -0.2) and
    /// rotated by `rotation` along its rotation's variable.
    fn posed(layout: &Layout, rotation: f64) -> Vec<f64> {
        let mut x = start_of(layout, &[V2::new(5.9, 0.0)]);
        let body = &layout.bodies[0];
        x[2 * body.translation] = 0.3;
        x[2 * body.translation + 1] = -0.2;
        x[2 * body.rotation] = rotation;
        x
    }

    #[test]
    fn a_body_s_points_get_slots_past_its_pose() {
        let layout = body_layout(true);
        // One free vertex on each chain, then the via, then the pose.
        assert_eq!(layout.count, 2 + 1 + 2);
        assert_eq!(layout.slots, layout.count + 5 + 5 + 1);
        let body = &layout.bodies[0];
        assert_eq!(body.slots(), layout.count..layout.slots);
        assert_eq!(layout.index[2][0], Some(layout.slots - 1));
        let start = start_of(&layout, &[V2::new(5.9, 0.0)]);
        let (polylines, _) = layout.unflatten(&start);
        assert_eq!(polylines, layout.starts);
    }

    #[test]
    fn a_body_s_points_keep_their_distances_and_its_gradient_is_their_force_and_torque() {
        let layout = body_layout(true);
        let x = posed(&layout, 0.4);
        let start = moved(&layout, &start_of(&layout, &[V2::new(5.9, 0.0)]));
        let after = moved(&layout, &x);
        for (a, b) in start.iter().enumerate() {
            for (c, d) in start.iter().enumerate() {
                let drift = (after[a] - after[c]).norm() - (*b - *d).norm();
                assert!(drift.abs() < 1e-12, "{a}, {c}: {drift}");
            }
        }
        let gradient = layout.gradient(&x, &springs(&layout.unflatten(&x).0).1, &[V2::default()]);
        assert_eq!(gradient.len(), 2 * layout.count);
        let step = 1e-6;
        for (n, &g) in gradient.iter().enumerate() {
            let at = |d: f64| {
                let mut y = x.clone();
                y[n] += d;
                springs(&layout.unflatten(&y).0).0
            };
            let numeric = (at(step) - at(-step)) / (2.0 * step);
            assert!((g - numeric).abs() < 1e-6, "{n}: {g} against {numeric}");
        }
    }

    #[test]
    fn a_body_whose_rotation_is_held_has_no_gradient_on_it() {
        let layout = body_layout(false);
        let x = posed(&layout, 0.0);
        let gradient = layout.gradient(&x, &springs(&layout.unflatten(&x).0).1, &[V2::default()]);
        let rotation = layout.bodies[0].rotation;
        assert_eq!(
            [gradient[2 * rotation], gradient[2 * rotation + 1]],
            [0.0, 0.0]
        );
        assert_ne!(gradient[2 * layout.bodies[0].translation], 0.0);
    }

    #[test]
    fn a_body_moves_back_whole_when_any_of_its_points_does() {
        let layout = body_layout(true);
        let body = &layout.bodies[0];
        let mut back = vec![false; layout.slots];
        back[body.first + 3] = true;
        let back = layout.variables_back(back);
        assert_eq!(back.len(), layout.count);
        let moved: Vec<usize> = (0..layout.count).filter(|&v| back[v]).collect();
        assert_eq!(moved, vec![body.translation, body.rotation]);
    }

    #[test]
    fn two_bodies_a_chain_joins_go_back_as_one() {
        let bodies = [
            BodyParts {
                members: vec![0],
                ends: vec![(2, End::First)],
                rotates: true,
            },
            BodyParts {
                members: vec![1],
                ends: vec![(2, End::Last), (3, End::First)],
                rotates: true,
            },
        ];
        let unit = units(5, &[], &[], &bodies);
        assert!(unit[..4].iter().all(|&u| u == unit[0]));
        assert_ne!(unit[4], unit[0]);
    }
}
