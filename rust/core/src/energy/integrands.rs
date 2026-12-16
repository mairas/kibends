//! The functions of distance the energy integrates, their slopes and their
//! curvatures.
//!
//! An obstacle repels by a log barrier, P·(-ln(d/F) + d/F - 1) at gap d
//! past the clearance boundary, weight P = `repulsion` and range F =
//! `falloff_range` (`barrier`), whose push P·(1/d - 1/F) grows as the gap
//! closes: copper rests with margin beyond clearance and reaches it only
//! where something presses harder than the push the barrier can give. Below
//! the standoff d₀ the barrier is continued along its tangent at d₀, so it
//! stays finite at and inside clearance and its push is capped at
//! P·(1/d₀ - 1/F); there the clearance hinge, weighted far more, is the
//! wall. Its own tension presses a lone track against a corner of radius R
//! with about 1/R per mm, below that cap where R exceeds its inverse, 0.02
//! mm at the default P 1 and F 1.5 mm, so that it keeps margin around any
//! corner it keeps clearance from; only other copper or a via's pull
//! presses it to clearance.
//!
//! Vias of one net that spread push each other by the capped cubic
//! P·(1 - d/F)³ instead (`falloff`), which has no wall, so that stitching
//! vias spread without blocking each other.

use super::EnergyParams;
use crate::numeric::{clip, cube, maximum, minimum};

/// A function of the distance to an obstacle, giving its value and slope.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Integrand {
    /// The log barrier plus the clearance hinge, weighted.
    Obstacle {
        repulsion: f64,
        falloff_range: f64,
        clearance_weight: f64,
        standoff: f64,
    },
    /// The clearance hinge alone, weighted: for what only limits where a
    /// thing may go and does not repel it.
    Hinge { weight: f64, standoff: f64 },
    /// The cubic falloff alone, weighted: for what pushes away without
    /// being a wall.
    Repulsion { weight: f64, falloff_range: f64 },
}

impl Integrand {
    pub fn obstacle(params: &EnergyParams) -> Self {
        Self::Obstacle {
            repulsion: params.repulsion,
            falloff_range: params.falloff_range,
            clearance_weight: params.clearance_weight,
            standoff: params.standoff,
        }
    }

    pub fn hinge(params: &EnergyParams) -> Self {
        Self::Hinge {
            weight: params.clearance_weight,
            standoff: params.standoff,
        }
    }

    pub fn repulsion(params: &EnergyParams) -> Self {
        Self::Repulsion {
            weight: params.repulsion,
            falloff_range: params.falloff_range,
        }
    }

    /// The value and the slope at `distance`.
    pub fn at(&self, distance: f64) -> (f64, f64) {
        match *self {
            Self::Obstacle {
                repulsion,
                falloff_range,
                clearance_weight,
                standoff,
            } => {
                let (barrier_value, barrier_slope) =
                    barrier(repulsion, falloff_range, standoff, distance);
                let (hinge_value, hinge_slope) = hinge(standoff, distance);
                (
                    barrier_value + clearance_weight * hinge_value,
                    barrier_slope + clearance_weight * hinge_slope,
                )
            }
            Self::Hinge { weight, standoff } => {
                let (value, slope) = hinge(standoff, distance);
                (weight * value, weight * slope)
            }
            Self::Repulsion {
                weight,
                falloff_range,
            } => {
                let (value, slope) = falloff(falloff_range, distance);
                (weight * value, weight * slope)
            }
        }
    }
}

/// `Integrand::Obstacle`'s second derivative by the distance, and inside
/// an obstacle that at its boundary. Inside, the integrand is linear, but a
/// step back out meets the boundary's curvature, and a track pressed at
/// the clearance lies a round-off inside it as often as outside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Curvature {
    repulsion: f64,
    falloff_range: f64,
    clearance_weight: f64,
    standoff: f64,
}

impl Curvature {
    pub fn obstacle(params: &EnergyParams) -> Self {
        Self {
            repulsion: params.repulsion,
            falloff_range: params.falloff_range,
            clearance_weight: params.clearance_weight,
            standoff: params.standoff,
        }
    }

    /// The curvature at `distance`.
    pub fn at(&self, distance: f64) -> f64 {
        let outside = maximum(distance, 0.0);
        self.repulsion * barrier_curvature(self.falloff_range, self.standoff, outside)
            + self.clearance_weight * hinge_curvature(self.standoff, outside)
    }
}

/// The pull of two vias on each other at centre distance r with limit
/// distance r_min: the shifted-force -w·(1/r - 1/R) - w·(r - R)/R² of
/// weight w = `attraction` and range R = `attraction_range`, which has zero
/// value and slope at R and is 0 beyond, continued linearly below r_min,
/// so that it stays finite and leaves the clearance hinge the wall there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attraction {
    pub weight: f64,
    pub range: f64,
}

impl Attraction {
    pub fn new(params: &EnergyParams) -> Self {
        Self {
            weight: params.attraction,
            range: params.attraction_range,
        }
    }

    /// The value and the slope at centre distance `distance` and limit
    /// distance `limit`.
    pub fn at(&self, distance: f64, limit: f64) -> (f64, f64) {
        let (weight, cutoff) = (self.weight, self.range);
        if weight == 0.0 {
            return (0.0, 0.0);
        }
        let squared_cutoff = cutoff.powi(2);
        let at = minimum(maximum(distance, limit), cutoff);
        let slope = weight * (1.0 / (at * at) - 1.0 / squared_cutoff);
        let value = -weight * (1.0 / at - 1.0 / cutoff) - weight * (at - cutoff) / squared_cutoff;
        (value + slope * (distance - at), slope)
    }
}

/// The log barrier of weight `repulsion` and range F = `falloff_range`,
/// P·(-ln(d/F) + d/F - 1) on [d₀, F) with d₀ = `standoff`, 0 from F on,
/// +∞ included, and its tangent at d₀ below d₀; 0 everywhere when P is 0
/// or F is not beyond d₀.
///
/// Zero value and slope at F, so farther copper has no effect; its
/// curvature jumps from P/F² to 0 there. The tangent keeps it finite at and
/// inside clearance, its slope continuous at d₀ and constant below.
pub fn barrier(repulsion: f64, falloff_range: f64, standoff: f64, distance: f64) -> (f64, f64) {
    if repulsion == 0.0 || falloff_range <= standoff || distance >= falloff_range {
        return (0.0, 0.0);
    }
    let at = maximum(distance, standoff);
    let ratio = at / falloff_range;
    let value = repulsion * (-libm::log(ratio) + ratio - 1.0);
    let slope = repulsion * (1.0 / falloff_range - 1.0 / at);
    (value + slope * (distance - at), slope)
}

/// (1 - d/range)³ on [0, range), 0 beyond, linear continuation below 0.
///
/// Zero value and slope at range, so farther copper has no effect. Inside
/// an obstacle the linear continuation keeps it bounded instead of growing
/// cubically.
pub fn falloff(falloff_range: f64, distance: f64) -> (f64, f64) {
    let remaining = 1.0 - clip(distance, 0.0, falloff_range) / falloff_range;
    let boundary_slope = -3.0 / falloff_range;
    let inside = minimum(distance, 0.0);
    let value = cube(remaining) + boundary_slope * inside;
    let slope = if distance < 0.0 {
        boundary_slope
    } else {
        boundary_slope * (remaining * remaining)
    };
    (value, slope)
}

/// CHOMP clearance hinge with standoff ε: 0 beyond ε, (ε-d)²/(2ε) on
/// [0, ε), ε/2 - d inside.
pub fn hinge(standoff: f64, distance: f64) -> (f64, f64) {
    let depth = standoff - minimum(distance, standoff);
    if distance < 0.0 {
        (standoff / 2.0 - distance, -1.0)
    } else {
        (depth * depth / (2.0 * standoff), -depth / standoff)
    }
}

/// The second derivative of `barrier` per unit weight: 1/d² on [d₀, F),
/// 0 where it is linear or 0.
pub fn barrier_curvature(falloff_range: f64, standoff: f64, distance: f64) -> f64 {
    if distance >= standoff && distance < falloff_range {
        1.0 / (distance * distance)
    } else {
        0.0
    }
}

/// The second derivative of `hinge`: 1/ε on its quadratic part.
pub fn hinge_curvature(standoff: f64, distance: f64) -> f64 {
    if distance >= 0.0 && distance < standoff {
        1.0 / standoff
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEP: f64 = 1e-6;

    fn params() -> EnergyParams {
        EnergyParams {
            repulsion: 0.7,
            falloff_range: 1.5,
            clearance_weight: 50.0,
            standoff: 0.2,
            points_per_edge: 3,
            attraction: 0.3,
            attraction_range: 3.0,
        }
    }

    /// Distances across every part of the integrands: inside, at the
    /// boundary, within the standoff and the falloff, and beyond.
    const SWEEP: [f64; 11] = [-0.5, -1e-3, 0.0, 0.05, 0.1, 0.199, 0.3, 0.7, 1.0, 1.4, 3.0];

    /// The barrier P·(-ln(d/F) + d/F - 1) and its slope P·(1/F - 1/d).
    fn log_barrier(p: &EnergyParams, d: f64) -> (f64, f64) {
        let x = d / p.falloff_range;
        (
            p.repulsion * (-libm::log(x) + x - 1.0),
            p.repulsion * (1.0 / p.falloff_range - 1.0 / d),
        )
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * b.abs().max(1.0)
    }

    fn central_slope(f: impl Fn(f64) -> f64, d: f64) -> f64 {
        (f(d + STEP) - f(d - STEP)) / (2.0 * STEP)
    }

    #[test]
    fn each_slope_is_its_value_s_derivative() {
        let p = params();
        for integrand in [
            Integrand::obstacle(&p),
            Integrand::hinge(&p),
            Integrand::repulsion(&p),
        ] {
            for d in SWEEP {
                let numeric = central_slope(|x| integrand.at(x).0, d);
                let slope = integrand.at(d).1;
                assert!(
                    (numeric - slope).abs() <= 1e-4 * slope.abs().max(1.0),
                    "{integrand:?} at {d}: {slope} against {numeric}"
                );
            }
        }
    }

    #[test]
    fn the_curvature_is_the_slope_s_derivative_outside() {
        let p = params();
        let integrand = Integrand::obstacle(&p);
        let curvature = Curvature::obstacle(&p);
        for d in SWEEP.into_iter().filter(|&d| d > 0.0 && d != 0.199) {
            let numeric = central_slope(|x| integrand.at(x).1, d);
            let exact = curvature.at(d);
            assert!(
                (numeric - exact).abs() <= 1e-4 * exact.abs().max(1.0),
                "at {d}: {exact} against {numeric}"
            );
        }
    }

    #[test]
    fn inside_an_obstacle_the_curvature_is_the_boundary_s() {
        let p = params();
        let curvature = Curvature::obstacle(&p);
        assert_eq!(curvature.at(-0.05), curvature.at(0.0));
        assert!(curvature.at(0.0) > 0.0);
    }

    #[test]
    fn the_integrands_vanish_beyond_their_reach() {
        let p = params();
        assert_eq!(Integrand::obstacle(&p).at(p.falloff_range), (0.0, 0.0));
        assert_eq!(Integrand::hinge(&p).at(p.standoff + 0.01), (0.0, -0.0));
    }

    #[test]
    fn between_the_standoff_and_the_range_the_obstacle_is_the_log_barrier() {
        let p = params();
        let integrand = Integrand::obstacle(&p);
        for d in [p.standoff, 0.3, 0.7, 1.0, 1.4] {
            let (value, slope) = integrand.at(d);
            let (barrier, barrier_slope) = log_barrier(&p, d);
            assert!(close(value, barrier), "at {d}: {value} against {barrier}");
            assert!(close(slope, barrier_slope), "at {d}: {slope}");
            let curvature = Curvature::obstacle(&p).at(d);
            let barrier_curvature = p.repulsion / (d * d);
            let hinge = if d < p.standoff {
                p.clearance_weight / p.standoff
            } else {
                0.0
            };
            assert!(
                close(curvature, barrier_curvature + hinge),
                "at {d}: {curvature}"
            );
        }
    }

    #[test]
    fn below_the_standoff_the_barrier_is_its_tangent_there() {
        let p = params();
        let integrand = Integrand::obstacle(&p);
        let hinge = Integrand::hinge(&p);
        let (at_standoff, standoff_slope) = log_barrier(&p, p.standoff);
        for d in [0.1, 1e-3, 0.0, -0.1, -0.5] {
            let (value, slope) = integrand.at(d);
            let (hinge_value, hinge_slope) = hinge.at(d);
            let tangent = at_standoff + standoff_slope * (d - p.standoff);
            assert!(value.is_finite() && slope.is_finite());
            assert!(close(value, tangent + hinge_value), "at {d}: {value}");
            assert!(
                close(slope, standoff_slope + hinge_slope),
                "at {d}: {slope}"
            );
        }
        let hinge_alone = p.clearance_weight * hinge_curvature(p.standoff, 0.1);
        assert_eq!(Curvature::obstacle(&p).at(0.1), hinge_alone);
    }

    #[test]
    fn from_its_range_on_the_obstacle_is_zero() {
        let p = params();
        let integrand = Integrand::obstacle(&p);
        let curvature = Curvature::obstacle(&p);
        for d in [p.falloff_range, 2.0 * p.falloff_range, f64::INFINITY] {
            let (value, slope) = integrand.at(d);
            assert_eq!((value, slope.abs()), (0.0, 0.0), "at {d}");
            assert_eq!(curvature.at(d), 0.0, "at {d}");
        }
    }

    #[test]
    fn without_room_beyond_the_standoff_or_a_weight_the_obstacle_is_the_hinge() {
        let p = params();
        for without in [
            EnergyParams {
                falloff_range: p.standoff,
                ..p
            },
            EnergyParams {
                falloff_range: p.standoff / 2.0,
                ..p
            },
            EnergyParams {
                repulsion: 0.0,
                ..p
            },
        ] {
            let obstacle = Integrand::obstacle(&without);
            let hinge = Integrand::hinge(&without);
            let curvature = Curvature::obstacle(&without);
            for d in SWEEP {
                assert_eq!(obstacle.at(d), hinge.at(d), "{without:?} at {d}");
                let outside = maximum(d, 0.0);
                let hinge_curvature =
                    without.clearance_weight * hinge_curvature(without.standoff, outside);
                assert_eq!(curvature.at(d), hinge_curvature, "{without:?} at {d}");
            }
        }
    }

    /// `Integrand::repulsion` of `params()` at -0.5, -1e-3, 0, 0.05, 0.1,
    /// 0.199, 0.7, 1.4, 3 and +∞, as the cubic falloff gave them.
    const CUBIC_REPULSION: [(f64, f64, f64); 10] = [
        (-0.5, 1.4, -1.4),
        (-1e-3, 0.7013999999999999, -1.4),
        (0.0, 0.7, -1.4),
        (0.05, 0.6323074074074073, -1.3082222222222222),
        (0.1, 0.5691259259259259, -1.2195555555555555),
        (0.199, 0.45672643872592583, -1.0531739555555553),
        (0.7, 0.10619259259259264, -0.39822222222222237),
        (1.4, 0.0002074074074074083, -0.00622222222222224),
        (3.0, 0.0, -0.0),
        (f64::INFINITY, 0.0, -0.0),
    ];

    #[test]
    fn the_same_net_spread_keeps_the_cubic_falloff_to_the_bit() {
        let repulsion = Integrand::repulsion(&params());
        for (d, value, slope) in CUBIC_REPULSION {
            let (got, got_slope) = repulsion.at(d);
            assert_eq!(
                (got.to_bits(), got_slope.to_bits()),
                (value.to_bits(), slope.to_bits()),
                "at {d}: {got}, {got_slope}"
            );
        }
    }

    #[test]
    fn the_attraction_vanishes_at_its_range_and_is_linear_inside_the_limit() {
        let attraction = Attraction::new(&params());
        assert_eq!(attraction.at(3.0, 0.8), (0.0, 0.0));
        assert_eq!(attraction.at(4.0, 0.8), (0.0, 0.0));
        let (at_limit, slope) = attraction.at(0.8, 0.8);
        let (inside, inside_slope) = attraction.at(0.3, 0.8);
        assert_eq!(inside_slope, slope);
        assert!((inside - (at_limit - 0.5 * slope)).abs() < 1e-12);
        let off = Attraction {
            weight: 0.0,
            range: 3.0,
        };
        assert_eq!(off.at(0.5, 0.8), (0.0, 0.0));
    }

    #[test]
    fn the_attraction_s_slope_is_its_value_s_derivative() {
        let attraction = Attraction::new(&params());
        for r in [0.3, 0.81, 1.7, 2.99] {
            let numeric = central_slope(|x| attraction.at(x, 0.8).0, r);
            let slope = attraction.at(r, 0.8).1;
            assert!((numeric - slope).abs() <= 1e-6 * slope.abs().max(1.0));
        }
    }
}
