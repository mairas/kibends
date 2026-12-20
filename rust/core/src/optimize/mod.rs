//! The optimizer's run loop: every chain, coupled section and moving via of
//! a run as one L-BFGS problem, given bursts until it settles.
//!
//! The energy of a problem (`problem`) is the sum of each chain's energy in
//! its static field plus the other chains on its layer, taken as one
//! function of every free vertex. The distance the obstacle terms take is
//! the smooth minimum over the obstacles near a point
//! (`field::smooth::smooth_minimum`), so where a quadrature point of one
//! chain sees another chain, the obstacle term's gradient also reaches, by
//! that chain's share, the two vertices of its edge nearest the point. The
//! checks take exact distances. Chains on different layers do not see each
//! other, but a run's every layer is one problem, and an outer iteration
//! (`advance`) gives it one burst until it has settled
//! (`state::State::step`): lay each chain out again at the spacing of the
//! level it runs at, simplified and its long edges split, and each section
//! so at the final spacing (`state`), run L-BFGS over every free
//! vertex without bounds (`Bursts`, `burst`), scaled by each variable's
//! stiffness (`layout`), its line searches taking no trial that enters a
//! clearance anew or deeper (`checks::Check::clearance_entered`), so that every state
//! a burst takes keeps the clearance its start keeps, and move back what
//! the checks reject after it, a section bent too tightly (`checks`).
//!
//! Copper of one net does not interact: a chain sees nothing of the chains,
//! tracks and vias of its net (`members::Members::seen`), and its static
//! field holds none of its net's copper, so chains of one net may come
//! close, overlap or cross. Nor do the tracks of a diff pair's two nets:
//! those may come close, overlap or cross too, and KiCad's DRC reports it
//! if they do. A selection that branches is split at each junction into
//! chains that end there, loose: those ends are one shared variable, and
//! the branches, of one net, do not see each other.
//!
//! A coupled section of a differential pair is a member of its layer's
//! problem as its centreline: its free vertices are variables, its energy
//! has the bend-radius hinge, and it keeps clear of the others as the diff
//! pair's outer extent, but for the chains of its two nets, which it
//! ignores and which ignore it, so that its fan-outs leave it freely. The
//! others see its two tracks, offset from the centreline at each
//! evaluation, so where the obstacle term pulls on a track's edge, the
//! gradient goes back through the offset to the centreline's vertices
//! (`pair_blocks::PairOffset::offset_pullback`). Besides the edge check, a
//! burst moves back what `polylines::SelfCheck` finds: a centreline newly
//! bent below its limit. A held member, such as a held section, is fully
//! pinned and never laid out again. A section the run would end bent too tightly
//! is held so within the run: its problem is built again with the section
//! as drawn and goes on from its best state, with what would come too close
//! to the section put back where it started (`state::State::go_on_from`).
//!
//! A moving via is two more variables, its centre. The ends of the chains
//! it joins are not variables of their own: each is the via's centre plus
//! its offset at the start, at every evaluation, so they keep their offsets
//! exactly and their gradient goes to the via. Its own obstacle terms are
//! described in `problem`. The layers that any moving via spans make one
//! problem, every member on them included, whether or not the vias' spans
//! overlap; a via sees only what lies on its layers, and two vias keep
//! their distance only where their spans overlap.
//!
//! A rigid body, a footprint's copper, moves by its pose, a translation
//! and a rotation, its variables (`layout`). Its copper is rigid members,
//! zero-width closed rings that its pose moves whole, and the chain ends
//! on its pads move with it as a via's do with the via; the rigid members
//! of one body do not see each other (`members::Members::seen`). Being of
//! no width, a ring sees only copper near its edge, so the checks also
//! keep what an outline did not hold from ending wholly inside it
//! (`outlines`). What only stops a ring, without repelling it
//! (`members::Rigid::stops`), holds each of its vertices as a moving via's
//! stops hold its centre: where zones of its net connect it, each vertex
//! stays inside them, or goes no further out than it started. Unless Allow
//! via in pad, a pad's outline and a via of its net, moving or standing
//! still, never newly overlap, judged as a moving via and a pad standing
//! still are, by area: one that starts overlapping goes no deeper
//! (`outlines`). A stop hinge with its wall at touching holds each pair
//! apart, as a moving via's stop term holds it from a pad standing still,
//! so that a body pulled onto a via of its net slides along it, a moving
//! via steps aside, and a pair that starts overlapping is pushed apart
//! (`outlines::PadStops`).
//!
//! When it stops
//! -------------
//! A problem settles after MAX_ABNORMAL_BURSTS abnormal bursts in a row; at a
//! level a descending coarser one handed over to, when its first burst ends
//! abnormally and moves nothing; at a coarse level with no via nor body,
//! once every chain is held; or, after any burst that ends normally and is not cut,
//! from a level's first on, when that burst moves nothing by
//! `settled_change` and moves nothing back, when its lowest energy levels
//! off against the run's decrease (`state::levelled_off`, over the level's
//! last `state::LEVEL_WINDOW` bursts or all of them while it has run
//! fewer), or when its lowest energy and its tracks' length stall over
//! `stall_window` bursts, the energy by a tolerance for each unit of the
//! moving members' and vias' summed weight
//! (`problem::Problem::stall_weight`), and the length, each track's times
//! its member's weight, by one (`stalled`); every weight is 1 unless the
//! problem is weighed by width (`problem::Problem::weigh_by_width`).
//! Levelling off and stalling both settle a level only once it has run
//! `state::LEVEL_WINDOW` bursts, or before that on a burst L-BFGS ended by
//! its own convergence (gradient or decrease) with nothing moved back.
//! At a coarse level any of
//! these hands over to the next level instead (`state`), so only the final
//! level gives up. The settle threshold and
//! the energy's tolerance hold per member, so that a problem and far-apart
//! copies of it stall together. Members that have settled still add their
//! tolerance, so one still gaining energy while its length grows may stop
//! sooner beside them. The run converges when the problem has settled, not
//! on abnormal bursts, and otherwise stops at the iteration
//! cap, counted at each level (`advance`),
//! or at the time limit, which ends the running burst before its next
//! line-search trial, at its last accepted point (`burst`), or a step
//! before its burst (`state::State::step`); a cut burst's
//! state goes through the checks and the
//! guard as any, and it settles nothing. The run reports whether the
//! problem owes a burst at its level (`Notice::Owing`,
//! `state::State::owes_burst`), so that the caller's time limit lets
//! those bursts reach an iteration: each burst tells its stop whether it
//! has accepted one (`burst::Stop`). At the time limit or the cap the
//! caller may hand the problem, if still before the final level, over to
//! its next level, as if it had settled there (`state::State::hand_over`),
//! and advance again, so that a time limit and the cap count once for each
//! level and every level the problem is handed to runs a burst, given a
//! cap of at least one. The problem keeps its best state
//! either way. A run where the problem settled without moving anything had
//! nothing to do.

pub mod checks;
pub mod layout;
pub mod outlines;
pub mod problem;
pub mod state;

use crate::burst;
use crate::numeric::python_max;
use checks::{Check, Round};
use problem::{Lookups, Objective};
use state::State;

/// After this many abnormal L-BFGS ends in a row a problem counts as
/// settled and keeps what its bursts reached.
pub const MAX_ABNORMAL_BURSTS: u32 = 3;

/// A run whose steps change no shape by more than this, KiCad's 1 nm grid,
/// mm, has nothing to do, however its stop rules are set.
pub const NOTHING_MOVED: f64 = 1e-6;

/// Depth inside the clearance, mm, that the violation guard ignores as
/// float noise: a track routed at exactly the clearance splits into
/// vertices about 1e-15 mm inside. Far below KiCad's 1 nm coordinate step.
pub const INSIDE_TOLERANCE: f64 = 1e-7;

/// How much deeper than at the start something already inside may measure
/// without going deeper, mm: round-off in measuring a shape that moved
/// along what it is inside, such as an edge sliding inside a clearance, up
/// to about 1e-16 mm. A thousandth of KiCad's 1 nm coordinate step.
pub const DEEPER_ROUND_OFF: f64 = 1e-9;

/// A chain end: its first point or its last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    First,
    Last,
}

impl End {
    /// The end's index in a polyline of `len` vertices.
    pub fn of(self, len: usize) -> usize {
        match self {
            End::First => 0,
            End::Last => len - 1,
        }
    }
}

/// The most coarse spacings a run's schedule may hold before its final
/// spacing.
pub const MAX_COARSE_LEVELS: usize = 7;

/// The coarse spacings a problem runs at before its final spacing, mm,
/// coarsest first; `Default` holds none, while the CLI and
/// `kibends.bursts` default to 1.6 and 0.4. Held in a fixed array so that
/// `Settings` stays `Copy`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoarseSpacings {
    values: [f64; MAX_COARSE_LEVELS],
    count: usize,
}

impl CoarseSpacings {
    /// `spacings`, or None if there are more than `MAX_COARSE_LEVELS`.
    pub fn new(spacings: &[f64]) -> Option<Self> {
        let count = spacings.len();
        if count > MAX_COARSE_LEVELS {
            return None;
        }
        let mut values = [0.0; MAX_COARSE_LEVELS];
        values[..count].copy_from_slice(spacings);
        Some(Self { values, count })
    }

    /// The spacings, coarsest first.
    pub fn as_slice(&self) -> &[f64] {
        &self.values[..self.count]
    }
}

/// What the run loop and a problem's bursts take of the optimizer's
/// settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The longest edge between a chain's vertices at the final level, mm.
    pub spacing: f64,
    /// The levels a problem runs at before the final spacing.
    pub coarse: CoarseSpacings,
    /// A problem whose burst moves no shape and no via's centre by this
    /// much, mm, settles.
    pub settled_change: f64,
    pub stall_window: usize,
    pub stall_tolerance: f64,
    pub burst: burst::Settings,
}

/// The energy of a problem was not finite: its members' value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NotFinite(pub f64);

/// Whether a problem whose moving members and vias weigh `weight` in sum
/// has stalled: over `stall_window` bursts its lowest energy fell by no
/// more than `stall_tolerance` for each unit of that weight, and its
/// tracks' summed `lengths`, each weighted as its energy is, by no more
/// than one tolerance.
/// With every weight 1 (`problem::Problem::weigh_by_width`) the weight is
/// the count of moving members and vias.
///
/// The energy side counts per member and via, so that a problem and two
/// far-apart copies of it stall together on it. Moving vias that repel
/// each other, such as a selected grid of stitching vias, settle on a
/// shallow energy: once they have made way for the routes they creep on by
/// tens of micrometres a burst while the energy keeps falling by about a
/// micrometre a burst, and their share of the tolerance trades that small
/// gain away. The length side keeps that share from stopping routes that
/// still get shorter as the vias spread, and holds for the whole problem:
/// per member, it let a stitched plane's routes end 17 µm longer. So two
/// copies of a problem may run longer than one; optimized together they
/// may also settle a burst sooner, since their joint steps differ, and end
/// within micrometres of it (the tent: 6 bursts against 7, about 2 µm
/// longer).
/// Measured in https://github.com/mairas/kibends/issues/138 and
/// https://github.com/mairas/kibends/issues/114.
pub fn stalled(lowest: &[f64], lengths: &[f64], settings: &Settings, weight: f64) -> bool {
    let window = settings.stall_window;
    if lowest.len() <= window {
        return false;
    }
    let gain = lowest[lowest.len() - 1 - window] - lowest[lowest.len() - 1];
    let shortened = lengths[lengths.len() - 1 - window] - lengths[lengths.len() - 1];
    gain <= settings.stall_tolerance * weight && shortened <= settings.stall_tolerance
}

/// What one burst cost and moved, for the run's caller to log.
#[derive(Clone, Debug, PartialEq)]
pub struct BurstReport {
    /// The level of the schedule it ran at (`state::Shared::spacing_at`).
    pub level: usize,
    pub iterations: u64,
    pub evaluations: u64,
    /// Seconds the evaluations took.
    pub evaluating: f64,
    /// Seconds the rest of the step took: L-BFGS's own work, laying the
    /// shapes out and the checks.
    pub rest: f64,
    /// What L-BFGS says ended it; empty for a burst that did not run it.
    pub message: String,
    /// The lowest energy the problem's bursts have reached, and its
    /// tracks' summed length after this one, unweighted.
    pub lowest: f64,
    pub length: f64,
    /// The problem's free members, and each one's length and shape change
    /// in the burst.
    pub members: Vec<usize>,
    pub lengths: Vec<f64>,
    pub changes: Vec<f64>,
}

/// What the run tells its caller as it goes.
#[derive(Clone, Debug, PartialEq)]
pub enum Notice {
    /// L-BFGS ended a burst of the problem abnormally, `streak` in a row.
    Abnormal {
        streak: u32,
    },
    Burst(BurstReport),
    /// The problem enters `level` of a schedule with coarse levels: the
    /// coarsest before its first burst, each finer one, and the final one,
    /// as a coarser one hands over.
    Stage {
        level: usize,
    },
    /// Whether the problem owes a burst at its level
    /// (`state::State::owes_burst`): at the start of `advance` and after
    /// each step that changes it, so that the caller's time limit waits for
    /// the bursts owed.
    Owing {
        owing: bool,
    },
    /// After an outer iteration: its number, its largest change, and the
    /// problem's length and energy.
    Progress {
        iteration: u64,
        change: f64,
        length: f64,
        energy: f64,
    },
}

/// A burst as its runner reports it, its point after the check moved back
/// what crossed.
#[derive(Clone, Debug, PartialEq)]
pub struct Ran {
    pub point: Vec<f64>,
    pub abnormal: bool,
    pub iterations: u64,
    pub evaluations: u64,
    pub message: String,
    pub cut: bool,
    /// Whether L-BFGS ended it by its own convergence test, on the gradient
    /// or the decrease (`crate::burst::Burst::converged`).
    pub converged: bool,
    pub evaluating: f64,
}

/// What runs a problem's bursts: L-BFGS over `objective` from `start` with
/// the per-coordinate `scale`, its evaluations searching through
/// `lookups`, then `check`'s revert on the point it reached. Returns the
/// burst and the first round the check found, if it ran.
pub trait Bursts<E> {
    fn run(
        &mut self,
        objective: Objective,
        lookups: Lookups,
        start: Vec<f64>,
        scale: Vec<f64>,
        check: Check,
    ) -> Result<(Ran, Option<Round>), E>;
}

/// What the run asks whether to end: the caller's stop or time limit.
pub type Expired<'a, E> = dyn FnMut() -> Result<bool, E> + 'a;

/// Whether `expired`, if given, answers true.
pub(crate) fn asked<E>(expired: &mut Option<&mut Expired<'_, E>>) -> Result<bool, E> {
    expired.as_mut().map_or(Ok(false), |e| e())
}

/// How an `advance` ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The problem settled, not on abnormal bursts, and moved nothing.
    NothingToDo,
    /// The problem settled, not on abnormal bursts.
    Converged,
    /// The problem settled on abnormal bursts, or was given up on before.
    GaveUp,
    IterationCap,
    /// `expired` answered true.
    TimeLimit,
}

/// Outer iterations of `problem`, counted on from the run's `iteration`,
/// each giving it one burst unless it has settled, until it has settled,
/// `expired` answers true, asked after each step and within it
/// (`State::step`), or it has run `cap` at the level it runs at. The count
/// at a level starts at the call, which comes at a level's first entry, a
/// hand-over or a hold, and again when a step settles its level and enters
/// the next, so that a level settling in the iteration that reaches `cap`
/// leaves the next a full count. A first step's entry at the coarsest
/// level comes before its burst, which counts there. `gave_up` says the
/// problem was given up on before. After each outer iteration it reports
/// its progress.
pub fn advance<E: From<NotFinite>>(
    problem: &mut State,
    iteration: &mut u64,
    cap: u64,
    gave_up: bool,
    mut expired: Option<&mut Expired<'_, E>>,
    bursts: &mut dyn Bursts<E>,
    report: &mut dyn FnMut(Notice) -> Result<(), E>,
) -> Result<Outcome, E> {
    let mut owing = problem.owes_burst();
    report(Notice::Owing { owing })?;
    let mut at_level = 0;
    while at_level < cap {
        *iteration += 1;
        at_level += 1;
        let mut out_of_time = false;
        let mut change = 0.0;
        if !problem.settled {
            // Only a level settled and left raises the level from the one
            // the step bursts at, 0 for an unstarted problem, which stands
            // at the final level until its step enters level 0.
            let level = problem.bursting_level();
            let stepped = problem.step(expired.as_deref_mut(), bursts, report)?;
            if problem.level > level {
                at_level = 0;
            }
            if let Some(stepped) = stepped {
                change = python_max(change, stepped);
            }
            if problem.owes_burst() != owing {
                owing = !owing;
                report(Notice::Owing { owing })?;
            }
            out_of_time = stepped.is_none() || asked(&mut expired)?;
        }
        report(Notice::Progress {
            iteration: *iteration,
            change,
            length: problem.length(),
            energy: problem.energy,
        })?;
        if problem.settled {
            return Ok(if gave_up || problem.gave_up() {
                Outcome::GaveUp
            } else if !problem.moved {
                Outcome::NothingToDo
            } else {
                Outcome::Converged
            });
        }
        if out_of_time {
            return Ok(Outcome::TimeLimit);
        }
    }
    Ok(Outcome::IterationCap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        Settings {
            spacing: 0.1,
            coarse: CoarseSpacings::default(),
            settled_change: 0.005,
            stall_window: 3,
            stall_tolerance: 1e-3,
            burst: burst::Settings {
                max_iterations: 50,
                ftol: 1e-9,
                gtol: 1e-10,
            },
        }
    }

    #[test]
    fn coarse_spacings_hold_up_to_the_most_levels_in_order() {
        let most = [6.4, 3.2, 1.6, 0.8, 0.4, 0.2, 0.15];
        assert_eq!(CoarseSpacings::new(&most).unwrap().as_slice(), most);
        assert_eq!(CoarseSpacings::new(&[]).unwrap().as_slice(), &[] as &[f64]);
        assert_eq!(CoarseSpacings::new(&[]), Some(CoarseSpacings::default()));
        let too_many = [12.8, 6.4, 3.2, 1.6, 0.8, 0.4, 0.2, 0.15];
        assert_eq!(CoarseSpacings::new(&too_many), None);
    }

    #[test]
    fn a_problem_stalls_when_energy_and_length_stop_falling_over_the_window() {
        let s = settings();
        let flat = [10.0, 9.9998, 9.9996, 9.9995];
        assert!(!stalled(&flat[..3], &flat[..3], &s, 1.0));
        assert!(stalled(&flat, &flat, &s, 1.0));
        let falling = [10.0, 9.0, 8.0, 7.0];
        assert!(!stalled(&falling, &flat, &s, 1.0));
        // The energy's tolerance grows with the members and vias, the
        // length's does not.
        let slow = [10.0, 9.9992, 9.9985, 9.998];
        assert!(!stalled(&slow, &flat, &s, 1.0));
        assert!(stalled(&slow, &flat, &s, 3.0));
        assert!(!stalled(&flat, &slow, &s, 3.0));
    }

    #[test]
    fn the_energy_side_allows_a_tolerance_per_unit_of_summed_weight() {
        let s = settings();
        let flat = [10.0, 10.0, 10.0, 10.0];
        // A gain of 1.2 tolerances: past one unweighted member's share,
        // within a member weighing 1.5.
        let gain = [10.0, 9.9996, 9.9992, 9.9988];
        assert!(!stalled(&gain, &flat, &s, 1.0));
        assert!(stalled(&gain, &flat, &s, 1.5));
        // The length side stays one tolerance, whatever the weight.
        let shortening = [10.0, 9.9996, 9.9992, 9.9988];
        assert!(!stalled(&flat, &shortening, &s, 7.5));
    }
}
