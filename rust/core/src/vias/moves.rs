//! Moving vias in the optimizer: the chain ends they carry, the fields they
//! make and the distances they keep.
//!
//! The optimizer makes each moving via's centre a variable of its problem
//! and carries the chain ends it joins at their offsets from it: an end
//! joined off-centre stays where it overlaps the via's copper.
//!
//! A via and a chain are near when the chain is on a layer the via spans
//! and is of another net: each is then in the other's field. Copper of one
//! net does not interact, whether the chain ends at the via or not. On a
//! zone's layers a moving via keeps the zone's clearance from the chains
//! and vias moving with it. Copper of the two nets of a diff pair keeps
//! the pair's gap where its netclass sets one narrower than its clearance
//! (`rules::PairGap`).
//!
//! The walls of a moving footprint's hole, one on each copper layer
//! (`members::Wall`), are chains of no width to the vias too: a via sees a
//! hole once, on the first layer of it that it reaches, its ring kept the
//! hole clearance from it and its hole hole-to-hole
//! (`rules::via_wall_inflation`), as a moving via's field counts a hole
//! once. A plated hole of its own net only stops it, at hole-to-hole, as
//! one standing still does (`MovingVias::stops`).

use std::collections::{HashMap, HashSet};

use crate::field::build::{MovingVia, moving_via_obstacles};
use crate::field::chain::ChainField;
use crate::geometry::V2;
use crate::rules::{
    self, HoleRules, PairGap, Via, Zone, via_via_inflation, via_wall_inflation, zones_on,
};

/// A selected chain as the moving vias see it.
#[derive(Clone, Debug)]
pub struct Chain {
    pub net: String,
    /// The ordinal of its layer.
    pub layer: i32,
    pub width: f64,
    /// Its net's netclass clearance, mm.
    pub clearance: f64,
    pub first: V2,
    pub last: V2,
    /// For the wall of a moving footprint's hole, its hole; None for a
    /// chain, a section or a rigid outline of copper.
    pub wall: Option<Hole>,
}

/// The hole a wall walls: whether it is plated, and its number, which its
/// walls on the other layers share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hole {
    pub plated: bool,
    pub hole: usize,
}

/// A moving via: its netclass clearance, the zones it stays inside, and
/// the chain ends it carries, each a chain's index and whether it is the
/// chain's last point.
#[derive(Clone, Debug)]
pub struct Moving {
    pub via: Via,
    pub clearance: f64,
    pub zones: Vec<Zone>,
    pub ends: Vec<(usize, bool)>,
}

/// A chain end that moves with a via, and its offset from the via's
/// centre, kept as the via moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct End {
    pub chain: usize,
    pub last: bool,
    pub offset: V2,
}

/// The moving vias of a run, and the chains they move among.
pub struct MovingVias {
    chains: Vec<Chain>,
    vias: Vec<Moving>,
    ends: Vec<Vec<End>>,
    clearances: HashMap<String, f64>,
    chains_near: Vec<Vec<usize>>,
    /// Per via, the walls of its net's plated holes that only stop it.
    stopped_by: Vec<Vec<usize>>,
    vias_near: Vec<Vec<usize>>,
    holes: HoleRules,
    /// By net, the gap it keeps from the other net of its diff pair.
    pair_gaps: HashMap<String, f64>,
}

impl MovingVias {
    pub fn new(
        chains: Vec<Chain>,
        vias: Vec<Moving>,
        holes: HoleRules,
        pair_gaps: HashMap<String, f64>,
    ) -> Self {
        let ends = vias
            .iter()
            .map(|v| {
                v.ends
                    .iter()
                    .map(|&(chain, last)| {
                        let c = &chains[chain];
                        let at = if last { c.last } else { c.first };
                        End {
                            chain,
                            last,
                            offset: at - v.via.position,
                        }
                    })
                    .collect()
            })
            .collect();
        let mut clearances: HashMap<String, f64> = HashMap::new();
        for c in &chains {
            clearances.insert(c.net.clone(), c.clearance);
        }
        for v in &vias {
            clearances.insert(v.via.net.clone(), v.clearance);
        }
        let (chains_near, stopped_by): (Vec<Vec<usize>>, Vec<Vec<usize>>) =
            vias.iter().map(|v| near(&chains, &v.via)).unzip();
        let mut vias_near: Vec<Vec<usize>> = vec![Vec::new(); chains.len()];
        for (v, near) in chains_near.iter().enumerate() {
            for &i in near.iter().filter(|&&i| chains[i].wall.is_none()) {
                vias_near[i].push(v);
            }
        }
        Self {
            chains,
            vias,
            ends,
            clearances,
            chains_near,
            stopped_by,
            vias_near,
            holes,
            pair_gaps,
        }
    }

    pub fn via_count(&self) -> usize {
        self.vias.len()
    }

    pub fn chain_count(&self) -> usize {
        self.chains.len()
    }

    /// The chain ends via v carries.
    pub fn ends(&self, v: usize) -> &[End] {
        &self.ends[v]
    }

    fn clearance_of(&self, net: &str) -> f64 {
        self.clearances.get(net).copied().unwrap_or(f64::NAN)
    }

    fn pair_of(&self, net: &str) -> Option<PairGap> {
        PairGap::of(net, &self.pair_gaps)
    }

    /// The vias near chain i, at `positions`, as obstacles to it; None
    /// when none is one, as for a wall, which the vias see through their
    /// rings (`rings`).
    pub fn via_obstacles_for_chain(&self, i: usize, positions: &[V2]) -> Option<ChainField> {
        let chain = &self.chains[i];
        let placed: Vec<Via> = self.vias_near[i]
            .iter()
            .map(|&v| Via {
                position: positions[v],
                ..self.vias[v].via.clone()
            })
            .collect();
        let moving: Vec<MovingVia<'_>> = self.vias_near[i]
            .iter()
            .zip(&placed)
            .map(|(&v, via)| MovingVia {
                via,
                clearance: self.clearance_of(&via.net),
                zones: &self.vias[v].zones,
            })
            .collect();
        moving_via_obstacles(
            chain.layer,
            &chain.net,
            chain.width,
            chain.clearance,
            &moving,
            self.holes.hole_clearance,
            self.pair_of(&chain.net),
        )
    }

    /// The distance via v's centre keeps from via u's; None if no rule
    /// applies. It is the same as u's from v's, the larger of both vias'
    /// zone distances.
    pub fn apart(&self, v: usize, u: usize) -> Option<f64> {
        let (a, b) = (&self.vias[v], &self.vias[u]);
        via_via_inflation(
            &a.via,
            self.clearance_of(&a.via.net),
            &b.via,
            self.clearance_of(&b.via.net),
            self.holes,
            &a.zones,
            &b.zones,
            self.pair_of(&a.via.net),
        )
    }

    /// The chains near via v, in what it sees and seeing it, and how far
    /// each keeps its centreline from v's centre, by v's zones on that
    /// chain's layer.
    pub fn rings(&self, v: usize) -> Vec<(usize, f64)> {
        let moving = &self.vias[v];
        self.chains_near[v]
            .iter()
            .filter_map(|&i| {
                let chain = &self.chains[i];
                if let Some(wall) = chain.wall {
                    return via_wall_inflation(&moving.via, &chain.net, wall.plated, self.holes)
                        .map(|ring| (i, ring));
                }
                rules::via_chain_inflation(
                    &moving.via,
                    self.clearance_of(&moving.via.net),
                    rules::Track {
                        net: &chain.net,
                        width: chain.width,
                        clearance: chain.clearance,
                    },
                    self.holes.hole_clearance,
                    &zones_on(&moving.zones, &[chain.layer]),
                    self.pair_of(&moving.via.net),
                )
                .map(|ring| (i, ring))
            })
            .collect()
    }

    /// The walls of the plated holes of via v's net it reaches, each once,
    /// that only stop it, and how far each keeps from its centre:
    /// hole-to-hole.
    pub fn stops(&self, v: usize) -> Vec<(usize, f64)> {
        let via = &self.vias[v].via;
        self.stopped_by[v]
            .iter()
            .filter_map(|&i| {
                via_wall_inflation(via, &self.chains[i].net, true, self.holes).map(|d| (i, d))
            })
            .collect()
    }
}

/// The chains `via` sees, and the walls that only stop it, ascending: the
/// chains of other nets on a layer it spans, and of each hole's walls the
/// first on such a layer, a stop where its hole is a plated one of its
/// net.
fn near(chains: &[Chain], via: &Via) -> (Vec<usize>, Vec<usize>) {
    let mut seen = Vec::new();
    let mut stopped = Vec::new();
    let mut holes: HashSet<usize> = HashSet::new();
    for (i, chain) in chains.iter().enumerate() {
        if !via.reaches(chain.layer) {
            continue;
        }
        match chain.wall {
            None if chain.net != via.net => seen.push(i),
            None => {}
            Some(wall) if holes.insert(wall.hole) => {
                if wall.plated && chain.net == via.net {
                    stopped.push(i);
                } else {
                    seen.push(i);
                }
            }
            Some(_) => {}
        }
    }
    (seen, stopped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Field;
    use crate::rules::{HOLE_CLEARANCE, HOLE_TO_HOLE, Span};

    fn chain(net: &str, layer: i32) -> Chain {
        Chain {
            net: net.into(),
            layer,
            width: 0.2,
            clearance: 0.2,
            first: V2::new(0.0, 0.0),
            last: V2::new(5.0, 0.1),
            wall: None,
        }
    }

    fn moving(net: &str, at: V2, ends: Vec<(usize, bool)>) -> Moving {
        Moving {
            via: Via {
                id: net.into(),
                net: net.into(),
                position: at,
                diameter: 0.6,
                drill: 0.3,
                span: Span { low: 0, high: 2 },
            },
            clearance: 0.2,
            zones: Vec::new(),
            ends,
        }
    }

    fn vias() -> MovingVias {
        MovingVias::new(
            vec![chain("SIG", 0), chain("GND", 0), chain("SIG", 31)],
            vec![
                moving("SIG", V2::new(5.0, 0.0), vec![(0, true)]),
                moving("GND", V2::new(2.0, 2.0), vec![]),
            ],
            HoleRules {
                hole_clearance: HOLE_CLEARANCE,
                hole_to_hole: HOLE_TO_HOLE,
            },
            HashMap::new(),
        )
    }

    #[test]
    fn each_chain_is_near_the_vias_it_is_near_ascending() {
        const NETS: usize = 3;
        const LAYERS: i32 = 4;
        const CHAINS: usize = 60;
        const VIAS: usize = 40;
        // Coprime to CHAINS, so the vias take their nets from chains all
        // over.
        const NET_STEP: usize = 7;
        let mut random = crate::testing::Random(0x2545_f491_4f6c_dd1d);
        let mut net = || format!("N{}", random.below(NETS));
        let names: Vec<String> = (0..CHAINS).map(|_| net()).collect();
        let chains: Vec<Chain> = names
            .iter()
            .enumerate()
            .map(|(k, n)| chain(n, k as i32 % LAYERS))
            .collect();
        let vias: Vec<Moving> = (0..VIAS)
            .map(|k| {
                let mut via = moving(&names[(NET_STEP * k) % CHAINS], V2::new(0.0, 0.0), vec![]);
                let low = k as i32 % LAYERS;
                via.via.span = Span {
                    low,
                    high: low + (k as i32 / LAYERS) % LAYERS,
                };
                via
            })
            .collect();
        let found = MovingVias::new(
            chains,
            vias,
            HoleRules {
                hole_clearance: HOLE_CLEARANCE,
                hole_to_hole: HOLE_TO_HOLE,
            },
            HashMap::new(),
        );
        let expected: Vec<Vec<usize>> = (0..found.chain_count())
            .map(|i| {
                (0..found.via_count())
                    .filter(|&v| found.chains_near[v].contains(&i))
                    .collect()
            })
            .collect();
        assert!(expected.iter().any(|v| v.len() > 1));
        assert_eq!(found.vias_near, expected);
    }

    #[test]
    fn a_via_sees_each_hole_once_and_its_net_s_plated_holes_as_stops() {
        let wall = |net: &str, layer: i32, plated: bool, hole: usize| Chain {
            width: 0.0,
            clearance: HOLE_CLEARANCE,
            wall: Some(Hole { plated, hole }),
            ..chain(net, layer)
        };
        let chains = vec![
            wall("GND", 0, true, 0),
            wall("GND", 1, true, 0),
            wall("SIG", 0, true, 1),
            wall("SIG", 1, true, 1),
            wall("<hole>", 1, false, 2),
            chain("GND", 1),
        ];
        let through = moving("SIG", V2::new(0.0, 0.0), vec![]);
        let mut blind = moving("SIG", V2::new(3.0, 0.0), vec![]);
        blind.via.span = Span { low: 1, high: 2 };
        let holes = HoleRules {
            hole_clearance: HOLE_CLEARANCE,
            hole_to_hole: HOLE_TO_HOLE,
        };
        let vias = MovingVias::new(chains, vec![through, blind], holes, HashMap::new());
        let ring = (0.3 + HOLE_CLEARANCE).max(0.15 + HOLE_TO_HOLE);
        let hole = 0.15 + HOLE_TO_HOLE;
        // On the first layer of each hole it reaches, the track as before.
        assert_eq!(
            vias.rings(0),
            vec![(0, ring), (4, ring), (5, 0.1 + 0.2 + 0.3)]
        );
        assert_eq!(
            vias.rings(1),
            vec![(1, ring), (4, ring), (5, 0.1 + 0.2 + 0.3)]
        );
        assert_eq!(vias.stops(0), vec![(2, hole)]);
        assert_eq!(vias.stops(1), vec![(3, hole)]);
    }

    #[test]
    fn ends_keep_their_offsets() {
        let vias = vias();
        let end = vias.ends(0)[0];
        assert_eq!((end.chain, end.last), (0, true));
        assert_eq!(end.offset, V2::new(5.0, 0.1) - V2::new(5.0, 0.0));
    }

    #[test]
    fn a_via_is_near_chains_of_other_nets_on_its_layers() {
        let vias = vias();
        assert_eq!(
            vias.rings(0).iter().map(|r| r.0).collect::<Vec<_>>(),
            vec![1]
        );
        assert_eq!(vias.rings(1)[0], (0, 0.1 + 0.2 + 0.3));
        let at = [V2::new(5.0, 0.0), V2::new(1.0, 1.0)];
        let field = vias.via_obstacles_for_chain(0, &at).unwrap();
        let (d, _) = field.signed_distance(&[V2::new(1.0, 1.0)], f64::INFINITY);
        assert!((d[0] + 0.6).abs() < 1e-12);
        assert!(vias.via_obstacles_for_chain(2, &at).is_none());
        assert_eq!(vias.apart(0, 1), Some(0.3 + 0.2 + 0.3));
    }
}
