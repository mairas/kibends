//! The clearance rules and the static fields' builders as Python sees
//! them (`kibends_core::rules`, `kibends_core::field::build`): vias,
//! zones and a layer's copper read from the snapshot into plain records,
//! the board's items a run's fields share, and the builders.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use crate::arrays::{BoolArg, IntpArg, flags_of, floats_of, points_of, same_lengths};
use crate::field::{Obstacles, Shapes};
use crate::fields::ChainField;
use kibends_core::field::build::{self, Layer, MovingVia, PairTrack, ViaRules};
use kibends_core::geometry::{Shape, V2};
use kibends_core::rules::{self, HoleRules, PairGap, Span};

/// A via, as the rules take it: its id, net, centre, ring diameter and
/// drill, and the span of its drill as copper layer ordinals.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "kibends._core")]
pub struct Via {
    pub(crate) inner: rules::Via,
}

#[gen_stub_pymethods]
#[pymethods]
impl Via {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        id: String,
        net: String,
        x: f64,
        y: f64,
        diameter: f64,
        drill: f64,
        low: i32,
        high: i32,
    ) -> Self {
        Self {
            inner: rules::Via {
                id,
                net,
                position: V2::new(x, y),
                diameter,
                drill,
                span: Span { low, high },
            },
        }
    }
}

/// A zone a via stays inside, as the rules take it: its clearance to other
/// nets' copper, the margin the via's centre keeps inside it, and the
/// ordinals of the layers on which it reaches the via's ring.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "kibends._core")]
pub struct Zone {
    pub(crate) inner: rules::Zone,
}

#[gen_stub_pymethods]
#[pymethods]
impl Zone {
    #[new]
    fn new(clearance: f64, margin: f64, layers: Vec<i32>) -> Self {
        Self {
            inner: rules::Zone {
                clearance,
                margin,
                layers,
            },
        }
    }
}

pub(crate) fn zones_of(zones: &[PyRef<'_, Zone>]) -> Vec<rules::Zone> {
    zones.iter().map(|z| z.inner.clone()).collect()
}

/// The copper of one layer as the builders take it
/// (`kibends_core::field::build::Layer`).
#[gen_stub_pyclass]
#[pyclass(frozen, module = "kibends._core")]
pub struct BoardLayer {
    inner: Arc<Layer>,
}

/// The shapes of `shapes`, one per item of `count` items.
fn shapes_of(shapes: &Shapes, count: usize) -> PyResult<Vec<Shape>> {
    same_lengths(&[shapes.shapes.len(), count])?;
    Ok(shapes.shapes.clone())
}

#[gen_stub_pymethods]
#[pymethods]
impl BoardLayer {
    /// The layer `name` of `ordinal`: its pads, each with its id, net,
    /// position, drill, slot (`build::Pad`), whether plated, clearance override (NaN for none)
    /// and the index of its copper among `pad_shapes`, -1 for none; its
    /// tracks' nets, widths and centrelines; its vias; its graphics' ids,
    /// nets and shapes; its keepouts of tracks and of vias; the board outline,
    /// None if Edge.Cuts is not closed; the netclass clearance per net,
    /// `default_clearance` for any other; and by net, the gap it keeps from
    /// the other net of its diff pair (`rules::PairGap`).
    #[new]
    #[pyo3(signature = (
        name, ordinal, pad_ids, pad_nets, pad_positions, pad_drills, pad_slots, pad_plated,
        pad_overrides, pad_shape_of, pad_shapes, track_nets, track_widths,
        track_shapes, vias, graphic_ids, graphic_nets, graphic_shapes, track_keepouts,
        via_keepouts, outline, clearances, default_clearance, pair_gaps,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: String,
        ordinal: i32,
        pad_ids: Vec<String>,
        pad_nets: Vec<String>,
        pad_positions: PyReadonlyArray2<'_, f64>,
        pad_drills: PyReadonlyArray1<'_, f64>,
        pad_slots: PyReadonlyArray2<'_, f64>,
        pad_plated: BoolArg<'_>,
        pad_overrides: PyReadonlyArray1<'_, f64>,
        pad_shape_of: IntpArg<'_>,
        pad_shapes: PyRef<'_, Shapes>,
        track_nets: Vec<String>,
        track_widths: PyReadonlyArray1<'_, f64>,
        track_shapes: PyRef<'_, Shapes>,
        vias: Vec<PyRef<'_, Via>>,
        graphic_ids: Vec<String>,
        graphic_nets: Vec<String>,
        graphic_shapes: PyRef<'_, Shapes>,
        track_keepouts: PyRef<'_, Shapes>,
        via_keepouts: PyRef<'_, Shapes>,
        outline: Option<PyRef<'_, Shapes>>,
        clearances: HashMap<String, f64>,
        default_clearance: f64,
        pair_gaps: HashMap<String, f64>,
    ) -> PyResult<Self> {
        let positions = points_of(&pad_positions)?;
        let drills = floats_of(&pad_drills);
        let slots = points_of(&pad_slots)?;
        let plated = flags_of(&pad_plated);
        let overrides = floats_of(&pad_overrides);
        let shape_of = pad_shape_of.0.as_array().to_vec();
        same_lengths(&[
            pad_ids.len(),
            pad_nets.len(),
            positions.len(),
            drills.len(),
            slots.len(),
            plated.len(),
            overrides.len(),
            shape_of.len(),
        ])?;
        let shape = |k: isize| -> PyResult<Option<Shape>> {
            if k < 0 {
                return Ok(None);
            }
            usize::try_from(k)
                .ok()
                .and_then(|k| pad_shapes.shapes.get(k))
                .cloned()
                .map(Some)
                .ok_or_else(|| PyValueError::new_err("a pad's shape index is out of range"))
        };
        let pads = pad_ids
            .into_iter()
            .zip(pad_nets)
            .enumerate()
            .map(|(k, (id, net))| {
                Ok(build::Pad {
                    id,
                    net,
                    position: positions[k],
                    drill: drills[k],
                    slot: slots[k],
                    plated: plated[k],
                    shape: shape(shape_of[k])?,
                    clearance_override: (!overrides[k].is_nan()).then_some(overrides[k]),
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let widths = floats_of(&track_widths);
        same_lengths(&[track_nets.len(), widths.len()])?;
        let tracks = track_nets
            .into_iter()
            .zip(widths)
            .zip(shapes_of(&track_shapes, track_shapes.shapes.len())?)
            .map(|((net, width), centreline)| build::Track {
                net,
                width,
                centreline,
            })
            .collect::<Vec<_>>();
        if tracks.len() != track_shapes.shapes.len() {
            return Err(PyValueError::new_err("one centreline per track"));
        }
        same_lengths(&[graphic_ids.len(), graphic_nets.len()])?;
        let graphics: Vec<build::Graphic> = graphic_ids
            .into_iter()
            .zip(&graphic_nets)
            .zip(shapes_of(&graphic_shapes, graphic_nets.len())?)
            .map(|((id, net), shape)| build::Graphic {
                id,
                net: net.clone(),
                shape,
            })
            .collect();
        let outline = match outline {
            None => None,
            Some(o) => match o.shapes.as_slice() {
                [one] => Some(one.clone()),
                _ => return Err(PyValueError::new_err("the outline must be one shape")),
            },
        };
        Ok(Self {
            inner: Arc::new(Layer {
                name,
                ordinal,
                pads,
                tracks,
                vias: vias.iter().map(|v| v.inner.clone()).collect(),
                graphics,
                track_keepouts: track_keepouts.shapes.clone(),
                via_keepouts: via_keepouts.shapes.clone(),
                outline,
                clearances,
                default_clearance,
                pair_gaps,
            }),
        })
    }

    /// Whether the layer has the board outline: Edge.Cuts is closed.
    #[getter]
    fn has_outline(&self) -> bool {
        self.inner.outline.is_some()
    }
}

/// The board's layers' items as a run's fields share them, without the
/// vias, pads and graphics whose ids are in `moving`
/// (`kibends_core::field::build::BoardItems`).
#[gen_stub_pyclass]
#[pyclass(frozen, module = "kibends._core")]
pub struct BoardItems {
    inner: Arc<build::BoardItems>,
}

#[gen_stub_pymethods]
#[pymethods]
impl BoardItems {
    #[new]
    fn new(layers: Vec<PyRef<'_, BoardLayer>>, moving: Vec<String>) -> Self {
        Self {
            inner: Arc::new(build::BoardItems::new(
                layers.iter().map(|l| l.inner.clone()).collect(),
                moving.into_iter().collect(),
            )),
        }
    }
}

impl BoardItems {
    /// The index of a layer of the board, checked.
    fn layer(&self, layer: usize) -> PyResult<usize> {
        if layer < self.inner.layers().len() {
            Ok(layer)
        } else {
            Err(PyValueError::new_err(
                "the board has no layer of that index",
            ))
        }
    }
}

/// Obstacles for a track of `net` and `width` mm on the board's layer of
/// index `layer`, but the moving vias
/// (`kibends_core::field::build::chain_obstacles`).
#[gen_stub_pyfunction]
#[pyfunction]
fn build_obstacles(
    py: Python<'_>,
    board: PyRef<'_, BoardItems>,
    layer: usize,
    net: &str,
    width: f64,
    edge_clearance: f64,
    hole_clearance: f64,
) -> PyResult<Obstacles> {
    let field = build::chain_obstacles(
        &board.inner,
        board.layer(layer)?,
        net,
        width,
        edge_clearance,
        hole_clearance,
    );
    Obstacles::of(py, field)
}

/// Obstacles for a rigid outline of a footprint's copper, of `net`, on the
/// board's layer of index `layer`, keeping its pad's own `clearance`, None
/// for its netclass's and its pair's gap, but the moving copper
/// (`kibends_core::field::build::rigid_obstacles`).
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (board, layer, net, clearance, edge_clearance, hole_clearance))]
fn build_rigid_obstacles(
    py: Python<'_>,
    board: PyRef<'_, BoardItems>,
    layer: usize,
    net: &str,
    clearance: Option<f64>,
    edge_clearance: f64,
    hole_clearance: f64,
) -> PyResult<Obstacles> {
    let field = build::rigid_obstacles(
        &board.inner,
        board.layer(layer)?,
        net,
        clearance,
        edge_clearance,
        hole_clearance,
    );
    Obstacles::of(py, field)
}

/// What only stops a rigid outline of `net` on the board's layer of index
/// `layer`: the rings of its net's vias standing still; None if nothing
/// does (`kibends_core::field::build::rigid_stops`).
#[gen_stub_pyfunction]
#[pyfunction]
fn build_rigid_stops(
    py: Python<'_>,
    board: PyRef<'_, BoardItems>,
    layer: usize,
    net: &str,
) -> PyResult<Option<Obstacles>> {
    build::rigid_stops(&board.inner, board.layer(layer)?, net)
        .map(|field| Obstacles::of(py, field))
        .transpose()
}

/// Obstacles for the wall of a moving footprint's hole of `net`, plated
/// or not, on the board's layer of index `layer`, with `holes` the board's
/// holes, but those of its net that only stop a plated one
/// (`kibends_core::field::build::wall_obstacles`).
#[gen_stub_pyfunction]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn build_wall_obstacles(
    py: Python<'_>,
    board: PyRef<'_, BoardItems>,
    layer: usize,
    net: &str,
    plated: bool,
    holes: bool,
    hole_clearance: f64,
    hole_to_hole: f64,
) -> PyResult<Obstacles> {
    let rules = HoleRules {
        hole_clearance,
        hole_to_hole,
    };
    let field = build::wall_obstacles(&board.inner, board.layer(layer)?, net, plated, holes, rules);
    Obstacles::of(py, field)
}

/// What only stops the wall of a moving footprint's plated hole of `net`,
/// counted on the board's layer of index `layer`: its net's plated holes;
/// None if nothing does (`kibends_core::field::build::wall_stops`).
#[gen_stub_pyfunction]
#[pyfunction]
fn build_wall_stops(
    py: Python<'_>,
    board: PyRef<'_, BoardItems>,
    layer: usize,
    net: &str,
    hole_clearance: f64,
    hole_to_hole: f64,
) -> PyResult<Option<Obstacles>> {
    let rules = HoleRules {
        hole_clearance,
        hole_to_hole,
    };
    build::wall_stops(&board.inner, board.layer(layer)?, net, rules)
        .map(|field| Obstacles::of(py, field))
        .transpose()
}

/// Obstacles for the centreline of a coupled section of a differential
/// pair on the board's layer of index `layer`, its tracks of `width`,
/// `gap` mm apart, of nets `a_net` and `b_net` at `a_points` and
/// `b_points`, but the moving vias
/// (`kibends_core::field::build::pair_obstacles`).
#[gen_stub_pyfunction]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn build_pair_obstacles(
    py: Python<'_>,
    board: PyRef<'_, BoardItems>,
    layer: usize,
    a_net: &str,
    a_points: PyReadonlyArray2<'_, f64>,
    b_net: &str,
    b_points: PyReadonlyArray2<'_, f64>,
    width: f64,
    gap: f64,
    edge_clearance: f64,
    hole_clearance: f64,
) -> PyResult<Obstacles> {
    let a = points_of(&a_points)?;
    let b = points_of(&b_points)?;
    let field = build::pair_obstacles(
        &board.inner,
        board.layer(layer)?,
        PairTrack {
            net: a_net,
            points: &a,
        },
        PairTrack {
            net: b_net,
            points: &b,
        },
        width,
        gap,
        edge_clearance,
        hole_clearance,
    );
    Obstacles::of(py, field)
}

fn ids(ids: &[String]) -> HashSet<&str> {
    ids.iter().map(String::as_str).collect()
}

/// A moving via's field over the board's layers it spans, and the vias
/// whose ids are in `split` apart, None if none is one
/// (`kibends_core::field::build::via_obstacles`).
#[gen_stub_pyfunction]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn split_via_obstacles(
    py: Python<'_>,
    board: PyRef<'_, BoardItems>,
    via: PyRef<'_, Via>,
    split: Vec<String>,
    edge_clearance: f64,
    hole_clearance: f64,
    hole_to_hole: f64,
    zones: Vec<PyRef<'_, Zone>>,
) -> PyResult<(Obstacles, Option<Obstacles>)> {
    let fields = build::via_obstacles(
        &board.inner,
        &via.inner,
        &ids(&split),
        ViaRules {
            edge_clearance,
            holes: HoleRules {
                hole_clearance,
                hole_to_hole,
            },
        },
        &zones_of(&zones),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        Obstacles::of(py, fields.field)?,
        fields.split.map(|s| Obstacles::of(py, s)).transpose()?,
    ))
}

/// What of `via`'s net on the board's layers it spans stops it: its pads
/// and holes, and its vias, each None if none is one
/// (`kibends_core::field::build::own_net_stops`).
#[gen_stub_pyfunction]
#[pyfunction]
fn own_net_stops(
    py: Python<'_>,
    board: PyRef<'_, BoardItems>,
    via: PyRef<'_, Via>,
    hole_clearance: f64,
    hole_to_hole: f64,
    allow_via_in_pad: bool,
) -> PyResult<(Option<Obstacles>, Option<ChainField>)> {
    let stops = build::own_net_stops(
        &board.inner,
        &via.inner,
        HoleRules {
            hole_clearance,
            hole_to_hole,
        },
        allow_via_in_pad,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        stops.items.map(|s| Obstacles::of(py, s)).transpose()?,
        stops.vias.map(|v| ChainField { inner: Arc::new(v) }),
    ))
}

/// `vias`, at their positions, as obstacles to a track of `net`, `width`
/// and netclass `clearance` on the layer of `ordinal`, or None if none is
/// one; `clearances` and `zones` give each via's netclass clearance and
/// the zones it stays inside, and `pair_gaps` by net the gap it keeps from
/// the other net of its diff pair
/// (`kibends_core::field::build::moving_via_obstacles`).
#[gen_stub_pyfunction]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn moving_via_obstacles(
    ordinal: i32,
    net: &str,
    width: f64,
    clearance: f64,
    vias: Vec<PyRef<'_, Via>>,
    clearances: Vec<f64>,
    hole_clearance: f64,
    zones: Vec<Vec<PyRef<'_, Zone>>>,
    pair_gaps: HashMap<String, f64>,
) -> PyResult<Option<ChainField>> {
    same_lengths(&[vias.len(), clearances.len(), zones.len()])?;
    let zones: Vec<Vec<rules::Zone>> = zones.iter().map(|z| zones_of(z)).collect();
    let moving: Vec<MovingVia<'_>> = vias
        .iter()
        .zip(clearances)
        .zip(&zones)
        .map(|((v, clearance), zones)| MovingVia {
            via: &v.inner,
            clearance,
            zones,
        })
        .collect();
    Ok(build::moving_via_obstacles(
        ordinal,
        net,
        width,
        clearance,
        &moving,
        hole_clearance,
        PairGap::of(net, &pair_gaps),
    )
    .map(|field| ChainField {
        inner: Arc::new(field),
    }))
}

/// The distance `via`'s centre keeps from `other`'s, None if no rule
/// applies, with `pair_gaps` by net the gap a net keeps from the other net
/// of its diff pair (`kibends_core::rules::via_via_inflation`).
#[gen_stub_pyfunction]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn via_via_inflation(
    via: PyRef<'_, Via>,
    clearance: f64,
    other: PyRef<'_, Via>,
    other_clearance: f64,
    hole_clearance: f64,
    hole_to_hole: f64,
    zones: Vec<PyRef<'_, Zone>>,
    other_zones: Vec<PyRef<'_, Zone>>,
    pair_gaps: HashMap<String, f64>,
) -> Option<f64> {
    rules::via_via_inflation(
        &via.inner,
        clearance,
        &other.inner,
        other_clearance,
        HoleRules {
            hole_clearance,
            hole_to_hole,
        },
        &zones_of(&zones),
        &zones_of(&other_zones),
        PairGap::of(&via.inner.net, &pair_gaps),
    )
}

/// The distance `via`'s centre keeps from the centreline of a chain of
/// `net`, `width` and netclass `chain_clearance`, None for a chain of its
/// net, with `pair_gaps` by net the gap a net keeps from the other net of
/// its diff pair (`kibends_core::rules::via_chain_inflation`).
#[gen_stub_pyfunction]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn via_chain_inflation(
    via: PyRef<'_, Via>,
    clearance: f64,
    net: &str,
    width: f64,
    chain_clearance: f64,
    hole_clearance: f64,
    zones: Vec<PyRef<'_, Zone>>,
    pair_gaps: HashMap<String, f64>,
) -> Option<f64> {
    rules::via_chain_inflation(
        &via.inner,
        clearance,
        rules::Track {
            net,
            width,
            clearance: chain_clearance,
        },
        hole_clearance,
        &zones_of(&zones),
        PairGap::of(&via.inner.net, &pair_gaps),
    )
}

/// The distance `via`'s centre keeps from the wall of a moving footprint's
/// hole of `net`, plated or not (`kibends_core::rules::via_wall_inflation`).
#[gen_stub_pyfunction]
#[pyfunction]
fn via_wall_inflation(
    via: PyRef<'_, Via>,
    net: &str,
    plated: bool,
    hole_clearance: f64,
    hole_to_hole: f64,
) -> Option<f64> {
    rules::via_wall_inflation(
        &via.inner,
        net,
        plated,
        HoleRules {
            hole_clearance,
            hole_to_hole,
        },
    )
}

/// The distance a track of `width` and `clearance` keeps its centreline
/// from that of a track of another net (`kibends_core::rules::track_inflation`).
#[gen_stub_pyfunction]
#[pyfunction]
fn track_inflation(width: f64, clearance: f64, other_width: f64, other_clearance: f64) -> f64 {
    rules::track_inflation(width, clearance, other_width, other_clearance)
}

/// Registers the rules and builders in `m`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Via>()?;
    m.add_class::<Zone>()?;
    m.add_class::<BoardLayer>()?;
    m.add_class::<BoardItems>()?;
    m.add_function(wrap_pyfunction!(build_obstacles, m)?)?;
    m.add_function(wrap_pyfunction!(build_pair_obstacles, m)?)?;
    m.add_function(wrap_pyfunction!(build_rigid_obstacles, m)?)?;
    m.add_function(wrap_pyfunction!(build_rigid_stops, m)?)?;
    m.add_function(wrap_pyfunction!(build_wall_obstacles, m)?)?;
    m.add_function(wrap_pyfunction!(build_wall_stops, m)?)?;
    m.add_function(wrap_pyfunction!(split_via_obstacles, m)?)?;
    m.add_function(wrap_pyfunction!(own_net_stops, m)?)?;
    m.add_function(wrap_pyfunction!(moving_via_obstacles, m)?)?;
    m.add_function(wrap_pyfunction!(via_via_inflation, m)?)?;
    m.add_function(wrap_pyfunction!(via_chain_inflation, m)?)?;
    m.add_function(wrap_pyfunction!(via_wall_inflation, m)?)?;
    m.add_function(wrap_pyfunction!(track_inflation, m)?)?;
    Ok(())
}
