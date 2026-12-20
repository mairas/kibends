//! Building the static fields from the board's items: a chain's field per
//! (layer, net, width), a coupled section's, a moving via's, and what only
//! stops a via.
//!
//! Python reads the board's snapshot of each layer into a `Layer`, its
//! copper, holes, keepouts and board outline as plain shapes. A run's
//! fields share one `BoardItems`: each layer's items, less the moving
//! vias and the moving bodies' pads and graphics, in one item set (`items::ItemSet`) whose items keep their records
//! (`items::Record`), so that Python can name them. A builder picks the
//! items each field holds by walking the layers' records and inflates them
//! by the clearance rules (`rules`); the field is a view of the sets that
//! holds which items it has, in its order, and their inflations
//! (`edges::StaticEdges`). A layer's set orders its items as a chain's
//! field takes them: pads' copper, tracks, vias' rings, graphics, track
//! keepouts, pads' holes, vias' holes, via keepouts, the board outline.
//! A hole is the line its clearance inflates: a via's or a round drill's
//! centre, or the segment between the centres of a slot's round ends, so
//! that a slot is held as the capsule it is (`Pad::slot`).
//!
//! A chain's static field is one per (layer, net, width), from other nets'
//! copper, holes, track keepouts and the board edge (`chain_obstacles`); no
//! copper of the chain's net is an obstacle, and its holes are not either,
//! except unplated ones. A coupled section of a differential pair keeps
//! clear as one track as wide as the pair (`pair_obstacles`). A rigid
//! outline of a moving body's copper keeps clear as a chain of its net and
//! no width, but of no track keepout (`rigid_obstacles`), and the rings of
//! its net's vias standing still only stop it, its copper touching them
//! but not overlapping them (`rigid_stops`). A moving
//! via's field spans every layer it spans, including rule areas keeping
//! out vias but not those keeping out tracks only, which the chain ends it
//! carries keep out of by their own fields (`via_obstacles`). The wall of
//! a moving footprint's hole keeps a via's hole's rules alone from the
//! copper of its layer, and on one layer from every hole
//! (`wall_obstacles`), its net's plated holes only stopping it
//! (`wall_stops`). What only
//! limits a via without repelling it is held apart, as the board edge is:
//! the fabrication rules within its net, hole-to-hole and pad overlap
//! (`own_net_stops`). On a zone's layers the via also keeps the zone's
//! clearance and margin from other-net copper where that exceeds the
//! netclass rule (`rules::zone_inflation`). The vias standing still that a moving via pairs with leave its field and are
//! built apart, each as the field would count it.
//!
//! A moving via's field is one view over the sets of every layer it
//! spans, in the order its builder takes them: the first layer's copper,
//! with the other vias' rings, then each other layer's copper, the holes,
//! the via keepouts and the outline. A ring of another via lies in the set
//! of the layer where it was last met, and counts as copper of the
//! field's first layer (`edges::Override::Layer`); a pad that only stops
//! a via is its copper held as no copper (`edges::Override::Stop`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::chain::ChainField;
use super::edges::{Member, Override, StaticEdges, number};
use super::items::Source;
use super::items::{Copper, Interner, ItemIds, ItemSet, Record};
use super::obstacles::{Obstacles, edge_obstacle, obstacle_ids};
use super::{Kind, TOUCH_TOLERANCE};
use crate::geometry::{Part, Shape, V2};
use crate::rules::{HoleRules, Keeper, PairGap, Via, Zone, via_inflation, zones_on};

/// shapely's type id of a Point.
const POINT: i32 = 0;

/// A pad: its copper on the layer, if it has any there, and its hole, a
/// capsule: the segment `position` ± `slot` inflated by half of `drill`.
#[derive(Clone, Debug)]
pub struct Pad {
    /// Its KiCad id, by which a run names a pad that moves.
    pub id: String,
    pub net: String,
    pub position: V2,
    /// The diameter of its hole's round ends: a slot's short axis; 0 for
    /// no hole.
    pub drill: f64,
    /// Half the segment between the centres of a slot's round ends, from
    /// `position`; zero for a round drill.
    pub slot: V2,
    /// Whether its hole is plated; an NPTH pad's is not.
    pub plated: bool,
    pub shape: Option<Shape>,
    /// Its own clearance, replacing its netclass's.
    pub clearance_override: Option<f64>,
}

/// A track that is not being replaced.
#[derive(Clone, Debug)]
pub struct Track {
    pub net: String,
    pub width: f64,
    pub centreline: Shape,
}

/// Copper graphics, text and shapes, of a net.
#[derive(Clone, Debug)]
pub struct Graphic {
    /// A shape's KiCad id or a text's own, by which a run names the copper
    /// that moves.
    pub id: String,
    pub net: String,
    pub shape: Shape,
}

/// The copper of one layer, without the tracks being replaced, as the
/// snapshot reads it: pads whatever their layers, since their holes cross
/// every layer, vias only on the layers they span; no copper zones, which
/// reflow after an edit.
#[derive(Clone, Debug, Default)]
pub struct Layer {
    pub name: String,
    pub ordinal: i32,
    pub pads: Vec<Pad>,
    pub tracks: Vec<Track>,
    pub vias: Vec<Via>,
    pub graphics: Vec<Graphic>,
    /// Rule areas on the layer that keep out tracks.
    pub track_keepouts: Vec<Shape>,
    /// Rule areas on the layer that keep out vias.
    pub via_keepouts: Vec<Shape>,
    /// The board area, None if Edge.Cuts is not closed.
    pub outline: Option<Shape>,
    /// Netclass clearance per net name, mm.
    pub clearances: HashMap<String, f64>,
    pub default_clearance: f64,
    /// By net, the gap it keeps from the other net of its diff pair
    /// instead of the netclass clearance, mm.
    pub pair_gaps: HashMap<String, f64>,
}

impl Layer {
    /// The net's netclass clearance; the Default one for no net.
    pub fn clearance(&self, net: &str) -> f64 {
        self.clearances
            .get(net)
            .copied()
            .unwrap_or(self.default_clearance)
    }

    /// The gap the net keeps from the other net of its diff pair, None
    /// where it keeps the netclass clearance.
    pub fn pair(&self, net: &str) -> Option<PairGap> {
        PairGap::of(net, &self.pair_gaps)
    }
}

fn point(p: V2) -> Shape {
    Shape {
        parts: vec![Part::Line(vec![p])],
        type_id: POINT,
    }
}

/// `pad`'s hole as a field measures from it: the segment between the
/// centres of its round ends, a point for a round drill.
fn hole_shape(pad: &Pad) -> Shape {
    if pad.slot == V2::default() {
        point(pad.position)
    } else {
        Shape::line(vec![pad.position - pad.slot, pad.position + pad.slot])
    }
}

/// How a field measures to `shape`: to its area, or to its geometry.
fn kind_of(shape: &Shape) -> Kind {
    if shape.is_area() {
        Kind::Area
    } else {
        Kind::Line
    }
}

/// Each of a layer's records' items in its set, None for a record that
/// has none there: a pad without copper on the layer or without a drill,
/// a moving via, pad or graphic.
#[derive(Default)]
struct Records {
    pad_copper: Vec<Option<u32>>,
    pad_holes: Vec<Option<u32>>,
    tracks: Vec<u32>,
    via_rings: Vec<Option<u32>>,
    via_holes: Vec<Option<u32>>,
    graphics: Vec<Option<u32>>,
    track_keepouts: Vec<u32>,
    via_keepouts: Vec<u32>,
    outline: Option<u32>,
}

/// A layer's set as it is gathered.
struct Gathered {
    layer: u32,
    shapes: Vec<Shape>,
    kinds: Vec<Kind>,
    copper: Copper,
    records: Vec<Record>,
}

impl Gathered {
    /// Adds `shape` of `kind`, from record `index` of `source`, as copper
    /// of the net numbered `net` reaching `extent` mm beyond it, or None
    /// for what is not copper; and gives its index.
    fn add(
        &mut self,
        shape: Shape,
        kind: Kind,
        copper: Option<(u32, f64)>,
        source: Source,
        index: usize,
    ) -> u32 {
        let item = number(self.shapes.len());
        self.shapes.push(shape);
        self.kinds.push(kind);
        self.copper.net.push(copper.map(|(net, _)| net));
        self.copper.layer.push(copper.map(|_| self.layer));
        self.copper
            .extent
            .push(copper.map_or(0.0, |(_, extent)| extent));
        self.records.push(Record {
            source,
            layer: self.layer,
            index: number(index),
        });
        item
    }
}

/// The board's layers' items as a run's fields share them: one set per
/// layer, without the vias, pads and graphics whose ids are in `moving`,
/// which the optimizer adds at their current positions, a pad's hole with
/// it. A layer's copper is on the layer of its index.
pub struct BoardItems {
    layers: Vec<Arc<Layer>>,
    sets: Vec<Arc<ItemSet>>,
    records: Vec<Records>,
    moving: HashSet<String>,
}

impl BoardItems {
    pub fn new(layers: Vec<Arc<Layer>>, moving: HashSet<String>) -> Self {
        let mut interner = Interner::new();
        let mut sets = Vec::with_capacity(layers.len());
        let mut records = Vec::with_capacity(layers.len());
        for (l, layer) in layers.iter().enumerate() {
            let (set, found) = gather(layer, number(l), &moving, &mut interner);
            sets.push(Arc::new(set));
            records.push(found);
        }
        Self {
            layers,
            sets,
            records,
            moving,
        }
    }

    pub fn layers(&self) -> &[Arc<Layer>] {
        &self.layers
    }

    fn layer(&self, l: usize) -> &Layer {
        &self.layers[l]
    }

    fn is_moving(&self, via: &Via) -> bool {
        self.moving.contains(&via.id)
    }

    /// Layer l's vias but the moving ones.
    fn still_vias(&self, l: usize) -> Vec<ViaRef> {
        self.layer(l)
            .vias
            .iter()
            .enumerate()
            .filter(|(_, v)| !self.is_moving(v))
            .map(|(index, _)| ViaRef { layer: l, index })
            .collect()
    }
}

/// Layer `layer`'s items, in the order a chain's field takes them, and
/// each record's.
fn gather(
    from: &Layer,
    layer: u32,
    moving: &HashSet<String>,
    interner: &mut Interner,
) -> (ItemSet, Records) {
    let mut set = Gathered {
        layer,
        shapes: Vec::new(),
        kinds: Vec::new(),
        copper: Copper::default(),
        records: Vec::new(),
    };
    let mut found = Records::default();
    let mut net = |name: &str, extent: f64| Some((interner.name(name), extent));
    for (k, pad) in from.pads.iter().enumerate() {
        let shape = pad.shape.as_ref().filter(|_| !moving.contains(&pad.id));
        let item = shape.map(|shape| {
            set.add(
                shape.clone(),
                kind_of(shape),
                net(&pad.net, 0.0),
                Source::Pad,
                k,
            )
        });
        found.pad_copper.push(item);
    }
    for (k, track) in from.tracks.iter().enumerate() {
        let shape = &track.centreline;
        let copper = net(&track.net, track.width / 2.0);
        let item = set.add(shape.clone(), kind_of(shape), copper, Source::Track, k);
        found.tracks.push(item);
    }
    for (k, via) in from.vias.iter().enumerate() {
        let item = (!moving.contains(&via.id)).then(|| {
            let copper = net(&via.net, via.diameter / 2.0);
            set.add(point(via.position), Kind::Line, copper, Source::ViaRing, k)
        });
        found.via_rings.push(item);
    }
    for (k, graphic) in from.graphics.iter().enumerate() {
        let item = (!moving.contains(&graphic.id)).then(|| {
            let shape = &graphic.shape;
            let copper = net(&graphic.net, 0.0);
            set.add(shape.clone(), kind_of(shape), copper, Source::Graphic, k)
        });
        found.graphics.push(item);
    }
    for (k, shape) in from.track_keepouts.iter().enumerate() {
        let item = set.add(shape.clone(), kind_of(shape), None, Source::TrackKeepout, k);
        found.track_keepouts.push(item);
    }
    for (k, pad) in from.pads.iter().enumerate() {
        let item = (pad.drill > 0.0 && !moving.contains(&pad.id))
            .then(|| set.add(hole_shape(pad), Kind::Line, None, Source::PadHole, k));
        found.pad_holes.push(item);
    }
    for (k, via) in from.vias.iter().enumerate() {
        let item = (!moving.contains(&via.id))
            .then(|| set.add(point(via.position), Kind::Line, None, Source::ViaHole, k));
        found.via_holes.push(item);
    }
    for (k, shape) in from.via_keepouts.iter().enumerate() {
        let item = set.add(shape.clone(), kind_of(shape), None, Source::ViaKeepout, k);
        found.via_keepouts.push(item);
    }
    found.outline = from
        .outline
        .as_ref()
        .map(|outline| set.add(outline.clone(), Kind::Outside, None, Source::Outline, 0));
    let items = ItemSet::new(set.shapes, set.kinds, Some(set.copper), Some(interner))
        .with_records(set.records);
    (items, found)
}

/// A via standing still, by its layer and index there.
#[derive(Clone, Copy, Debug)]
struct ViaRef {
    layer: usize,
    index: usize,
}

/// A field's items as they are picked from the board's sets: each by its
/// layer and index there, with its inflation, and the items taken
/// otherwise than their sets hold them.
struct Built<'b> {
    board: &'b BoardItems,
    /// The layer of each part.
    parts: Vec<usize>,
    members: Vec<Member>,
    inflations: Vec<f64>,
    overrides: Vec<(u32, Override)>,
}

impl<'b> Built<'b> {
    fn new(board: &'b BoardItems) -> Self {
        Self {
            board,
            parts: Vec::new(),
            members: Vec::new(),
            inflations: Vec::new(),
            overrides: Vec::new(),
        }
    }

    /// Item `item` of layer l's set, inflated by `inflation`.
    fn push(&mut self, l: usize, item: u32, inflation: f64, how: Option<Override>) {
        let part = match self.parts.iter().position(|&p| p == l) {
            Some(part) => part,
            None => {
                self.parts.push(l);
                self.parts.len() - 1
            }
        };
        if let Some(how) = how {
            self.overrides.push((number(self.members.len()), how));
        }
        self.members.push(Member {
            part: number(part),
            index: item,
        });
        self.inflations.push(inflation);
    }

    /// Copper of `net` on layer l, item `item` of layer r's set, reaching
    /// `extent` mm beyond its geometry, with `clearance` its own, as an
    /// obstacle to what `keeper` keeps; nothing for copper of its own net.
    #[allow(clippy::too_many_arguments)]
    fn kept(
        &mut self,
        keeper: &Keeper,
        l: usize,
        (r, item): (usize, u32),
        net: &str,
        extent: f64,
        clearance: f64,
    ) {
        if let Some(inflation) = keeper.copper(net, extent, clearance) {
            let how = (r != l).then_some(Override::Layer(number(l)));
            self.push(r, item, inflation, how);
        }
    }

    /// Layer l's copper, with `vias` in place of the layer's vias, holes
    /// and keepouts left out; `via_keeper` gives the keeper of each via's
    /// ring. `keep` says which of the layer's items are there.
    fn copper(
        &mut self,
        l: usize,
        keeper: &Keeper,
        vias: &[ViaRef],
        via_keeper: &dyn Fn(&Via) -> Keeper,
        keep: &Keep,
    ) {
        let board = self.board;
        let layer = board.layer(l);
        let records = &board.records[l];
        for (k, pad) in layer.pads.iter().enumerate() {
            if let Some(item) = records.pad_copper[k]
                && keep.pads.as_ref().is_none_or(|p| p[k])
            {
                // A pad's own clearance wins over a pair's gap, as in
                // KiCad's DRC, where a local override takes precedence.
                match pad.clearance_override {
                    Some(clearance) => {
                        let keeper = keeper.clone().with_pair(None);
                        self.kept(&keeper, l, (l, item), &pad.net, 0.0, clearance);
                    }
                    None => {
                        let clearance = layer.clearance(&pad.net);
                        self.kept(keeper, l, (l, item), &pad.net, 0.0, clearance);
                    }
                }
            }
        }
        for (k, track) in layer.tracks.iter().enumerate() {
            if keep.tracks.as_ref().is_none_or(|t| t[k]) {
                self.kept(
                    keeper,
                    l,
                    (l, records.tracks[k]),
                    &track.net,
                    track.width / 2.0,
                    layer.clearance(&track.net),
                );
            }
        }
        for v in vias {
            let via = &board.layer(v.layer).vias[v.index];
            let ring = board.records[v.layer].via_rings[v.index]
                .expect("a via standing still is in its layer's set");
            self.kept(
                &via_keeper(via),
                l,
                (v.layer, ring),
                &via.net,
                via.diameter / 2.0,
                layer.clearance(&via.net),
            );
        }
        for (k, graphic) in layer.graphics.iter().enumerate() {
            if let Some(item) = records.graphics[k]
                && keep.graphics.as_ref().is_none_or(|g| g[k])
            {
                self.kept(
                    keeper,
                    l,
                    (l, item),
                    &graphic.net,
                    0.0,
                    layer.clearance(&graphic.net),
                );
            }
        }
    }

    /// The holes of layer l's pads `pads` keeps and of `vias`, as
    /// obstacles to `keeper`.
    fn holes(
        &mut self,
        l: usize,
        pads: &dyn Fn(usize, &Pad) -> bool,
        vias: &[ViaRef],
        keeper: &Keeper,
    ) {
        let board = self.board;
        for (k, pad) in board.layer(l).pads.iter().enumerate() {
            if let Some(hole) = board.records[l].pad_holes[k]
                && pads(k, pad)
                && let Some(inflation) = keeper.hole(&pad.net, pad.drill / 2.0, pad.plated)
            {
                self.push(l, hole, inflation, None);
            }
        }
        for v in vias {
            let via = &board.layer(v.layer).vias[v.index];
            if let Some(inflation) = keeper.hole(&via.net, via.drill / 2.0, true) {
                let hole = board.records[v.layer].via_holes[v.index]
                    .expect("a via standing still is in its layer's set");
                self.push(v.layer, hole, inflation, None);
            }
        }
    }

    /// The items' obstacles, then the board edge, layer l's outline
    /// inflated by `edge_inflation`, if it has one.
    fn with_edge(
        &mut self,
        outline: Option<usize>,
        edge_inflation: f64,
    ) -> (Vec<u32>, Option<f64>) {
        let keys: Vec<(ItemIds, f64)> = self
            .members
            .iter()
            .zip(&self.inflations)
            .map(|(m, &inflation)| {
                let set = &self.board.sets[self.parts[m.part as usize]];
                let ids = set.ids(m.index as usize).expect("a board's sets have ids");
                (ids, inflation)
            })
            .collect();
        let mut ids = obstacle_ids(&keys);
        match outline.and_then(|l| self.board.records[l].outline.map(|item| (l, item))) {
            None => (ids, None),
            Some((l, item)) => {
                ids.push(edge_obstacle(&ids));
                self.push(l, item, edge_inflation, None);
                (ids, Some(edge_inflation))
            }
        }
    }

    /// The field of the items, and the board edge as `with_edge` takes it.
    fn field(mut self, outline: Option<usize>, edge_inflation: f64) -> Obstacles {
        let (ids, edge_inflation) = self.with_edge(outline, edge_inflation);
        let parts = self
            .parts
            .iter()
            .map(|&l| self.board.sets[l].clone())
            .collect();
        let edges = StaticEdges::view(parts, self.members, self.inflations, ids, self.overrides);
        Obstacles::of(edges, edge_inflation)
    }
}

/// Which of a layer's pads, tracks and graphics a field holds; None for
/// all.
#[derive(Default)]
struct Keep {
    pads: Option<Vec<bool>>,
    tracks: Option<Vec<bool>>,
    graphics: Option<Vec<bool>>,
}

/// Layer l's items, those `keep` keeps, and with `keepouts` its track
/// keepouts, as obstacles to `keeper`, and the board edge `edge_clearance`
/// beyond its half width.
#[allow(clippy::too_many_arguments)]
fn layer_obstacles(
    board: &BoardItems,
    l: usize,
    keeper: &Keeper,
    edge_clearance: f64,
    keep: &Keep,
    vias: &[ViaRef],
    keepouts: bool,
) -> Obstacles {
    let mut built = Built::new(board);
    built.copper(l, keeper, vias, &|_| keeper.clone(), keep);
    if keepouts {
        for &item in &board.records[l].track_keepouts {
            built.push(l, item, keeper.radius, None);
        }
    }
    let pads = |k: usize, _: &Pad| keep.pads.as_ref().is_none_or(|p| p[k]);
    built.holes(l, &pads, vias, keeper);
    built.field(Some(l), edge_clearance + keeper.radius)
}

/// Obstacles for a track of `net` and `width` mm on the board's layer l.
///
/// Copper clearance is the larger of both items' netclass clearances, with
/// a pad's own override replacing its netclass, and the pair's gap for
/// copper of the other net of `net`'s diff pair (`rules::PairGap`), but
/// for a pad with an override. Copper of `net` is never
/// an obstacle; its holes are not either, except unplated ones. The moving
/// vias, which the optimizer adds at their current positions, are left
/// out.
pub fn chain_obstacles(
    board: &BoardItems,
    l: usize,
    net: &str,
    width: f64,
    edge_clearance: f64,
    hole_clearance: f64,
) -> Obstacles {
    let layer = board.layer(l);
    let keeper = Keeper::track(Some(net), width, layer.clearance(net), hole_clearance)
        .with_pair(layer.pair(net));
    layer_obstacles(
        board,
        l,
        &keeper,
        edge_clearance,
        &Keep::default(),
        &board.still_vias(l),
        true,
    )
}

/// Obstacles for a rigid outline of `net` on the board's layer l, an
/// outline of a footprint's copper that a body carries: as a chain's of
/// its net and no width, but without track keepouts, which keep out
/// tracks, not pads or shapes. `clearance` is its pad's own clearance,
/// which replaces both its netclass's and its pair's gap, as in KiCad's
/// DRC; None for its netclass clearance, keeping the pair's gap from the
/// other net of its diff pair (`rules::PairGap`). The moving vias, pads and
/// graphics are left out.
pub fn rigid_obstacles(
    board: &BoardItems,
    l: usize,
    net: &str,
    clearance: Option<f64>,
    edge_clearance: f64,
    hole_clearance: f64,
) -> Obstacles {
    let layer = board.layer(l);
    let keeper = match clearance {
        Some(clearance) => Keeper::track(Some(net), 0.0, clearance, hole_clearance),
        None => Keeper::track(Some(net), 0.0, layer.clearance(net), hole_clearance)
            .with_pair(layer.pair(net)),
    };
    layer_obstacles(
        board,
        l,
        &keeper,
        edge_clearance,
        &Keep::default(),
        &board.still_vias(l),
        false,
    )
}

/// What of `net` on the board's layer l only stops a rigid outline of
/// that net, or None if nothing does: the rings of its net's vias standing
/// still, which its copper may touch but not overlap, since a via in a pad
/// needs the fabricator to fill and cap it, as `own_net_stops` holds a
/// moving via from its net's pads. The run drops them with Allow via in
/// pad.
pub fn rigid_stops(board: &BoardItems, l: usize, net: &str) -> Option<Obstacles> {
    let mut built = Built::new(board);
    for r in board.still_vias(l) {
        let via = &board.layer(l).vias[r.index];
        if via.net == net {
            let ring = board.records[l].via_rings[r.index]
                .expect("a via standing still is in its layer's set");
            built.push(l, ring, via.diameter / 2.0, None);
        }
    }
    (!built.members.is_empty()).then(|| built.field(None, 0.0))
}

/// Every via of the board standing still, each once by its id, in the
/// order first met, its first record: a via is in the set of each layer it
/// spans.
fn every_still_via(board: &BoardItems) -> Vec<ViaRef> {
    let mut seen: HashSet<&str> = HashSet::new();
    (0..board.layers().len())
        .flat_map(|l| board.still_vias(l))
        .filter(|r| seen.insert(board.layer(r.layer).vias[r.index].id.as_str()))
        .collect()
}

/// Whether a hole of `net`, plated or not, only stops a plated wall of
/// `wall_net` (`wall_stops`).
fn stops_wall(wall_net: &str, plated: bool, net: &str, hole_plated: bool) -> bool {
    plated && hole_plated && net == wall_net
}

/// Obstacles for the wall of a moving footprint's hole of `net`, plated or
/// not, on the board's layer l (`rules::Keeper::wall`): the copper there of
/// every other net, and of its own unless `plated`, kept the hole
/// clearance from, and with `holes` every hole of the board standing
/// still, kept hole-to-hole from, but the plated holes of its net where it
/// is plated, which only stop it (`wall_stops`). A hole crosses every
/// layer, so its walls take the holes on one layer alone, as a moving
/// via's field takes them on its first, and that layer takes every via's
/// hole, of the vias spanning other layers too. No keepout, zone or board
/// edge: a via's hole keeps none of them. The moving vias, pads and
/// graphics are left out.
pub fn wall_obstacles(
    board: &BoardItems,
    l: usize,
    net: &str,
    plated: bool,
    holes: bool,
    rules: HoleRules,
) -> Obstacles {
    let keeper = Keeper::wall(net, plated, rules.hole_clearance, rules.hole_to_hole);
    let mut built = Built::new(board);
    built.copper(
        l,
        &keeper,
        &board.still_vias(l),
        &|_| keeper.clone(),
        &Keep::default(),
    );
    if holes {
        let vias: Vec<ViaRef> = every_still_via(board)
            .into_iter()
            .filter(|r| !stops_wall(net, plated, &board.layer(r.layer).vias[r.index].net, true))
            .collect();
        let pads = |_: usize, p: &Pad| !stops_wall(net, plated, &p.net, p.plated);
        built.holes(l, &pads, &vias, &keeper);
    }
    built.field(None, 0.0)
}

/// What only stops the wall of a moving footprint's plated hole of `net`,
/// counted on the board's layer l, as the walls' holes are
/// (`wall_obstacles`), or None if nothing does: the holes of its net's
/// plated pads and vias standing still, which keep hole-to-hole alone
/// from it, as from a moving via of its net (`own_net_stops`).
pub fn wall_stops(board: &BoardItems, l: usize, net: &str, rules: HoleRules) -> Option<Obstacles> {
    let keeper = Keeper::wall(net, true, rules.hole_clearance, rules.hole_to_hole);
    let vias: Vec<ViaRef> = every_still_via(board)
        .into_iter()
        .filter(|r| board.layer(r.layer).vias[r.index].net == net)
        .collect();
    let mut built = Built::new(board);
    built.holes(
        l,
        &|_, p| stops_wall(net, true, &p.net, p.plated),
        &vias,
        &keeper,
    );
    (!built.members.is_empty()).then(|| built.field(None, 0.0))
}

/// One track of a coupled section: its net and centreline.
pub struct PairTrack<'a> {
    pub net: &'a str,
    pub points: &'a [V2],
}

/// Obstacles for the centreline of a coupled section of a differential
/// pair, its tracks `a` and `b` of `width` `gap` mm apart, on the board's
/// layer l.
///
/// The centreline keeps clear as one track as wide as the pair would:
/// half its outer extent, a track width and half the gap, plus the larger
/// of the two nets' clearances and the obstacle's own. That is exact beside
/// the pair and errs on the safe side ahead of it.
///
/// Copper of the pair's own nets is an obstacle like any other's, since
/// the other track must keep clear of it and the centreline cannot tell its
/// two sides apart; it keeps the pair's diff-pair gap instead where that
/// is narrower (`rules::PairGap`). Copper that overlaps the section's track of its own
/// net is left out: what the section connects to, at its pinned ends or
/// between them, where the centreline cannot keep clear of it. Copper that
/// a fan-out beyond the section connects to stays, as the other track keeps
/// clear of it in its own fan-out's place. The moving vias are left out, as
/// for a chain (`chain_obstacles`).
#[allow(clippy::too_many_arguments)]
pub fn pair_obstacles(
    board: &BoardItems,
    l: usize,
    a: PairTrack<'_>,
    b: PairTrack<'_>,
    width: f64,
    gap: f64,
    edge_clearance: f64,
    hole_clearance: f64,
) -> Obstacles {
    let layer = board.layer(l);
    // A pair of one net keeps the second track's line, as a mapping by net
    // would.
    let mut connected: HashMap<&str, Shape> = HashMap::new();
    for track in [&a, &b] {
        connected.insert(track.net, Shape::line(track.points.to_vec()));
    }
    let free = |net: &str, shape: &Shape, extent: f64| {
        connected
            .get(net)
            .is_none_or(|line| shape.shape_distance(line) > extent + width / 2.0 + TOUCH_TOLERANCE)
    };
    let keep = Keep {
        pads: Some(
            layer
                .pads
                .iter()
                .map(|p| p.shape.as_ref().is_none_or(|s| free(&p.net, s, 0.0)))
                .collect(),
        ),
        tracks: Some(
            layer
                .tracks
                .iter()
                .map(|t| free(&t.net, &t.centreline, t.width / 2.0))
                .collect(),
        ),
        graphics: Some(
            layer
                .graphics
                .iter()
                .map(|g| free(&g.net, &g.shape, 0.0))
                .collect(),
        ),
    };
    let vias: Vec<ViaRef> = board
        .still_vias(l)
        .into_iter()
        .filter(|r| {
            let v = &layer.vias[r.index];
            free(&v.net, &point(v.position), v.diameter / 2.0)
        })
        .collect();
    let clearance = py_max(layer.clearance(a.net), layer.clearance(b.net));
    let pair = layer
        .pair(a.net)
        .filter(|p| p.nets.iter().any(|n| n == b.net))
        .map(|p| PairGap {
            nets: vec![a.net.to_owned(), b.net.to_owned()],
            gap: p.gap,
        });
    let keeper = Keeper {
        net: None,
        radius: width + gap / 2.0,
        clearance,
        hole_clearance,
        hole_radius: None,
        hole_to_hole: crate::rules::HOLE_TO_HOLE,
        zones: Vec::new(),
        pair,
        wall: None,
    };
    layer_obstacles(board, l, &keeper, edge_clearance, &keep, &vias, true)
}

/// Python's `max(a, b)`: `a` unless `b` is greater.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Why a via's field cannot be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoLayer(pub String);

impl std::fmt::Display for NoLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no layer that via {} spans was given", self.0)
    }
}

impl std::error::Error for NoLayer {}

/// The layers a moving via spans, its net's clearance and its keeper
/// there, and the vias there that stand still, of other nets and of its
/// own.
struct Surroundings {
    spanned: Vec<usize>,
    clearance: f64,
    keeper: Keeper,
    others: Vec<ViaRef>,
    own: Vec<ViaRef>,
}

impl Surroundings {
    fn of(board: &BoardItems, via: &Via, holes: HoleRules) -> Result<Self, NoLayer> {
        let layers = board.layers();
        let spanned: Vec<usize> = (0..layers.len())
            .filter(|&l| via.reaches(layers[l].ordinal))
            .collect();
        let Some(&first) = spanned.first() else {
            return Err(NoLayer(via.id.clone()));
        };
        let clearance = layers[first].clearance(&via.net);
        let keeper = Keeper::via(
            via,
            clearance,
            holes.hole_clearance,
            holes.hole_to_hole,
            Vec::new(),
        )
        .with_pair(layers[first].pair(&via.net));
        // By id, in the order first met, the last record met, as a Python
        // dict keeps them.
        let mut order: Vec<&str> = Vec::new();
        let mut standing: HashMap<&str, ViaRef> = HashMap::new();
        for &l in &spanned {
            for (index, v) in layers[l].vias.iter().enumerate() {
                if v.id == via.id || board.is_moving(v) {
                    continue;
                }
                if standing.insert(&v.id, ViaRef { layer: l, index }).is_none() {
                    order.push(&v.id);
                }
            }
        }
        let (own, others) = order
            .iter()
            .map(|id| standing[id])
            .partition(|r| layers[r.layer].vias[r.index].net == via.net);
        Ok(Self {
            spanned,
            clearance,
            keeper,
            others,
            own,
        })
    }

    /// The keeper of another via's ring: with `zones` on the layers both
    /// span.
    fn via_keeper(&self, board: &BoardItems, zones: &[Zone], other: &Via) -> Keeper {
        let on: Vec<i32> = self
            .spanned
            .iter()
            .map(|&l| board.layer(l).ordinal)
            .filter(|&o| other.reaches(o))
            .collect();
        self.keeper.with_zones(zones_on(zones, &on))
    }
}

/// Whether `pad` has a plated hole of `via`'s net, which only stops the
/// via (`own_net_stops`) and is left out of its field.
fn plated_of(pad: &Pad, via: &Via) -> bool {
    pad.net == via.net && pad.plated
}

/// A moving via's field, and the vias it pairs with apart.
pub struct ViaFields {
    pub field: Obstacles,
    /// The vias of `split`, as obstacles to the via, None if none is one.
    pub split: Option<Obstacles>,
}

/// The fabrication rules and clearances a via keeps.
#[derive(Clone, Copy, Debug)]
pub struct ViaRules {
    pub edge_clearance: f64,
    pub holes: HoleRules,
}

/// Obstacles for `via` at any position, over every layer of the board it
/// spans. The outside of the regions of its zones is not among them, nor
/// is anything of its own net: those only limit where the via may go and
/// do not repel it (`own_net_stops`).
///
/// Rule areas keeping out vias on those layers keep its ring out; those
/// keeping out tracks only do not, as in KiCad's DRC. The chain ends it
/// carries keep out of them by their chains' fields.
///
/// Its ring keeps the copper clearance, as a track of its diameter would,
/// and its hole keeps the hole clearance, to other nets' copper on each of
/// those layers. On a layer of one of `zones`, its centre also keeps the
/// zone's clearance and margin from that copper, so that the refill
/// reaches it. Its hole keeps hole-to-hole from every other hole of
/// another net the layers hold, and an unplated hole of its own net keeps
/// the hole clearance. One field over all the layers' items is their
/// minimum. The via itself and the moving vias, which the caller adds at
/// their current positions, are left out; so is the copper of zones, which
/// KiCad refills.
///
/// The vias of other nets whose ids are in `split` are left out of the
/// field and come back apart, as obstacles to `via`, each as the field
/// would count it.
pub fn via_obstacles(
    board: &BoardItems,
    via: &Via,
    split: &HashSet<&str>,
    rules: ViaRules,
    zones: &[Zone],
) -> Result<ViaFields, NoLayer> {
    let found = Surroundings::of(board, via, rules.holes)?;
    let is_split = |r: &ViaRef| split.contains(board.layer(r.layer).vias[r.index].id.as_str());
    let (picked, kept): (Vec<ViaRef>, Vec<ViaRef>) =
        found.others.iter().copied().partition(|r| is_split(r));
    let field = via_field(board, &found, via, &kept, rules.edge_clearance, zones);
    if picked.is_empty() {
        return Ok(ViaFields { field, split: None });
    }
    let first = found.spanned[0];
    let mut built = Built::new(board);
    for r in &picked {
        let other = &board.layer(r.layer).vias[r.index];
        let ring = board.records[r.layer].via_rings[r.index]
            .expect("a via standing still is in its layer's set");
        built.kept(
            &found.via_keeper(board, zones, other),
            first,
            (r.layer, ring),
            &other.net,
            other.diameter / 2.0,
            board.layer(first).clearance(&other.net),
        );
    }
    built.holes(first, &|_, _| false, &picked, &found.keeper);
    Ok(ViaFields {
        field,
        split: Some(built.field(None, 0.0)),
    })
}

fn via_field(
    board: &BoardItems,
    found: &Surroundings,
    via: &Via,
    others: &[ViaRef],
    edge_clearance: f64,
    zones: &[Zone],
) -> Obstacles {
    let keeper = &found.keeper;
    let on = |l: usize| keeper.with_zones(zones_on(zones, &[board.layer(l).ordinal]));
    let first = found.spanned[0];
    let mut built = Built::new(board);
    // The via spans every layer here, so another via's ring counts once, as
    // do pads' holes, which are the same on every layer.
    let via_keeper = |other: &Via| found.via_keeper(board, zones, other);
    built.copper(first, &on(first), others, &via_keeper, &Keep::default());
    for &l in &found.spanned[1..] {
        let keeper = on(l);
        built.copper(l, &keeper, &[], &|_| keeper.clone(), &Keep::default());
    }
    built.holes(first, &|_, p| !plated_of(p, via), others, keeper);
    for &l in &found.spanned {
        for &item in &board.records[l].via_keepouts {
            built.push(l, item, keeper.radius, None);
        }
    }
    built.field(Some(first), edge_clearance + keeper.radius)
}

/// What of a via's net limits it: its pads and holes, and its vias.
pub struct OwnNetStops {
    pub items: Option<Obstacles>,
    pub vias: Option<ChainField>,
}

/// What of `via`'s net on the layers of the board it spans limits it, as
/// obstacles that stop it without repelling it.
///
/// Copper of one net does not interact, but two drilling rules hold: the
/// holes of its net's vias, but the moving ones, and of its net's plated
/// pads keep hole-to-hole from its hole, as two moving vias of one net
/// keep (`rules::via_via_inflation`); and its ring may touch its net's pads
/// but not overlap them, since a via in a pad needs the fabricator to fill
/// and cap it, unless `allow_via_in_pad`, which KiCad's DRC does not check
/// either.
pub fn own_net_stops(
    board: &BoardItems,
    via: &Via,
    holes: HoleRules,
    allow_via_in_pad: bool,
) -> Result<OwnNetStops, NoLayer> {
    let found = Surroundings::of(board, via, holes)?;
    let first = found.spanned[0];
    let mut built = Built::new(board);
    built.holes(first, &|_, p| plated_of(p, via), &[], &found.keeper);
    if !allow_via_in_pad {
        for &l in &found.spanned {
            for (k, pad) in board.layer(l).pads.iter().enumerate() {
                if pad.net == via.net
                    && let Some(item) = board.records[l].pad_copper[k]
                {
                    built.push(l, item, found.keeper.radius, Some(Override::Stop));
                }
            }
        }
    }
    let items = (!built.members.is_empty()).then(|| built.field(None, 0.0));
    let own = found.own.iter().map(|r| {
        (
            &board.layer(r.layer).vias[r.index],
            found.clearance,
            Vec::new(),
        )
    });
    let vias = vias_field(&found.keeper, own);
    Ok(OwnNetStops { items, vias })
}

/// A via at its position as an obstacle to a chain: its netclass
/// clearance and the zones it stays inside.
#[derive(Clone, Copy, Debug)]
pub struct MovingVia<'a> {
    pub via: &'a Via,
    pub clearance: f64,
    pub zones: &'a [Zone],
}

/// `vias`, at their positions, as obstacles to a track of `net`, `width`
/// and netclass `clearance` (mm) on the layer of `ordinal`, or None if
/// none is one.
///
/// Each counts as `chain_obstacles` counts a via on the board: its ring and
/// hole, kept at the clearances of both nets. A via of `net` is no
/// obstacle, nor is one not spanning the layer. A via of another net inside
/// zones keeps their clearance and margin on the layer from the track, as
/// `rules::via_chain_inflation` keeps it. `pair` is the gap the track keeps
/// from the other net of its diff pair.
pub fn moving_via_obstacles(
    ordinal: i32,
    net: &str,
    width: f64,
    clearance: f64,
    vias: &[MovingVia<'_>],
    hole_clearance: f64,
    pair: Option<PairGap>,
) -> Option<ChainField> {
    let keeper = Keeper::track(Some(net), width, clearance, hole_clearance).with_pair(pair);
    let reaching = vias
        .iter()
        .filter(|v| v.via.reaches(ordinal))
        .map(|v| (v.via, v.clearance, zones_on(v.zones, &[ordinal])));
    vias_field(&keeper, reaching)
}

/// The vias' rings and holes as obstacles to `keeper`, or None if none is
/// one; each with its netclass clearance and the zones it stays inside
/// where the keeper is.
fn vias_field<'a>(
    keeper: &Keeper,
    vias: impl IntoIterator<Item = (&'a Via, f64, Vec<Zone>)>,
) -> Option<ChainField> {
    let mut centres = Vec::new();
    let mut inflations = Vec::new();
    for (v, clearance, zones) in vias {
        if let Some(inflation) = via_inflation(keeper, v, clearance, &zones) {
            centres.push(v.position);
            inflations.push(inflation);
        }
    }
    if centres.is_empty() {
        return None;
    }
    // Zero-length edges: a chain field measures to a point exactly as to an
    // edge. Each via is an obstacle of its own.
    let obstacles = (0..centres.len()).collect();
    Some(ChainField::new(&centres, &centres, inflations, obstacles))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Field;
    use crate::field::items::Picked;
    use crate::field::obstacles::Item;
    use crate::rules::{HOLE_CLEARANCE, HOLE_TO_HOLE, Span};
    use crate::testing::Random;

    const HOLES: HoleRules = HoleRules {
        hole_clearance: HOLE_CLEARANCE,
        hole_to_hole: HOLE_TO_HOLE,
    };
    const RULES: ViaRules = ViaRules {
        edge_clearance: 0.3,
        holes: HOLES,
    };
    /// Points a field is asked at, over the boards below.
    const POINTS: usize = 300;
    const SIDE: f64 = 12.0;
    const REACH: f64 = 0.5;

    fn via(id: &str, net: &str, at: (f64, f64)) -> Via {
        Via {
            id: id.into(),
            net: net.into(),
            position: V2::new(at.0, at.1),
            diameter: 0.6,
            drill: 0.3,
            span: Span { low: 0, high: 2 },
        }
    }

    fn square(x: f64, y: f64, half: f64) -> Shape {
        Shape::polygon(vec![vec![
            V2::new(x - half, y - half),
            V2::new(x + half, y - half),
            V2::new(x + half, y + half),
            V2::new(x - half, y + half),
            V2::new(x - half, y - half),
        ]])
    }

    fn pad(net: &str, at: (f64, f64), plated: bool) -> Pad {
        Pad {
            id: format!("pad {net} {} {}", at.0, at.1),
            net: net.into(),
            position: V2::new(at.0, at.1),
            drill: 0.8,
            slot: V2::default(),
            plated,
            shape: Some(square(at.0, at.1, 1.0)),
            clearance_override: None,
        }
    }

    fn track(net: &str, from: (f64, f64), to: (f64, f64), width: f64) -> Track {
        Track {
            net: net.into(),
            width,
            centreline: Shape::line(vec![V2::new(from.0, from.1), V2::new(to.0, to.1)]),
        }
    }

    fn layer(name: &str, ordinal: i32) -> Layer {
        Layer {
            name: name.into(),
            ordinal,
            default_clearance: 0.2,
            ..Layer::default()
        }
    }

    fn board(layers: Vec<Layer>, moving: &[&str]) -> BoardItems {
        BoardItems::new(
            layers.into_iter().map(Arc::new).collect(),
            moving.iter().map(|&id| id.to_owned()).collect(),
        )
    }

    /// A layer of copper of several nets: pads of two shapes, tracks
    /// meeting end to end, at a width change and at a T-junction, vias,
    /// a keepout and the board outline.
    fn busy(name: &str, ordinal: i32) -> Layer {
        let mut busy = layer(name, ordinal);
        busy.pads = vec![
            pad("SIG", (2.0, 2.0), true),
            pad("SIG", (5.0, 2.0), false),
            pad("GND", (8.0, 2.0), true),
            Pad {
                clearance_override: Some(0.4),
                ..pad("HV", (2.0, 9.0), true)
            },
        ];
        busy.tracks = vec![
            track("GND", (1.0, 5.0), (4.0, 5.0), 0.25),
            track("GND", (4.0, 5.0), (6.0, 5.0), 0.25),
            track("GND", (6.0, 5.0), (8.0, 5.0), 0.4),
            track("GND", (5.0, 5.0), (5.0, 7.0), 0.25),
            track("SIG", (1.0, 4.0), (10.0, 4.0), 0.25),
            track("HV", (3.0, 10.0), (10.0, 10.0), 0.25),
        ];
        busy.vias = vec![
            via("moving", "GND", (7.0, 7.0)),
            via("still", "GND", (9.0, 7.0)),
            via("signal", "SIG", (3.0, 7.0)),
        ];
        busy.graphics = vec![Graphic {
            id: "logo".into(),
            net: String::new(),
            shape: square(10.0, 2.0, 0.5),
        }];
        busy.track_keepouts = vec![square(10.0, 8.0, 0.5)];
        busy.via_keepouts = vec![square(1.0, 1.0, 0.3)];
        busy.outline = Some(square(SIDE / 2.0, SIDE / 2.0, SIDE / 2.0));
        busy.clearances = HashMap::from([("HV".to_owned(), 0.4)]);
        busy
    }

    fn sources(field: &Obstacles) -> Vec<(Source, usize)> {
        field
            .picked()
            .unwrap()
            .iter()
            .map(|p| (p.source, p.index))
            .collect()
    }

    /// `field` built again from copies of its items, as `Obstacles::new`
    /// builds a field.
    fn owned(board: &BoardItems, field: &Obstacles) -> Obstacles {
        let edges = field.edges();
        let items = field
            .picked()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let layer = board.layer(p.layer);
                let (net, extent) = match p.source {
                    Source::Pad => (layer.pads[p.index].net.clone(), 0.0),
                    Source::Track => {
                        let t = &layer.tracks[p.index];
                        (t.net.clone(), t.width / 2.0)
                    }
                    Source::ViaRing => {
                        let v = &layer.vias[p.index];
                        (v.net.clone(), v.diameter / 2.0)
                    }
                    Source::Graphic => (layer.graphics[p.index].net.clone(), 0.0),
                    _ => (String::new(), 0.0),
                };
                let copper = p.copper.map(|l| board.layer(l).name.clone());
                Item {
                    shape: edges.shape(k).clone(),
                    inflation: edges.inflations()[k],
                    net: copper.is_some().then_some(net),
                    extent: if copper.is_some() { extent } else { 0.0 },
                    layer: copper,
                }
            })
            .collect();
        let outline = field
            .edge_inflation()
            .map(|_| edges.shape(edges.len() - 1).clone());
        Obstacles::new(items, outline, field.edge_inflation().unwrap_or(0.0))
    }

    /// Asserts that `field` answers as one built from copies of its items.
    fn answers_as_owned(board: &BoardItems, field: &Obstacles) {
        let again = owned(board, field);
        let (a, b) = (field.edges(), again.edges());
        assert_eq!(a.obstacles(), b.obstacles());
        assert_eq!(a.clearance_obstacles(), b.clearance_obstacles());
        assert_eq!(a.clearance_obstacles(), a.unfiltered_clearance_obstacles());
        let mut random = Random(195);
        let points: Vec<V2> = (0..POINTS).map(|_| random.point(SIDE)).collect();
        let ends: Vec<V2> = (0..POINTS).map(|_| random.point(SIDE)).collect();
        for reach in [REACH, f64::INFINITY] {
            assert_eq!(
                field.signed_distance(&points, reach),
                again.signed_distance(&points, reach)
            );
            assert_eq!(
                field.smooth_distance(&points, reach),
                again.smooth_distance(&points, reach)
            );
            assert_eq!(a.distances(&points, reach), b.distances(&points, reach));
            assert_eq!(
                a.search(&points, reach, REACH),
                b.search(&points, reach, REACH)
            );
        }
        assert_eq!(
            field.segments_clear(&points, &ends, 0.0),
            again.segments_clear(&points, &ends, 0.0)
        );
    }

    #[test]
    fn same_net_copper_is_no_obstacle_but_an_unplated_hole_is() {
        let mut top = layer("F.Cu", 0);
        top.pads = vec![pad("SIG", (0.0, 0.0), true), pad("SIG", (5.0, 0.0), false)];
        top.tracks = vec![track("SIG", (0.0, 3.0), (5.0, 3.0), 0.2)];
        let board = board(vec![top], &[]);
        let built = chain_obstacles(&board, 0, "SIG", 0.2, 0.3, HOLE_CLEARANCE);
        // The unplated pad's copper is of the net too; only its hole stays.
        assert_eq!(sources(&built), vec![(Source::PadHole, 1)]);
        answers_as_owned(&board, &built);
        let other = chain_obstacles(&board, 0, "GND", 0.2, 0.3, HOLE_CLEARANCE);
        assert_eq!(other.picked().unwrap().len(), 5);
        answers_as_owned(&board, &other);
    }

    #[test]
    fn a_chain_s_field_answers_as_one_of_its_own_items() {
        let board = board(vec![busy("F.Cu", 0), busy("B.Cu", 2)], &["moving"]);
        for l in 0..2 {
            for net in ["SIG", "GND", "HV", ""] {
                for width in [0.25, 0.4] {
                    let field = chain_obstacles(&board, l, net, width, 0.3, HOLE_CLEARANCE);
                    assert!(field.picked().unwrap().iter().all(|p| p.layer == l));
                    answers_as_owned(&board, &field);
                }
            }
        }
    }

    #[test]
    fn a_section_s_field_leaves_out_what_overlaps_its_own_track() {
        let board = board(vec![busy("F.Cu", 0)], &[]);
        let along = [V2::new(1.0, 4.0), V2::new(10.0, 4.0)];
        let beside = [V2::new(1.0, 4.4), V2::new(10.0, 4.4)];
        let field = pair_obstacles(
            &board,
            0,
            PairTrack {
                net: "SIG",
                points: &along,
            },
            PairTrack {
                net: "N",
                points: &beside,
            },
            0.25,
            0.15,
            0.3,
            HOLE_CLEARANCE,
        );
        let tracks: Vec<usize> = sources(&field)
            .into_iter()
            .filter(|&(source, _)| source == Source::Track)
            .map(|(_, k)| k)
            .collect();
        assert_eq!(tracks, vec![0, 1, 2, 3, 5]);
        answers_as_owned(&board, &field);
    }

    #[test]
    fn a_moving_via_s_split_vias_leave_its_field() {
        let mut top = layer("F.Cu", 0);
        top.vias = vec![
            via("me", "SIG", (0.0, 0.0)),
            via("ground", "GND", (2.0, 0.0)),
            via("other", "X", (4.0, 0.0)),
            via("own", "SIG", (6.0, 0.0)),
        ];
        let me = top.vias[0].clone();
        let board = board(vec![top], &["me"]);
        let split = HashSet::from(["ground"]);
        let fields = via_obstacles(&board, &me, &split, RULES, &[]).unwrap();
        let rings: Vec<usize> = sources(&fields.field)
            .into_iter()
            .filter(|&(source, _)| source == Source::ViaRing)
            .map(|(_, k)| k)
            .collect();
        assert_eq!(rings, vec![2]);
        let apart = fields.split.unwrap();
        assert_eq!(
            sources(&apart),
            vec![(Source::ViaRing, 1), (Source::ViaHole, 1)]
        );
        let stops = own_net_stops(&board, &me, HOLES, false).unwrap();
        assert!(stops.items.is_none());
        let vias = stops.vias.unwrap();
        // Hole to hole from the via of its net: 0.15 + 0.15 + 0.25.
        let (d, _) = vias.signed_distance(&[V2::new(6.0, 0.0)], f64::INFINITY);
        assert!((d[0] + 0.55).abs() < 1e-12);
    }

    #[test]
    fn moving_vias_leave_a_chain_s_field_keeping_the_others_indices() {
        let mut top = layer("F.Cu", 0);
        top.vias = vec![
            via("moving", "GND", (0.0, 0.0)),
            via("still", "GND", (2.0, 0.0)),
        ];
        let board = board(vec![top], &["moving"]);
        let built = chain_obstacles(&board, 0, "SIG", 0.2, 0.3, HOLE_CLEARANCE);
        assert_eq!(
            sources(&built),
            vec![(Source::ViaRing, 1), (Source::ViaHole, 1)]
        );
        answers_as_owned(&board, &built);
    }

    #[test]
    fn a_rigid_outline_s_field_holds_no_moving_copper_and_no_track_keepout() {
        let mut top = busy("F.Cu", 0);
        let moved = top.pads[2].id.clone();
        top.graphics.push(Graphic {
            id: "text".into(),
            net: "<text>".into(),
            shape: square(12.0, 12.0, 0.5),
        });
        let board = board(vec![top], &["moving", &moved, "logo"]);
        let built = rigid_obstacles(&board, 0, "SIG", None, 0.3, HOLE_CLEARANCE);
        let picked = sources(&built);
        // Not the moving pad, its hole, the moving via, the moving logo,
        // the track keepout or the SIG copper; the still graphic stays.
        for gone in [
            (Source::Pad, 2),
            (Source::PadHole, 2),
            (Source::ViaRing, 0),
            (Source::Graphic, 0),
            (Source::TrackKeepout, 0),
            (Source::Pad, 0),
        ] {
            assert!(!picked.contains(&gone), "{gone:?} in {picked:?}");
        }
        for kept in [(Source::Pad, 3), (Source::Graphic, 1), (Source::ViaRing, 1)] {
            assert!(picked.contains(&kept), "{kept:?} not in {picked:?}");
        }
        answers_as_owned(&board, &built);
        // A chain's field of the board leaves the moving copper out too.
        let chain = sources(&chain_obstacles(&board, 0, "SIG", 0.2, 0.3, HOLE_CLEARANCE));
        assert!(!chain.contains(&(Source::Pad, 2)) && !chain.contains(&(Source::Graphic, 0)));
    }

    #[test]
    fn a_rigid_outline_keeps_its_own_clearance_else_its_netclass_s_and_pair_gap() {
        let mut top = layer("F.Cu", 0);
        top.tracks = vec![
            track("D_N", (0.0, 0.0), (5.0, 0.0), 0.2),
            track("GND", (0.0, 3.0), (5.0, 0.0), 0.2),
        ];
        top.clearances = HashMap::from([("D_P".to_owned(), 0.3), ("D_N".to_owned(), 0.3)]);
        top.pair_gaps = HashMap::from([("D_P".to_owned(), 0.1), ("D_N".to_owned(), 0.1)]);
        let board = board(vec![top], &[]);
        let inflations = |clearance: Option<f64>| {
            rigid_obstacles(&board, 0, "D_P", clearance, 0.3, HOLE_CLEARANCE)
                .edges()
                .inflations()
                .to_vec()
        };
        // Half the track's width plus the pair's gap to its other net, and
        // plus the larger netclass clearance, the Default one, to another.
        assert_eq!(inflations(None)[..2], [0.1 + 0.1, 0.1 + 0.3]);
        // A pad's own clearance replaces the pair's gap, the larger of it
        // and the other's netclass clearance kept.
        assert_eq!(inflations(Some(0.15))[..2], [0.1 + 0.3, 0.1 + 0.2]);
        assert_eq!(inflations(Some(0.5))[..2], [0.1 + 0.5, 0.1 + 0.5]);
    }

    #[test]
    fn a_rigid_outline_s_stops_are_the_rings_of_its_net_s_vias_standing_still() {
        let board = board(vec![busy("F.Cu", 0)], &["moving"]);
        let stops = rigid_stops(&board, 0, "GND").expect("a still GND via");
        // Not the moving GND via, nor the SIG via, nor any pad of GND.
        assert_eq!(sources(&stops), vec![(Source::ViaRing, 1)]);
        // Its ring may touch the via's, not overlap it.
        let (distance, _) = stops.signed_distance(&[V2::new(9.3, 7.0)], f64::INFINITY);
        assert!(distance[0].abs() < 1e-12, "{distance:?}");
        answers_as_owned(&board, &stops);
        assert!(rigid_stops(&board, 0, "HV").is_none());
    }

    #[test]
    fn a_wall_keeps_the_hole_clearance_from_copper_and_holes_on_one_layer() {
        let mut top = busy("F.Cu", 0);
        top.pads.push(pad("GND", (10.0, 10.0), true));
        let mut bottom = busy("B.Cu", 2);
        bottom.vias = vec![via("blind", "HV", (6.0, 9.0))];
        let board = board(vec![top, bottom], &["moving"]);
        let on = |l: usize, holes: bool| wall_obstacles(&board, l, "SIG", true, holes, HOLES);
        let first = on(0, true);
        let picked = sources(&first);
        // Not the wall's own net's copper, nor its plated holes, which only
        // stop it; the unplated SIG hole stays, as do the other nets'
        // holes, the blind via's from the other layer among them.
        for gone in [
            (Source::Pad, 0),
            (Source::PadHole, 0),
            (Source::TrackKeepout, 0),
        ] {
            assert!(!picked.contains(&gone), "{gone:?} in {picked:?}");
        }
        for kept in [
            (Source::Pad, 2),
            (Source::PadHole, 1),
            (Source::PadHole, 2),
            (Source::ViaHole, 1),
            (Source::ViaHole, 0),
        ] {
            assert!(picked.contains(&kept), "{kept:?} not in {picked:?}");
        }
        assert_eq!(first.edge_inflation(), None);
        // Copper keeps the hole clearance, whatever its netclass: the HV
        // pad's own 0.4 mm too; holes hole-to-hole.
        let inflation = |field: &Obstacles, item: (Source, usize)| {
            let at = sources(field).iter().position(|&p| p == item).unwrap();
            field.edges().inflations()[at]
        };
        assert_eq!(inflation(&first, (Source::Pad, 3)), HOLE_CLEARANCE);
        assert_eq!(
            inflation(&first, (Source::Track, 0)),
            0.125 + HOLE_CLEARANCE
        );
        assert_eq!(inflation(&first, (Source::PadHole, 2)), 0.4 + HOLE_TO_HOLE);
        answers_as_owned(&board, &first);
        // On another layer the holes are counted on the first already.
        let second = sources(&on(1, false));
        assert!(
            second
                .iter()
                .all(|(s, _)| !matches!(s, Source::PadHole | Source::ViaHole))
        );
        assert!(second.contains(&(Source::Track, 0)));
        // An unplated wall keeps the hole clearance from its net's copper.
        let unplated = wall_obstacles(&board, 0, "SIG", false, true, HOLES);
        assert!(sources(&unplated).contains(&(Source::Pad, 0)));
    }

    #[test]
    fn a_plated_wall_is_stopped_by_its_net_s_holes_alone() {
        let board = board(vec![busy("F.Cu", 0)], &["moving"]);
        let stops = wall_stops(&board, 0, "GND", HOLES).expect("GND holes");
        // The plated GND pad's hole and the still GND via's, at
        // hole-to-hole; no copper.
        assert_eq!(
            sources(&stops),
            vec![(Source::PadHole, 2), (Source::ViaHole, 1)]
        );
        assert_eq!(
            stops.edges().inflations(),
            [0.4 + HOLE_TO_HOLE, 0.15 + HOLE_TO_HOLE]
        );
        answers_as_owned(&board, &stops);
        assert!(wall_stops(&board, 0, "HV", HOLES).is_some());
        assert!(wall_stops(&board, 0, "NONE", HOLES).is_none());
    }

    /// Three busy layers, the through via "moving" moving, and a blind
    /// via standing on the inner and bottom layers only. On the top layer
    /// a track of each other via's net touches its ring: one ending on the
    /// through via's centre, one passing beside the blind via, which is
    /// not on the top layer but counts there.
    fn stack() -> (BoardItems, Via) {
        let mut top = busy("F.Cu", 0);
        top.tracks.extend([
            track("SIG", (3.0, 7.0), (1.5, 7.0), 0.25),
            track("HV", (6.0, 8.4), (8.0, 8.4), 0.25),
        ]);
        let mut inner = busy("In1.Cu", 1);
        let mut bottom = busy("B.Cu", 2);
        let blind = Via {
            span: Span { low: 1, high: 2 },
            ..via("blind", "HV", (6.0, 8.0))
        };
        inner.vias.push(blind.clone());
        bottom.vias.push(blind);
        let me = top.vias[0].clone();
        (board(vec![top, inner, bottom], &["moving"]), me)
    }

    /// A zone on the inner and bottom layers whose clearance exceeds the
    /// netclass rule.
    fn plane() -> Vec<Zone> {
        vec![Zone {
            clearance: 0.6,
            margin: 0.2,
            layers: vec![1, 2],
        }]
    }

    #[test]
    fn a_via_s_fields_answer_as_ones_of_their_own_items() {
        let (board, me) = stack();
        for zones in [Vec::new(), plane()] {
            for split in [HashSet::new(), HashSet::from(["signal", "blind"])] {
                let fields = via_obstacles(&board, &me, &split, RULES, &zones).unwrap();
                answers_as_owned(&board, &fields.field);
                if let Some(apart) = &fields.split {
                    answers_as_owned(&board, apart);
                }
            }
        }
        for allow in [false, true] {
            let stops = own_net_stops(&board, &me, HOLES, allow).unwrap();
            answers_as_owned(&board, &stops.items.unwrap());
        }
    }

    fn keepouts(field: &Obstacles) -> Vec<(Source, usize)> {
        sources(field)
            .into_iter()
            .filter(|&(s, _)| matches!(s, Source::TrackKeepout | Source::ViaKeepout))
            .collect()
    }

    #[test]
    fn a_via_keeps_out_of_via_keepouts_and_a_chain_out_of_track_keepouts() {
        let (board, me) = stack();
        let fields = via_obstacles(&board, &me, &HashSet::new(), RULES, &[]).unwrap();
        // The via keepout of each of the three layers it spans.
        assert_eq!(keepouts(&fields.field), vec![(Source::ViaKeepout, 0); 3]);
        let chain = chain_obstacles(&board, 0, "SIG", 0.25, 0.3, HOLE_CLEARANCE);
        assert_eq!(keepouts(&chain), vec![(Source::TrackKeepout, 0)]);
    }

    #[test]
    fn a_via_inside_a_track_keepout_is_clear_of_it() {
        let mut top = layer("F.Cu", 0);
        top.track_keepouts = vec![square(0.0, 0.0, 2.0)];
        top.vias = vec![via("me", "SIG", (0.0, 0.0))];
        let me = top.vias[0].clone();
        let board = board(vec![top], &["me"]);
        let fields = via_obstacles(&board, &me, &HashSet::new(), RULES, &[]).unwrap();
        let (d, _) = fields
            .field
            .signed_distance(&[V2::new(0.0, 0.0)], f64::INFINITY);
        assert!(d[0].is_infinite());
    }

    #[test]
    fn a_blind_via_s_ring_counts_on_the_field_s_first_layer() {
        let (board, me) = stack();
        let fields = via_obstacles(&board, &me, &HashSet::new(), RULES, &[]).unwrap();
        let ring = fields
            .field
            .picked()
            .unwrap()
            .into_iter()
            .find(|p| {
                p.source == Source::ViaRing && board.layer(p.layer).vias[p.index].id == "blind"
            })
            .unwrap();
        // Last met on the bottom layer, its copper is the top layer's.
        assert_eq!((ring.layer, ring.copper), (2, Some(0)));
    }

    #[test]
    fn a_ring_counted_on_the_first_layer_joins_the_copper_it_touches_there() {
        let (board, me) = stack();
        let fields = via_obstacles(&board, &me, &HashSet::new(), RULES, &[]).unwrap();
        let picked = fields.field.picked().unwrap();
        let joined = fields.field.edges().clearance_obstacles();
        let of = |source: Source, layer: usize, index: usize| {
            let k = picked
                .iter()
                .position(|p| p.source == source && p.layer == layer && p.index == index)
                .unwrap();
            joined[k]
        };
        let ring = |id: &str| {
            let k = picked
                .iter()
                .position(|p| {
                    p.source == Source::ViaRing && board.layer(p.layer).vias[p.index].id == id
                })
                .unwrap();
            joined[k]
        };
        // The top layer's two added tracks follow its six busy ones.
        assert_eq!(ring("signal"), of(Source::Track, 0, 6));
        assert_eq!(ring("blind"), of(Source::Track, 0, 7));
        assert_ne!(ring("signal"), ring("blind"));
        answers_as_owned(&board, &fields.field);
    }

    /// The pairs the board's sets remember.
    fn touches_known(board: &BoardItems) -> usize {
        board.sets.iter().map(|s| s.touches_known()).sum()
    }

    #[test]
    fn via_fields_of_different_nets_join_as_measured_sharing_touches() {
        let (board, me) = stack();
        let signal = board.layer(0).vias[2].clone();
        assert_ne!(signal.net, me.net);
        let field = |via: &Via| {
            via_obstacles(&board, via, &HashSet::new(), RULES, &[])
                .unwrap()
                .field
        };
        let first = field(&me);
        let joined = first.edges().clearance_obstacles().to_vec();
        let known = touches_known(&board);
        assert!(known > 0);
        let second = field(&signal);
        let edges = second.edges();
        assert_eq!(
            edges.clearance_obstacles(),
            edges.unfiltered_clearance_obstacles()
        );
        // Built again, its join empty, the first field finds every pair it
        // asks remembered.
        let known = touches_known(&board);
        let again = field(&me);
        let edges = again.edges();
        assert_eq!(edges.clearance_obstacles(), joined);
        assert_eq!(
            edges.clearance_obstacles(),
            edges.unfiltered_clearance_obstacles()
        );
        assert_eq!(touches_known(&board), known);
    }

    /// Three layers of random copper of three nets, net-less among them:
    /// through and blind vias, every other one moving, tracks of widths up
    /// to 2 mm, some starting on a via of their net, and pads.
    fn random_board(random: &mut Random) -> BoardItems {
        const NETS: [&str; 3] = ["", "A", "B"];
        const WIDTHS: [f64; 4] = [0.2, 0.25, 0.5, 2.0];
        let mut layers: Vec<Layer> = ["F.Cu", "In1.Cu", "B.Cu"]
            .into_iter()
            .zip(0..)
            .map(|(name, ordinal)| layer(name, ordinal))
            .collect();
        let mut moving = Vec::new();
        for k in 0..8 {
            let p = random.point(SIDE);
            let blind = k % 3 == 2;
            let v = Via {
                span: Span {
                    low: i32::from(blind),
                    high: 2,
                },
                ..via(&format!("v{k}"), NETS[random.below(NETS.len())], (p.x, p.y))
            };
            if k % 2 == 0 {
                moving.push(v.id.clone());
            }
            for l in &mut layers[usize::from(blind)..] {
                l.vias.push(v.clone());
            }
        }
        for l in &mut layers {
            for _ in 0..12 {
                let starts = &l.vias;
                let (net, from) = if random.unit() < 0.3 && !starts.is_empty() {
                    let v = &starts[random.below(starts.len())];
                    (v.net.clone(), v.position)
                } else {
                    (
                        NETS[random.below(NETS.len())].to_owned(),
                        random.point(SIDE),
                    )
                };
                let to = random.point(SIDE);
                let width = WIDTHS[random.below(WIDTHS.len())];
                l.tracks
                    .push(track(&net, (from.x, from.y), (to.x, to.y), width));
            }
            for _ in 0..10 {
                let at = random.point(SIDE);
                let net = NETS[random.below(NETS.len())];
                l.pads.push(Pad {
                    shape: Some(square(at.x, at.y, random.uniform(0.3, 1.0))),
                    ..pad(net, (at.x, at.y), random.unit() < 0.5)
                });
            }
        }
        let ids: Vec<&str> = moving.iter().map(String::as_str).collect();
        board(layers, &ids)
    }

    /// The fields of one board share the pairs their sets remember, so
    /// each field after the first joins mostly from them.
    #[test]
    fn every_via_field_joins_copper_as_measuring_every_pair_does() {
        let mut joins = 0;
        for seed in 1..=4 {
            let mut random = Random(seed);
            let board = random_board(&mut random);
            let movers: Vec<Via> = (0..board.layers().len())
                .flat_map(|l| board.layer(l).vias.iter())
                .filter(|v| board.is_moving(v))
                .cloned()
                .collect();
            for me in &movers {
                let fields = via_obstacles(&board, me, &HashSet::new(), RULES, &[]).unwrap();
                let stops = own_net_stops(&board, me, HOLES, true).unwrap();
                for field in [Some(fields.field), stops.items].into_iter().flatten() {
                    let edges = field.edges();
                    let joined = edges.clearance_obstacles();
                    assert_eq!(joined, edges.unfiltered_clearance_obstacles());
                    joins += edges
                        .obstacles()
                        .iter()
                        .zip(joined)
                        .filter(|(o, j)| o != j)
                        .count();
                }
            }
        }
        assert!(joins > 0);
    }

    #[test]
    fn a_pad_on_every_layer_is_one_obstacle_to_a_via() {
        let (board, me) = stack();
        let fields = via_obstacles(&board, &me, &HashSet::new(), RULES, &[]).unwrap();
        let obstacles = fields.field.edges().obstacles();
        let pads: Vec<(usize, u32)> = fields
            .field
            .picked()
            .unwrap()
            .iter()
            .zip(obstacles)
            .filter(|(p, _)| p.source == Source::Pad && p.index == 0)
            .map(|(p, &o)| (p.layer, o))
            .collect();
        assert_eq!(pads.len(), 3);
        assert!(pads.iter().all(|&(_, o)| o == pads[0].1));
    }

    #[test]
    fn a_zoned_via_s_field_holds_the_plain_one_s_items_inflated_apart() {
        let (board, me) = stack();
        let plain = via_obstacles(&board, &me, &HashSet::new(), RULES, &[]).unwrap();
        let zoned = via_obstacles(&board, &me, &HashSet::new(), RULES, &plane()).unwrap();
        assert_eq!(plain.field.picked(), zoned.field.picked());
        let (a, b) = (plain.field.edges(), zoned.field.edges());
        assert!(
            a.inflations()
                .iter()
                .zip(b.inflations())
                .any(|(x, y)| x < y)
        );
        // The inner layer's width change and T-junction keep their
        // obstacles apart in both, their inflations growing alike.
        assert_eq!(a.obstacle_count(), b.obstacle_count());
    }

    #[test]
    fn a_via_s_own_pads_stop_it_as_no_copper() {
        let (board, me) = stack();
        let stops = own_net_stops(&board, &me, HOLES, false).unwrap();
        let picked = stops.items.unwrap().picked().unwrap();
        let pads: Vec<&Picked> = picked
            .iter()
            .filter(|p| p.source == Source::PadStop)
            .collect();
        // The ground pad on each of the three layers.
        assert_eq!(pads.len(), 3);
        assert!(pads.iter().all(|p| p.copper.is_none() && p.index == 2));
    }

    #[test]
    fn a_via_s_overlapping_own_pads_stay_apart_to_its_clearance_checks() {
        let mut top = layer("F.Cu", 0);
        top.vias = vec![via("me", "GND", (0.0, 0.0))];
        // Two pads of its net whose copper overlaps.
        top.pads = vec![pad("GND", (3.0, 0.0), true), pad("GND", (4.5, 0.0), true)];
        let me = top.vias[0].clone();
        let board = board(vec![top], &["me"]);
        let stops = own_net_stops(&board, &me, HOLES, false)
            .unwrap()
            .items
            .unwrap();
        let edges = stops.edges();
        let stop: Vec<u32> = stops
            .picked()
            .unwrap()
            .iter()
            .zip(edges.clearance_obstacles())
            .filter(|(p, _)| p.source == Source::PadStop)
            .map(|(_, &o)| o)
            .collect();
        assert_eq!(stop.len(), 2);
        // Held as no copper, they are not joined as touching copper is.
        assert_ne!(stop[0], stop[1]);
        let between = edges.distances(&[V2::new(3.75, 0.0)], f64::INFINITY);
        assert!(between.obstacle.contains(&(stop[0] as usize)));
        assert!(between.obstacle.contains(&(stop[1] as usize)));
        answers_as_owned(&board, &stops);
    }

    #[test]
    fn a_via_of_no_spanned_layer_is_an_error() {
        let me = Via {
            span: Span { low: 3, high: 4 },
            ..via("me", "SIG", (0.0, 0.0))
        };
        let board = board(vec![layer("F.Cu", 0)], &["me"]);
        let result = own_net_stops(&board, &me, HOLES, false);
        assert_eq!(result.err().map(|e| e.0), Some("me".to_owned()));
    }

    #[test]
    fn moving_vias_of_the_track_s_net_or_another_layer_are_no_obstacles() {
        let a = via("a", "SIG", (0.0, 0.0));
        let b = via("b", "GND", (1.0, 0.0));
        let c = Via {
            span: Span { low: 3, high: 4 },
            ..via("c", "GND", (2.0, 0.0))
        };
        let moving = |via| MovingVia {
            via,
            clearance: 0.2,
            zones: &[],
        };
        let none = moving_via_obstacles(0, "SIG", 0.2, 0.2, &[moving(&a)], 0.25, None);
        assert!(none.is_none());
        let all = [moving(&a), moving(&b), moving(&c)];
        let field = moving_via_obstacles(0, "SIG", 0.2, 0.2, &all, 0.25, None).unwrap();
        assert_eq!(field.len(), 1);
    }
}
