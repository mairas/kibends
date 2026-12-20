# Moving footprints

With Move footprints on, a run moves footprints as well as tracks and
vias. Each footprint that may move slides and rotates as one rigid piece,
carrying the selected tracks that end on its pads, while the tracks
around it are smoothed. Moving footprints is experimental and off by
default.

## Switching it on

| Panel switch | Command line | Settings key | Default |
|---|---|---|---|
| Move footprints | `--move-footprints`, `--no-move-footprints` | `move_footprints` | off |
| Rotate footprints | `--rotate-footprints`, `--no-rotate-footprints` | `rotate_footprints` | on |

Rotate footprints applies only while Move footprints is on, and the panel
disables it otherwise. Off, every footprint that moves keeps its
orientation.

The board's settings file keeps both, as it keeps the panel's other
fields: the panel writes them after each smooth that commits
([Settings file](panel.md#settings-file)), and the command line follows
the file unless a flag overrides it
([The board's settings file](cli.md#the-boards-settings-file)).

## Which footprints move

The candidates are the selected footprints, those of selected groups
included, or in a whole-board run every footprint of the board. A
selected pad does not make its footprint a candidate.

Every candidate moves unless one of the reasons below holds it, and that
includes footprints that no track ends on, such as fiducials, test points
and parts not yet routed. Those have no track to shorten, so only the
push of the copper around them moves them, as it moves a
[stitching via](selection.md#stitching-vias). Lock a footprint to keep it
where it is.

In a run on a selection, select the tracks on a part's pads along with
the part: an unselected track on one of its pads holds it in place.

## Why a footprint stays

A candidate stays as drawn when:

- it is locked;
- it is in a group, or holds a group of its own;
- it holds an item kibends does not move with it: a zone, a rule area, a
  text box, or an item kibends cannot read;
- it holds copper text: a text, or a visible field, on a copper layer;
- it holds a shape on Edge.Cuts, which would move the board's outline;
- it holds no copper, such as a footprint of unplated holes alone, or
  holds copper kibends does not model, such as a bezier copper shape;
- a track of a group ends on one of its pads;
- a track on one of its pads holds a coupled section of a differential
  pair ([Differential pairs](differential-pairs.md));
- other copper of a pad's net touches its copper, and the run would not
  keep that contact: an unselected or locked track, a via, a via in one of
  its pads included, as under an exposed pad, another footprint's pad or
  copper shape, a copper shape of the board, or a selected track that the
  selection does not join to that pad through the tracks ending on it, as
  it joins tracks to a via ([Vias](selection.md#vias));
- its copper or one of its holes starts inside a clearance, or its
  courtyard starts overlapping another footprint's
  ([The start check](#the-start-check)). Where two footprints that would
  move start too close, both stay.

A footprint that stays holds the tracks on its pads, as any pad does.

The command line prints one line counting the footprints that stay, such
as `3 footprints stay fixed (-v names each and why)`, and `-v` names each
with its reason. The panel's report counts them too, and its run log
names each and why ([Run logs](cli.md#run-logs)); the panel does not
list them, since a whole-board run can leave hundreds.

## How a footprint moves

A footprint that moves is one rigid piece. Its pads, copper shapes, holes
and courtyards move together, and so do its fields, texts, graphics and
3D models. It carries the ends of the selected tracks on its pads'
anchors, and on the points where tracks connect to a pad away from its
anchor ([Pads and vias a chain touches](selection.md#pads-and-vias-a-chain-touches)),
as a moving via carries the track ends on its centre, so its tracks stay
connected.

Its position and rotation are optimized together with the tracks: the
tracks it carries pull it to shorten them, and the copper of other nets
pushes its pads and copper shapes away, as it pushes tracks; other
footprints' pads push its pads away whatever their nets
([Holes, pads and zones](#holes-pads-and-zones)). While optimizing, it may
rotate by any angle.

After optimizing, the rotation is rounded to a whole number of 0.1°
steps, about the centroid of the footprint's copper, which stays where
the optimizer put it. It is the rotation that is rounded, not the angle,
so a footprint drawn at an angle off the 0.1° grid keeps its offset from
it. Its origin is rounded to KiCad's 1 nm grid. The rounding of the rotation
moves a point of its copper by at most 0.05° at the point's distance from the
centroid, about 9 µm at 10 mm. kibends checks no clearance after the
rounding; KiCad's DRC reports any it breaks.

The report lists each footprint the run moved, by reference: how far its
origin moved, where to, and its orientation, adding "without rotating"
for one that was not let rotate.

## Footprints that keep their angle

A footprint whose field `Kibends.Rotate` holds `false` moves without
rotating, whatever Rotate footprints says. Use it for a part whose
orientation matters, such as a connector, while the parts around it
rotate.

- `false`, in any case and with spaces around it ignored, keeps the
  footprint's orientation.
- `true`, or no such field, leaves it to Rotate footprints.
- Any other value is ignored, with a warning naming the footprint and the
  value.

The field cannot make a footprint rotate while Rotate footprints is off.
The field's name must be written exactly so.

Add the field in the footprint's properties, or add it to the symbol:
Update PCB from Schematic copies a symbol's fields to its footprint.
Keep the field hidden, or on a layer other than copper, since visible
text on a copper layer keeps the footprint fixed.

## Courtyards

A moving footprint's courtyard, its outline on F.CrtYd or B.CrtYd, is kept
0.01 mm from the courtyard of every other footprint on the same side,
moving or standing still. Courtyards push each other only within 0.25 mm
beyond that gap, a much shorter reach than the copper's push (Repulsion's
range), so parts can end up close together.

- A footprint whose courtyard starts overlapping another's, crossing it
  or holding it whole, stays where it is; KiCad's DRC reports the overlap.
- One whose courtyard starts touching another's, or nearer than 0.01 mm,
  moves, and the run brings the two no nearer.
- A footprint without a courtyard moves with its copper alone, and only
  the clearances of its copper and holes keep it from other parts. A
  courtyard whose outline does not close is ignored, as if absent; KiCad's
  DRC reports it as malformed.

## Holes, pads and zones

The holes of a moving footprint, plated and unplated, move with it. Each
keeps the hole clearance from other copper, but a plated hole's own net,
and hole to hole from every other hole, the values that the project's
Board Setup or `--hole-clearance` and `--hole-to-hole` give
([Clearances](clearances.md#where-the-values-come-from)). A slotted hole
is kept by its real outline.

A moving pad keeps the netclass clearance from other nets' copper on
every copper layer it has copper on, or its own clearance where the pad
or the footprint overrides it. From every other footprint's pads on a
copper layer both have copper on, moving or standing still, it keeps the
larger of the two pads' clearances whatever their nets, so that a track
between two parts' pads of one net never pulls one pad onto the other.
Another footprint's pad of its net pushes it only within 0.25 mm beyond
that clearance, as courtyards push each other; one of another net pushes
it as other copper does. The pads of one footprint may stay as
close to each other as they are drawn. A pad stays inside the zones of
its net that connect it, so that the refill reconnects it, and out of
rule areas that keep out pads. Each point of the pad's outline stays
inside those zones, kept a little within their edge, or goes no further
outside than it was drawn, so a pad drawn across a zone's edge holds its
footprint where it is. To let such a part move, enlarge the zone, or
connect the parts with tracks and draw the zones once the layout is done. Unless Allow via in pad is on, a moving
pad does not newly cover a via of its net.

## The start check

A run checks the copper as drawn before it changes anything
([The start check](clearances.md#the-start-check)). A footprint whose
copper or hole starts inside a clearance, or whose courtyard starts
overlapping another's, does not refuse the run: it stays fixed, with the
place for its reason, and the run goes on without moving it. A pad drawn
nearer another footprint's pad of its net than their clearance, but apart
from it, is no such place: the footprint moves, and the run brings the two
no nearer. One that touches or overlaps it is connected to it, and stays
([Why a footprint stays](#why-a-footprint-stays)). Selected
tracks and vias that start inside a clearance still refuse the run, which
commits nothing and names each place.

## What only KiCad's DRC checks

Refill the zones and run KiCad's DRC after a run that moved footprints.
kibends does not check:

- the clearances the rounding of a rotation may break;
- courtyard rules beyond overlap, such as a custom rule that keeps
  courtyards farther apart;
- silkscreen and solder mask: silk over pads or other silk, and mask
  clearance and bridges between pads;
- rule areas that keep out footprints;
- custom DRC rules and board minimums, as for tracks
  ([What only KiCad's DRC checks](clearances.md#what-only-kicads-drc-checks));
- thermal reliefs, island removal and narrow necks in the zones its pads
  connect to.

Nor does kibends know what else limits where a part may go, such as its
height or a connector's place at the board's edge. Lock such parts, or
leave them unselected.

## Undo and the selection

A run that moves footprints is still one undo step in KiCad: one Ctrl+Z
puts the footprints, vias and tracks back. A moved footprint is updated
in place, keeping its id and its pads'. If a footprint the run moves
changed in KiCad after the run read it, the run commits nothing.

After a run on a selection, the footprints it moved are added to KiCad's
selection, with the new tracks and the moved vias.
