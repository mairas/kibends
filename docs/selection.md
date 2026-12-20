# What gets smoothed

kibends smooths what is selected in the PCB editor, or the whole board
when the panel runs with nothing selected (or the command line runs with
`--all`). This page describes how it turns that selection into routes and
which selected vias move with them. With Move footprints on, selected
footprints move too ([Moving footprints](footprints.md)).

After a run on a selection, kibends adds the new tracks, the vias that
moved and the footprints that moved to KiCad's selection, so a second run
needs no new selection. The free vias that Add free vias added are left
out ([Stitching vias](#stitching-vias)). A whole-board run adds nothing to
the selection.

`kibends unhop` reads the selection, or the whole board when nothing is
selected, in its own way: a detour counts only when both its vias and
every track between them are selected
([Removing layer-change detours](unhop.md#selection)).

## Chains

kibends works on chains. A chain is a connected piece of selected tracks
of one net and one width on one layer, its segments joined end to end. A
route that changes layers through a via is one chain on each layer. Each
chain is replaced by a new chain of straight tracks.

All chains of a run are smoothed together, on every layer, so neighbouring
chains make room for each other. Chains of different nets keep their
clearance to each other. Chains of one net neither push nor hold each
other, and may come close, overlap or cross.

A selected arc track is read as short straight pieces along the arc and
replaced by straight tracks like the rest of its chain. A locked arc stays
an arc.

Teardrops are ignored: KiCad redraws them when the zones are refilled.
Selected pads and other items are ignored, and so are selected
footprints unless Move footprints is on.

## What stays where it is

- Locked tracks are never modified. A locked track in the middle of a
  selected route splits it into two chains.
- The tracks, arcs and vias of a selected group, such as a length-tuning
  pattern, stay as drawn, as do those of groups inside it. The tracks that
  touch the group end there.
- The two ends of each chain stay where they are, unless they end at a via
  or on a footprint that moves, or lie inside a pad or a via the chain
  connects to elsewhere (below).
- Every point where other copper of the chain's net touches it stays where
  it is: an unselected track, a copper shape, or the end of another
  selected chain.

## Pads and vias a chain touches

A chain is joined to a pad at the pad's anchor, and to a via at its
centre. KiCad drags only the track ends there along when you later move
the footprint or the via, so kibends keeps those ends there: they stay
where they are, or move with a via or a footprint that moves
([Moving footprints](footprints.md)).

- A point exactly on a pad's anchor or a via's centre stays there, or
  moves with the via or the pad's footprint.
- A track whose centreline runs exactly through a pad's anchor or a via's
  centre gets such a point there. KiCad leaves a via that you drag onto a
  track on the track's centreline without splitting the track; kibends
  splits it there into two tracks that end at the via.
- Selected tracks whose copper overlaps a pad or a via's ring away from
  its anchor get a stub: a new straight track to the anchor, as wide as
  the copper there allows, so that no copper changes. It leaves their
  centreline at the point nearest the anchor or, on a pad, at the middle
  of a stretch of the centreline inside the pad or at a track end inside
  it, whichever of these gives the widest stub. Where the tracks pass the
  pad or via, they are split there, and the three meet as a T that moves
  freely. This
  holds for every pad the tracks touch, whatever its shape, through-hole
  pads included, and for every via, selected or not, moving or staying. A
  stub can be as thin as the overlap it replaces, or as narrow as a
  fine-pitch pad; KiCad's DRC reports one under the board's minimum width.
- Where none of those points gives a stub, as where a custom pad's
  anchor lies outside its copper, an L-shaped pad turns away from the
  track, or the stub would have no width, the tracks connect to the pad or
  the via at one point instead: of those points, the one nearest the
  anchor whose track copper reaches the pad's or the via's. A track whose
  copper only grazes a pad connects at the point of its centreline
  nearest the pad. The tracks are split there and their chains end there,
  held in place; the rest of their stretch inside the pad moves freely.
  Tracks that touch a pad apart from each other get a point each. Tracks
  that the selection already joins to the anchor, or to such a point,
  through other selected tracks, grouped ones included, or through stubs
  to other pads or vias, get none: that copper connects them, and they
  move freely. A
  track that ends on or passes through an anchor outside the pad's
  copper, where its copper misses the pad, is not held there.
- A via that may move gets no such point, since KiCad drags only the
  track ends on its centre along. A track that touches it away from its
  centre without a stub keeps it from moving, unless the rest of the
  selection joins that track to the via, and then connects to it at such
  a point.
- An end inside a pad or a via's ring whose route already reaches the
  anchor, or the point where it connects to the pad or via, and that no
  other copper touches, is free: the pad or via joins everything that end
  touched. A dead end there shrinks into it, and its track is deleted.
- A stub whose T the run draws into the anchor merges away, and the
  tracks that met it there end on the anchor.
- A track end on a pad's anchor or a via's centre, a stub's included, or
  on the point where tracks connect to the pad or via, counts as part of
  the pad or via: it holds no selected track already
  connected to the pad or via through the selection, and holds any other
  track where their copper touches, as the pad or via does.

A split track, a stub and the track it hangs off are replaced only when
the run changes one of their chains. A run that changes nothing commits
nothing, stubs included. Tracks of a selected group get no stub.

KiCad connects a track to a pad or via wherever their copper overlaps, so
these rules keep every connection. After a run that changes a chain,
its tracks connect to every pad or via they touch through a track end of
the selection: on its anchor, or, where no stub fits, on the one point
where those tracks connect to it. Copper that a
chain slides over during the run, but did not touch before it, is not
joined to it: the next run finds that overlap and joins it.

## Junctions and T-ends

Where three or more selected tracks of one net meet at their ends, the
selection branches. It is split into chains that end at the junction. The
junction moves with them unless other copper of the net holds it, and the
branches meet at one point again in the result. Tracks of two widths that
meet end to end, as where a route narrows, branch the same way. Since wide
tracks weigh more, such a junction moves toward the wide side, and a loose
neck-down slides to the wide route's other end
([Track width](panel.md#track-width)).

A track that ends on the middle of another, a T, branches there too: the
other track is split at the point nearest the end, and the end moves onto
it. If that is not clean, for example the track crosses the other instead
of ending on it, runs along it, or other copper, such as a pad, is on its
end, the end keeps its place and the other track is held where they touch.
An end on the centre of a via keeps its place too, whether the via moves
or not. A via that may move carries the end, and moves only when the rest
of the selection joins the other track to it as well; otherwise it stays,
since the end is the other track's only connection to it.

Tracks of two widths that overlap, as at a neck-down whose narrow track
ends inside the wide one's copper rather than on its end, stay separate
chains, held where one reaches the other.

## Tracks of one net that cross

Where selected tracks of one net overlap or cross away from their ends,
nothing holds them together, and the run may move them apart, even where
that overlap was their only connection. A stub drawn past the track it
crosses may come off it. Draw such a stub to end on the track, as a T, or
check the ratsnest after the run.

## Loops

A closed loop is cut where copper of its net touches it (a junction,
another track, a pad or a via) and smoothed from there. A loop that
nothing of its net touches is cut at its first point. A loop that
surrounds nothing shrinks: to nothing when it is held at one point, and
its tracks are deleted, or to a line when it is held at two.

## Vias

An unselected via stays where it is and holds the chain ends on its
centre.

Select a via together with its tracks to let it move with them. A selected
via moves when all of these hold:

- it is not locked;
- it is not on a net of a differential pair (see
  [Differential pairs](differential-pairs.md#vias));
- every copper item of its net touching it on a layer it spans, or
  touching a chain end it carries on that end's layer, is a zone of its
  net, or a selected track or via that the selection joins to it (below);
- on each layer where a selected track touches it, it carries a chain end
  on that layer, or a zone of its net reaches it there;
- it carries no end of a group's track;
- it is not at the edge of a zone of its net, where moving it might lose
  the connection it has now;
- it carries a chain end, or a zone of its net reaches it.

A chain end on a selected via's centre belongs to that via, which carries
it when it moves and holds it when it stays; of vias stacked on one
centre, the one with the smaller id. The selection joins two selected
vias when selected chains lead from one to the other through selected
vias and junctions, each chain with one end belonging to the via before
it, or meeting the chain before it, and the other to the via after it.
A chain that runs through the centre of a selected via that may not move,
locked or on a net of a differential pair, on a layer the via spans, also
leads to it, since the via holds the chain's vertex there. It joins a selected track to a
via when one of the chains the track is part of is joined to it so. These
connections hold whichever of the vias move, so moving a via loses
nothing joined to it. Unselected and locked tracks, pads, copper shapes
and unselected vias are never joined.

One chain end is enough. A pad's fan-out via moves along its track toward
the pad until the pad stops it, unless the via may sit in the pad (Allow
via in pad in the panel, `--allow-via-in-pad` on the command line). Use
that only where the fabricator fills and caps vias in pads: KiCad's DRC
does not check via-in-pad.

Where two selected tracks meet at the centre of a moving via, the chain is
cut there into two chains that end at the via, and both move with it. So
is a selected track whose centreline runs through the via's centre, as
after you drag the via onto it, and a stub from a track that passes the
via (see above). A selected track that touches a via with no chain end on
its centre on the track's layer, which only a group's track can, holds the
via where it is unless a zone of its net reaches the via on that layer.
Otherwise the via could slide off the track and be left connecting a
single layer.

Vias of one net set close together, such as a few vias where a wide track
changes layers, may touch each other and the tracks ending at their
neighbours. A selected track whose copper reaches a neighbour's ring gets a
stub to its centre, as above. When selected tracks run from via to via,
the selection joins them, and each moves on its own. They may draw closer together, down to
the hole-to-hole clearance.

Through, blind, buried and micro vias move alike, each on the layers it
spans. Copper on a layer a via does not reach neither moves with it nor
holds it. Stacked vias of one net, such as a micro via on a buried via,
touch each other, so they hold each other where they are unless selected
chains join them through another selected via.

### Why a selected via stays

A selected via that does not move stays because:

- it is locked;
- it is on a net of a differential pair;
- a track of a group ends at it;
- other copper of its net touches it, or touches a chain end it would
  carry on that end's layer: an unselected or locked track, a pad, a
  copper shape, an unselected via, or a selected track or via that the
  selection does not join to it;
- a selected track touches it on a layer where no selected chain ends at
  it and no zone of its net reaches it, such as a group's track passing
  over it;
- it sits at the edge of a zone of its net, so moving it might lose the
  connection it has now;
- no selected track ends at it and no zone of its net reaches it.

The command line's `--verbose` names each such via and its reason.

### Stitching vias

A selected via that no selected track ends at, and that no copper but a
zone of its net touches, is a stitching via. It moves too, even when the
selection holds no tracks or only locked ones. It has no length to
shorten, so only the copper around it moves it: it backs away from other
nets' copper close by until the pushes balance. Ground vias are also drawn
toward signal vias near them, and toward through-hole signal pins that
change layers ([Return vias](return-vias.md)).

Unselected stitching vias near the selection can be added to it: Add free
vias in the panel, on by default, or `--add-free-vias` on the command
line, off unless the board's settings file turns it on
([The board's settings file](cli.md#the-boards-settings-file)). A run then also moves each free via, one no track
touches and no copper but a zone of its net reaches, that lies within the
attraction range of a selected via, centre to centre, or of a selected
track's copper edge. Only what you selected counts: an added via does not
widen the range. Locked vias, vias on a net of a differential pair, and
vias of a group or tuning pattern are never added. The option does
nothing while Attraction is 0 and in a whole-board run. The run's summary
and the panel's Scope row count the vias added, and `--verbose` names
each with its position. An added via that starts inside a clearance
refuses the run, as selected copper does, and the refusal names it as
added by what turned free vias on, the option or the board's settings
file. After a run the added vias are left out of the
selection, so a second run adds from what you selected, not from them.

### Vias in zones

A moved via stays inside the zones of its net that reached its ring, on
each layer where one did, and keeps the zone's clearance from other nets'
copper there, so that the next refill connects it again. kibends works
from the zone outlines and priorities, not from the current fill, which
may be out of date.

A zone with no net connects nothing, as KiCad fills it, so it is no
via's zone, not even of a via with no net.

Thermal reliefs, island removal, hatched fills and a zone's minimum width
through narrow necks are not modelled. A via can end up where the refill
leaves no copper, in a gap of a hatch, or connected only through a narrow
neck. KiCad's DRC reports those.
