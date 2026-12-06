# Removing layer-change detours

Routing a board in straight lines, then smoothing it, often leaves a track
that drops to the other side through a via and comes straight back through
a second via, with nothing in between that needs the other side. `kibends
unhop` finds such detours, moves the track back onto the layer it left,
as drawn, and deletes both vias. It changes nothing else.

```sh
kibends unhop       # the selection, or the whole board when nothing is selected
kibends unhop -v    # also says why each detour it found stays
```

## What counts as a detour

A detour is a path of straight tracks on an outer layer, F.Cu or B.Cu,
between two vias of one net, where:

- each via joins the path to one or more tracks on one shared layer, the
  one the path moves to, the same at both vias, and to nothing else: a T,
  a cross or any star of tracks meeting exactly on a via's centre counts;
- nothing else of the net touches either via, on any layer: no other
  track, pad, copper shape or via;
- every track at a via ends exactly on its centre;
- each joint of the path is two tracks meeting end to end, and nothing
  else of the net touches the path between the vias.

The path may be of any length and its tracks of any width. Moved, its ends
meet the tracks on the shared layer end to end where the vias were; where
a via joined several, they all keep their ends on that point and meet the
moved path there.

These are not detours, and unhop leaves them alone:

- a path on an inner layer, such as F.Cu → In1.Cu → F.Cu, which is often
  a deliberate stripline;
- a route across three layers, such as F.Cu → B.Cu → In1.Cu;
- a path that branches, or that a pad, a via or another track of its net
  touches on the way;
- two vias already joined by one track on the shared layer.

A hop whose via also holds, on its centre, a track on the path's own
layer, or a track on a third layer, is a detour in every other respect,
but unhop leaves it with reason "branch": the via is that track's only
link to the rest of the route, so removing it would cut the track off.

## Selection

With nothing selected, unhop covers the whole board. Otherwise a detour
counts only when both its vias and every track of its path are selected.
The tracks on the shared layer need not be, since they do not change.
After a run on a selection, the moved tracks are selected; a run on the
whole board selects nothing.

## Why a detour stays

Most detours a board holds are hops that something on the shared layer
needs: an other-net track crossing where the path would land. unhop
removes a detour only where its moved copper keeps clearance on the
shared layer, by the same rules as the [start check](clearances.md#the-start-check):
the netclass clearances, and the edge and hole clearances from the
project file.

A detour it leaves is not listed. The outcome line counts them when none
was removed, and `-v` logs each with its net, its vias' positions and one
of these reasons. A detour one of whose vias another detour's removal
deletes is gone after the run, and is neither counted nor logged.

| Reason | Why |
|---|---|
| clearance | The moved path would come inside a clearance on the shared layer. |
| conflict | Two detours of different nets would move into each other's clearance. Both stay, so the result does not depend on which was found first. |
| zone | A zone of the net reaches either via, or its outline meets the path. Moving the path could cut that zone's connection, or leave part of it an island, after a refill. A zone with no net connects nothing and does not count. |
| locked | A via or a path track is locked. |
| grouped | A via or a path track belongs to a group, such as a length-tuning pattern. |
| diff pair | The net is one of a differential pair; removing its vias alone would make the pair asymmetric. |
| arc | The path holds an arc track. |
| overlapping | The detour shares a via with another, or its path is another's track on the shared layer (below). |
| partly selected | Only some of its vias and path tracks are selected. |
| branch | A via also holds a track of the net, on its centre, on the path's layer or on a third layer, which would lose its connection (above). It takes precedence over every other reason. Where that track is the path of another hop that does not branch itself, selecting both whole leaves both overlapping instead. |

## Two hops in a row

A route that hops twice, F.Cu → B.Cu → F.Cu → B.Cu → F.Cu, holds three
overlapping detours that share their vias. unhop leaves all three, with
reason "overlapping", and a second run finds them again. Select one of
them whole, its two vias and its path, and run unhop on the selection: a
selection run counts only the detours it selects whole, so the selected
one moves and deletes its two vias. A detour that shared one of them is
gone, and is not counted; a second run finds the route's remaining hops.

Two paths on the path's layer that leave one via, each to a via of its
own, are two overlapping detours, and unhop never removes that via:
moving one path alone would leave the other's end where the via was.
Selecting one of them whole does not free it either; both are then left
with reason "branch".

The same holds where a detour's track on the shared layer runs on to a
via that is a T or a star on the detour's layer: that track is the path
of a second detour, and the two are left "overlapping". Select the first
one whole to remove it.

## One pass

unhop judges every detour against the board as it read it. A detour
nested inside another, or one whose path is blocked by copper the same
run removes, is found by a second run.

## Zones and the DRC

unhop never refills zones and never runs the DRC. Refill the zones (B)
after a run, since the moved tracks and the deleted vias change what the
pours flow around, and run KiCad's DRC.

## Length-matched nets

kibends cannot read length rules. Removing a detour changes its net's
length, and the output names every net it changed: check any of them that
is length-matched.

## Then smooth

A moved path keeps its shape, corners included, and it now meets the
tracks of the shared layer end to end. Run unhop first, then
[`kibends smooth`](cli.md) over the nets it changed, to straighten each
route across the place where the vias were.
