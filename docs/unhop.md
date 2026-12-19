# Removing layer-change detours

Routing a board in straight lines, then smoothing it, often leaves a track
that drops to the other side through a via and comes straight back through
a second via, with nothing in between that needs the other side. `kibends
unhop` finds such detours, moves the track back onto the layer it left,
as drawn, and deletes the vias, but one that other copper of the net
needs ([A via that stays](#a-via-that-stays)). It changes nothing else.

```sh
kibends unhop       # the selection, or the whole board when nothing is selected
kibends unhop -v    # also says why each detour it found stays
```

## What counts as a detour

A detour is a path of straight tracks on an outer layer, F.Cu or B.Cu,
between two vias of one net, where:

- each via joins the path to one or more tracks on one shared layer, the
  one the path moves to, the same at both vias: a T, a cross or any star
  of tracks meeting exactly on a via's centre counts;
- nothing else of the net needs at least one of the vias
  ([A via that stays](#a-via-that-stays));
- every track at a via ends exactly on its centre;
- each joint of the path is two tracks meeting end to end, and nothing
  else of the net touches the path between the vias, but copper that
  also touches one of the vias, which keeps that via.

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

## A via that stays

Where other copper of the net touches a via, and does not meet the tracks
the via joins on the shared layer or the moved path there, the via stays,
and the path still moves: the moved path ends on the via's centre on the
shared layer, and the via joins it to that copper as before. A test point
pad on the path's layer that overlaps the via's ring is one such: the pad
keeps the via, and the other via goes. So is a track on the path's own
layer, or on a third layer, that ends on the via's centre: the via is its
link to the rest of the route. A pad the via sits in on the shared layer
keeps nothing, since it meets the tracks the via joins there. Where
something needs both vias, moving the path would delete neither, and
unhop leaves it alone.

unhop moves a path only where the next run could not move it back: at
least one end of the moved path must be open. An end at a via that stays
is open when the via then holds tracks on the shared layer alone. An end
at a deleted via is open when two or more tracks meet the moved path
there, or when the one track there runs on, on the shared layer, to a
junction, a dead end, or a via that holds tracks on the shared layer
alone. It is open too where that track is the path of a neighbouring
detour that unhop leaves for clearance, a zone, a lock, a group, a diff
pair or an arc, or of one that is no detour since other copper of its net
touches its path: the next run sees the moved path and that neighbour as
one path, which holds the neighbour's tracks or meets that copper, and
leaves it too. Where the neighbour is blocked only by another net's
copper that the same run moves away, the next run may move the joined
path and delete two more vias. A neighbour left for any other reason, partly
selected, conflict, both vias stay or both ends continue, does not open
the end. Where both ends of the moved path would run on to vias that
hold tracks on another layer, the moved path would be a detour again,
and unhop leaves it with reason "both ends continue". unhop judges this
on the board as it read it, so where the same run deletes the via an end
runs on to, a second run moves that detour.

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
of these reasons. A detour that shares a via with a removed detour is gone
after the run where that via goes, or where it stays and the removed
detour's moved path lies on the left one's layer there and the via holds
tracks on no other layer; it is then neither counted nor logged.

| Reason | Why |
|---|---|
| clearance | The moved path would come inside a clearance on the shared layer. |
| conflict | Two detours of different nets would move into each other's clearance. Both stay, so the result does not depend on which was found first. |
| zone | A zone of the net reaches either via, or its outline meets the path. Moving the path could cut that zone's connection, or leave part of it an island, after a refill. A zone with no net connects nothing and does not count. |
| locked | A via or a path track is locked. |
| grouped | A via or a path track belongs to a group, such as a length-tuning pattern. |
| diff pair | The net is one of a differential pair; removing its vias alone would make the pair asymmetric. |
| arc | The path holds an arc track. |
| both ends continue | Both ends of the moved path would run on to vias that hold tracks on another layer, and neither through a detour left for a reason the next run would find again, nor through a path other copper of its net touches, so the next run would move it back ([A via that stays](#a-via-that-stays)). |
| partly selected | Only some of its vias and path tracks are selected. |
| both vias stay | Moving it would delete neither via: a detour that shares one of them and stays keeps it, since its path still ends there, and other copper of the net, or another such detour, keeps the other ([A via that stays](#a-via-that-stays)). Where other copper keeps both vias whatever its neighbours do, it is no detour and is not logged. |
| beside a moved detour | It shares a via with a removed detour, and their paths leave that via on different layers or move to different layers, so only one of them can move. It is logged only where it is still a detour after the run, as on a four-layer board where the removed detour moved to an inner layer and its via stays. |

## Several hops in a row

A route that changes layer at every via, F.Cu → B.Cu → F.Cu → B.Cu →
F.Cu, holds a detour between each two vias in a row, each sharing a via
with the next: each path is the next one's track on the shared layer.
Only one of two detours that share a via this way can move, since moving
it deletes that via, or, where the via stays, puts the moved path on the
other's layer there. unhop judges every one of them for everything else
first, clearance and conflict included, and only then picks among those
that may move: the shorter path moves, and of two of equal length the
one their vias' ids pick, so that every run picks the same. The other
stays as it is, its end on the moved path's layer where the via was, so
the two meet end to end and the route stays connected; it is no longer a
detour, and is neither counted nor logged. A detour that shares no via
with a moved one may move too: of three hops in a row whose outer paths
are the shorter, both outer ones move, and the middle path joins them on
their layer. Where the middle path is the shorter, both its ends run on
to vias that hold tracks on the other layer, so it stays ("both ends
continue") and the outer ones move. Where an outer one stays for
clearance or another reason the next run would find again, the middle
one moves, since the route left holds that outer path and cannot move
either ([A via that stays](#a-via-that-stays)). A neighbour left for
clearance, a zone, a lock, a group, a diff pair or an arc, or one that
other copper of its net touches, does not hold a detour back. A neighbour
left as partly selected, conflict, "both vias stay" or "both ends
continue" can: where both ends of a detour run on through such
neighbours to vias that hold tracks on the other layer, the detour stays
as "both ends continue".

In a selection run, a detour counts only when it is selected whole. A
partly selected neighbour can hold back a detour selected whole: selecting
the middle hop of three moves nothing, since both its ends run on through
the outer ones, which stay. Select the whole route to remove its hops.

Two paths on the path's layer that leave one via, each to a via of its
own, are two detours judged as any other, and both may move. The via
they share then goes, but where something else needs it, and both moved
paths meet the tracks it joined on the shared layer. Where one of them
stays, for clearance or any other reason, the via stays too and joins
its path to the moved one. Where neither may move alone, since each
needs the other's path gone for their via to go, unhop weighs them
together, and both move where both can. Where one stays and the other's
far via stays too, the other is left as "both vias stay".

## One pass

unhop judges every detour against the board as it read it. A detour
nested inside another, one whose path is blocked by copper the same run
removes, or one whose ends both run on to vias the same run deletes, is
found by a second run.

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
