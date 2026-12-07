# The panel

The panel is a small window for selecting, running, looking at the result
in KiCad and running again. It runs two operations: Smooth, which
shortens and rounds the selected tracks, and Unhop, which removes
layer-change detours ([Removing layer-change detours](unhop.md)). The
window stays above other windows, except on Wayland, which does not allow
it.

Open it with the kibends button in the PCB editor's toolbar, which the
plugin from KiCad's Plugin and Content Manager adds (see
[Install](../README.md#install)), or by running `kibends-panel`, which
comes with the `gui` extra.

There is one panel per KiCad: pressing the button again, or starting
`kibends-panel` again for the same KiCad, brings the open panel to the
front instead of opening another. A panel started from a terminal talks
to the KiCad that `KICAD_API_SOCKET` names, or to KiCad's default socket.
KiCad gives the panels it starts a token (`KICAD_API_TOKEN`) that is new
each time KiCad starts, and the panel counts as that KiCad's only with the
same token: after KiCad restarts, the button opens a new panel, and a
panel started from a terminal without the token is a panel of its own.

<img src="images/panel.png" width="400" alt="The panel after a run on a selection of HALMET">

## Layout

From the top, the window holds:

- the scope line, which both operations share;
- the Smooth card, open when the panel opens;
- the Unhop card, folded when the panel opens;
- the report area, which shows the report of the latest run of either
  operation, and is empty while a smooth runs.

Each card's header line has a fold arrow and the card's title on the
left, and its button on the right. The arrow folds or unfolds what is
inside the card: Smooth's fields, or what Unhop does. Under that, outside
the fold, each card has a status line, which says "No result yet" until
the operation first runs, then its latest result and how long ago, such
as "Settled: 3 chains, 2 vias changed · 3 min ago" or "Removed 2 detours
(4 vias) on 2 nets · just now". A failure, or a stop that committed
nothing, leaves the status line as it was, except a failure during the
commit, after which it says the commit may have landed. Opening another
board clears both status lines.

Outside its fold, the Smooth card also holds the graph, then its progress
line with the time, then Next level and Stop.

## Scope line

The top line says what Smooth or Unhop will touch, and is refreshed about
once a second:

- **Selection**: 12 of 1567 tracks, 3 of 210 vias. Arcs and the members
  of selected groups count as tracks.
- **Whole board**: 1567 tracks, 210 vias (nothing selected).

It also says when KiCad cannot be reached, has no board open, or is busy
with an open tool or dialog. Smooth and Unhop are disabled until the
panel can run.

## Fields

The fields are Smooth's; Unhop has none. They start at their defaults
each time the panel opens and keep their values while it stays open.
Lists take commas or spaces. An invalid value disables Smooth, not Unhop,
and shows a message under its field once you leave it. A folded Smooth
card, or a folded Advanced, says how many of its fields need a fix, with
a warning sign beside its arrow.

| Field | Default | What it does |
|---|---|---|
| Ground nets | detected | The nets whose vias and through-hole pads are returns for the others ([Return vias](return-vias.md)). |
| Time limit | none | Seconds each spacing level may optimize. At the last level, the run stops and commits the best result so far. |
| Max iterations | 200 | Iterations each spacing level may take. A coarse level that reaches it hands over to the next, whose count starts again; at the last level, the run stops and commits the best result so far. Raise it for large selections that stop at the cap. |
| Weight by width | on | Wide tracks weigh more, so thin tracks give way to them ([Track width](#track-width)). Off, every track weighs the same. |
| Add free vias | on | Also move the unselected stitching vias within Attraction's range of a selected via or a selected track's copper ([Stitching vias](selection.md#stitching-vias)). Ignored, and disabled, while Attraction is 0, and in a whole-board run. |
| Allow via in pad | off | Let a moving via settle inside a pad of its own net. Use it only where the fabricator fills and caps vias in pads ([Vias](selection.md#vias)). |

The caption under Ground nets says how the nets were found. Typing in the
field makes the list yours; Use detected, or emptying the field, goes back
to detection, and so does opening another board. The field is ignored
while Attraction is 0.

Under Advanced:

| Field | Default | What it does |
|---|---|---|
| Repulsion | 0.5 | How strongly tracks and vias keep away from other nets' copper, relative to length. It rounds bends and centres tracks in free space. 0 pulls tracks tight against obstacles at exactly the clearance. |
| range | 1 mm | How far beyond the clearance that push reaches. |
| Attraction | 1.15 | How strongly ground vias and signal vias, and the through-hole pads among them, pull each other ([Return vias](return-vias.md)). 0 turns it off. |
| range | 3 mm | Distance at which that pull fades out: centre to centre between two vias, from a pad's hole wall to a via's centre. |
| Spacing | 1.6, 0.4, 0.1 mm | The distances between track points that the run works at, coarsest first: at most 8 values, each smaller than the one before, the last at most 0.1 mm. The coarse levels straighten long tracks quickly, the last adds the detail around copper. A coarse level hands over to the next when the tracks settle, the time limit runs out or it reaches Max iterations. One value runs at it alone, which rarely helps. |

Restore defaults resets the fields under Advanced, and leaves Ground
nets, Time limit, Max iterations, Weight by width, Add free vias and Allow
via in pad as they are.

With the defaults, a 90° corner around a pad gets a bend radius of about
1.3 mm. More Repulsion or a longer range widens bends and spreads tracks
further from their neighbours where there is room.

The edge, hole and hole-to-hole clearances come from the project file (see
[Clearances](clearances.md)); the panel has no fields for them.

## Track width

With Weight by width on, the default, each selected track's length and
its push away from other copper count in proportion to its width, against
the narrowest selected track: a millimetre of a 1.5 mm track costs 7.5
times one of a 0.2 mm track. Where widths are sized for current, a
track's resistive loss is in proportion to its width times its length, so
the run trades the thin tracks' length for the wide ones'. A moving via
weighs as the widest selected track whose end it carries.

- Where a wide track and a thin one compete for room, as around one
  corner, the thin one gives way and the wide one takes the shorter path.
  Tracks that do not compete keep their shapes.
- A point where widths meet and that nothing holds moves toward the wide
  side. A loose neck-down, where a route narrows with no pad or via at the
  change, slides to the wide route's other end, and the wide part can
  vanish. A via where a wide track forks into thin ones slides back along
  the wide track, lengthening the thin branches. Where the wide part must
  stay, hold the change with a pad or a via that stays, or lock a track.

Turn Weight by width off (`--equal-weight` on the command line) where
width does not follow current: wide ground returns, widths set for
impedance, or wide tracks drawn for heat rather than current. Those would
otherwise push the signals beside them aside.

## Running

A card's button starts its operation. While either runs, both buttons and
every field are disabled. Return presses the button that has the focus;
in a field, or with no button focused, it does nothing. When
a smooth starts, the focus moves to Stop, and Return never presses Stop
or Next level, so a held Return cannot change the run it started; when
the run ends, the focus goes back to the button of the operation that
ran.

Smooth's progress line names the stage: reading, building obstacles,
optimizing (with the spacing level and the iteration), simplifying and
committing. The time since the button was pressed is beside it. While an
unhop runs, Unhop's status line names its stage, reading or committing,
and its time instead, and turns into its result when it ends.

The graph in the Smooth card plots how much the selected tracks' summed
length has changed since the start, by iteration. It appears when the
first smooth starts and then stays, folded card or not, and an unhop
leaves it as it is. A dashed line marks where each finer spacing level
starts. The graph shows the length before the final simplification, so
it differs slightly from the figure in the report.

Stop, or Esc, ends optimizing and commits the best result so far. A stop
before optimizing commits nothing. Once the run simplifies the result,
it can no longer stop.

Next level ends the coarse spacing level the run optimizes at and goes
on at the next, finer one from the best result so far, as the time limit
or Max iterations does when it ends a coarse level; the time limit and
the iteration count then start again. Use it when the graph has flattened at a coarse level: stopping
there would commit a result laid out at the last spacing but never
refined at it. It is enabled only while optimizing before the last
level, and after a press it reads "Moving on…" and stays disabled until
the run reaches the next level. A press ends only the level it was made
at: if that level settles by itself first, the press is dropped and the
run optimizes the next level as it would have, with Next level enabled
again. At the last level, Stop ends the run.

An unhop cannot be stopped: it takes a few seconds even on a large
board, nearly all of it reading the board from KiCad. Stop stays
disabled and Esc does nothing while it runs.

Closing the window while a smooth can still stop asks whether to stop it
and close. Later in a smooth, and during an unhop, the window closes when
the run ends, unless the run fails: then it stays open on the failure,
which may say the commit may have landed, and closing again closes it. If
the smooth reaches the point where it can no longer stop
while the question is open, the question goes away and the window stays
open on the run's outcome.

## Smooth's report

When a smooth ends, the report says how it ended and what it committed:

- **Length**: the summed length change of the chains it changed.
- **Changed**: how many [chains](selection.md#chains) and vias it changed.
- **Optimized**: its iterations and time.
- **Rejected**: its edge moves refused, each a step of a track segment
  that would have entered a clearance.
- **Note**: for a run stopped before the last spacing level, that the
  result is laid out at the last spacing but less refined.
- **Scope**: the selection or whole board it read, and the free vias it
  added, if any.
- **Warnings**: the warnings the run logged, if any, behind a show link.

The headline names the ending:

- **Settled**: the run finished.
- **Stopped**: you pressed Stop.
- **Stopped at the time limit** or **at the iteration cap**: the last
  spacing level reached Time limit or Max iterations, and the run
  committed the best result it had.
- **Stopped on abnormal bursts**: the optimizer could not improve the
  result further and committed the best it had, which may fall short of
  the smoothest.
- **Nothing to do**: the tracks are already as short and smooth as these
  settings allow, and nothing was committed.
- **Stopped; nothing changed**: you pressed Stop before the run changed
  anything.

## Unhop's report

When an unhop ends, the headline says what it did:

- **Removed 2 detours (4 vias) on 2 nets**: committed as one undo step.
- **No detours removed; 3 left**: it found detours, but none could move.
  The panel does not list them; [Why a detour stays](unhop.md#why-a-detour-stays)
  gives the reasons a detour stays.
- **No detours found**.

Below it, the report names the scope, selection or whole board. A box
with a Copy button lists the nets changed and, for each detour removed,
its net, its layers and where its two vias were, in the board's grid
coordinates. Check the length-matched nets among them, and refill the
zones. The warnings the run logged, if any, are behind a show link, as in
Smooth's report.

## Failures

A run of either operation is one undo step in KiCad. A failure says what
failed and what to do, with any long detail in a box with a Copy button;
the operation's button tries again. "KiCad is busy" means a tool or
dialog is open in the PCB editor: close it and run again.

Each run logs what it did to a file of its own, and the detail of a
failure shown with the error icon ends with the file's path; [Run logs](cli.md#run-logs) says where
the files are and how many are kept.
