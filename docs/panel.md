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
inside the card: Smooth's fields and its settings line, or what Unhop
does. Under that, outside the fold, each card has a status line, which
says "No result yet" until the operation first runs, then its latest
result and how long ago, such as "Settled: 3 chains, 2 vias changed · 3
min ago" or "Removed 2 detours (4 vias) on 2 nets · just now". A failure, or a stop that committed
nothing, leaves the status line as it was, except a failure during the
commit, after which it says the commit may have landed. Opening another
board clears both status lines.

Outside its fold, the Smooth card also holds the graph, then its progress
line with the time, then Next level and Stop.

## Scope line

The top line says what Smooth or Unhop will touch, and is refreshed about
once a second:

- **Selection**: 12 of 1567 tracks, 3 of 210 vias. Arcs and the members
  of selected groups count as tracks. With Move footprints on, it also
  counts the selected footprints, those of selected groups included:
  12 of 1567 tracks, 3 of 210 vias, 2 footprints. A selection of
  footprints alone then has something to smooth; with Move footprints
  off, it reads as a selection with no tracks or vias.
- **Whole board**: 1567 tracks, 210 vias (nothing selected). With Move
  footprints on: 1567 tracks, 210 vias, footprints included.

It also says when KiCad cannot be reached, has no board open, or is busy
with an open tool or dialog. Smooth and Unhop are disabled until the
panel can run.

## Fields

The fields are Smooth's; Unhop has none. When the panel opens a board,
they take the values of the board's settings file, if it has one, which
keeps them from one session to the next ([Settings file](#settings-file));
otherwise they keep their values while the panel stays open. Lists take
commas or spaces. An invalid value disables Smooth, not Unhop, and shows a
message under its field once you leave it. A folded Smooth card, or a
folded Advanced, says how many of its fields need a fix, with a warning
sign beside its arrow.

| Field | Default | What it does |
|---|---|---|
| Ground nets | detected | The nets whose vias and through-hole pads are returns for the others ([Return vias](return-vias.md)). |
| Time limit | none | Seconds each spacing level may optimize. At the last level, the run stops and commits the best result so far. |
| Max iterations | 200 | Iterations each spacing level may take. A coarse level that reaches it hands over to the next, whose count starts again; at the last level, the run stops and commits the best result so far. Raise it for large selections that stop at the cap. |
| Weight by width | on | Wide tracks weigh more, so thin tracks give way to them ([Track width](#track-width)). Off, every track weighs the same. |
| Add free vias | on | Also move the unselected stitching vias within Attraction's range of a selected via or a selected track's copper ([Stitching vias](selection.md#stitching-vias)). Ignored, and disabled, while Attraction is 0, and in a whole-board run. |
| Allow via in pad | off | Let a moving via settle inside a pad of its own net. Use it only where the fabricator fills and caps vias in pads ([Vias](selection.md#vias)). |
| Move footprints | off | Also move the selected footprints, or every footprint in a whole-board run, carrying the selected track ends on their pads. Locked footprints, and those kibends cannot carry, stay fixed ([Moving footprints](footprints.md)). |
| Rotate footprints | on | Let moving footprints rotate as well as move, in steps of 0.1°. Off, every footprint keeps its orientation. A footprint whose `Kibends.Rotate` field is `false` keeps it either way ([Footprints that keep their angle](footprints.md#footprints-that-keep-their-angle)). Ignored, and disabled, while Move footprints is off; the settings file still keeps its value. |

The caption under Ground nets says how the nets were found. Typing in the
field makes the list yours, and so does a list from the board's settings
file, captioned "From the board's settings file."; Use detected, or
emptying the field, goes back to detection. Opening another board takes
the list its settings file gives, else goes back to detection. The field
is ignored while Attraction is 0.

Under Advanced:

| Field | Default | What it does |
|---|---|---|
| Repulsion | 1 | How strongly tracks and vias keep away from other nets' copper, relative to length. Copper rests with a margin beyond its clearance and is pressed toward the clearance only where space is tight. It rounds bends, centres tracks in free space and sets how hard stitching vias spread ([Return vias](return-vias.md#stitching-vias-spread-apart)). 0 pulls tracks tight against obstacles at exactly the clearance. |
| range | 1.5 mm | How far beyond the clearance that push reaches, and so the widest margin it keeps. |
| Attraction | 4 | How strongly ground vias and signal vias, and the through-hole pads among them, pull each other ([Return vias](return-vias.md)). 0 turns it off. |
| range | 3 mm | Distance at which that pull fades out: centre to centre between two vias, from a pad's hole wall to a via's centre. |
| Spacing | 1.6, 0.4, 0.1 mm | The distances between track points that the run works at, coarsest first: at most 8 values, each smaller than the one before, the last at most 0.1 mm. The coarse levels straighten long tracks quickly, the last adds the detail around copper. A coarse level hands over to the next when the tracks settle, the time limit runs out or it reaches Max iterations. One value runs at it alone, which rarely helps. |

Restore defaults resets the fields under Advanced and both footprint
switches, and leaves Ground nets, Time limit, Max iterations, Weight by
width, Add free vias and Allow via in pad as they are. The settings file keeps its values until a smooth
that commits writes the new ones.

The push from other nets' copper grows as a gap closes, so a track keeps
a margin even where it bends around a pad's corner; only other copper
pressing on it, or a via's pull, takes it to the clearance. With the
defaults, a 90° corner around a pad gets a bend radius of about 2.05 mm.
More Repulsion or a longer range widens bends and spreads tracks further
from their neighbours where there is room.

The edge, hole and hole-to-hole clearances come from the project file (see
[Clearances](clearances.md)); the panel has no fields for them.

## Settings file

The panel keeps each board's Smooth settings in a file named after the
board, in the directory of the project's `.kicad_pro`: `halmet.kibends.toml`
for `halmet.kicad_pcb`. It is TOML, meant to be read and edited by hand.
Commit it with the project, so that the next run on the board, from any
checkout, starts from the values that drew its tracks. The command line
reads the file too, and never writes it
([The board's settings file](cli.md#the-boards-settings-file)).

With the panel's defaults, the file reads:

```toml
ground_nets = []
max_iterations = 200
weight_by_width = true
add_free_vias = true
allow_via_in_pad = false
move_footprints = false
rotate_footprints = true
repulsion = 1.0
range = 1.5
attraction = 4.0
attraction_range = 3.0
spacing = [1.6, 0.4, 0.1]
kibends_version = "0.4.0"
```

| Key | Field | Value |
|---|---|---|
| `ground_nets` | Ground nets | Net names; `[]` follows detection. |
| `time_limit` | Time limit | Seconds; absent means no limit. |
| `max_iterations` | Max iterations | A whole number. |
| `weight_by_width` | Weight by width | `true` or `false`. |
| `add_free_vias` | Add free vias | `true` or `false`. |
| `allow_via_in_pad` | Allow via in pad | `true` or `false`. |
| `move_footprints` | Move footprints | `true` or `false`. |
| `rotate_footprints` | Rotate footprints | `true` or `false`. |
| `repulsion` | Repulsion | A number. |
| `range` | Repulsion's range | mm. |
| `attraction` | Attraction | A number. |
| `attraction_range` | Attraction's range | mm. |
| `spacing` | Spacing | mm, coarsest first. |
| `kibends_version` | no field | The kibends version that last wrote the file. It is informational and never checked. |

The file holds one set of values per board: those of the last smooth
that committed, whatever that smooth covered. Undoing the smooth in
KiCad, or closing the board without saving it, leaves the file as that
smooth wrote it.

### Reading

The panel reads the file when it first sees a board and when KiCad shows
another board, never otherwise.

- A file that reads sets every field. A key it lacks, or gives a value
  of the wrong type, sets the field's default, and edits no smooth
  committed are dropped. A value the field's checks reject shows its
  message at once, and Smooth is disabled until it is fixed.
- An unknown key, or one of the wrong type, is ignored. The settings line
  counts the ignored keys, and its tooltip names them.
- With no file, a board never saved, or a file that does not read, the
  fields stay as they are, but a typed ground-net list goes back to
  detection. Tuned values so carry over to another board, such as the
  other board of a sandwich or a copy made with Save As, and the first
  smooth there that commits writes them to that board's file.
- Saving a board for the first time is no switch: every field stays, a
  typed ground-net list included, unless a settings file of the board's
  name is already there, which the panel then reads as for a switch.
  The panel cannot tell this from opening, after a board never saved,
  another board that has no settings file, so every field stays then too.

The panel does not watch the file: a hand edit made while the panel is
open is overwritten by the next smooth that commits. Close and reopen the
panel after editing the file, or open another board and come back.

### Writing

After each smooth that commits, the panel writes the values that smooth
started with to the settings file of the board it read: every key,
defaults included, but `time_limit` only when there is a time limit, and
`kibends_version`. Ground nets that follow detection are written as `[]`,
so detection keeps running on that board. The panel changes only the
values in the file, so comments, key order and keys it does not know
survive. A file that already holds every value is left untouched, and a
file that does not read is never overwritten. A smooth that commits
nothing, stops before committing, fails, or may have landed writes
nothing.

Since every value is written, a board keeps its values across kibends
upgrades, even where a new version changes a default. A newer optimizer
can still move the result with the same values, and the nets that
detection finds may change with the board's zones or with an upgrade. To
take up new defaults, press Restore defaults, reset the fields above
Advanced by hand if wanted, and run a smooth that commits. Deleting a key
from the file, with the panel closed, also gives its field the default.

A file that holds `repulsion = 0.5`, `range = 1.0` and `attraction =
1.15`, or `repulsion = 0.3`, `range = 1.0` and `attraction = 0.84`, was
written by a build whose defaults those were. Both keep tracks nearer
other copper than the defaults do, and return vias farther apart: a 90°
corner around a pad bends at about 1.45 or 1.32 mm instead of 2.05 mm,
and a signal via and a ground via of 0.6/0.3 mm at 0.127 mm clearance
rest 0.38 or 0.30 mm past the distance they must keep instead of
0.21 mm. Restore the defaults as above to take them up.

### The settings line

The settings line, under Rotate footprints, says where the fields' values
come from and whether they were saved. Its tooltip says "Settings are
saved to this file, beside the board, after each smooth that commits."

| Line | When |
|---|---|
| Cannot read `halmet.kibends.toml`, line 3 | The panel cannot read the file: it does not parse, or is not UTF-8. A smooth that commits finds the same and leaves the file as it is, so nothing is saved until the file is fixed. |
| Not saved: the reason | The latest write failed, such as in a read-only directory. |
| Differs from `halmet.kibends.toml` | The fields differ from what the panel last read from the file or wrote to it. |
| Saved to `halmet.kibends.toml` | The latest smooth that committed wrote the file, or found it holding its values already. |
| From `halmet.kibends.toml` | The fields hold what the panel read from the file, with " · 2 keys ignored" when it ignored keys. |
| No settings file yet | The board has no file; the first smooth that commits writes one. |
| Save the board to keep its settings | The board has never been saved, so it has no project directory. |

"Differs from" replaces "Saved to" and "From" while the fields differ.
"Cannot read" and "Not saved" stay until the next read or write. With either, a
folded Smooth card shows a warning sign beside its arrow, and its title
adds " — settings not saved" unless a field needs a fix, whose count it
shows instead.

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
- **Changed**: how many [chains](selection.md#chains) and vias it changed,
  and how many footprints it moved, if any; the footprints alone when it
  changed no chain or via.
- **Optimized**: its iterations and time.
- **Rejected**: its edge moves refused, each a step of a track segment
  that would have entered a clearance.
- **Note**: for a run stopped before the last spacing level, that the
  result is laid out at the last spacing but less refined.
- **Scope**: the selection or whole board it read, the free vias it
  added, if any, and, with Move footprints on, the footprints it could
  move or had to leave.
- **Warnings**: the warnings the run logged, if any, behind a show link.

With Move footprints on, a box with a Copy button lists each footprint the
run moved, by reference: how far its origin moved, where to in the board's
grid coordinates, and its orientation. Footprints that stay fixed are only
counted there, since a whole-board run can leave hundreds; the run's log,
whose path the box gives, names each one and why at DEBUG.

The headline names the ending:

- **Settled**: the run finished.
- **Stopped**: you pressed Stop.
- **Stopped at the time limit** or **at the iteration cap**: the last
  spacing level reached Time limit or Max iterations, and the run
  committed the best result it had.
- **Stopped on abnormal bursts**: the optimizer could not improve the
  result further and committed the best it had, which may fall short of
  the smoothest.
- **Nothing to do**: these settings leave everything in scope as it is,
  and nothing was committed.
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

"Starts inside a clearance" lists each place where the selected copper is
too close to something. A place shown in the link colour is a link: a
click on it selects the items it names in KiCad, the track, via or
footprint there and what it is too close to, and zooms the editor to them,
showing at least about 5 mm of the board. The click replaces the selection
in KiCad, and nothing restores it, so select again before the next Smooth.
The place clicked last stays highlighted. From the keyboard, Tab moves to
the list and then from link to link, and Return follows the link. A place
that names no item KiCad can select is plain text. The list grows with the
window.

While a click is being carried out, further clicks do nothing. Smooth and
Unhop are disabled from the click until the panel has read the selection it
left, usually a moment, so that a run always covers what the scope line
shows; while KiCad is busy or cannot be reached they stay disabled. A click
that fails, as when KiCad is busy or the items are gone from the board, says
why under the list, in place of the note there, until the next click or run;
the list stays.

Each run logs what it did to a file of its own, and the detail of a
failure shown with the error icon ends with the file's path; [Run logs](cli.md#run-logs) says where
the files are and how many are kept.
