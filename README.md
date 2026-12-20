# kibends

kibends smooths the tracks of a KiCad board. It replaces each selected
route with a short, smooth path that keeps its clearance to other copper,
and it does so in the running PCB editor as one undo step.

<table>
  <tr><th>Before</th><th>After</th></tr>
  <tr>
    <td><img src="https://raw.githubusercontent.com/mairas/kibends/main/docs/images/halmet-before.png" alt="HALMET before smoothing"></td>
    <td><img src="https://raw.githubusercontent.com/mairas/kibends/main/docs/images/halmet-after.png" alt="HALMET after smoothing"></td>
  </tr>
</table>

## Why

Mostly for the looks, as inspired by
[mitxela/kicad-round-tracks](https://github.com/mitxela/kicad-round-tracks):
those pre-1990s hand-drawn PCBs look groovy! There may be theoretical
benefits in reducing the power and signal track lengths, and the more
even spacing between tracks may also help signal integrity a little.

The result follows the board's clearances: netclass clearances and the
edge, hole and hole-to-hole clearances from the project. Custom DRC rules
are not read (see [Limits](#limits)).

The board stays fully editable. The result is ordinary straight track
segments, so you can push, drag and reroute it with KiCad's router like
any other track, and run kibends again afterwards.

The board's topology does not change in general: tracks keep their
connections and stay on the same side of the copper around them. In rare
cases a track can jump over a lone via to its other side, where that
gives a shorter path.

## Install

kibends installs from KiCad's Plugin and Content Manager:

1. In the Plugin and Content Manager, open Manage repositories and add
   `https://github.com/mairas/kibends/releases/download/pcm/repository.json`.
2. Choose kibends in the repository list at the top of the window; adding
   a repository does not show it. Install kibends from the Plugins tab and
   apply the changes.
3. Open a board in the PCB editor and press the kibends button in the
   toolbar.

kibends runs outside KiCad. The first press of the button offers to
install [uv](https://docs.astral.sh/uv/) and kibends, which needs an
internet connection, and installs nothing until you agree. Later presses
open the panel, or bring it to the front.

You need KiCad 10 or later, with the API server enabled (Preferences >
Plugins > Enable KiCad API).

kibends has prebuilt packages for Windows on x86_64, macOS on Apple
silicon, and Linux with glibc 2.28 or later on x86_64 and aarch64.
Anywhere else the install builds kibends from source, which needs a Rust
toolchain, 1.90 or later. Without `cargo` on the path, the build downloads
one into its own cache; [rustup](https://rustup.rs) installs one to keep.
An older `cargo` on the path, such as a distribution's package, stops the
build.

The panel needs macOS 14 or later, or on Linux glibc 2.34 or later (2.39
on aarch64).

### Without the plugin manager

kibends is on PyPI. It needs Python 3.14; name it, since one of its
dependencies has no packages for 3.15 yet:

```sh
uv tool install --python 3.14 'kibends[gui]'
```

Without the `gui` extra you get only the [command line](#command-line).

## Using it

1. Open the board in KiCad's PCB editor.
2. Press the kibends button in the PCB editor's toolbar, or run
   `kibends-panel`. A small window opens and stays open between runs.
3. Select the tracks to smooth, on any copper layers, with the vias that
   may move with them. Select nothing to smooth the whole board. The top
   line of the panel says what Smooth will touch.
4. Press Smooth. The panel shows the progress and a graph of how much
   shorter the tracks get. Stop ends optimizing and commits the best result
   so far.
5. Look at the result in KiCad. The report in the panel says how much
   length the run saved, how many chains and vias it changed, and any
   warnings. One Ctrl+Z in KiCad undoes the whole run.
6. Refill the zones (B) and run KiCad's DRC.

<img src="https://raw.githubusercontent.com/mairas/kibends/main/docs/images/panel.png" width="400" alt="The panel after a run on a selection of HALMET">

To change a smoothed route, edit it by hand or with the router, select it
again and run again. After a run on a selection, the new tracks, moved
vias and moved footprints are selected, so a second run needs no new selection. Free vias the
run added (Add free vias) are left out of the selection.

After each smooth that commits, the panel saves its settings to the
board's settings file, `<board>.kibends.toml` beside the project's
`.kicad_pro`, and it fills its fields from that file when it opens the
board. Commit the file with the project, so that the next run starts
from the values that drew the board's tracks
([Settings file](https://github.com/mairas/kibends/blob/main/docs/panel.md#settings-file)).

The panel's Unhop card removes layer-change detours, a track that hops to the other outer layer and straight back; smooth the changed nets afterwards ([Removing layer-change detours](https://github.com/mairas/kibends/blob/main/docs/unhop.md)).

[The panel](https://github.com/mairas/kibends/blob/main/docs/panel.md) describes its cards, fields and reports, and
[What gets smoothed](https://github.com/mairas/kibends/blob/main/docs/selection.md) how kibends reads a selection.

## What it changes and what it does not

- A run is one undo step in KiCad. If any part fails, nothing is
  committed.
- Locked tracks, pads, other nets' copper and the tracks of selected
  groups, such as length-tuning patterns, are never modified, but pads
  move with their footprint when Move footprints is on.
- A via moves only when it is selected, or the run covers the whole
  board, and only where kibends can tell the move is safe;
  [which vias move](https://github.com/mairas/kibends/blob/main/docs/selection.md#vias) has the rules. A moved via
  stays inside the zones of its net that connected it.
- Footprints move only with Move footprints on (`--move-footprints`), off
  by default: the selected ones, or every footprint in a whole-board run,
  each as a rigid piece carrying the tracks on its pads, unless it is
  locked or kibends cannot carry it;
  [Moving footprints](https://github.com/mairas/kibends/blob/main/docs/footprints.md) has the rules.
- A route keeps its connections: its ends stay on the pads, vias and
  tracks they meet, and it keeps touching every pad and via it touched,
  except where other selected routes and vias still join the two: there a
  moving via may leave a route none of whose ends it carries, and a
  route's end that a moving via carries may leave another via it touched.
  Tracks of one net that only cross each other may come apart; see
  [crossing tracks](https://github.com/mairas/kibends/blob/main/docs/selection.md#tracks-of-one-net-that-cross).
- kibends never refills zones and never runs the DRC. Refill the zones and
  run KiCad's DRC after every run.

## Limits

- The output is straight track segments. A selected arc is replaced by
  straight tracks; kibends never draws KiCad arcs.
- kibends cannot read custom DRC rules (`.kicad_dru`) or board minimums.
  It keeps the netclass clearances and the edge, hole and hole-to-hole
  clearances from the project file. [Clearances](https://github.com/mairas/kibends/blob/main/docs/clearances.md) lists
  what only KiCad's DRC checks.
- A selection whose copper already violates a clearance is refused, with
  each place listed.
- Skew between the two tracks of a differential pair is not corrected.
  See [Differential pairs](https://github.com/mairas/kibends/blob/main/docs/differential-pairs.md).

## How it works

kibends looks for the shortest path for each route that still keeps away
from the copper around it. Tracks drift toward the middle of the free space
and bend smoothly round what they have to avoid. It refines all selected
routes and vias together, coarse to fine, so neighbouring tracks make room
for each other. Signal vias are also drawn toward their ground return vias
and through-hole ground pins
([Return vias](https://github.com/mairas/kibends/blob/main/docs/return-vias.md)).

Wide tracks weigh more than thin ones: each track's length counts in
proportion to its width, as its resistive loss does when widths are sized
for current, so where a wide track and a thin one compete for room, the
thin one gives way. Where widths do not follow current, such as wide
ground returns or widths set for impedance, turn off Weight by width in
the panel, or pass `--equal-weight`, so that every track weighs the same
([Track width](https://github.com/mairas/kibends/blob/main/docs/panel.md#track-width)).

## Command line

`kibends smooth` does the same as the panel's Smooth. It needs a
selection; `--all` smooths the whole board:

```sh
kibends smooth --dry-run   # optimize and report, change nothing
kibends smooth             # optimize and commit
kibends smooth --all       # the whole board, whatever is selected
```

Ctrl-C stops a run and commits the best result so far.
[Command line](https://github.com/mairas/kibends/blob/main/docs/cli.md) lists every option.

`kibends smooth` takes the board's settings file, which the panel
writes, as its defaults, its via switches included, and never writes it;
a flag overrides the file, and `--ignore-settings` runs with the built-in
defaults
([The board's settings file](https://github.com/mairas/kibends/blob/main/docs/cli.md#the-boards-settings-file)).

`kibends unhop` removes layer-change detours: a track that drops to the
other outer layer through a via and comes straight back through another
moves back onto the layer it left, as drawn, and its vias go, but one
that other copper of the net needs. It covers
the selection, or the whole board when nothing is selected; smooth the
changed nets afterwards. See
[Removing layer-change detours](https://github.com/mairas/kibends/blob/main/docs/unhop.md).

## Documentation

- [The panel](https://github.com/mairas/kibends/blob/main/docs/panel.md)
- [What gets smoothed](https://github.com/mairas/kibends/blob/main/docs/selection.md)
- [Moving footprints](https://github.com/mairas/kibends/blob/main/docs/footprints.md)
- [Differential pairs](https://github.com/mairas/kibends/blob/main/docs/differential-pairs.md)
- [Return vias](https://github.com/mairas/kibends/blob/main/docs/return-vias.md)
- [Removing layer-change detours](https://github.com/mairas/kibends/blob/main/docs/unhop.md)
- [Clearances](https://github.com/mairas/kibends/blob/main/docs/clearances.md)
- [Command line](https://github.com/mairas/kibends/blob/main/docs/cli.md)
- [Development](https://github.com/mairas/kibends/blob/main/docs/development.md)

kibends uses the KiCad IPC API through
[kicad-python](https://pypi.org/project/kicad-python/).
