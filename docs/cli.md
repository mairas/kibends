# Command line

`kibends smooth` runs the same smoothing as the panel, without a window.
It smooths the tracks and vias selected in KiCad's PCB editor, or the
whole board with `--all`. `kibends unhop` removes layer-change detours
([below](#removing-detours)).

```sh
kibends smooth --dry-run --plot chain.png   # look first
kibends smooth                              # then commit
```

`kibends smooth --help` lists the options with their defaults. The
options the panel has fields for take their defaults from the board's
settings file where it sets them ([below](#the-boards-settings-file)).

## Output

The command logs when it starts optimizing and its progress every few
seconds while a run lasts longer than that. When optimizing ends it
prints one line:

```
Optimizer: converged after 82 iterations in 299.0 s, 3 rejected edge moves
```

The ending is one of `converged`, `nothing to do`, `iteration cap
reached`, `time limit reached`, `stopped` or `stopped on abnormal bursts`
([the panel's report](panel.md#smooths-report) explains each). An edge
move is a step of a track segment the run refused because it would have
entered a clearance. Any warnings follow, then a line saying what was committed
(`Committed 'smooth': replaced 1578 tracks with 3445 and moved 318
vias`), or `Dry run: nothing committed`, or `Nothing to do`.

Every position it prints is in millimetres from the board's grid origin,
as described under [Clearances](clearances.md#the-start-check).

## The board's settings file

`kibends smooth` reads the board's settings file, which the panel writes
after each smooth that commits: `<board>.kibends.toml` in the directory
of the project's `.kicad_pro` ([Settings file](panel.md#settings-file)
lists its keys). It gives the options under [Shape](#shape) and
`--max-iterations` their values: a flag given wins, else the file's value,
else the built-in default. A key the file lacks takes the command line's
default. The command never writes the file. A file holding
`repulsion = 0.5`, `range = 1.0` and `attraction = 1.15`, or
`repulsion = 0.3`, `range = 1.0` and `attraction = 0.84`, keeps tracks
nearer other copper than the defaults, and return vias farther apart
([Writing](panel.md#writing)); `--repulsion`, `--range` and
`--attraction` override it for one run.

Before the run, the command reads the board's name and project from KiCad
through a connection of its own, and reads the file. One line at info
names the file and where each value came from: `as given`, `from the
file` or `by default`. A board with no project, or without a file, runs
with the flags and the built-in defaults.

The command follows the file's switches too: `add_free_vias`,
`allow_via_in_pad`, `move_footprints` and `rotate_footprints`. The panel's
Add free vias is on by default and the panel writes every value, so nearly
every file the panel wrote turns free vias on for the command line too.
When the file turns a switch from its default and no flag was given, the
command says so at info, naming the flag that turns it back:

```
halmet.kibends.toml turns on add free vias; --no-add-free-vias turns it off
```

The switches come in pairs, `--add-free-vias` and `--no-add-free-vias`,
`--allow-via-in-pad` and `--no-allow-via-in-pad`, `--equal-weight` and
`--no-equal-weight`, `--move-footprints` and `--no-move-footprints`,
`--rotate-footprints` and `--no-rotate-footprints`, so that a flag overrides the file either way. No
flag asks for no time limit, or for detected ground nets, over a file
that sets them; `--ignore-settings` reads no file and opens no extra
connection, so that every option the file would set takes its built-in
default.

A file that does not parse, or holds a value the option's checks refuse,
stops the command before the run with one line naming the file and the
line or the key:

```
halmet.kibends.toml: spacing must fall strictly, coarsest first, got 0.1, 0.4
```

An unknown key, or one of the wrong type, is warned about and ignored.

After a run that commits, the command reads the file again and warns when
a value it sets differs from the one the run used, a file without
`time_limit` counting as no limit. It does so under `--ignore-settings`
too:

```
halmet.kibends.toml no longer matches the board: this run used repulsion 3 where the file has 2
```

A dry run, or a board without a file, gives no such warning.

## Stopping

The first Ctrl-C while the run reads the board, builds its obstacles or
optimizes stops it. Stopped while optimizing, the run commits the best
result so far; stopped before, it commits nothing. A second Ctrl-C, or one
after optimizing, ends the run with "nothing committed". A Ctrl-C while
KiCad applies the commit may leave it landed, and the run says to check
KiCad's undo history.

## Run logs

Every run, of `smooth` or `unhop`, from the command line or the
[panel](panel.md), writes a log of its own at the debug level to a file,
whatever `-v` or `LOGURU_LEVEL` sets for the console. The files are in
the user log directory:

- macOS: `~/Library/Logs/kibends`
- Linux: `~/.local/state/kibends/log`
- Windows: `%LOCALAPPDATA%\kibends\Logs`

Each is named by the run's start time and operation, such as
`2026-12-04T10-15-03-smooth.log`. A run keeps the newest 10 and deletes
older ones when it starts. A file stops at 50 MB, with a last line
saying it was cut there. A run that fails with an error ends its file
with the error's traceback and names the file on stderr, after the error.
A run ended by Ctrl-C, or refused with something to do instead, such as
KiCad being busy, an empty selection or a board edited during the run,
does not name it. A log that cannot be written
gives one warning, and the run goes on without it.

## Options

### Scope and output

| Option | Effect |
|---|---|
| `--all` | Smooth every track, arc and via on the board, whatever is selected, shown or filtered in KiCad. Group members stay as drawn. The run adds nothing to KiCad's selection. |
| `--dry-run`, `-n` | Optimize and report without changing the board. |
| `--plot FILE` | Draw each original and smoothed chain over the area it must avoid, one subplot per chain titled with its length before and after; the format follows the extension. Needs the `plot` extra: `uv tool install --python 3.14 'kibends[gui,plot]'`. |
| `--verbose`, `-v` | Show progress after every iteration and the debug lines, such as why a selected via or footprint stays where it is. Overrides the `LOGURU_LEVEL` environment variable. |
| `--ignore-settings` | Do not read the board's settings file: the options it would set take their built-in defaults ([The board's settings file](#the-boards-settings-file)). |

### Shape

These set the panel's fields; [The panel](panel.md#fields) describes
each. Without the flag, each takes the value the board's settings file
gives under its key, else the default below.

| Option | Default | Panel field | Key |
|---|---|---|---|
| `--ground-nets NET ...` | detected | Ground nets | `ground_nets` |
| `--repulsion WEIGHT` | 1 | Repulsion | `repulsion` |
| `--range MM` | 1.5 | Repulsion's range | `range` |
| `--attraction WEIGHT` | 4 | Attraction | `attraction` |
| `--attraction-range MM` | 3 | Attraction's range | `attraction_range` |
| `--spacing MM ...` | 1.6 0.4 0.1 | Spacing | `spacing` |
| `--time-limit SECONDS` | none | Time limit | `time_limit` |
| `--equal-weight`, `--no-equal-weight` | off: tracks weigh by width | Weight by width, unchecked | `weight_by_width = false` |
| `--allow-via-in-pad`, `--no-allow-via-in-pad` | off | Allow via in pad | `allow_via_in_pad` |
| `--add-free-vias`, `--no-add-free-vias` | off (on in the panel) | Add free vias | `add_free_vias` |
| `--move-footprints`, `--no-move-footprints` | off | Move footprints | `move_footprints` |
| `--rotate-footprints`, `--no-rotate-footprints` | on | Rotate footprints | `rotate_footprints` |

[Moving footprints](footprints.md) describes what the two footprint
switches move, what stays fixed and why.

### Clearances

| Option | Default | Effect |
|---|---|---|
| `--edge-clearance MM` | project, else 0.3 | Clearance to the board edge. |
| `--hole-clearance MM` | project, else 0.25 | Clearance between drilled holes and other nets' copper. |
| `--hole-to-hole MM` | project, else 0.25 | Clearance between a moving via's or footprint's hole and other holes. |

Without these options, the values come from the project file
([Clearances](clearances.md)).

### Tuning

The defaults suit most boards. These options trade run time against how
close the result gets to the optimum.

| Option | Default | Effect, and when to touch it |
|---|---|---|
| `--chord-tolerance MM` | 0.01 | How far the committed straight tracks may depart from the smooth curve. Raise it for fewer, longer track segments. |
| `--max-iterations N` | 200 | The most iterations each spacing level takes. A coarse level that reaches it hands over to the next, whose count starts again; at the final spacing the run commits its best result. Raise it if runs end at the iteration cap. Without the flag, the board's settings file's `max_iterations` applies. |
| `--settled-change MM` | half `--chord-tolerance` | The tracks count as settled when an iteration moves none by this much. Rarely worth changing. |
| `--stall-tolerance MM` | 0.001 | The tracks also count as settled when they shorten by less than this over `--stall-window` iterations, each track's length times its weight ([Track width](panel.md#track-width)). Raising it saves little time. |
| `--stall-window N` | 3 | The iterations the stall check looks back over. |
| `--burst-iterations N` | 50 | Optimizer steps per iteration. Fewer are faster but may settle short of a smooth shape. |
| `--lbfgs-ftol TOL` | 1e-9 | Optimizer stopping threshold on the energy. Larger values shorten runs but can change the result a lot. |
| `--lbfgs-gtol TOL` | 1e-10 | Optimizer stopping threshold on the gradient. Rarely matters. |

A run uses every CPU core. Set the environment variable
`RAYON_NUM_THREADS=N` to use N threads instead; the result is the same.

## Removing detours

`kibends unhop` removes layer-change detours: a track that drops to the
other outer layer through a via and comes straight back through another.
It covers the selection, or the whole board when nothing is selected, and
takes no options but `--verbose` (`-v`).
[Removing layer-change detours](unhop.md) describes what counts as a
detour and why one stays.

It logs each detour it removes, with its net and its vias' positions, and
prints one line:

```
Removed 2 detours (4 vias) on 2 nets
```

or ``No detours removed; 3 left (`kibends unhop -v` gives reasons)`` when it
found detours but none could move, or `No detours found`. With `-v` it logs
each detour it leaves, with its reason.

`unhop` cannot be stopped. A Ctrl-C before the commit ends it with
"Interrupted: nothing committed" and exit status 1. A Ctrl-C while KiCad
applies the commit may leave it landed, as with `smooth`.
