# kibends

`kibends smooth` replaces each chain of track segments selected in KiCad's PCB editor (several chains per run, on any copper layers) with a short, smooth path of straight segments that keeps clearance to other copper and to the other selected chains. It talks to a running KiCad 10 through the IPC API (kicad-python, imported as `kipy`). The README and the pages in `docs/` are the user documentation.

The repository is public. Never write host names, addresses or other details of the author's machines into files, commits, issues or PRs.

## Commands

- `./run sync` installs dependencies, including the `plot` extra that `TestPlot` needs and the `gui` extra that the panel's widget tests need (on Qt's offscreen platform; skipped without it), and builds the Rust extension `kibends._core` (crates `rust/core` and `rust/py`) in cargo's dev profile. Run it in every fresh worktree before testing.
- `./run test` runs the fast tier; `./run test-all` runs everything, including `slow` tests. Both sync quietly first, so they test the current Rust code, and run the core crate's `cargo test` before pytest.
- `./run lint` runs `ruff check`, `ruff format --check`, `cargo fmt --check` and `cargo clippy -D warnings`; `./run format` formats with ruff and rustfmt and applies ruff's fixes.
- `./run typecheck` regenerates the stubs of `kibends._core` (`./run stubs`, into `src/kibends/_core/`) and fails if they changed, then runs pyright in strict mode over `src`, `tests`, `scripts` and `pcm` (the KiCad launcher, checked as Python 3.9 against the wx and certifi stubs in `typings/`). Keep code fully annotated and never use `Any`.
- `tests/data/scipy_baseline_darwin-arm64.json` holds what the optimizer gave on macOS arm64 on the scenarios and one bench case, at one spacing, recorded as `scripts/record_baseline.py` says; `tests/test_scipy_baseline.py` runs the same cases on every platform and compares, since the Rust optimizer computes the same bits everywhere: rust/core calls the `libm` crate, not the platform's libm, and `clippy.toml` forbids std's f64 functions that call it.
- `./run check` runs lint, typecheck and `test-all`, as CI does, in about a minute. Run it once before pushing, not after each edit or commit: while iterating, run the tests a change touches (`.venv/bin/python -m pytest tests/<file> -n0 -k <name>`, after `./run sync` if Rust changed, or `cargo test` in `rust/core`) and `./run lint` or `./run typecheck` to clear what those report.
- `./run bench` measures the optimizer's time, with its setup and the time outside L-BFGS apart, iterations, energy evaluations and neighbour-list searches on stitched planes, the scenarios, buses of parallel tracks (`--only bus`, one of them also timing simplification), a lone track solved beside a cluster of pressed tracks (`--only joint`, `--plot DIR` saving its length plots) and return vias. `--tree DIR` compares with another checkout of any era: it syncs DIR's virtualenv, runs DIR's own benchmark with DIR's interpreter, then this one's, and prints their rows side by side.
- `./run bumpversion patch|minor|major` bumps `VERSION`, `pyproject.toml`, `Cargo.toml` and the KiCad launcher's `REQUIRED_VERSION` (`pcm/plugins/kibends_launcher.py`) together; the PR checks require the four to agree. Releases follow the Halos flow (`docs/development.md`, Releasing).
- `./run pcm-package v<VERSION>+<N>` builds the KiCad PCM package, `packages.json`, the resources archive and `repository.json` of that stable release into `dist/pcm/` (`scripts/pcm_package.py`); `scripts/make_icons.py` redraws the plugin's icons, whose PNGs are committed.
- `./run help` lists the commands. `run` follows the halos convention: one bash function per command, documented with `#@` docstrings.

Ruff and pyright are configured in `pyproject.toml`. CI (`.github/workflows/pr.yml`) calls the halos-org shared checks workflow, which runs `.github/actions/run-tests` and `.github/actions/check-versions`, and `wheels.yml`, which builds the wheels and the sdist and runs `tests/test_scipy_baseline.py` against each wheel. `main.yml` stages releases; `release.yml` publishes a released version to PyPI with the wheels `wheels.yml` builds, then attaches the PCM files to the release.

## Where design detail lives

The design reference is the module docs in both languages: the Python module docstrings, and the Rust `//!` module docs in `rust/core`. Function and class docstrings, and Rust item `///` docs, hold the details. When behaviour changes, update the docs it touches in either language, not this file. This file changes only when an instruction, command or invariant changes, so a work brief should not ask for a CLAUDE.md edit otherwise.

## Pipeline

`run.run_smooth` runs the stages in order and prints nothing. `cli.smooth` and the panel (`kibends-panel`, `panel.controller` on worker threads) both call it and word its reports and errors through `present`.

1. Read: `snapshot` reads the selection and the board once per run; nothing after it uses kipy until the commit.
2. Extract: `chain` splits the selection into chains and pins them (junctions, stubs joining tracks, stubs to via centres and pad anchors); `vias` judges which selected vias move, stitching vias and zone containment included.
3. Obstacles: `obstacles` builds each chain's and each moving via's static field, and the via's limits.
4. Optimize: before the first burst, `inside` refuses a start inside a clearance (the start check); then `optimize` minimises length plus repulsion with bursts of L-BFGS (argmin's, ended by scipy's L-BFGS-B rules; `bursts`), one problem per run holding every chain, section and moving via, and returns the types in `results`. It sets the problems up and holds sections; the loop of bursts, checks, put-back and stall rules is Rust's (`kibends_core::optimize`). `members`, `neighbours`, `seen` and `via_moves` give what the members see of each other and their energy; `via_pairs` gives the pairwise term between ground vias and other vias, and between moving vias and plated through-hole pads; `polylines` measures, resamples and checks polylines; `pairs`, `pair_layout` and `pair_blocks` handle differential pairs.
5. Simplify: `simplify` merges each result into few straight segments, rechecking clearance.
6. Unchanged chains are left out of the commit (`run`).
7. Commit: `commit` re-reads what it replaces, refuses if it changed, and replaces tracks and vias in one KiCad commit.

`unhop.run_unhop` is a second pipeline, which `cli.unhop` calls and `present` words. It builds no optimizer problem. It reads the selection, else the whole board, and every track, arc and via once in integer nanometres; `detours.find` finds the layer-change detours among them; only then does it read the board, for their layers and vias, and `detours.judge` leaves those that may not move, each with a reason logged at debug; `commit.commit_detours` re-reads every item involved, moves each remaining path to its shared layer as drawn and deletes its vias, but those other copper of the net needs (`Detour.kept`), in one commit. It reports `Stage.READING`, then `Stage.COMMITTING`.

## Invariants

- One run is one undo step in KiCad.
- kibends never refills zones and never runs KiCad's DRC. The user refills the zones, or lets the DRC do it, and runs the DRC for everything the optimizer does not model (custom rules, board minimums, thermal reliefs, island removal, hatched fills, minimum-width necks).
- A moved via stays where the zones of its net that reached its ring connect it, taken together, on each layer where one did, and keeps the zone's clearance and margin from other-net copper there, so that the refill reconnects it.
- Locked tracks, the tracks, arcs and vias of a selected group, or of any group in a whole-board run (at any depth), other nets' copper, fixed vias and pads are never modified, nor are unselected vias unless a switch explicitly allows it (Add free vias, `--add-free-vias`, the board's settings file's `add_free_vias`).
- Pinned points stay where they are, except chain ends a moving via carries (`vias.end_owner`), which lie on its centre and stay there. A via owns only the chain ends on its centre; nothing holds a movable item at a fixed offset.
- A vertex on a pad's anchor or a via's centre stays there, or moves with a moving via, since KiCad's drag carries only the track ends there. Selected copper that overlaps a pad or a via's ring off its anchor reaches the anchor through a stub, as wide as the copper there allows, so the copper does not change (`chain.split_chains`). Where none of the feet tried gives a stub (the point nearest the anchor, the middle of each stretch of a centreline inside the pad, each track end inside it), each group of selected copper touching a pad or a via that stays connects to it at one point instead: the foot nearest the anchor whose copper reaches the item's. A group that other selected copper, grouped tracks and stubs to any pad or via included, already joins to the anchor or to such a point gets none. Its tracks are split there and its chains end there, pinned, and the item holds them nowhere else; a vertex on an anchor whose copper misses the pad is not pinned. A via that may move gets no such point. After a run that changes a chain, its tracks connect to every pad or via they touch through a track end of the selection, on its anchor or on a connection point. Tracks of a selected group get no stub, and a run that changes nothing commits none. A chain end inside a pad or a via's ring whose anchor or connection point its own selected copper reaches, and that no other copper reaches, is loose, as a junction's end is.
- The loose ends of a junction's branches move together and stay one point.
- Pinning uses both tracks' half widths: KiCad connects two tracks when their copper overlaps, not only when an end lies on the other's centreline.
- A run whose selected copper starts inside a clearance by the rules kibends reads (netclass clearance and diff-pair gap, edge and hole clearance, hole-to-hole) is refused before optimizing, with nothing committed and each place named (`inside`), but for copper within `START_TOLERANCE` (√2 nm, KiCad's grid rounding). An arc, selected or not, is judged by its chords: on its concave side a chord is allowed the arc's offset from it, and on its convex side an arc inside a clearance between clear chords starts, since the run replaces a selected arc and KiCad's DRC sees the drawn arc where the chain is left unchanged. A slotted hole is judged as a capsule, the segment between the centres of its round ends widened by half its short axis, as the fields hold it (`snapshot.Pad.slot`). Once started, no burst takes copper newly inside a clearance, nor deeper inside another selected chain's or moving via's, than it started: against members and vias each edge and obstacle is judged, against static copper each edge as a whole, so a run that starts clean ends clean.
- In a selection run, unhop modifies only selected vias and tracks, and only a detour whose two vias and every path track are selected. A whole-board run removes every qualifying detour, as a whole-board smooth moves every movable via. It leaves the copper the invariants above protect (locked, grouped, diff-pair) as it is, and a via a zone of its net reaches.
- Any failure before the push, in any chain, drops the whole commit. The CLI's first interrupt while reading, building obstacles or optimizing stops the run: a stop before optimizing commits nothing, one while optimizing commits the best result so far; a second interrupt, or one after optimizing, ends the run with "nothing committed". A connection loss or an interrupt during the push is reported as "may have landed", never as success.
- Selected arcs are segmented before smoothing; output is always straight tracks.
- Each energy evaluation spreads over rayon's default pool (`parallel`) and gives the same bits whatever the thread count; `./run test` and `test-all` run one rayon thread per xdist worker.

## Units and coordinates

Segment endpoints and widths from KiCad are integer nanometres, so endpoint matching is exact. Everything after the snapshot is millimetre floats and shapely geometry, in KiCad's board frame with y pointing down. Printed positions are relative to the board's grid origin instead: every printed point goes through the run's `coords.UserFrame`. Reports keep positions in the board frame and carry the frame; their descriptions are text already formatted in it.

## KiCad API limits

- kicad-python 0.8.0 cannot read board design rules: no minimum clearance, no custom rules, no edge, hole or hole-to-hole clearance. The optimizer uses netclass clearances, and between the two nets of a diff pair the netclass's diff-pair gap where it is narrower, which kipy's netclasses do give, plus the edge, hole and hole-to-hole clearance it reads from the project file (`.kicad_pro`, `rules`), which `--edge-clearance`, `--hole-clearance` and `--hole-to-hole` override; the user's KiCad DRC checks everything else. Recheck newer kicad-python releases for a rules getter.
- An intermittent "KiCad is busy" error (`AS_BUSY`) means the user has a tool or dialog open in the PCB editor. It is not a code regression.
- Every IPC failure ends the run: in the CLI with one log line through `cli._exit_on_failure`, in the panel in its scope line for a probe and in its report area for a run, after which Run can retry. The exceptions are a copper-text render KiCad refuses for another reason, which only warns and leaves the text to KiCad's DRC, and the selection after a push (`commit._select`), which is logged at debug since the commit has landed.

## Provenance

Parts of `snapshot`, `commit` and `cli` are copied and trimmed from kistitch (https://github.com/hatlabs/kistitch, MIT, Copyright (c) 2025 Hat Labs Oy). Each such module says so in its docstring; keep those notices.

## Tests

Tests never need a running KiCad: `tests/conftest.py` provides kipy object builders and fake boards, and `tests/scenarios.py` holds optimizer scenarios, which `scripts/plot_scenarios.py` renders for tuning.

The optimizer's floating-point result differs between platforms (BLAS, CPU), so a test compares what passes through it within a named tolerance that says what it stands for (`NM_ROUNDING`, `REPORTED`, `STRAIGHT_TOLERANCE`), or by a property simplification makes exact, such as a straight route merging into one segment. It compares exactly only what the optimizer does not produce (pins, frozen and unchanged copper, ids, widths, nets, commit inputs) or two results of the same machine.

### Test speed

A slow suite slows every edit-test cycle for the person running it, so keep test run time down when adding or changing tests.

- `./run test` (the fast tier) aims to finish in under 10 s wall-clock, and each of its tests in under 1 s, setup included. These are targets, not merge gates: wall time varies with the machine's load.
- To find slow tests, run `./run test -n0 --durations=10`, which rebuilds the Rust extension first; the parallel run hides slow tests.
- Make a slow test faster before marking it `slow`: coarser optimizer settings, a smaller scenario, a fake instead of the real thing. Mark it `slow` only when it needs the real thing.
- A change that adds or modifies tests reports the test time from a run it makes anyway, such as `./run check`; it never reruns the suite only to time it.

## Review

A finding about kibends' behaviour matters when the change drops a connection (copper that reached a pad, a via or another track no longer does after a run), adds a lock (pins copper that could otherwise move), or breaks an invariant above. Side effects of the optimizer are accepted and are not findings: necks and stubs narrower than their track, micrometre stubs, T junctions, extra stubs, and rare geometries such as stacked pads or overlapping vias. KiCad's DRC reports what matters among them; never propose special-case handling for them. Diff-pair vias never move, by design: moving one makes the pair asymmetric, which skews its tracks.
