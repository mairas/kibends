from dataclasses import replace
from pathlib import Path

import pytest
from kipy.errors import ApiError
from kipy.errors import ConnectionError as KiCadConnectionError
from kipy.proto.common.envelope_pb2 import ApiStatusCode

from kibends import cli, present
from kibends.chain import ChainError
from kibends.commit import (
    BoardChangedError,
    CommitUncertainError,
    CreateItemsError,
    DeleteItemsError,
)
from kibends.coords import UserFrame
from kibends.inside import INSIDE_MESSAGE, InsideClearanceError
from kibends.present import Field, Invalid, PanelFields, SmoothValues
from kibends.results import PolylineStats, Termination
from kibends.run import (
    PLOT_EXTRA_MESSAGE,
    ChainReport,
    FixedFootprintReport,
    FootprintReport,
    NoBoardError,
    OptimizerReport,
    PlotUnavailableError,
    RunReport,
    Scope,
    ScopeKind,
    ScopeOption,
    ViaReport,
)
from kibends.settings import FileSettings, Settings, SettingsError
from kibends.snapshot import SelectionError
from kibends.unhop import RemovedDetour, UnhopReport

SELECTION = Scope(ScopeKind.SELECTION, 12, 3)


def chain(before: float, after: float, *, changed: bool = True) -> ChainReport:
    return ChainReport(
        "SIG",
        "F.Cu",
        0.2,
        "SIG on F.Cu",
        2,
        PolylineStats(before, 2, float("inf")),
        PolylineStats(after, 5, 1.0),
        1,
        changed,
    )


def via(*, moved: bool) -> ViaReport:
    return ViaReport("v", (0.0, 0.0), (0.5, 0.0) if moved else (0.0, 0.0), 2)


def part(reference: str = "R1", *, moved: bool) -> FootprintReport:
    """A candidate footprint at (10, 5), moved 1 mm up if `moved`."""
    end = (10.0, 4.0) if moved else (10.0, 5.0)
    return FootprintReport(reference, (10.0, 5.0), end, 0.0, 0.0, True)


def report(
    chains: tuple[ChainReport, ...] = (),
    vias: tuple[ViaReport, ...] = (),
    termination: Termination = Termination.CONVERGED,
    scope: Scope = SELECTION,
    *,
    footprints: tuple[FootprintReport, ...] = (),
    fixed: tuple[FixedFootprintReport, ...] = (),
) -> RunReport:
    return RunReport(
        chains,
        vias,
        (),
        termination,
        38,
        False,
        12.44,
        (),
        UserFrame(),
        footprints=footprints,
        fixed_footprints=fixed,
        committed=True,
        scope=scope,
    )


class TestSummary:
    def test_sums_the_changed_chains_length_change_and_names_the_scope(
        self,
    ) -> None:
        chains = (chain(10.0, 7.5), chain(4.0, 4.29), chain(3.0, 1.0, changed=False))

        text = present.summary(report(chains, (via(moved=True), via(moved=False))))

        assert text == (
            "Settled after 38 iterations in 12.4 s; 2 chains, 1 via changed; "
            "length -2.21 mm; 7 rejected edge moves; selection of 12 tracks, 3 vias"
        )

    def test_a_longer_result_has_a_plus_sign(self) -> None:
        assert "length +0.50 mm" in present.summary(report((chain(1.0, 1.5),)))

    def test_a_change_rounding_to_zero_has_no_sign(self) -> None:
        assert "length 0.00 mm" in present.summary(report((chain(1.0, 0.999),)))

    def test_names_a_whole_board_run(self) -> None:
        whole = Scope(ScopeKind.BOARD, 1567, 210)

        text = present.summary(report((chain(1.0, 0.5),), scope=whole))

        assert text.endswith("; whole board of 1567 tracks, 210 vias")

    @pytest.mark.parametrize(
        ("added", "ending"),
        [(4, ", 2 vias, 4 free vias added"), (1, ", 2 vias, 1 free via added")],
    )
    def test_counts_the_free_vias_added(self, added: int, ending: str) -> None:
        scope = Scope(ScopeKind.SELECTION, 5, 2, added_vias=added)

        text = present.summary(report((chain(1.0, 0.5),), scope=scope))

        assert text.endswith(f"selection of 5 tracks{ending}")

    @pytest.mark.parametrize(
        ("termination", "ending"),
        [
            (Termination.CONVERGED, "Settled"),
            (Termination.STOPPED, "Stopped"),
            (Termination.TIME_LIMIT, "Stopped at the time limit"),
            (Termination.ITERATION_CAP, "Stopped at the iteration cap"),
            (Termination.GAVE_UP, "Stopped on abnormal bursts"),
        ],
    )
    def test_begins_with_how_the_run_ended(
        self, termination: Termination, ending: str
    ) -> None:
        text = present.summary(report((chain(1.0, 0.5),), termination=termination))

        assert text.startswith(f"{ending} after 38 iterations")

    def test_without_changes_is_nothing_to_do(self) -> None:
        unchanged = (chain(1.0, 1.0, changed=False),)

        assert present.summary(report(unchanged, (via(moved=False),))) == (
            "Nothing to do"
        )

    def test_a_stop_without_changes_says_nothing_changed(self) -> None:
        stopped = report(termination=Termination.STOPPED)

        assert present.summary(stopped) == "Stopped; nothing changed"

    def test_a_moved_via_alone_is_a_change(self) -> None:
        text = present.summary(report(vias=(via(moved=True),)))

        assert "0 chains, 1 via changed; length 0.00 mm" in text

    def test_a_run_that_moved_only_parts_counts_them_alone(self) -> None:
        text = present.summary(report(footprints=(part(moved=True),)))

        assert "; 1 footprint changed; length 0.00 mm;" in text


class TestNormalised:
    @pytest.mark.parametrize(
        ("text", "listed"),
        [
            ("GND  PGND,AGND, ", "GND, PGND, AGND"),
            (" 1.6 0.4,0.1", "1.6, 0.4, 0.1"),
            ("0..5 x", "0..5, x"),
            ("  ", ""),
        ],
    )
    def test_separates_the_items_with_a_comma_and_a_space(
        self, text: str, listed: str
    ) -> None:
        assert present.normalised(text) == listed


class TestFigures:
    def test_count_and_sum_what_the_summary_says(self) -> None:
        chains = (chain(10.0, 7.5), chain(4.0, 4.29), chain(3.0, 1.0, changed=False))

        figures = present.figures(report(chains, (via(moved=True), via(moved=False))))

        assert figures == present.RunFigures(
            ending="Settled",
            iterations=38,
            elapsed=12.44,
            chains=2,
            vias=1,
            footprints=0,
            length_change=-2.21,
            rejected=7,
            scope=SELECTION,
        )

    def test_count_the_footprints_that_moved(self) -> None:
        moved = report(footprints=(part(moved=True), part("R2", moved=False)))

        assert present.figures(moved).footprints == 1

    def test_a_change_rounding_to_zero_is_zero(self) -> None:
        change = present.figures(report((chain(1.0, 0.999),))).length_change

        assert (change, str(change)) == (0.0, "0.0")


class TestChangedCounts:
    def test_counts_chains_and_vias(self) -> None:
        f = present.figures(report((chain(10.0, 7.5),)))

        assert present.changed_counts(f) == "1 chain, 0 vias"

    def test_a_run_that_moved_only_parts_counts_them_alone(self) -> None:
        f = present.figures(report(footprints=(part(moved=True),)))

        assert present.changed_counts(f) == "1 footprint"

    def test_parts_that_moved_follow_the_chains_and_vias(self) -> None:
        moved = (part(moved=True), part("R2", moved=True), part("R3", moved=False))
        f = present.figures(report((), (via(moved=True),), footprints=moved))

        assert present.changed_counts(f) == "0 chains, 1 via, 2 footprints"


class TestErrorMessage:
    @pytest.mark.parametrize(
        "error",
        [
            SelectionError("The selection holds no tracks or vias"),
            ChainError("no tracks that can be modified"),
            BoardChangedError(("t1",)),
            CommitUncertainError("Lost the connection; it may have landed"),
            CreateItemsError("KiCad created 0 of 2 tracks"),
            DeleteItemsError("KiCad deleted 0 of 2 tracks"),
            InsideClearanceError(()),
            NoBoardError("No board is open in KiCad"),
            PlotUnavailableError(PLOT_EXTRA_MESSAGE),
            SettingsError(Path("boat.kibends.toml"), "must be positive", key="range"),
        ],
        ids=lambda e: type(e).__name__,
    )
    def test_an_expected_error_gives_its_own_text(self, error: Exception) -> None:
        assert present.error_message(error) == str(error)

    def test_every_expected_error_is_covered(self) -> None:
        assert len(present.EXPECTED_ERRORS) == 10
        assert present.error_message(InsideClearanceError(())) == INSIDE_MESSAGE

    def test_busy_kicad(self) -> None:
        busy = ApiError("busy", code=ApiStatusCode.AS_BUSY)

        assert present.error_message(busy) == present.BUSY_MESSAGE

    def test_another_refusal_names_kicads_reason(self) -> None:
        assert present.error_message(ApiError("nope")) == (
            "KiCad refused the request: nope"
        )

    def test_unreachable_kicad(self) -> None:
        message = present.error_message(KiCadConnectionError("Failed to connect"))

        assert message.startswith("Cannot reach KiCad (Failed to connect): ")
        assert "not running" in message and "timed out after 30 s" in message

    def test_an_interrupt_commits_nothing(self) -> None:
        assert present.error_message(KeyboardInterrupt()) == (
            "Interrupted: nothing committed"
        )

    def test_an_unexpected_error_names_its_type(self) -> None:
        message = present.error_message(RuntimeError("boom"))

        assert message == "Unexpected error: RuntimeError: boom"


class TestSmoothOptions:
    def test_settled_change_is_half_the_chord_tolerance(self) -> None:
        options = present.smooth_options(SmoothValues(chord_tolerance=0.04))

        assert options.settings.settled_change == 0.02

    def test_a_given_settled_change_wins(self) -> None:
        values = SmoothValues(chord_tolerance=0.04, settled_change=0.003)

        assert present.smooth_options(values).settings.settled_change == 0.003

    def test_the_schedule_ends_at_the_final_spacing(self) -> None:
        options = present.smooth_options(SmoothValues(spacing=(0.4, 0.2, 0.05)))

        assert options.settings.spacing == 0.05
        assert options.settings.coarse_spacings == (0.4, 0.2)

    def test_the_command_lines_defaults_are_the_values_defaults(self) -> None:
        from_cli = cli.smooth_options(cli.parse_args(["smooth"]))

        assert from_cli == present.smooth_options(
            SmoothValues(override_names=cli.CLEARANCE_FLAGS)
        )


def read(**texts: str) -> SmoothValues:
    values = present.read_panel(replace(PanelFields(), **texts))
    assert isinstance(values, SmoothValues)
    return values


def invalid(**texts: str) -> dict[Field, str]:
    result = present.read_panel(replace(PanelFields(), **texts))
    assert isinstance(result, Invalid)
    return dict(result.messages)


class TestReadPanel:
    def test_the_defaults_give_the_command_lines_options_on_the_panels_scope(
        self,
    ) -> None:
        # The panel adds free vias by default; the command line does not.
        from_cli = cli.smooth_options(cli.parse_args(["smooth"]))

        options = present.smooth_options(read())

        assert options == replace(
            from_cli,
            scope=ScopeOption.SELECTION_ELSE_BOARD,
            override_names={},
            add_free_vias=True,
        )
        assert not from_cli.add_free_vias

    def test_reads_every_field(self) -> None:
        fields = PanelFields(
            ground_nets="GND, PGND  AGND",
            time_limit="2.5",
            max_iterations="350",
            weight_by_width=False,
            repulsion="0",
            falloff_range="0.7",
            attraction="0",
            attraction_range="1.5",
            spacing="0.4 0.05",
            allow_via_in_pad=True,
            add_free_vias=False,
            move_footprints=True,
            rotate_footprints=False,
        )

        values = present.read_panel(fields)

        assert values == SmoothValues(
            ground_nets=("GND", "PGND", "AGND"),
            time_limit=2.5,
            max_iterations=350,
            weight_by_width=False,
            repulsion=0.0,
            falloff_range=0.7,
            attraction=0.0,
            attraction_range=1.5,
            spacing=(0.4, 0.05),
            allow_via_in_pad=True,
            add_free_vias=False,
            move_footprints=True,
            rotate_footprints=False,
            scope=ScopeOption.SELECTION_ELSE_BOARD,
        )

    def test_empty_ground_nets_and_time_limit_mean_detection_and_none(self) -> None:
        values = read(ground_nets="  ", time_limit=" ")

        assert values.ground_nets == ()
        assert values.time_limit is None

    def test_max_iterations_reads_as_a_whole_number(self) -> None:
        assert read(max_iterations=" 350 ").max_iterations == 350

    def test_the_default_max_iterations_is_the_command_lines(self) -> None:
        assert read().max_iterations == 200

    @pytest.mark.parametrize(
        ("text", "problem"),
        [
            (" ", "needs a value"),
            ("0", "must be positive"),
            ("-3", "must be positive"),
            ("2.5", "must be a whole number"),
            ("many", "must be a whole number"),
        ],
    )
    def test_a_bad_max_iterations_is_refused(self, text: str, problem: str) -> None:
        assert invalid(max_iterations=text) == {
            Field.MAX_ITERATIONS: f"Max iterations: {problem}"
        }

    def test_a_zero_time_limit_is_refused(self) -> None:
        assert invalid(time_limit="0") == {
            Field.TIME_LIMIT: "Time limit: must be positive"
        }

    @pytest.mark.parametrize(
        ("field", "name"),
        [
            (Field.REPULSION, "repulsion"),
            (Field.ATTRACTION, "attraction"),
            (Field.RANGE, "falloff_range"),
            (Field.ATTRACTION_RANGE, "attraction_range"),
            (Field.TIME_LIMIT, "time_limit"),
        ],
    )
    def test_a_negative_value_is_refused(self, field: Field, name: str) -> None:
        message = invalid(**{name: "-1"})[field]

        assert message.startswith(f"{field.value}: must")

    @pytest.mark.parametrize("text", ["inf", "-inf", "nan"])
    def test_a_value_that_is_not_finite_is_refused(self, text: str) -> None:
        assert invalid(repulsion=text) == {
            Field.REPULSION: "Repulsion: must be a finite number"
        }

    def test_a_value_that_is_not_a_number_is_refused(self) -> None:
        assert invalid(falloff_range="far") == {
            Field.RANGE: "Repulsion range: must be a number, got far"
        }

    @pytest.mark.parametrize(
        ("field", "name"),
        [
            (Field.REPULSION, "repulsion"),
            (Field.RANGE, "falloff_range"),
            (Field.ATTRACTION, "attraction"),
            (Field.ATTRACTION_RANGE, "attraction_range"),
            (Field.SPACING, "spacing"),
        ],
    )
    def test_an_empty_required_field_is_refused(self, field: Field, name: str) -> None:
        assert invalid(**{name: " "}) == {field: f"{field.value}: needs a value"}

    def test_every_invalid_field_has_its_message(self) -> None:
        assert set(
            invalid(repulsion="-1", time_limit="0", max_iterations="0", spacing="")
        ) == {
            Field.REPULSION,
            Field.TIME_LIMIT,
            Field.MAX_ITERATIONS,
            Field.SPACING,
        }

    @pytest.mark.parametrize(
        ("text", "problem"),
        [
            ("0.05 0.1", "must fall strictly, coarsest first, got 0.05, 0.1"),
            ("0.2", "the final spacing, the last value, must be at most 0.1, got 0.2"),
            ("0.4 -0.05", "must be positive"),
            ("0.4 x", "must be a number, got x"),
        ],
    )
    def test_a_bad_spacing_schedule_is_refused_as_on_the_command_line(
        self, text: str, problem: str
    ) -> None:
        assert invalid(spacing=text) == {Field.SPACING: f"Spacing: {problem}"}

    def test_the_default_spacing_is_listed_with_commas(self) -> None:
        assert PanelFields().spacing == "1.6, 0.4, 0.1"

    def test_spacing_values_may_be_separated_by_commas(self) -> None:
        assert read(spacing="0.4, 0.2,0.05").spacing == (0.4, 0.2, 0.05)


EVERY_KEY = FileSettings(
    ground_nets=("GND", "AGND"),
    time_limit=5.0,
    max_iterations=350,
    weight_by_width=False,
    add_free_vias=False,
    allow_via_in_pad=True,
    move_footprints=True,
    rotate_footprints=False,
    repulsion=2.0,
    falloff_range=0.75,
    attraction=0.0,
    attraction_range=3.0,
    spacing=(0.8, 0.2, 0.05),
)


class TestFileFields:
    def test_a_file_without_keys_gives_the_defaults(self) -> None:
        fields = present.file_fields(FileSettings())

        assert fields == PanelFields()
        assert (fields.move_footprints, fields.rotate_footprints) == (False, True)

    def test_gives_each_value_as_its_field_shows_it(self) -> None:
        assert present.file_fields(EVERY_KEY) == PanelFields(
            ground_nets="GND, AGND",
            time_limit="5",
            max_iterations="350",
            weight_by_width=False,
            repulsion="2",
            falloff_range="0.75",
            attraction="0",
            attraction_range="3",
            spacing="0.8, 0.2, 0.05",
            allow_via_in_pad=True,
            add_free_vias=False,
            move_footprints=True,
            rotate_footprints=False,
        )

    @pytest.mark.parametrize("value", [0.0123456789, 1e-7, 0.1 + 0.2, 123456789.0])
    def test_a_value_reads_back_as_the_same_float(self, value: float) -> None:
        fields = present.file_fields(
            FileSettings(repulsion=value, spacing=(value * 10, value))
        )

        assert read(repulsion=fields.repulsion).repulsion == value
        assert present.file_fields(FileSettings(repulsion=0.5)).repulsion == "0.5"
        assert fields.spacing.split(", ")[1] == fields.repulsion

    def test_a_value_the_checks_reject_is_given_as_it_is(self) -> None:
        fields = present.file_fields(FileSettings(repulsion=-1.0))

        assert fields.repulsion == "-1"
        assert invalid(repulsion=fields.repulsion) == {
            Field.REPULSION: "Repulsion: must not be negative"
        }


class TestPanelSettings:
    def test_gives_every_value_the_fields_loaded_from_a_file_give(self) -> None:
        values = present.read_panel(present.file_fields(EVERY_KEY))
        assert isinstance(values, SmoothValues)

        assert present.panel_settings(values) == Settings(
            ground_nets=("GND", "AGND"),
            time_limit=5.0,
            max_iterations=350,
            weight_by_width=False,
            add_free_vias=False,
            allow_via_in_pad=True,
            move_footprints=True,
            rotate_footprints=False,
            repulsion=2.0,
            falloff_range=0.75,
            attraction=0.0,
            attraction_range=3.0,
            spacing=(0.8, 0.2, 0.05),
        )

    def test_detected_ground_nets_and_no_limit_stay_so(self) -> None:
        settings = present.panel_settings(read())

        assert settings.ground_nets == ()
        assert settings.time_limit is None


class TestSameValues:
    @pytest.mark.parametrize(
        "texts",
        [
            {},
            {"repulsion": f"{present.DEFAULT_REPULSION:.2f}"},
            {"repulsion": f" {present.DEFAULT_REPULSION:g}"},
            {"spacing": "1.6 0.4  0.1"},
            {"ground_nets": "GND"},
            {"max_iterations": "0200"},
        ],
    )
    def test_texts_that_give_the_same_values_are_the_same(
        self, texts: dict[str, str]
    ) -> None:
        base = PanelFields(ground_nets="GND")
        assert present.same_values(replace(base, **texts), base)

    @pytest.mark.parametrize(
        "texts",
        [
            {"repulsion": "0.6"},
            {"time_limit": "5"},
            {"ground_nets": ""},
            {"ground_nets": "GND, AGND"},
            {"spacing": "0.4, 0.1"},
            {"repulsion": "x"},
            {"repulsion": ""},
        ],
    )
    def test_texts_that_give_other_values_differ(self, texts: dict[str, str]) -> None:
        base = PanelFields(ground_nets="GND")
        assert not present.same_values(replace(base, **texts), base)

    @pytest.mark.parametrize(
        "flag",
        [
            "weight_by_width",
            "add_free_vias",
            "allow_via_in_pad",
            "move_footprints",
            "rotate_footprints",
        ],
    )
    def test_a_switch_turned_differs(self, flag: str) -> None:
        base = PanelFields()
        turned = replace(base, **{flag: not getattr(base, flag)})
        assert not present.same_values(turned, base)

    def test_a_rejected_text_is_the_same_only_as_itself(self) -> None:
        base = PanelFields(repulsion="-1")

        assert present.same_values(PanelFields(repulsion="-1"), base)
        assert not present.same_values(PanelFields(repulsion="-1.0"), base)
        assert not present.same_values(PanelFields(), base)


FRAME = UserFrame((1.0, 2.0))


def removed(net: str, x: float = 5.0) -> RemovedDetour:
    return RemovedDetour(net, ((x, 5.0), (x + 5, 5.0)), "B.Cu", "F.Cu", 3)


def unhopped(*detours: RemovedDetour, left: int = 0) -> UnhopReport:
    return UnhopReport(detours, left, ScopeKind.SELECTION, FRAME)


class TestUnhopHeadline:
    @pytest.mark.parametrize(
        ("report", "headline"),
        [
            (unhopped(removed("SIG")), "Removed 1 detour (2 vias) on 1 net"),
            (
                unhopped(removed("SIG"), removed("SIG", 20), removed("CLK"), left=4),
                "Removed 3 detours (6 vias) on 2 nets",
            ),
            (
                unhopped(left=1),
                "No detours removed; 1 left",
            ),
            (
                unhopped(left=3),
                "No detours removed; 3 left",
            ),
            (unhopped(), "No detours found"),
        ],
        ids=["one", "several", "one left", "several left", "none"],
    )
    def test_words_each_outcome(self, report: UnhopReport, headline: str) -> None:
        assert present.unhop_headline(report) == headline

    def test_names_each_removed_detour_in_the_user_frame(self) -> None:
        report = unhopped(removed("SIG"), removed("CLK", 20))

        assert present.removed_detours(report) == [
            "SIG: moved 3 tracks from B.Cu to F.Cu and deleted the vias at "
            "(4.000, 3.000) and (9.000, 3.000)",
            "CLK: moved 3 tracks from B.Cu to F.Cu and deleted the vias at "
            "(19.000, 3.000) and (24.000, 3.000)",
        ]

    def test_names_the_one_via_deleted_where_the_other_stays(self) -> None:
        report = unhopped(RemovedDetour("SIG", ((5.0, 5.0),), "B.Cu", "F.Cu", 3))

        assert present.unhop_headline(report) == "Removed 1 detour (1 via) on 1 net"
        assert present.removed_detours(report) == [
            "SIG: moved 3 tracks from B.Cu to F.Cu and deleted the via at "
            "(4.000, 3.000)"
        ]


class TestUnhopErrorMessage:
    def test_an_empty_selection_names_unhop(self) -> None:
        message = present.unhop_error_message(
            SelectionError("selection has no tracks or vias")
        )

        assert message.startswith("Nothing to unhop: selection has no tracks or vias")
        assert "smooth" not in message.lower()
        assert "nothing for the whole board" in message

    def test_a_changed_item_is_not_called_selected(self) -> None:
        message = present.unhop_error_message(BoardChangedError(["t1", "v2"]))

        assert message == (
            "Tracks or vias changed in KiCad since they were read: t1, v2; run again"
        )

    def test_other_errors_are_worded_as_for_smooth(self) -> None:
        busy = ApiError("busy", code=ApiStatusCode.AS_BUSY)

        assert present.unhop_error_message(busy) == present.error_message(busy)


def footprints(
    *moved: FootprintReport, fixed: tuple[FixedFootprintReport, ...] = ()
) -> OptimizerReport:
    return OptimizerReport(
        (),
        (),
        (),
        Termination.CONVERGED,
        1,
        False,
        0.1,
        (),
        FRAME,
        footprints=moved,
        fixed_footprints=fixed,
    )


class TestFootprintLines:
    def test_names_a_moved_footprint_without_a_negative_zero(self) -> None:
        start = (10.0004, 6.0)
        moved = FootprintReport("R1", start, (10.0, 5.0), 0.0, 0.0, True)

        assert present.footprint_lines(footprints(moved)) == [
            "Footprint R1 moved by (0.000, -1.000) mm to (9.000, 3.000), at 0°"
        ]

    def test_a_footprint_that_does_not_rotate_moved_without_rotating(
        self,
    ) -> None:
        held = FootprintReport("J1", (10.0, 5.0), (10.0, 4.0), 0.0, 90.0, False)

        assert present.footprint_lines(footprints(held)) == [
            "Footprint J1 moved by (0.000, -1.000) mm to (9.000, 2.000), at 90°, "
            "without rotating"
        ]

    def test_an_unmoved_footprint_gets_no_line(self) -> None:
        held = FootprintReport("R2", (10.0, 5.0), (10.0, 5.0), 0.0, 90.0, True)

        assert present.footprint_lines(footprints(held)) == []

    def test_counts_the_fixed_footprints_after_the_moved_ones(self) -> None:
        moved = FootprintReport("R1", (10.0, 5.0), (10.0, 4.0), 0.0, 0.0, True)
        fixed = (
            FixedFootprintReport("R2", "it is locked"),
            FixedFootprintReport("J1", "pad J1:1 is drilled"),
        )

        lines = present.footprint_lines(footprints(moved, fixed=fixed))

        assert lines[1:] == ["2 footprints stay fixed (-v names each and why)"]

    def test_the_count_names_where_to_find_the_reasons(self) -> None:
        fixed = (
            FixedFootprintReport("R2", "it is locked"),
            FixedFootprintReport("J1", "pad J1:1 is drilled"),
        )

        lines = present.footprint_lines(
            footprints(fixed=fixed), named_by="the run's log"
        )

        assert lines == ["2 footprints stay fixed (the run's log names each and why)"]

    def test_one_fixed_footprint_is_counted_in_the_singular(self) -> None:
        fixed = (FixedFootprintReport("R2", "it is locked"),)

        assert present.footprint_lines(footprints(fixed=fixed)) == [
            "1 footprint stays fixed (-v names it and why)"
        ]
