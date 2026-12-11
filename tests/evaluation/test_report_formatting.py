"""
Tests of vision_training/evaluation/report_formatting.py: the formatting of the per-class metrics files, the
percentages of the texts read by a person ("94.03 %", "99 %", "+0.52 points"), and the block of the report rendered as
plain text for Results.txt (header, metrics, notes, the per-class table worst first with its legend, width, class
names kept as text, the rates listed by the task written as percentages and the other values with 4 decimals, the
headline metric outside the grid allowed among the percent metrics), the rates of the graded columns coloured from
red to green in the console only, the graded metrics of the grid in the colour of their rate without background, the
highlighted rows and the colour of the confusion matrix note, the empty lines of the section breaks and the spaces
of the column spacing, and the colours of the console report kept when its output goes through a pipe ('| tee').
"""

import math
import pytest

from rich.padding import Padding
from rich.table import Table
from typing import List

from vision_training.core.contracts import EvaluationResults, EvaluationTable
from vision_training.evaluation.report_formatting import (CONFUSION_MATRIX_NOTE_TITLE, GRADED_METRIC_VALUE_STYLE,
                                                          HIGHLIGHTED_ROW_STYLE, METRIC_NAME_STYLE,
                                                          METRIC_VALUE_STYLE, NOTE_STYLE, NOTE_STYLES_BY_TITLE,
                                                          REPORT_WIDTH, build_metrics_grid,
                                                          build_note_renderable, build_report_renderables,
                                                          build_table_renderable, build_table_renderables,
                                                          format_file_value, format_percentage,
                                                          format_percentage_label, format_percentage_tick,
                                                          format_points, format_points_tick, format_report_value,
                                                          grade_rate_style, print_report, render_report_text)


def build_class_table(rows: list, percent_columns: List[str]) -> EvaluationTable:
    """
    Builds a per-class table of the tests: the class name, its samples and its F1, sorted by ascending F1.

    Args:
        rows (list): The rows of the table, in class index order.
        percent_columns (List[str]): The columns written as percentages, e.g. ["F1"].

    Returns:
        EvaluationTable: The per-class table.
    """
    return {"title": "Per Class Metrics", "columns": ["Class", "Samples", "F1"], "rows": rows, "sort_column": "F1",
            "per_class": True, "legend": "Worst F1 first.", "percent_columns": percent_columns}


def build_results(tables: list, percent_metrics: List[str]) -> EvaluationResults:
    """
    Builds the evaluation results of the tests: 6 evaluated images, three global metrics and a value that is not a rate,
    a note and the given tables.

    Args:
        tables (list): The tables of the results.
        percent_metrics (List[str]): The global metrics written as percentages, e.g. ["Accuracy"].

    Returns:
        EvaluationResults: The results.
    """
    return {"evaluated_samples": "6 Test Images",
            "metrics": {"Accuracy": 0.8333333, "Balanced Accuracy": 0.75, "Macro F1": 0.7222,
                        "Effective Rank": 12.5},
            "notes": ["Error Images : 1 in 1 class pairs, at most 1 per pair"], "tables": tables, "scalars": {},
            "class_scalars": {}, "images": {}, "sample_images": {}, "files": {}, "headline_metric": "Accuracy",
            "percent_metrics": percent_metrics}


def render_block(results: EvaluationResults) -> List[str]:
    """
    Renders the block of the report of the tests as the plain text lines of Results.txt.

    Args:
        results (EvaluationResults): The results of the tests (build_results).

    Returns:
        List[str]: The lines of the block.
    """
    return render_report_text(renderables=build_report_renderables(results=results, iteration=4,
                                                                   timestamp="2026-10-04 14:32",
                                                                   per_class_report=True)).splitlines()


def test_file_values_are_formatted() -> None:
    """
    Verifies the values of the per-class metrics files: floats with 6 decimals, missing values as empty cells, the
    other values as they are.
    """
    assert [format_file_value(value=value) for value in [0.25, None, math.nan, 7, "star"]] == [
        "0.250000", "", "", 7, "star"]


def test_percentages_follow_the_research_reports() -> None:
    """
    Verifies the percentages read by a person, as in the research reports: a measured rate with two decimals and a
    space before the sign, an axis tick or a target precision with the fewest decimals, a difference in points with its
    sign and never "-0.00", a report cell in percent only when asked, the missing values still written "—".
    """
    assert [format_percentage(value=value) for value in [0.9403, 1.0, 0.0, 0.123456]] == [
        "94.03 %", "100.00 %", "0.00 %", "12.35 %"]
    assert [format_percentage_label(value=value) for value in [0.99, 0.985, 0.2, 0.0, 1.0]] == [
        "99 %", "98.5 %", "20 %", "0 %", "100 %"]
    assert format_percentage_tick(value=0.4, position=3) == "40 %"
    assert [format_points(difference=difference) for difference in [0.0052, -0.0052, -0.000001, 0.0]] == [
        "+0.52 points", "-0.52 points", "+0.00 points", "+0.00 points"]
    assert [format_points_tick(difference=difference) for difference in [0.005, -0.01, 0.0, -0.0000001]] == [
        "+0.5", "-1", "0", "0"]
    assert [format_report_value(value=value, in_percent=True) for value in [0.5, 1, None, math.nan, "0.9998"]] == [
        "50.00 %", "100.00 %", "—", "—", "0.9998"]
    assert format_report_value(value=0.5) == "0.5000"


def test_averaged_weights_block_opens_with_a_dashed_rule() -> None:
    """
    Verifies that the block of the averaged (EMA) weights opens with an empty line and three dashed rules, the last
    one holding its header, told apart from the three double lines of a new iteration, and that the notes of a block
    are an empty line apart.
    """
    results = build_results(tables=[], percent_metrics=[])
    results["notes"] = ["Confusion Matrix Of The Exported Detector", "Error Images : 1 in 1 class pairs"]
    lines = render_report_text(renderables=build_report_renderables(
        results=results, iteration=4, timestamp="2026-10-04 14:32", per_class_report=True,
        averaged_weights=True)).splitlines()
    assert lines[0] == "" and set(lines[1]) == set(lines[2]) == {"╌"}
    assert lines[3].startswith("Iteration 4 · 6 Test Images · 2026-10-04 14:32 ╌")
    assert "═" not in "\n".join(lines)
    note_index = next(index for index, line in enumerate(lines) if "Confusion Matrix" in line)
    assert lines[note_index + 1] == "" and "Error Images" in lines[note_index + 2]


def test_report_block_is_rendered_as_plain_text() -> None:
    """
    Verifies the block of the report written to Results.txt: the header with the iteration, the evaluated samples and
    the time, the global metrics with 4 decimals when the task lists no percent metric, the note, the per-class table
    worst first with its legend, no console colour codes, no line wider than the report, and the class names kept as
    text (rich markup brackets) or cut with an ellipsis when too long.
    """
    table = build_class_table(rows=[["circle", 3, 1.0], ["[unk]", 1, 0.0], ["a" * 40, 2, 0.5]], percent_columns=[])
    lines = render_block(results=build_results(tables=[table], percent_metrics=[]))
    text = "\n".join(lines)

    # A new iteration opens with an empty line and three double lines, the header written in the third
    assert lines[0] == "" and set(lines[1]) == set(lines[2]) == {"═"} and len(lines[1]) == REPORT_WIDTH
    assert lines[3].startswith("Iteration 4 · 6 Test Images · 2026-10-04 14:32 ═")
    assert "Accuracy" in lines[4] and "0.8333" in lines[4] and "Balanced Accuracy" in lines[4]
    assert "Error Images : 1 in 1 class pairs, at most 1 per pair" in text
    assert "Per Class Metrics" in text and "Worst F1 first." in text
    table_rows = [line.split()[0] for line in lines if line.strip().startswith(("circle", "[unk]", "aaa"))]
    assert table_rows == ["[unk]", "a" * 31 + "…", "circle"]
    assert "\x1b" not in text and all(len(line) <= REPORT_WIDTH for line in lines)


def test_percent_metrics_and_columns_are_written_as_percentages() -> None:
    """
    Verifies that the rates listed by the task are written as percentages in the metrics grid and the tables of
    Results.txt, the other values keeping 4 decimals or their integer, and that the rows are still sorted on the raw
    values.
    """
    table = build_class_table(rows=[["circle", 3, 1.0], ["square", 1, 0.0], ["star", 2, 0.12345]],
                              percent_columns=["F1"])
    lines = render_block(results=build_results(tables=[table], percent_metrics=["Accuracy", "Balanced Accuracy",
                                                                                "Macro F1"]))
    text = "\n".join(lines)

    # Rates of the grid in percent, the value that is not a rate with 4 decimals
    assert "83.33 %" in lines[4] and "75.00 %" in lines[4] and "0.8333" not in text
    assert "72.22 %" in lines[5] and "12.5000" in lines[5]

    # Per-class rows worst F1 first, the samples as integers and the F1 in percent
    table_rows = [line.split() for line in lines if line.strip().startswith(("circle", "square", "star"))]
    assert table_rows == [["square", "1", "0.00", "%"], ["star", "2", "12.35", "%"], ["circle", "3", "100.00", "%"]]


def test_wide_tables_cut_the_names_rather_than_the_values() -> None:
    """
    Verifies that a per-class table wider than the report, like the percent table of a run of 71 classes with long
    names and the curve and threshold columns, narrows its first column: the long names are cut with an ellipsis while
    every header and value of the other columns stays whole, and no line is wider than the report.
    """
    columns = ["Class", "Frames", "Precision", "Recall", "F1", "ROC AUC", "Average\nPrecision", "Threshold\n@ P99 %",
               "Recall\n@ P99 %"]
    rows = [["disappearing_hollow_parallelogram", 1234, 0.307612, 1.0, 0.123456, 0.65715, 1.0, 0.999912, 0.004321],
            ["no_change", 98765, 0.5, 0.25, 0.75, 0.5, 0.5, 0.5, 0.5]]
    percent_columns = [column for column in columns[2:] if "Threshold" not in column]
    table = {"title": "Per Class Metrics", "columns": columns, "rows": rows, "sort_column": "F1", "per_class": True,
             "legend": "Worst F1 first.", "percent_columns": percent_columns}
    lines = render_block(results=build_results(tables=[table], percent_metrics=[]))

    # Long name cut, the headers and the values of the other columns whole
    name_row = next(line for line in lines if line.strip().startswith("disappearing"))
    assert name_row.split()[0].endswith("…") and name_row.count("…") == 1
    assert name_row.split()[1:] == ["1234", "30.76", "%", "100.00", "%", "12.35", "%", "65.72", "%", "100.00", "%",
                                    "0.9999", "0.43", "%"]
    header_text = "\n".join(lines[:12])
    assert "…" not in header_text.replace(name_row, "") and "Precision" in header_text and "@ P99 %" in header_text
    assert all(len(line) <= REPORT_WIDTH for line in lines)


def test_headline_metric_outside_the_grid_may_be_a_percent_metric() -> None:
    """
    Verifies that the percent metrics may name the headline metric when it is a scalar outside the grid, like the
    OKS mAP@0.5/area of the keypoint detection written as a percentage in the best checkpoint line, the grid writing
    its own percent metrics as percentages and the others with 4 decimals, while another scalar outside the grid is
    still refused.
    """
    results = {**build_results(tables=[], percent_metrics=["Accuracy", "OKS mAP@0.5/area"]),
               "headline_metric": "OKS mAP@0.5/area"}
    lines = render_block(results=results)
    assert "83.33 %" in lines[4] and "0.7500" in lines[4] and "OKS mAP@0.5/area" not in "\n".join(lines)

    # A scalar outside the grid that is not the headline metric stops the report
    with pytest.raises(ValueError, match="headline metric 'OKS mAP@0.5/area'"):
        render_block(results={**results, "percent_metrics": ["Accuracy", "OKS mAP@0.75/area"]})


@pytest.mark.parametrize(argnames="percent_metrics, percent_columns",
                         argvalues=[(["Top-5 Accuracy"], []), ([], ["Recall"])])
def test_unknown_percent_names_are_refused(percent_metrics: List[str], percent_columns: List[str]) -> None:
    """
    Verifies that a percent metric missing from the metrics, or a percent column missing from the columns of its
    table, stops the report instead of leaving a rate with 4 decimals.

    Args:
        percent_metrics (List[str]): The percent metrics given by the task.
        percent_columns (List[str]): The percent columns of the per-class table.
    """
    table = build_class_table(rows=[["circle", 3, 1.0]], percent_columns=percent_columns)
    with pytest.raises(ValueError, match="percent"):
        render_block(results=build_results(tables=[table], percent_metrics=percent_metrics))


def test_graded_columns_colour_their_rates_from_red_to_green() -> None:
    """
    Verifies that the rates of the graded columns (the anchor recall) are coloured red at 0, amber at 0.5 and green at
    1, blended in between and clamped outside, a missing value and the other columns keeping the default colour, that
    the plain text of Results.txt carries no colour code, and that a graded column outside the percent columns is
    refused.
    """
    assert grade_rate_style(rate=0.0) == "rgb(215,58,50)" and grade_rate_style(rate=1.0) == "rgb(45,160,70)"
    assert grade_rate_style(rate=0.5) == "rgb(205,150,20)" and grade_rate_style(rate=0.25) == "rgb(210,104,35)"
    assert grade_rate_style(rate=1.4) == grade_rate_style(rate=1.0) and grade_rate_style(rate=-0.1) == "rgb(215,58,50)"
    assert grade_rate_style(rate=None) == "" and grade_rate_style(rate=float("nan")) == ""

    # Cells of the graded column coloured by their rate, those of the other columns left plain
    table: EvaluationTable = {"title": "Anchor Recall", "columns": ["Objects", "Count", "All Levels"],
                              "rows": [["All Objects", 4, 0.0], ["Small", 2, 1.0], ["Large", 0, None]],
                              "sort_column": None, "per_class": False, "legend": "", "percent_columns": ["All Levels"],
                              "graded_columns": ["All Levels"]}
    columns = build_table_renderable(table=table).columns
    assert [str(cell.style) for cell in columns[2].cells] == ["rgb(215,58,50)", "rgb(45,160,70)", ""]
    assert all(str(cell.style) == "" for column in columns[:2] for cell in column.cells)

    # The plain text of Results.txt without colour codes, the rates still in percent
    text = render_report_text(renderables=build_table_renderables(table=table))
    assert "\x1b[" not in text and "100.00 %" in text

    # A graded column must be a percent column, whose cells hold rates
    with pytest.raises(ValueError, match="graded columns"):
        build_table_renderable(table={**table, "graded_columns": ["Count"]})


def test_graded_metrics_are_written_in_the_colour_of_their_rate() -> None:
    """
    Verifies that the graded metrics of the grid (the key rates of the classification) have bold names and their values
    written in bold text of the colour of their rate, without background and without added spaces, a missing value
    staying bold without colour, that the other metrics of their grid are plain, that a grid without graded metrics
    keeps its bold names and bold green values, that the graded metrics of the results reach the grid of the report
    while Results.txt carries no colour code, and that a graded metric must be one of the metrics written as
    percentages.
    """
    metrics = {"Accuracy": 1.0, "Balanced Accuracy": 0.0, "Macro F1": float("nan"), "Effective Rank": 12.5}
    grid = build_metrics_grid(metrics=metrics, percent_metrics=["Accuracy", "Balanced Accuracy", "Macro F1"],
                              headline_metric="Accuracy", graded_metrics=["Accuracy", "Balanced Accuracy", "Macro F1"])
    names = [str(cell) for column_index in [0, 2] for cell in grid.columns[column_index].cells]
    name_styles = [str(cell.style) for column_index in [0, 2] for cell in grid.columns[column_index].cells]
    values = [str(cell) for column_index in [1, 3] for cell in grid.columns[column_index].cells]
    value_styles = [str(cell.style) for column_index in [1, 3] for cell in grid.columns[column_index].cells]
    assert names == ["Accuracy", "Macro F1", "Balanced Accuracy", "Effective Rank"]
    assert name_styles == ["bold", "bold", "bold", ""]
    assert values == ["100.00 %", "—", "0.00 %", "12.5000"]
    assert value_styles == [f"{GRADED_METRIC_VALUE_STYLE} rgb(45,160,70)", "bold",
                            f"{GRADED_METRIC_VALUE_STYLE} rgb(215,58,50)", ""]
    assert not any(" on " in style for style in value_styles)

    # Without graded metrics, every name bold and every value bold green, as for the tasks other than classification
    plain_grid = build_metrics_grid(metrics=metrics, percent_metrics=["Accuracy"], headline_metric="Accuracy")
    assert {str(cell.style) for cell in plain_grid.columns[0].cells} == {METRIC_NAME_STYLE}
    assert {str(cell.style) for cell in plain_grid.columns[1].cells} == {METRIC_VALUE_STYLE}
    assert str(list(plain_grid.columns[1].cells)[0]) == "100.00 %"

    # The graded metrics of the results reach the grid of the report, Results.txt keeping its plain text
    results = {**build_results(tables=[], percent_metrics=["Accuracy", "Balanced Accuracy", "Macro F1"]),
               "graded_metrics": ["Accuracy"]}
    renderables = build_report_renderables(results=results, iteration=4, timestamp="2026-10-04 14:32",
                                           per_class_report=True)
    report_grid = next(part.renderable for part in renderables
                       if isinstance(part, Padding) and isinstance(part.renderable, Table))
    accuracy_style = f"{GRADED_METRIC_VALUE_STYLE} {grade_rate_style(rate=0.8333333)}"
    assert str(list(report_grid.columns[1].cells)[0].style) == accuracy_style
    lines = render_block(results=results)
    assert "Accuracy   83.33 %" in lines[4] and not any("\x1b" in line for line in lines)

    # A graded metric must be a rate of the grid written as a percentage
    for graded_metrics in [["Effective Rank"], ["Top-5 Accuracy"]]:
        with pytest.raises(ValueError, match="graded metrics"):
            build_metrics_grid(metrics=metrics, percent_metrics=["Accuracy"], headline_metric="Accuracy",
                               graded_metrics=graded_metrics)


def test_console_report_keeps_its_colours_through_a_pipe(capsys: pytest.CaptureFixture,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies that the report printed in the console keeps its colours when its output is not a terminal, as with the
    trainings launched with '| tee -i -a <log>' (the captured output of pytest being a pipe too): the text of the
    accuracy in the colour of its rate without background, in true colour under COLORTERM=truecolor, and that NO_COLOR
    still turns the colours off.

    Args:
        capsys (pytest.CaptureFixture): The pytest fixture capturing the printed report.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture setting the colour variables of the environment.
    """
    results = {**build_results(tables=[], percent_metrics=["Accuracy", "Balanced Accuracy", "Macro F1"]),
               "graded_metrics": ["Accuracy"]}
    renderables = build_report_renderables(results=results, iteration=4, timestamp="2026-10-04 14:32",
                                           per_class_report=True)

    # Colours through the pipe, the text of the accuracy (83.33 %) in its grade colour, no colour drawn as a background
    monkeypatch.delenv(name="NO_COLOR", raising=False)
    monkeypatch.setenv(name="COLORTERM", value="truecolor")
    print_report(renderables=renderables)
    coloured_output = capsys.readouterr().out
    grade_colour = grade_rate_style(rate=0.8333333).removeprefix("rgb(").removesuffix(")").replace(",", ";")
    assert f"38;2;{grade_colour}m83.33 %" in coloured_output and "48;2;" not in coloured_output

    # No colour with NO_COLOR
    monkeypatch.setenv(name="NO_COLOR", value="1")
    print_report(renderables=renderables)
    assert "38;2;" not in capsys.readouterr().out


def test_highlighted_rows_and_confusion_matrix_note_stand_apart() -> None:
    """
    Verifies that a highlighted row (all the objects of the size tables) is bold, its plain cells in
    HIGHLIGHTED_ROW_STYLE and its graded rates keeping their colour, the other rows unchanged, that a sorted table
    refuses highlighted rows, and that the confusion matrix note takes its own colour with a bold title while the other
    notes keep NOTE_STYLE.
    """
    table: EvaluationTable = {"title": "Proposal Recall", "columns": ["Objects", "Count", "Recall@0.5"],
                              "rows": [["All Objects", 4, 1.0], ["Small", 2, 0.0]], "sort_column": None,
                              "per_class": False, "legend": "", "percent_columns": ["Recall@0.5"],
                              "graded_columns": ["Recall@0.5"], "highlighted_rows": [0]}
    columns = build_table_renderable(table=table).columns
    assert [str(cell.style) for cell in columns[0].cells] == [HIGHLIGHTED_ROW_STYLE, ""]
    assert [str(cell.style) for cell in columns[2].cells] == ["bold rgb(45,160,70)", "rgb(215,58,50)"]
    with pytest.raises(ValueError, match="highlighted rows"):
        build_table_renderable(table={**table, "sort_column": "Recall@0.5"})

    # The confusion matrix note in its own colour, its title in bold, another note in the note style
    confusion_note = build_note_renderable(note=f"{CONFUSION_MATRIX_NOTE_TITLE}\n  Matched: IoU >= 0.5 on the boxes")
    assert str(confusion_note.style) == NOTE_STYLES_BY_TITLE[CONFUSION_MATRIX_NOTE_TITLE] != NOTE_STYLE
    assert [(span.start, span.end, str(span.style)) for span in confusion_note.spans] == [
        (0, len(CONFUSION_MATRIX_NOTE_TITLE), "bold")]
    assert str(build_note_renderable(note="Sample Images : 8 fixed test images").style) == NOTE_STYLE


def measure_count_gap(table: EvaluationTable) -> int:
    """
    Measures the spaces between the name 'All Objects' and the count after it on the rendered line of a two-column
    table, for the column spacing test.

    Args:
        table (EvaluationTable): The table, whose first row is 'All Objects' with a one-digit count.

    Returns:
        int: The number of spaces between the name and the count.
    """
    lines = render_report_text(renderables=build_table_renderables(table=table)).splitlines()
    row_end = next(line for line in lines if "All Objects" in line).split("All Objects")[1]
    return len(row_end) - len(row_end.lstrip(" "))


def test_section_breaks_and_column_spacing() -> None:
    """
    Verifies that the section breaks of a table add an empty line before their rows (the groups of the size tables),
    that the column spacing widens the gap between two columns from the default 2 spaces, and that a sorted table
    with section breaks is refused, its rows no longer being in the stored order the breaks refer to.
    """
    table: EvaluationTable = {"title": "Recall", "columns": ["Objects", "Count"],
                              "rows": [["All Objects", 3], ["Small", 1], ["Large", 2], ["Block 3", 3]],
                              "sort_column": None, "per_class": False, "legend": "", "percent_columns": [],
                              "section_breaks": [1, 3]}
    lines = render_report_text(renderables=build_table_renderables(table=table)).splitlines()
    first_row_index = next(index for index, line in enumerate(lines) if "All Objects" in line)
    assert [line.split()[0] if line.strip() else "" for line in lines[first_row_index:first_row_index + 6]] == [
        "All", "", "Small", "Large", "", "Block"]

    # The gap between the first column and the right-aligned counts (the column separator, then 4 spaces of the
    # 'Count' header) follows the column spacing, 2 by default
    assert measure_count_gap(table={**table, "section_breaks": []}) == 2 + 1 + 4
    assert measure_count_gap(table={**table, "section_breaks": [], "column_spacing": 6}) == 6 + 1 + 4

    with pytest.raises(ValueError, match="section breaks"):
        build_table_renderable(table={**table, "sort_column": "Count"})
