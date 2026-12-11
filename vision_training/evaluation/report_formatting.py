"""
Formatting of the report of an evaluated checkpoint, identical in the console and in the Results.txt file of the run:
the header naming the iteration, the evaluated samples and the time, the grid of the global metrics, the notes and the
tables of the task (the per-class ones only with the per-class report), drawn with rich, plus the formatting of the
values written to the per-class metrics files. Pure functions, used by evaluation_report.py.

It also holds the percentages of every text read by a person, so that the rates (accuracy, precision, recall, F1, ROC
AUC, average precision, shares) are written alike in Results.txt, the console summaries, the figures and the comparison
scripts: "94.03 %" for a measured rate, "99 %" for an axis tick or a target precision of the configuration, "+0.52
points" for a difference between two rates. The thresholds, probabilities, temperatures and losses stay between 0 and
1, and so do the files read back by the scripts and the export (class_metrics.csv, class_thresholds.json, the
evaluation summary, the TensorBoard and MLflow scalars). Its twin in the temperature explorer page is formatPercent and
formatPoints of temperature_explorer_template.html.
"""

import math
import numbers

from io import StringIO
from rich import box
from rich.console import Console, RenderableType
from rich.measure import Measurement
from rich.padding import Padding
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from typing import Any, Dict, List, Optional

from vision_training.core.contracts import EvaluationResults, EvaluationTable
from vision_training.utilities.os_utilities import create_terminal_console

# Width of the report in characters, the same in the console and in Results.txt so that both layouts match, and the
# indentation of the content below the header
REPORT_WIDTH = 120
REPORT_INDENT = 2

# Number of name and value pairs of the global metrics written on every line of the metrics grid
METRICS_PER_ROW = 2

# Format of the time written in the header of every block, and separator of the parts of the header
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M"
HEADER_SEPARATOR = " · "

# Text of a missing value (a class without samples, a precision never reached), and decimals of the values written in
# the report and in the per-class metrics files
MISSING_VALUE_TEXT = "—"
REPORT_DECIMALS = 4
FILE_DECIMALS = 6

# Percentages of the rates read by a person, as in the research reports: two decimals and a space before the sign
# ("94.03 %"), the fewest decimals up to two for the values that are not measured (axis ticks, target precisions), and
# the unit of a difference between two rates ("+0.52 points")
PERCENT_DECIMALS = 2
PERCENT_SIGN = " %"
POINTS_UNIT = " points"

# Largest width of the first column of a table (the class names), longer names being cut with an ellipsis, and the
# width it may be narrowed to when the other columns need the room of the report (percent columns of a wide table)
FIRST_COLUMN_MAXIMUM_WIDTH = 32
FIRST_COLUMN_MINIMUM_WIDTH = 12

# Width of the console measuring the natural width of a table, wide enough for any report table
MEASUREMENT_CONSOLE_WIDTH = 1000

# Colours of the rates of the graded columns at 0, 0.5 and 1 (red, amber, green), mid-tone so that the coloured text
# reads on dark and light terminals alike, the rates between them blended linearly
GRADE_COLOURS = [(0.0, (215, 58, 50)), (0.5, (205, 150, 20)), (1.0, (45, 160, 70))]

# Console styles of the parts of the report, left out of Results.txt
HEADER_STYLE = "bold cyan"
METRIC_NAME_STYLE = "bold"
METRIC_VALUE_STYLE = "bold green"
NOTE_STYLE = "yellow"
TABLE_TITLE_STYLE = "bold"
TABLE_HEADER_STYLE = "bold"
LEGEND_STYLE = "dim"

# Styles of a metrics grid holding graded metrics (the key rates of the classification): their names bold and their
# values written as badges, bold black text on the colour of their rate (black reads on the red, amber and green alike),
# the other metrics of the grid plain so that the graded ones stand out; every value of such a grid gets a space on
# each side, so that the badges have a margin and the values stay aligned
GRADED_METRIC_NAME_STYLE = "bold"
GRADED_METRIC_BADGE_STYLE = "bold rgb(0,0,0) on"
UNGRADED_METRIC_STYLE = ""
BADGE_MARGIN = " "

# Characters of the three rules opening a block of the report (BLOCK_RULE_COUNT, the header in the last one): double
# lines for the trained weights of a new iteration, the strong break between two iterations, and dashed lines for the
# averaged (EMA) weights of the same iteration; both blocks start after an empty line
ITERATION_RULE_CHARACTERS = "═"
AVERAGED_WEIGHTS_RULE_CHARACTERS = "╌"
BLOCK_RULE_COUNT = 3

# Style of the cells of the highlighted rows of a table outside its graded columns (whose rates keep their grade colour
# and only turn bold), e.g. the row of all the objects of the size tables
HIGHLIGHTED_ROW_STYLE = "bold green"

# Title (first line) of the confusion matrix note of the detection tasks, and the notes drawn in a style of their own,
# found by their title, so that the confusion matrix stands apart from the other notes; its title is also bold
CONFUSION_MATRIX_NOTE_TITLE = "Confusion Matrix Of The Exported Detector"
NOTE_STYLES_BY_TITLE = {CONFUSION_MATRIX_NOTE_TITLE: "magenta"}


def is_missing_value(value: Any) -> bool:
    """
    Tells whether a cell of a report table has no value, None or a NaN float (e.g. the recall of a class without test
    samples), so that it is written "—" and sorted after the classes with a value.

    Args:
        value (Any): The raw cell.

    Returns:
        bool: True if the cell has no value.
    """
    return value is None or (isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral) and
                             math.isnan(value))


def convert_to_percentage(value: float) -> float:
    """
    Turns a rate between 0 and 1 into its percentage, the single place where the formatting of the percentages read by
    a person multiplies by 100, so that the reports, figures and scripts cannot drift apart.

    Args:
        value (float): The rate, e.g. 0.9403, or a difference between two rates.

    Returns:
        float: The percentage, e.g. 94.03, or the difference in percentage points.
    """
    return 100.0 * value


def round_percentage(value: float) -> float:
    """
    Rounds the percentage of a rate or of a difference to the PERCENT_DECIMALS written, without a negative zero, so that
    a tiny negative difference is written "+0.00 points" in the reports and "+0.00 %" in the console summary, which
    reads it as no change.

    Args:
        value (float): The rate or the difference, between 0 and 1.

    Returns:
        float: The rounded percentage, e.g. 94.03, 0.0 for a difference rounding to zero.
    """
    # Adding 0.0 turns the negative zero of a rounded tiny negative value into a positive zero
    return round(convert_to_percentage(value=value), PERCENT_DECIMALS) + 0.0


def format_percentage(value: float) -> str:
    """
    Writes a measured rate as a percentage with two decimals and a space before the sign, e.g. 0.9403 as "94.03 %",
    the form of the accuracies, precisions, recalls, F1 scores, ROC AUC, average precisions and shares of the reports,
    console summaries, figures and comparison scripts.

    Args:
        value (float): The rate, between 0 and 1.

    Returns:
        str: The percentage, e.g. "94.03 %".
    """
    return f"{round_percentage(value=value):.{PERCENT_DECIMALS}f}{PERCENT_SIGN}"


def format_percentage_label(value: float) -> str:
    """
    Writes a percentage that is not a measured value, an axis tick or a target precision of the configuration, with
    the fewest decimals up to two, e.g. 0.99 as "99 %", 0.985 as "98.5 %" and 0.2 as "20 %", so that the axes and the
    table headers stay short next to the measured rates written with two decimals.

    Args:
        value (float): The tick or the target precision, between 0 and 1.

    Returns:
        str: The percentage, e.g. "99 %".
    """
    percentage_text = f"{round_percentage(value=value):.{PERCENT_DECIMALS}f}".rstrip("0").rstrip(".")
    return f"{percentage_text}{PERCENT_SIGN}"


def format_percentage_tick(value: float, position: Optional[int] = None) -> str:
    """
    Writes a tick of a matplotlib axis of rates as a percentage label (format_percentage_label), given to a
    FuncFormatter by the confusion matrix, the ROC and precision-recall images and the comparison figures.

    Args:
        value (float): The value of the tick, between 0 and 1.
        position (Optional[int]): The position of the tick, given by matplotlib and not used. Defaults to None.

    Returns:
        str: The tick label, e.g. "20 %".
    """
    return format_percentage_label(value=value)


def format_points(difference: float) -> str:
    """
    Writes a difference between two rates in percentage points with two decimals and its sign, e.g. 0.0052 as "+0.52
    points", for the changes of the console summary, the recall changes of the temperature explorer and the gaps of the
    comparison figures. A difference rounding to zero is written "+0.00 points".

    Args:
        difference (float): The difference between two rates.

    Returns:
        str: The difference, e.g. "+0.52 points".
    """
    return f"{round_percentage(value=difference):+.{PERCENT_DECIMALS}f}{POINTS_UNIT}"


def format_points_tick(difference: float, position: Optional[int] = None) -> str:
    """
    Writes a tick of a matplotlib axis of differences between two rates in percentage points, with its sign and the
    fewest decimals up to two and without the unit given by the axis name, e.g. 0.005 as "+0.5" and 0 as "0", for the
    gap panels of the comparison figures.

    Args:
        difference (float): The value of the tick, a difference between two rates.
        position (Optional[int]): The position of the tick, given by matplotlib and not used. Defaults to None.

    Returns:
        str: The tick label, e.g. "+0.5".
    """
    rounded_difference = round_percentage(value=difference)
    difference_text = f"{abs(rounded_difference):.{PERCENT_DECIMALS}f}".rstrip("0").rstrip(".")
    if rounded_difference == 0:
        return difference_text
    return f"{'+' if rounded_difference > 0 else '-'}{difference_text}"


def format_report_value(value: Any, in_percent: bool = False) -> str:
    """
    Writes a cell of the report of an evaluated checkpoint: text as it is, integers as they are, other numbers with 4
    decimals, and missing values as "—". The cells of a rate shown as a percentage (a metric listed in the
    'percent_metrics' of the results, a column listed in the 'percent_columns' of its table) are written "94.03 %".

    Args:
        value (Any): The raw cell: text, an integer, a float or None.
        in_percent (bool): Whether a number of the cell is a rate written as a percentage. Defaults to False.

    Returns:
        str: The text of the cell.

    Raises:
        TypeError: If the cell is of another type.
    """
    if is_missing_value(value=value):
        return MISSING_VALUE_TEXT
    if isinstance(value, str):
        return value
    if in_percent and isinstance(value, numbers.Real) and not isinstance(value, bool):
        return format_percentage(value=float(value))
    if isinstance(value, numbers.Integral):
        return str(value)
    if isinstance(value, numbers.Real):
        return f"{value:.{REPORT_DECIMALS}f}"
    raise TypeError(f"A report cell must be text, a number or None, got {type(value).__name__}.")


def format_file_value(value: Any) -> Any:
    """
    Writes a value of a per-class metrics file (class_metrics.csv): floats with 6 decimals, missing values as empty
    cells, the other values as they are, so that the file stays easy to read back with any CSV reader.

    Args:
        value (Any): The raw value.

    Returns:
        Any: The value written to the file.
    """
    if is_missing_value(value=value):
        return ""
    if isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral):
        return f"{value:.{FILE_DECIMALS}f}"
    return value


def order_table_rows(table: EvaluationTable) -> List[List[Any]]:
    """
    Orders the rows of a report table for display: by ascending value of its sort column, the worst classes first, the
    rows without value last and ties kept in their stored order (class index order), or in stored order when the table
    has no sort column.

    Args:
        table (EvaluationTable): The table.

    Returns:
        List[List[Any]]: The rows in display order.
    """
    if table["sort_column"] is None:
        return list(table["rows"])

    # Sort keys built as tuples, the row index breaking the ties so that the rows themselves are never compared
    sort_index = table["columns"].index(table["sort_column"])
    decorated_rows = []
    for row_index, row in enumerate(table["rows"]):
        value = row[sort_index]
        is_missing = is_missing_value(value=value)
        decorated_rows.append((is_missing, 0.0 if is_missing else float(value), row_index, row))
    return [decorated_row[3] for decorated_row in sorted(decorated_rows)]


def build_report_header(iteration: int, evaluated_samples: str, timestamp: str) -> str:
    """
    Builds the header of the block of an evaluated checkpoint, which starts every block of Results.txt so that the
    blocks can be found again, e.g. 'Iteration 4000 · 50000 Test Images · 2026-10-04 14:32'.

    Args:
        iteration (int): The training iteration of the evaluated checkpoint.
        evaluated_samples (str): The description of the evaluated samples, e.g. '50000 Test Images'.
        timestamp (str): The time of the evaluation, in TIMESTAMP_FORMAT.

    Returns:
        str: The header.
    """
    return HEADER_SEPARATOR.join([f"Iteration {iteration}", evaluated_samples, timestamp])


def build_metrics_grid(metrics: Dict[str, float], percent_metrics: List[str], headline_metric: str,
                       graded_metrics: Optional[List[str]] = None) -> Table:
    """
    Lays out the global metrics of an evaluated checkpoint as a grid of name and value pairs, two pairs per line, the
    rates listed by the task written as percentages ("94.03 %") and the other values with 4 decimals. The percent
    metrics may also name the headline metric when it is a scalar outside the grid (the OKS mAP@0.5/area of the
    keypoint detection), written as a percentage in the best checkpoint line of the evaluation of several checkpoints.
    The graded metrics (the key rates of the classification) have bold names and their values written as badges, bold
    black text on the red to green colour of their rate (grade_rate_style), so that they are found and judged at a
    glance; the other metrics of their grid are plain, every value of the grid getting a space on each side so that
    they stay aligned with the badges (also in Results.txt, without the colours). A grid without graded metrics keeps
    every name bold and every value bold green.

    Args:
        metrics (Dict[str, float]): The global metrics, in display order.
        percent_metrics (List[str]): The names of the metrics written as percentages, e.g. ['Accuracy', 'Macro F1'].
        headline_metric (str): The name of the scalar comparing the checkpoints, e.g. 'OKS mAP@0.5/area'.
        graded_metrics (Optional[List[str]]): The names of the rates written as badges coloured by their value, e.g.
            ['Accuracy', 'Balanced Accuracy'], or None for none. Defaults to None.

    Returns:
        Table: The grid of the metrics.

    Raises:
        ValueError: If a percent metric is neither one of the metrics nor the headline metric, or a graded metric is
            not one of the metrics written as percentages.
    """
    unknown_metrics = [metric_name for metric_name in percent_metrics
                       if metric_name not in metrics and metric_name != headline_metric]
    if unknown_metrics:
        raise ValueError(f"Expected the percent metrics to be among the metrics {list(metrics)} or the headline metric "
                         f"{headline_metric!r}, got {unknown_metrics}.")
    graded_metrics = graded_metrics or []
    ungraded_metrics = [metric_name for metric_name in graded_metrics
                        if metric_name not in metrics or metric_name not in percent_metrics]
    if ungraded_metrics:
        raise ValueError(f"Expected the graded metrics to be rates among the metrics written as percentages "
                         f"{[name for name in metrics if name in percent_metrics]}, got {ungraded_metrics}.")
    grid = Table.grid(padding=(0, 3))
    for _ in range(2 * METRICS_PER_ROW):
        grid.add_column()

    # One line per group of pairs, the last line completed with empty cells
    metric_items = list(metrics.items())
    for first_index in range(0, len(metric_items), METRICS_PER_ROW):
        cells = []
        for metric_name, metric_value in metric_items[first_index:first_index + METRICS_PER_ROW]:
            metric_text = format_report_value(value=metric_value, in_percent=metric_name in percent_metrics)

            # A graded rate written as a badge on the colour of its value (bold only for a missing value, which has no
            # colour), the other metrics of its grid plain, every value of the grid given the margin of the badges
            if metric_name in graded_metrics:
                grade_colour = grade_rate_style(rate=metric_value)
                name_style = GRADED_METRIC_NAME_STYLE
                value_style = (f"{GRADED_METRIC_BADGE_STYLE} {grade_colour}" if grade_colour
                               else GRADED_METRIC_NAME_STYLE)
                metric_text = f"{BADGE_MARGIN}{metric_text}{BADGE_MARGIN}"
            elif graded_metrics:
                name_style, value_style = UNGRADED_METRIC_STYLE, UNGRADED_METRIC_STYLE
                metric_text = f"{BADGE_MARGIN}{metric_text}{BADGE_MARGIN}"
            else:
                name_style, value_style = METRIC_NAME_STYLE, METRIC_VALUE_STYLE
            cells += [Text(text=metric_name, style=name_style), Text(text=metric_text, style=value_style)]
        cells += [Text(text="")] * (2 * METRICS_PER_ROW - len(cells))
        grid.add_row(*cells)
    return grid


def grade_rate_style(rate: Any) -> str:
    """
    Gives the console colour of a rate of a graded column, red for 0, amber for 0.5 and green for 1 (GRADE_COLOURS),
    so that the weak cells of a table such as the anchor recall stand out at a glance; a missing value keeps the
    default colour.

    Args:
        rate (Any): The raw cell, a rate between 0 and 1 or None.

    Returns:
        str: The rich style, e.g. "rgb(215,58,50)", or "" for a missing value.
    """
    if not isinstance(rate, numbers.Real) or isinstance(rate, bool) or math.isnan(rate):
        return ""

    # Linear blend between the two colours around the clamped rate
    clamped_rate = min(max(float(rate), 0.0), 1.0)
    for (lower_rate, lower_colour), (upper_rate, upper_colour) in zip(GRADE_COLOURS, GRADE_COLOURS[1:]):
        if clamped_rate <= upper_rate:
            weight = (clamped_rate - lower_rate) / (upper_rate - lower_rate)
            red, green, blue = [round(lower + weight * (upper - lower))
                                for lower, upper in zip(lower_colour, upper_colour)]
            return f"rgb({red},{green},{blue})"
    raise ValueError(f"Expected the grade colours to end at a rate of 1, got {GRADE_COLOURS}.")


def build_table_renderable(table: EvaluationTable) -> Table:
    """
    Draws a report table: its header (bold in the console) and its rows in display order (order_table_rows), the first
    column (the names) left aligned and cut with an ellipsis beyond 32 characters, the values right aligned, the
    columns listed in its 'percent_columns' written as percentages ("94.03 %"). A table with percent columns wider than
    the report narrows its first column down to 12 characters, so that the long names are cut rather than the headers
    and values of the wider percent columns. Every text goes through rich Text, so that a class name such as '[unk]' is
    never read as console markup. The title is written on its own line by build_report_renderables, since a rich table
    title wraps at the width of a narrow table. The 'section_breaks' of a table add an empty line before their rows,
    and its 'column_spacing' sets the padding spaces between two columns (2 by default, beside the one space of the
    column separator). Its 'highlighted_rows' are bold, in HIGHLIGHTED_ROW_STYLE outside the graded columns.

    Args:
        table (EvaluationTable): The table.

    Returns:
        Table: The rich table.

    Raises:
        ValueError: If a percent column is not one of the columns of the table, a graded column not one of its percent
            columns, or a table with section breaks has a sort column, its rows then not shown in stored order.
    """
    unknown_columns = [column for column in table["percent_columns"] if column not in table["columns"]]
    if unknown_columns:
        raise ValueError(f"Expected the percent columns of the table '{table['title']}' to be among its columns "
                         f"{table['columns']}, got {unknown_columns}.")
    graded_columns = table["graded_columns"] if "graded_columns" in table else []
    ungraded_columns = [column for column in graded_columns if column not in table["percent_columns"]]
    if ungraded_columns:
        raise ValueError(f"Expected the graded columns of the table '{table['title']}' to be among its percent columns "
                         f"{table['percent_columns']}, got {ungraded_columns}.")
    section_breaks = table["section_breaks"] if "section_breaks" in table else []
    highlighted_rows = table["highlighted_rows"] if "highlighted_rows" in table else []
    if (section_breaks or highlighted_rows) and table["sort_column"] is not None:
        raise ValueError(f"Expected the table '{table['title']}' with section breaks or highlighted rows to keep its "
                         f"stored order, got the sort column {table['sort_column']!r}.")
    percent_column_flags = [column in table["percent_columns"] for column in table["columns"]]
    graded_column_flags = [column in graded_columns for column in table["columns"]]

    # Spaces between two columns split between the right padding of a column and the left padding of the next one
    column_spacing = table["column_spacing"] if "column_spacing" in table else 2
    renderable = Table(box=box.SIMPLE_HEAD, show_edge=False, header_style=TABLE_HEADER_STYLE,
                       padding=(0, column_spacing - column_spacing // 2, 0, column_spacing // 2))
    for column_index, column_name in enumerate(table["columns"]):
        if column_index == 0:
            renderable.add_column(header=Text(text=column_name), justify="left", no_wrap=True, overflow="ellipsis",
                                  max_width=FIRST_COLUMN_MAXIMUM_WIDTH)
        else:
            renderable.add_column(header=Text(text=column_name), justify="right", no_wrap=True)
    # Rows in display order, the cells of the percent columns written as percentages, those of the graded columns
    # coloured by their rate, the highlighted rows in bold, an empty line before every section break
    ordered_rows = order_table_rows(table=table)
    for row_index, row in enumerate(ordered_rows):
        if row_index in section_breaks:
            renderable.add_row(*[Text(text="") for _ in table["columns"]])
        highlighted = row_index in highlighted_rows
        cell_texts = []
        for cell, in_percent, graded in zip(row, percent_column_flags, graded_column_flags):
            # A graded rate keeps its colour, bold in a highlighted row; the other cells of that row take its style
            style = grade_rate_style(rate=cell) if graded else (HIGHLIGHTED_ROW_STYLE if highlighted else "")
            if graded and highlighted:
                style = f"bold {style}".strip()
            cell_texts.append(Text(text=format_report_value(value=cell, in_percent=in_percent), style=style))
        renderable.add_row(*cell_texts)

    # A table with percent columns wider than the room of the report gives the excess back from its first column, whose
    # long names are then cut with an ellipsis, instead of rich cutting every column evenly ("Precisi…", "30.76…"); the
    # tables without percentages keep the layout they always had
    excess_width = measure_table_width(renderable=renderable) - (REPORT_WIDTH - REPORT_INDENT)
    if table["percent_columns"] and excess_width > 0:
        first_column_texts = table["columns"][0].split("\n") + [format_report_value(value=row[0], in_percent=False)
                                                               for row in ordered_rows]
        first_column_width = min(max(Text(text=text).cell_len for text in first_column_texts),
                                 FIRST_COLUMN_MAXIMUM_WIDTH)
        renderable.columns[0].max_width = max(first_column_width - excess_width, FIRST_COLUMN_MINIMUM_WIDTH)
    return renderable


def measure_table_width(renderable: Table) -> int:
    """
    Measures the width a report table takes when nothing is cut, its paddings and column separators included, so that
    build_table_renderable can narrow the first column of a table that would not fit in the report.

    Args:
        renderable (Table): The rich table, with its columns and rows.

    Returns:
        int: The width of the table in characters.
    """
    console = Console(file=StringIO(), width=MEASUREMENT_CONSOLE_WIDTH)
    return Measurement.get(console=console, options=console.options, renderable=renderable).maximum


def build_table_renderables(table: EvaluationTable) -> List[RenderableType]:
    """
    Lays out one table of a report with its title above it and its legend below it, for the block of an evaluated
    checkpoint (build_report_renderables) and for the tables printed at the launch of a run, such as the anchor recall
    of the detection tasks, which take the layout of the report.

    Args:
        table (EvaluationTable): The table.

    Returns:
        List[RenderableType]: The title, the table and the legend when it has one.
    """
    renderables: List[RenderableType] = [Text(text=table["title"], style=TABLE_TITLE_STYLE),
                                         build_table_renderable(table=table)]
    if table["legend"]:
        renderables.append(Text(text=table["legend"], style=LEGEND_STYLE))
    return renderables


def build_note_renderable(note: str) -> Text:
    """
    Styles one note of the report of an evaluated checkpoint (build_report_renderables): NOTE_STYLE, or the style of
    its title in NOTE_STYLES_BY_TITLE with that title in bold, so that the confusion matrix of the detection tasks
    reads apart from the error and sample image notes.

    Args:
        note (str): The note, its title on its first line.

    Returns:
        Text: The styled note.
    """
    title = note.split("\n")[0]
    if title not in NOTE_STYLES_BY_TITLE:
        return Text(text=note, style=NOTE_STYLE)
    styled_note = Text(text=note, style=NOTE_STYLES_BY_TITLE[title])
    styled_note.stylize(style="bold", start=0, end=len(title))
    return styled_note


def build_report_renderables(results: EvaluationResults, iteration: int, timestamp: str, per_class_report: bool,
                             averaged_weights: bool = False) -> List[RenderableType]:
    """
    Builds the block of the report of an evaluated checkpoint, printed in the console and written to Results.txt: an
    empty line and the header rule, then indented below it the grid of the global metrics, the notes (e.g. the
    confusion matrix and the error images, an empty line apart) and the tables of the task with their legends, the
    per-class tables only with the per-class report. The block of the trained weights opens a new iteration with three
    double lines (ITERATION_RULE_CHARACTERS), the strongest break of the report, and the block of the averaged (EMA)
    weights of the same iteration with three dashed lines (AVERAGED_WEIGHTS_RULE_CHARACTERS), the header in the last
    one, so that the reader sees where an iteration and its averaged weights start, in the console and in Results.txt
    alike.

    Args:
        results (EvaluationResults): The results of the evaluation, computed by the task.
        iteration (int): The training iteration of the evaluated checkpoint.
        timestamp (str): The time of the evaluation, in TIMESTAMP_FORMAT.
        per_class_report (bool): Whether the per-class tables are shown.
        averaged_weights (bool): Whether the block reports the averaged (EMA) weights rather than the trained ones.
            Defaults to False.

    Returns:
        List[RenderableType]: The parts of the block, in order.
    """
    header = build_report_header(iteration=iteration, evaluated_samples=results["evaluated_samples"],
                                 timestamp=timestamp)
    # An empty line, then the rules of the kind of weights, the header written in the last one
    rule_characters = AVERAGED_WEIGHTS_RULE_CHARACTERS if averaged_weights else ITERATION_RULE_CHARACTERS
    renderables: List[RenderableType] = [Text(text=" ")]
    renderables += [Rule(style=HEADER_STYLE, characters=rule_characters) for _ in range(BLOCK_RULE_COUNT - 1)]
    renderables.append(Rule(title=Text(text=header, style=HEADER_STYLE), align="left", style=HEADER_STYLE,
                            characters=rule_characters))
    content: List[RenderableType] = []

    # Global metrics and notes, every note an empty line apart from the one before it
    if results["metrics"]:
        content.append(build_metrics_grid(metrics=results["metrics"], percent_metrics=results["percent_metrics"],
                                          headline_metric=results["headline_metric"],
                                          graded_metrics=results["graded_metrics"] if "graded_metrics" in results
                                          else None))
    for note_index, note in enumerate(results["notes"]):
        if note_index > 0:
            content.append(Text(text=" "))
        content.append(build_note_renderable(note=note))

    # Tables, separated from what comes before them by an empty line, each with its title above it and its legend
    # below it
    for table in results["tables"]:
        if table["per_class"] and not per_class_report:
            continue
        if content:
            content.append(Text(text=" "))
        content += build_table_renderables(table=table)

    renderables += [Padding(renderable=part, pad=(0, 0, 0, REPORT_INDENT)) for part in content]
    return renderables


def render_report_text(renderables: List[RenderableType]) -> str:
    """
    Renders the block of the report of an evaluated checkpoint as plain text, without colours, for the Results.txt
    file of the run: the same layout and width as in the console, the trailing spaces of every line removed.

    Args:
        renderables (List[RenderableType]): The parts of the block (build_report_renderables).

    Returns:
        str: The text of the block, ending with a line break.
    """
    buffer = StringIO()
    console = Console(file=buffer, width=REPORT_WIDTH, color_system=None, highlight=False, emoji=False)
    for renderable in renderables:
        console.print(renderable)
    return "\n".join(line.rstrip() for line in buffer.getvalue().rstrip("\n").split("\n")) + "\n"


def print_report(renderables: List[RenderableType]) -> None:
    """
    Prints the block of the report of an evaluated checkpoint in the console, with the colours of the report, at the
    same width as in Results.txt.

    Args:
        renderables (List[RenderableType]): The parts of the block (build_report_renderables).
    """
    console = create_terminal_console(width=REPORT_WIDTH, highlight=False, emoji=False)
    for renderable in renderables:
        console.print(renderable)
