"""
Console tables of the architecture panels printed at the launch of every training (TaskModel.print_summary, then
print_receptive_field_summary): the backbone, its receptive field and the necks and heads of every task are written as
one table row per block, level or stage, under one line holding the settings every row shares, and the settings of a
head as a table of one row, so that the launch summary stays short and the levels compare at a glance. Also writes the
counts of the console with their digits grouped by three, shared with the training summaries of MetricTracker.
"""

import math

from rich import box
from rich.console import Group
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from typing import Dict, List, Optional, Sequence

from vision_training.utilities.os_utilities import create_terminal_console

# Separator of the groups of three digits of the counts and speeds of the console ("6 656 000"), so that the thousands
# and millions read at a glance
THOUSANDS_SEPARATOR = " "

# Width of the console of the architecture panels, wide enough for the region proposal table of five anchor ratios
SUMMARY_PANEL_WIDTH = 100

# Separator of the settings shared by every row, written on one line above the table
SETTINGS_SEPARATOR = " · "

# Characters of a panel around its content (border and padding, left and right) and between two table columns (padding
# on both sides of the blank column divider), which bound the width left to the columns of a table
PANEL_FRAME_WIDTH = 4
COLUMN_GAP_WIDTH = 3


def format_grouped_number(value: float, decimals: int = 0) -> str:
    """
    Writes a count or a speed of the console with its digits grouped by three (THOUSANDS_SEPARATOR), e.g. "6 656 000"
    images, "1 234.5" images per second or "330 240" anchors, so that the user reads the thousands and millions of the
    training summaries and of the launch panels at a glance.

    Args:
        value (float): The number, an integer count or a speed.
        decimals (int): The number of decimals written. Defaults to 0.

    Returns:
        str: The number with its groups of three digits separated.
    """
    return f"{value:,.{decimals}f}".replace(",", THOUSANDS_SEPARATOR)


def format_feature_map_shape(shape: Sequence[int]) -> str:
    """
    Writes the shape of a feature map traced through the network of a launch panel as height x width x channels, e.g.
    "128x128x64" for a [1, 64, 128, 128] tensor, the notation of the receptive field and decoder panels, so that the
    shapes of the backbone, the branches and the decoder levels read the same way.

    Args:
        shape (Sequence[int]): The [batch, channels, height, width] shape of the feature map.

    Returns:
        str: The shape as height x width x channels.

    Raises:
        ValueError: If the shape is not that of a batch of feature maps.
    """
    if len(shape) != 4:
        raise ValueError(f"Expected the [batch, channels, height, width] shape of a feature map, got {list(shape)}.")
    return f"{shape[2]}x{shape[3]}x{shape[1]}"


def format_settings_line(settings: Dict[str, str]) -> str:
    """
    Writes the settings shared by every row of a launch panel on one line, each name in bold before its value, e.g.
    "Normalization: Batch · Modules: Residual Shortcuts", so that they are given once instead of on every block.

    Args:
        settings (Dict[str, str]): The value of every shared setting, keyed by its display name.

    Returns:
        str: The rich markup of the line.
    """
    return SETTINGS_SEPARATOR.join(f"[bold]{escape(markup=name)}:[/bold] {escape(markup=str(value))}"
                                   for name, value in settings.items())


def fit_column_widths(column_texts: List[List[str]], maximum_width: int,
                      wraps_values: bool = True) -> Optional[List[Optional[int]]]:
    """
    Gives the widths of the columns of a launch table so that it holds in the panel without cutting a word: every column
    keeps the width of its longest text when the table fits. Otherwise the headers longer than their values are first
    narrowed to about half their width (one more header line, shared by every column), then, when wraps_values allows
    it, the columns with the most room to lose are narrowed in the same way, their values wrapping onto a second line,
    rather than letting rich cut a header such as "Normalization".

    Args:
        column_texts (List[List[str]]): The header, then the cells, of every column.
        maximum_width (int): The width left to the table inside its panel, in characters.
        wraps_values (bool): Whether the values may wrap when narrowing the headers is not enough. Defaults to True.

    Returns:
        Optional[List[Optional[int]]]: The width of every column, None for a column keeping its natural width (every
            column when the table fits as it is), or None when the table cannot fit in maximum_width.
    """
    # Natural width (longest text), width with a wrapped header, and narrowest width of every column, never below its
    # longest word nor below half its natural width so that a text wraps onto about two lines
    natural_widths, header_wrapped_widths, narrowest_widths = [], [], []
    for header, *cells in column_texts:
        values_width = max((len(cell) for cell in cells), default=0)
        longest_word = max((len(word) for text in (header, *cells) for word in text.split()), default=0)
        natural_widths.append(max(len(header), values_width))
        header_wrapped_widths.append(max(values_width, longest_word, math.ceil(len(header) / 2)))
        narrowest_widths.append(max(longest_word, math.ceil(natural_widths[-1] / 2)))
    gaps_width = COLUMN_GAP_WIDTH * (len(column_texts) - 1)
    if sum(natural_widths) + gaps_width <= maximum_width:
        return [None] * len(column_texts)

    # Narrow the column with the most room to lose, first by wrapping the headers, then the values when allowed,
    # until the table fits, or give up when no column can lose more
    widths = list(natural_widths)
    for target_widths in [header_wrapped_widths] + ([narrowest_widths] if wraps_values else []):
        while sum(widths) + gaps_width > maximum_width:
            room_to_lose = [width - target_width for width, target_width in zip(widths, target_widths)]
            column_index = room_to_lose.index(max(room_to_lose))
            if room_to_lose[column_index] <= 0:
                break
            widths[column_index] = target_widths[column_index]
    return widths if sum(widths) + gaps_width <= maximum_width else None


def build_settings_tables(settings: Dict[str, str]) -> List[Table]:
    """
    Builds the settings of a head or a module of the launch summary as tables of one row, one column per setting: one
    table when its values hold in the panel (the headers wrapping if needed), otherwise the fewest tables holding them,
    the settings shared evenly between the stacked tables (the ten settings of a temporal module). A value wider than
    the panel ends in a table of its own, wrapped by rich, so that the launch never stops on its summary.

    Args:
        settings (Dict[str, str]): The value of every setting, keyed by its display name.

    Returns:
        List[Table]: The tables of one row, stacked in the panel.
    """
    setting_names = list(settings)
    table_names = []
    for number_tables in range(1, len(setting_names) + 1):
        table_size = math.ceil(len(setting_names) / number_tables)
        table_names = [setting_names[start:start + table_size] for start in range(0, len(setting_names), table_size)]
        if all(fit_column_widths(column_texts=[[name, str(settings[name])] for name in names],
                                 maximum_width=SUMMARY_PANEL_WIDTH - PANEL_FRAME_WIDTH, wraps_values=False) is not None
               for names in table_names):
            break
    return [build_summary_table(column_names=names, rows=[[str(settings[name]) for name in names]])
            for names in table_names]


def build_summary_table(column_names: List[str], rows: List[List[str]], right_aligned_columns: Sequence[str] = (),
                        footer_row: Optional[List[str]] = None,
                        row_styles: Optional[List[Optional[str]]] = None) -> Table:
    """
    Builds the table of a launch panel: one bold header per column, one row per block, level or stage, and an optional
    footer row (the total anchors of the region proposal network), without outer borders so that the panel holds it
    tightly, its columns narrowed by fit_column_widths when it is wider than the panel.

    Args:
        column_names (List[str]): The header of every column.
        rows (List[List[str]]): The cells of every row, in the order of the columns.
        right_aligned_columns (Sequence[str]): The columns of counts, aligned on their last digit. Defaults to none.
        footer_row (Optional[List[str]]): The cells of the footer row, None for no footer. Defaults to None.
        row_styles (Optional[List[Optional[str]]]): The rich style of every row, None for the default style, e.g.
            "bold green" for the blocks feeding the heads. Defaults to None.

    Returns:
        Table: The table.

    Raises:
        ValueError: If a row or the footer does not hold one cell per column.
    """
    # Every row gives one cell per column, so that no value lands under the wrong header
    for row in rows + ([] if footer_row is None else [footer_row]):
        if len(row) != len(column_names):
            raise ValueError(f"Expected one cell per column {column_names}, got {row}.")

    # Column widths holding in the panel, the natural ones when the table fits, the widest table kept to rich
    column_texts = [[column_name, *(str(row[column_index]) for row in rows + ([] if footer_row is None else
                                                                               [footer_row]))]
                    for column_index, column_name in enumerate(column_names)]
    column_widths = (fit_column_widths(column_texts=column_texts, maximum_width=SUMMARY_PANEL_WIDTH - PANEL_FRAME_WIDTH)
                     or [None] * len(column_names))

    # Columns of counts aligned right, the others left, the footer cells written below a blank separator
    table = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, header_style="bold",
                  show_footer=footer_row is not None)
    for column_index, column_name in enumerate(column_names):
        footer_cell = "" if footer_row is None else escape(markup=footer_row[column_index])
        table.add_column(header=column_name, footer=footer_cell, width=column_widths[column_index],
                         justify="right" if column_name in right_aligned_columns else "left")

    # Cells escaped so that a list such as [128, 64] is written as is rather than read as markup
    for row_index, row in enumerate(rows):
        table.add_row(*(escape(markup=str(cell)) for cell in row),
                      style=None if row_styles is None else row_styles[row_index])
    return table


def print_summary_panel(title: str, border_style: str, settings: Optional[Dict[str, str]] = None,
                        tables: Sequence[Table] = (), notes: Sequence[str] = ()) -> None:
    """
    Prints one architecture panel of the launch summary: the line of the settings shared by every row, the tables, then
    the notes below them (e.g. the global context of Squeeze-and-Excitation), in a panel fitted to its content.

    Args:
        title (str): The title of the panel, e.g. "Detection Architecture".
        border_style (str): The colour of the panel border.
        settings (Optional[Dict[str, str]]): The settings shared by every row, None or empty for no settings line.
            Defaults to None.
        tables (Sequence[Table]): The tables of the panel, from build_summary_table. Defaults to none.
        notes (Sequence[str]): The rich markup of the lines written below the tables. Defaults to none.
    """
    renderables = []
    if settings:
        renderables.append(Text.from_markup(text=format_settings_line(settings=settings)))
    renderables.extend(tables)
    renderables.extend(Text.from_markup(text=note) for note in notes)
    create_terminal_console(width=SUMMARY_PANEL_WIDTH).print(
        Panel(renderable=Group(*renderables), title=f"[bold]{title}[/bold]", border_style=border_style, expand=False))


def print_settings_panel(title: str, border_style: str, settings: Dict[str, str]) -> None:
    """
    Prints the settings of a head or a module of the launch summary (the classification head, the self-supervised
    heads, the temporal module) as tables of one row, one column per setting (build_settings_tables), rather than one
    line per setting.

    Args:
        title (str): The title of the panel, e.g. "Classification Head".
        border_style (str): The colour of the panel border.
        settings (Dict[str, str]): The value of every setting, keyed by its display name.
    """
    print_summary_panel(title=title, border_style=border_style, tables=build_settings_tables(settings=settings))
