"""
Tests of the console tables of the launch panels (vision_training/utilities/console_tables.py), used by the model
summaries of every task at the start of a training: the grouped counts, the feature map shapes, the widths that keep a
table inside its panel without cutting a word, and the settings of a head split into tables of one row.
"""

import pytest

from tests.testing_utilities import strip_console_codes
from vision_training.utilities.console_tables import (COLUMN_GAP_WIDTH, SUMMARY_PANEL_WIDTH, build_settings_tables,
                                                      build_summary_table, fit_column_widths, format_feature_map_shape,
                                                      format_grouped_number, print_settings_panel)

# Settings of a temporal module, ten columns too wide for one table of the panel width
TEMPORAL_MODULE_SETTINGS = {"Type": "temporal_convolution", "Hidden Size": "128", "Number Layers": "1",
                            "Number Heads": "4", "Kernel Size": "3", "Dropout Rate": "0.0", "Bidirectional": "True",
                            "Causal": "False", "Positional Embedding": "True", "Output Features": "256"}


def test_counts_are_grouped_by_three() -> None:
    """
    Verifies that the counts of the launch panels and of the training summaries are grouped by three digits, the
    decimals of a speed kept.
    """
    assert format_grouped_number(value=330240) == "330 240"
    assert format_grouped_number(value=96) == "96"
    assert format_grouped_number(value=1234.56, decimals=1) == "1 234.6"


def test_feature_map_shapes_read_height_width_channels() -> None:
    """
    Verifies that a traced feature map shape is written height x width x channels, and that a shape which is not that
    of a batch of feature maps is refused rather than written wrongly.
    """
    assert format_feature_map_shape(shape=[1, 64, 128, 96]) == "128x96x64"
    with pytest.raises(expected_exception=ValueError, match="Expected the \\[batch, channels, height, width\\] shape"):
        format_feature_map_shape(shape=[1, 64, 128])


def test_tables_refuse_rows_of_another_length() -> None:
    """
    Verifies that a row or a footer without one cell per column is refused, so that no value lands under the wrong
    header.
    """
    with pytest.raises(expected_exception=ValueError, match="Expected one cell per column"):
        build_summary_table(column_names=["Block", "Output"], rows=[["1"]])
    with pytest.raises(expected_exception=ValueError, match="Expected one cell per column"):
        build_summary_table(column_names=["Block", "Output"], rows=[["1", "8x8x16"]], footer_row=["Total"])


def test_wide_tables_wrap_their_headers_before_their_values() -> None:
    """
    Verifies the widths of a table wider than its panel: a table that fits keeps its natural widths, the long headers
    over short values are narrowed first, then the values only when allowed, and a table that cannot fit is reported.
    """
    # A narrow table keeps the natural width of every column
    assert fit_column_widths(column_texts=[["Block", "1"], ["Output", "8x8x16"]], maximum_width=40) == [None, None]

    # The long header over a short value wraps onto a second line at its longest word, the long value keeping its width
    column_texts = [["Representation Size", "128"], ["Method", "simclr (temperature 0.2)"]]
    widths = fit_column_widths(column_texts=column_texts, maximum_width=41)
    assert widths == [14, 24]
    assert sum(widths) + COLUMN_GAP_WIDTH <= 41

    # The long value wraps only when allowed, onto two lines at most and never below its longest word
    assert fit_column_widths(column_texts=column_texts, maximum_width=30, wraps_values=False) is None
    assert fit_column_widths(column_texts=column_texts, maximum_width=30) == [14, 12]
    assert fit_column_widths(column_texts=[["Type", "temporal_convolution"]], maximum_width=10) is None


def test_settings_too_wide_for_one_table_are_split_evenly() -> None:
    """
    Verifies that the settings of a head are one table of one row when their values hold in the panel, and are shared
    evenly between stacked tables when they do not, every table holding in the panel.
    """
    short_settings = {"Global Pooling": "flatten", "Input Features": "256", "Classes": "4"}
    assert [[column.header for column in table.columns] for table in build_settings_tables(settings=short_settings)] \
        == [list(short_settings)]

    tables = build_settings_tables(settings=TEMPORAL_MODULE_SETTINGS)
    assert [[column.header for column in table.columns] for table in tables] == [list(TEMPORAL_MODULE_SETTINGS)[:5],
                                                                                  list(TEMPORAL_MODULE_SETTINGS)[5:]]

    # A value wider than the panel ends in a table of its own rather than stopping the launch
    long_settings = {"Type": "gru", "Layers": str(list(range(40)))}
    assert [[column.header for column in table.columns] for table in build_settings_tables(settings=long_settings)] \
        == [["Type"], ["Layers"]]


def test_settings_panel_never_cuts_a_word(capsys: pytest.CaptureFixture) -> None:
    """
    Verifies that the printed settings panel of a temporal module stays within the panel width and keeps every header
    and value whole, rich cutting the words of a column too narrow with an ellipsis otherwise.

    Args:
        capsys (pytest.CaptureFixture): The captured standard output of the printed panel.
    """
    print_settings_panel(title="Temporal Module", border_style="blue", settings=TEMPORAL_MODULE_SETTINGS)
    panel_lines = strip_console_codes(text=capsys.readouterr().out).splitlines()
    assert "…" not in "\n".join(panel_lines)
    assert max(len(line) for line in panel_lines) <= SUMMARY_PANEL_WIDTH
    assert all(any(name in line for line in panel_lines) for name in TEMPORAL_MODULE_SETTINGS)
    assert any("temporal_convolution" in line for line in panel_lines)
