"""
Metric tracking of the general trainer: the averages of the training and validation losses and batch metrics over
every console interval, divided by the number of batches the interval really ran (fewer than information_dump in the
first interval of a resumed run), the throughput of the interval, the console summary printed at every information
dump (its counts and speeds with their digits grouped by three, "6 656 000", and the change of every value since the
previous summary) and the TensorBoard curves, the losses in one 'Loss' section (tensorboard_tags.py). The interval
averages and the throughput are also sent to the MLflow run of the training by the general trainer. The rates listed
by every task (get_percent_tracked_metrics of its trainer, such as the batch accuracy of the classification-like tasks)
are printed as the percentages of the reports, "94.03 %", their changes in percentage points written "+0.52 %", the
losses and other values with 4 decimals, their decimal points and best markers aligned in columns; TensorBoard and
MLflow keep every value between 0 and 1.
"""

import time

from torch.utils.tensorboard import SummaryWriter
from typing import Any, Dict, List, Optional, Tuple

from vision_training.evaluation.report_formatting import (PERCENT_DECIMALS, PERCENT_SIGN, format_percentage,
                                                          round_percentage)
from vision_training.tracking.tensorboard_tags import build_training_tag
from vision_training.utilities.os_utilities import color_text

# Smallest width of the console summary, whose header spans the separator lines from end to end
SUMMARY_MINIMUM_WIDTH = 120

# Largest values the header cells of the console summary are sized for, so that the bars between the cells keep their
# place during the whole run: training iterations, total and interval samples, samples and real frames per second.
# With their digits grouped, they keep the header of the image tasks at SUMMARY_MINIMUM_WIDTH characters
SUMMARY_MAXIMUM_ITERATIONS = 999_999
SUMMARY_MAXIMUM_TOTAL_SAMPLES = 999_999_999
SUMMARY_MAXIMUM_INTERVAL_SAMPLES = 999_999
SUMMARY_MAXIMUM_SAMPLES_PER_SECOND = 9999.9
SUMMARY_MAXIMUM_FRAMES_PER_SECOND = 999999.9

# Separator of the groups of three digits of the counts and speeds of the console summary ("6 656 000"), so that the
# thousands and millions read at a glance
THOUSANDS_SEPARATOR = " "

# Colour of the metric lines of each split in the console summary
SPLIT_COLORS = {"Train": "blue", "Valid": "yellow"}

# Suffix of the tracked keys that improve when they decrease (the losses), and the other tracked keys improving when
# they decrease: the mean absolute off-diagonal correlations of Barlow Twins and of the decorrelation of the hidden
# features, the redundancy they measure falling. Every other key (accuracy) improves when it increases
LOWER_IS_BETTER_SUFFIX = "_loss"
LOWER_IS_BETTER_KEYS = {"cross_correlation_off_diagonal", "hidden_feature_correlation"}

# Number of decimals of the metric values and of their changes, and width of a value or change column, room for the
# losses in the thousands of Barlow Twins ("-1234.5678"). A value with 4 decimals and a percentage with 2 decimals and
# its sign ("2.3456", "94.03 %", "-0.1111", "+0.52 %") have as many characters after their decimal point, so that
# right-aligned in the column their decimal points fall in the same column, and so do the best markers after them
METRIC_DECIMALS = 4
METRIC_COLUMN_WIDTH = 10

# Text of the marker of a value that is the best of the run for its split
BEST_MARKER = "Best"

# Key of the trackers of an interval counting the real frames of its training batches, for the frame throughput of the
# sequence tasks
INTERVAL_FRAMES_KEY = "interval_frames"

# Key of the trackers of an interval counting the batches accumulated in it, by which its sums are divided into means
INTERVAL_BATCHES_KEY = "interval_batches"


class MetricTracker:
    """
    Tracks the metrics of the training and validation batches for the general trainer: averages over the batches of
    every console log interval, the console summary printed at every information dump, and the TensorBoard curves
    written at every iteration. The tracked metrics are given by the task, as a mapping from model output keys (its
    losses and batch metrics, plus the total loss) to their display names.

    The tracker keeps the values of the previous summary, so that every summary shows the change of each value, green
    when it improved and red when it got worse, and the best value of the run marked. Nothing is kept across a
    resume, so the first summary of a resumed run has no change.
    """

    def __init__(self, tracked_metrics_mapping: Dict[str, str], batch_size: int, validation_iteration_ratio: int,
                 sample_name: str, counts_frames: bool, percent_metric_keys: List[str]) -> None:
        """
        Keeps the settings of the console summaries.

        Args:
            tracked_metrics_mapping (Dict[str, str]): The display name of every tracked metric key.
            batch_size (int): The number of samples of a batch.
            validation_iteration_ratio (int): How often a validation batch is evaluated (0 for never).
            sample_name (str): "Images" for the image tasks, "Sequences" for the sequence tasks, "Pairs" for the
                sequence comparison task.
            counts_frames (bool): Whether to count the real frames of the training batches (sequence tasks), to also
                print the frame throughput, False for the image tasks.
            percent_metric_keys (List[str]): The tracked keys that are rates printed as percentages with their changes
                in percentage points, e.g. ['accuracy'], the others printed with 4 decimals.

        Raises:
            ValueError: If a percent key is not a tracked key, or a loss has a display name not ending with ' Loss'.
        """
        unknown_keys = [metric_key for metric_key in percent_metric_keys if metric_key not in tracked_metrics_mapping]
        if unknown_keys:
            raise ValueError(f"Expected the percent keys to be among the tracked keys {list(tracked_metrics_mapping)}, "
                             f"got {unknown_keys}.")
        self.tracked_metrics_mapping = tracked_metrics_mapping
        self.percent_metric_keys = percent_metric_keys

        # TensorBoard tag of every tracked metric, the losses in the 'Loss' section, checked before the training starts
        self.tensorboard_tags = {metric_key: build_training_tag(metric_key=metric_key, display_name=display_name)
                                 for metric_key, display_name in tracked_metrics_mapping.items()}
        self.batch_size = batch_size
        self.validation_iteration_ratio = validation_iteration_ratio
        self.sample_name = sample_name
        self.counts_frames = counts_frames

        # Values of the last summary that printed them, and best values of the run, for every split and metric key.
        # The Valid values are only updated by the summaries whose interval ran validation batches.
        self.previous_values = {split_name: {} for split_name in SPLIT_COLORS}
        self.best_values = {split_name: {} for split_name in SPLIT_COLORS}

    def create_trackers(self) -> Dict[str, Any]:
        """
        Initializes a dictionary accumulating the sums of the tracked metrics over a console log interval, turned into
        means by average_trackers at its end.

        Returns:
            Dict[str, Any]: A dictionary with every metric key set to 0.0, the start time of the interval, its count
                of batches, and its count of real frames when the frames are counted.
        """
        tracker_dictionary = {"start_time": time.time(), INTERVAL_BATCHES_KEY: 0}
        for metric_key in self.tracked_metrics_mapping.keys():
            tracker_dictionary[metric_key] = 0.0
        if self.counts_frames:
            tracker_dictionary[INTERVAL_FRAMES_KEY] = 0

        return tracker_dictionary

    def count_frames(self, tracker_dictionary: Dict[str, Any], batch: Dict[str, Any]) -> None:
        """
        Adds the real frames of a training batch of the sequence tasks to the count of its interval, from which the
        console summary and the MLflow run of the training get the frame throughput. The padding frames are not
        counted, so that the throughput does not depend on the length of the longest sequence of every batch. The
        mask is read before the batch is moved to the device, without synchronising it.

        Args:
            tracker_dictionary (Dict[str, Any]): The training trackers of the interval, modified in place.
            batch (Dict[str, Any]): The training batch yielded by the loader, with its [B, T] sequence mask on the CPU.
        """
        if self.counts_frames:
            tracker_dictionary[INTERVAL_FRAMES_KEY] += int(batch["sequence_mask"].sum())

    @staticmethod
    def accumulate(tracker_dictionary: Optional[Dict[str, Any]], metric_values: Dict[str, float]) -> None:
        """
        Adds the metrics of one training or validation batch to the sums of its interval and counts the batch, the
        number of batches of an interval being only known at its end (fewer than information_dump in the first
        interval of a resumed run, every validation_iteration_ratio iterations for the validation).

        Args:
            tracker_dictionary (Optional[Dict[str, Any]]): The trackers of the interval, or None to track nothing.
            metric_values (Dict[str, float]): The scalar metrics of the batch, read from the device
                (BaseTrainer.track_iteration_metrics).
        """
        if tracker_dictionary is None:
            return
        for metric_key, metric_value in metric_values.items():
            if metric_key in tracker_dictionary:
                tracker_dictionary[metric_key] += metric_value
        tracker_dictionary[INTERVAL_BATCHES_KEY] += 1

    def average_trackers(self, tracker_dictionary: Dict[str, Any]) -> None:
        """
        Turns the sums of the training or validation trackers of an interval into means over the batches the interval
        really ran, at its console summary, before they are printed and sent to MLflow. An interval without batches
        keeps its sums of 0.

        Args:
            tracker_dictionary (Dict[str, Any]): The trackers of the interval, modified in place.
        """
        number_batches = tracker_dictionary[INTERVAL_BATCHES_KEY]
        if number_batches == 0:
            return
        for metric_key in self.tracked_metrics_mapping.keys():
            tracker_dictionary[metric_key] /= number_batches

    def log_to_tensorboard(self, writer: Optional[SummaryWriter], iteration: int,
                           metric_values: Dict[str, float]) -> None:
        """
        Writes the tracked metrics of one batch to TensorBoard, the losses in the 'Loss' section ('Loss/Total') and
        the other metrics under their display names ('Accuracy'), so that the training and validation curves of a
        metric share a chart above the test sections.

        Args:
            writer (Optional[SummaryWriter]): The TensorBoard writer to use. If None, writing is skipped.
            iteration (int): The current iteration index.
            metric_values (Dict[str, float]): The scalar metrics of the batch, read from the device
                (BaseTrainer.track_iteration_metrics).
        """
        if writer is None:
            return

        for metric_key, tensorboard_tag in self.tensorboard_tags.items():
            writer.add_scalar(tag=tensorboard_tag, scalar_value=metric_values[metric_key], global_step=iteration)

    @staticmethod
    def format_time_interval(duration_seconds: float) -> str:
        """
        Formats a time duration in seconds into a human-readable string with hours, minutes, and seconds.

        Args:
            duration_seconds (float): The time duration in seconds.

        Returns:
            str: The formatted time string.
        """
        hours = int(duration_seconds // 3600)
        minutes = int((duration_seconds % 3600) // 60)
        seconds = duration_seconds % 60

        # Format the time into a consistent HH:MM:SS layout
        return f"{hours:02d}:{minutes:02d}:{int(seconds):02d}"

    @staticmethod
    def format_grouped_number(value: float, decimals: int = 0) -> str:
        """
        Writes a count or a speed of the console summary with its digits grouped by three (THOUSANDS_SEPARATOR), e.g.
        "6 656 000" images or "1 234.5" images per second, so that the user reads the thousands and millions of the
        header and interval lines at a glance. The tutorial figure scripts write the summaries of older logs again
        with it.

        Args:
            value (float): The number, an integer count or a speed.
            decimals (int): The number of decimals written. Defaults to 0.

        Returns:
            str: The number with its groups of three digits separated.
        """
        return f"{value:,.{decimals}f}".replace(",", THOUSANDS_SEPARATOR)

    @staticmethod
    def is_lower_better(metric_key: str) -> bool:
        """
        Gives the direction in which a tracked metric improves, which sets the colour of its changes and the best
        marker in the console summary: the losses and the off-diagonal correlations (LOWER_IS_BETTER_KEYS) improve
        when they decrease, the other batch metrics (accuracy) when they increase.

        Args:
            metric_key (str): The model output key of the metric.

        Returns:
            bool: True for the losses and the off-diagonal correlations, False for the other metrics.
        """
        return metric_key.endswith(LOWER_IS_BETTER_SUFFIX) or metric_key in LOWER_IS_BETTER_KEYS

    @staticmethod
    def format_change(change: float, lower_is_better: bool, neutral_color: str, in_percent: bool) -> str:
        """
        Formats the signed change of a console summary value since the previous summary, so that the progress of the
        training reads at a glance: green when it goes in the improving direction, red when it goes in the other one,
        and in the colour of its line when it rounds to zero at the printed decimals. The change of a rate printed as a
        percentage is its difference in percentage points, written with the percent sign ("+0.52 %"), right-aligned in
        METRIC_COLUMN_WIDTH like the 4-decimal changes, so that their decimal points fall in the same column.

        Args:
            change (float): The current value minus the previous one.
            lower_is_better (bool): True when the value improves by decreasing (losses, off-diagonal correlations),
                False otherwise.
            neutral_color (str): The colour of a change rounding to zero, the colour of its line.
            in_percent (bool): Whether the value is a rate printed as a percentage, its change written "+0.52 %".

        Returns:
            str: The coloured signed change.
        """
        # A change rounding to zero is neither an improvement nor a degradation, and is printed as +0 rather than -0
        if in_percent:
            rounds_to_zero = round_percentage(value=change) == 0
            change_text = f"{round_percentage(value=change):+.{PERCENT_DECIMALS}f}{PERCENT_SIGN}"
        else:
            rounds_to_zero = round(change, METRIC_DECIMALS) == 0
            change_text = f"{0.0 if rounds_to_zero else change:+.{METRIC_DECIMALS}f}"
        change_text = f"{change_text:>{METRIC_COLUMN_WIDTH}}"
        if rounds_to_zero:
            return color_text(color=neutral_color, text=change_text)

        improved = change < 0 if lower_is_better else change > 0
        return color_text(color="green" if improved else "red", text=change_text)

    def format_metric_line(self, split_name: str, metric_key: str, display_name: str, current_value: float) -> str:
        """
        Builds one metric line of the console summary, the main training feedback read at every information dump: the
        interval mean, its change since the last summary that printed this split, and the best marker when it is the
        best value of the run, a rate listed in the percent keys printed as "94.03 %" with its change "+0.52 %". The
        values, the changes and the best markers are aligned in columns over the lines of a summary. Keeps the values
        for the next summary.

        Args:
            split_name (str): "Train" or "Valid".
            metric_key (str): The model output key of the metric.
            display_name (str): The name of the metric printed in the line.
            current_value (float): The mean of the metric over the interval.

        Returns:
            str: The coloured line.
        """
        line_color = SPLIT_COLORS[split_name]
        lower_is_better = self.is_lower_better(metric_key=metric_key)
        in_percent = metric_key in self.percent_metric_keys
        value_text = (format_percentage(value=current_value) if in_percent else
                      f"{current_value:.{METRIC_DECIMALS}f}")
        line = color_text(color=line_color, text=f"Moving Average of {split_name} {display_name:30} : "
                                                 f"{value_text:>{METRIC_COLUMN_WIDTH}}")

        # Add the change since the previous summary and the best marker, once there is a value to compare with
        is_best = False
        if metric_key in self.previous_values[split_name]:
            change = current_value - self.previous_values[split_name][metric_key]
            line += " " + self.format_change(change=change, lower_is_better=lower_is_better, neutral_color=line_color,
                                             in_percent=in_percent)
            best_value = self.best_values[split_name][metric_key]
            is_best = current_value < best_value if lower_is_better else current_value > best_value
            if is_best:
                line += " " + color_text(color=line_color, text=BEST_MARKER)

        # Keep the value for the change of the next summary, and the best value of the run
        self.previous_values[split_name][metric_key] = current_value
        if is_best or metric_key not in self.best_values[split_name]:
            self.best_values[split_name][metric_key] = current_value

        return line

    def compute_interval_statistics(self, training_tracker_dictionary: Dict[str, Any]) -> Tuple[float, float]:
        """
        Measures the speed of the training over the current console log interval, printed by the console summary and
        sent to the MLflow run of the training ('train/throughput', 'train/interval_seconds').

        Args:
            training_tracker_dictionary (Dict[str, Any]): The training trackers of the interval, with its start time.

        Returns:
            Tuple[float, float]: The throughput in samples per second, and the duration of the interval in seconds.
        """
        interval_samples = training_tracker_dictionary[INTERVAL_BATCHES_KEY] * self.batch_size
        duration = time.time() - training_tracker_dictionary["start_time"]
        return interval_samples / max(duration, 0.001), duration

    def compute_frame_throughput(self, training_tracker_dictionary: Dict[str, Any], duration: float) -> Optional[float]:
        """
        Measures the real frames processed per second over the current console log interval by the sequence tasks,
        printed by the console summary and sent to the MLflow run of the training ('train/frame_throughput').

        Args:
            training_tracker_dictionary (Dict[str, Any]): The training trackers of the interval, with its frame count.
            duration (float): The duration of the interval in seconds, from compute_interval_statistics.

        Returns:
            Optional[float]: The real frames per second, or None when the frames are not counted (image tasks).
        """
        if not self.counts_frames:
            return None
        return training_tracker_dictionary[INTERVAL_FRAMES_KEY] / max(duration, 0.001)

    def build_header_cells(self, iterations: int, total_samples: int, interval_samples: int,
                           samples_per_second: float, frames_per_second: Optional[float]) -> List[str]:
        """
        Writes the texts of the header cells of the console summary, for the values of an interval or for the largest
        expected values that size the cells (see format_summary_header), every number with its digits grouped by three
        (format_grouped_number).

        Args:
            iterations (int): The current global training iteration.
            total_samples (int): The number of samples trained on since the start of the run.
            interval_samples (int): The number of samples trained on in the interval.
            samples_per_second (float): The throughput of the interval in samples per second.
            frames_per_second (Optional[float]): The real frames per second of the sequence tasks, None for the image
                tasks, which get no frame cell.

        Returns:
            List[str]: The text of every header cell, without the bars between them.
        """
        header_cells = [f"Iteration: {self.format_grouped_number(value=iterations)}",
                        f"Total {self.sample_name}: {self.format_grouped_number(value=total_samples)}",
                        f"Interval {self.sample_name}: {self.format_grouped_number(value=interval_samples)}",
                        f"Throughput: {self.format_grouped_number(value=samples_per_second, decimals=1)} "
                        f"{self.sample_name} Per Second"]
        if frames_per_second is not None:
            header_cells.append(f"{self.format_grouped_number(value=frames_per_second, decimals=1)} Frames Per Second")
        return header_cells

    def format_interval_duration_line(self, interval_iterations: int, duration_seconds: float) -> str:
        """
        Writes the line of the console summary giving the length and duration of the interval, its iteration count
        with grouped digits (format_grouped_number), e.g. "Interval Of 1 000 Iterations Took 00:16:47.".

        Args:
            interval_iterations (int): The number of training iterations the interval really ran.
            duration_seconds (float): The duration of the interval in seconds.

        Returns:
            str: The line.
        """
        return (f"Interval Of {self.format_grouped_number(value=interval_iterations)} Iterations Took "
                f"{self.format_time_interval(duration_seconds=duration_seconds)}.")

    def format_validation_count_line(self, validation_interval_count: int) -> str:
        """
        Writes the line of the console summary giving the number of validation iterations averaged in the interval and
        the validation ratio of the run, with grouped digits (format_grouped_number). Only printed when the run
        validates (validation_iteration_ratio above 0).

        Args:
            validation_interval_count (int): The number of validation iterations that ran in the interval.

        Returns:
            str: The line.
        """
        return (f"Validation Iterations In This Interval: {self.format_grouped_number(value=validation_interval_count)}"
                f" (Ratio: Every {self.format_grouped_number(value=self.validation_iteration_ratio)} Training "
                f"Iterations).")

    def format_summary_header(self, iterations: int, total_samples: int, interval_samples: int,
                              samples_per_second: float, frames_per_second: Optional[float]) -> str:
        """
        Lays out the header of the console summary as cells between bars, the first and last bars at the ends of the
        separator lines printed around it. Every cell is as wide as its text at the largest expected values (the
        SUMMARY_MAXIMUM constants) plus a space on each side, so that the bars keep their place while the counts grow,
        and the cells share the extra space up to SUMMARY_MINIMUM_WIDTH characters. The texts are centred in their
        cells. A value larger than expected widens its cell instead of being cut.

        Args:
            iterations (int): The current global training iteration.
            total_samples (int): The number of samples trained on since the start of the run.
            interval_samples (int): The number of samples trained on in the interval.
            samples_per_second (float): The throughput of the interval in samples per second.
            frames_per_second (Optional[float]): The real frames per second of the sequence tasks, None for the image
                tasks.

        Returns:
            str: The header line, as wide as the separator lines of the summary.
        """
        header_cells = self.build_header_cells(iterations=iterations, total_samples=total_samples,
                                               interval_samples=interval_samples,
                                               samples_per_second=samples_per_second,
                                               frames_per_second=frames_per_second)
        largest_header_cells = self.build_header_cells(
            iterations=SUMMARY_MAXIMUM_ITERATIONS, total_samples=SUMMARY_MAXIMUM_TOTAL_SAMPLES,
            interval_samples=SUMMARY_MAXIMUM_INTERVAL_SAMPLES, samples_per_second=SUMMARY_MAXIMUM_SAMPLES_PER_SECOND,
            frames_per_second=None if frames_per_second is None else SUMMARY_MAXIMUM_FRAMES_PER_SECOND)

        # Width of every cell: its text at the largest expected values, or its current text when longer, plus a space
        # on each side
        cell_widths = [max(len(largest_header_cell), len(header_cell)) + 2
                       for header_cell, largest_header_cell in zip(header_cells, largest_header_cells)]

        # Share the space left up to the minimum width between the cells, the first cells taking the remainder
        number_cells = len(cell_widths)
        extra_width = max(0, SUMMARY_MINIMUM_WIDTH - sum(cell_widths) - (number_cells + 1))
        for cell_index in range(number_cells):
            cell_widths[cell_index] += extra_width // number_cells + int(cell_index < extra_width % number_cells)

        # Centre every text in its cell, between bars
        centred_cells = [header_cell.center(cell_width) for header_cell, cell_width in zip(header_cells, cell_widths)]
        return "|" + "|".join(centred_cells) + "|"

    def print_interval_summary(self, iterations: int, training_tracker_dictionary: Dict[str, Any],
                               validation_tracker_dictionary: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Prints the average of the training and validation metrics at the end of a console log interval, over the
        batches the interval really ran. It is the primary training feedback of the pipeline, showing the throughput
        in samples (and real frames for the sequence tasks) per second and every tracked metric with its change since
        the previous summary, so that the user can monitor the convergence at a glance. The header spans the separator
        lines from end to end (see format_summary_header).

        Args:
            iterations (int): Current global training iteration.
            training_tracker_dictionary (Dict[str, Any]): The averaged training trackers of the interval.
            validation_tracker_dictionary (Optional[Dict[str, Any]]): The averaged validation trackers of the interval,
                None without validation; the Valid lines are only printed when it holds at least one batch.

        Returns:
            Dict[str, Any]: A fresh training tracker dictionary for the next interval.
        """
        # Calculate sample scale and throughput metrics over the training iterations of the interval
        interval_iterations = training_tracker_dictionary[INTERVAL_BATCHES_KEY]
        validation_interval_count = (validation_tracker_dictionary[INTERVAL_BATCHES_KEY]
                                     if validation_tracker_dictionary is not None else 0)
        total_samples = iterations * self.batch_size
        interval_samples = interval_iterations * self.batch_size
        samples_per_second, duration = self.compute_interval_statistics(
            training_tracker_dictionary=training_tracker_dictionary)

        # Build the summary header, with the real frame throughput of the sequence tasks
        frames_per_second = self.compute_frame_throughput(training_tracker_dictionary=training_tracker_dictionary,
                                                          duration=duration)
        header = self.format_summary_header(iterations=iterations, total_samples=total_samples,
                                            interval_samples=interval_samples, samples_per_second=samples_per_second,
                                            frames_per_second=frames_per_second)

        # Display the header between separator lines of its width, its bars at their ends
        print_length = len(header)
        print("=" * print_length)
        print(header)
        print("-" * print_length)

        for metric_key, display_name in self.tracked_metrics_mapping.items():
            train_value = training_tracker_dictionary[metric_key]
            print(self.format_metric_line(split_name="Train", metric_key=metric_key, display_name=display_name,
                                          current_value=train_value))

            # Only display validation metrics if at least one validation iteration ran in this interval, so that the
            # Valid changes compare with the last interval that ran validation
            if validation_interval_count > 0:
                validation_value = validation_tracker_dictionary[metric_key]
                print(self.format_metric_line(split_name="Valid", metric_key=metric_key, display_name=display_name,
                                              current_value=validation_value))

        print("-" * print_length)
        print(self.format_interval_duration_line(interval_iterations=interval_iterations, duration_seconds=duration))

        # Show how many validation iterations contributed to the reported averages
        if self.validation_iteration_ratio > 0:
            print(self.format_validation_count_line(validation_interval_count=validation_interval_count))

        print("=" * print_length)

        return self.create_trackers()
