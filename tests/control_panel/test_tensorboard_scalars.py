"""
Tests of the TensorBoard curves of the control panel (vision_training/control_panel/tensorboard_scalars.py): the
curves are listed and read under the plain names of the reports, the 'Loss' and 'Test' sections of their tags left
out, a run resumed across these sections merging the points of its two tags, and the headline test metric of a run
without evaluation summary is found in its test curves.
"""

import time

from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from vision_training.control_panel.tensorboard_scalars import read_headline_summary, read_scalar_curve, read_scalar_tags


def write_resumed_run(run_folder: Path) -> None:
    """
    Writes the curves of a classification run resumed across the 'Loss' and 'Test' sections: its total loss under
    'Total Loss' for iterations 0 and 100 and under 'Loss/Total' for 200 and 300, its test accuracy under 'Accuracy'
    at 100 and under 'Test/Accuracy' at 300, and the recall of a class under 'Test Recall/circle' at 300.

    Args:
        run_folder (Path): The run folder.
    """
    wall_time = time.time() - 3600.0
    training_writer = SummaryWriter(log_dir=str(run_folder / "Tensorboard" / "Train"))
    for tag, iteration, value in [("Total Loss", 0, 2.0), ("Total Loss", 100, 1.5), ("Loss/Total", 200, 1.0),
                                  ("Loss/Total", 300, 0.5)]:
        training_writer.add_scalar(tag=tag, scalar_value=value, global_step=iteration, walltime=wall_time + iteration)
    training_writer.close()
    test_writer = SummaryWriter(log_dir=str(run_folder / "Tensorboard" / "Test"))
    for tag, iteration, value in [("Accuracy", 100, 0.6), ("Test/Accuracy", 300, 0.8),
                                  ("Test Recall/circle", 300, 0.9)]:
        test_writer.add_scalar(tag=tag, scalar_value=value, global_step=iteration, walltime=wall_time + iteration)
    test_writer.close()


def test_curves_of_a_resumed_run_read_under_their_plain_names(tmp_path: Path) -> None:
    """
    The curves of a run resumed across the 'Loss' and 'Test' sections are listed once under their plain names, and
    each is read with the points of its two tags.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    run_folder = tmp_path / "CLS_resumed"
    write_resumed_run(run_folder=run_folder)
    assert read_scalar_tags(run_folder=run_folder) == {"Train": ["Total Loss"], "Test": ["Accuracy", "Recall/circle"]}
    loss_curve = read_scalar_curve(run_folder=run_folder, folder_name="Train", tag="Total Loss")
    assert (loss_curve["steps"], loss_curve["values"]) == ([0, 100, 200, 300], [2.0, 1.5, 1.0, 0.5])
    accuracy_curve = read_scalar_curve(run_folder=run_folder, folder_name="Test", tag="Accuracy")
    assert accuracy_curve["steps"] == [100, 300]
    assert read_scalar_curve(run_folder=run_folder, folder_name="Test", tag="Test/Accuracy")["steps"] == []


def test_headline_of_a_run_without_summary_comes_from_its_test_curves(tmp_path: Path) -> None:
    """
    The headline accuracy of a run without evaluation summary is read from its test curves under its plain name, at
    its last and best evaluations.

    Args:
        tmp_path (Path): The pytest temporary directory.
    """
    run_folder = tmp_path / "CLS_resumed"
    write_resumed_run(run_folder=run_folder)
    summary = read_headline_summary(run_folder=run_folder, task="classification")
    assert (summary["metric"], summary["best_iteration"], summary["evaluation_count"]) == ("Accuracy", 300, 2)
    assert abs(summary["best_value"] - 0.8) < 1e-6
