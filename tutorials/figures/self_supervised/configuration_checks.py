"""
Listings of the configuration checks of the self-supervised series of the tutorial videos, made by
tutorials/figures/self_supervised/figures.py: the saved configuration of the SimCLR run is written again with the
mistakes of a listing of CHECK_LISTINGS (for chapter 1, the augmentation turned off, the crop of the views at a
probability of 0.5, an unknown method and a batch of one image; for chapter 4, the method alone switched to "dino"),
loaded by load_experiment_configuration of the repository, and the red block its checks print before the launch stops
is kept, its colours removed and its long lines wrapped to the width of the scene, as the listing of a checks scene:
the real messages of the current code, not a copy that could drift from it. For a run read from the run snapshots,
the file written keeps the dataset paths the run saved, and the checks read a copy pointing at the dataset files
committed in the snapshots (its label mapping file), so that the listing and the file stay those of a build from the
real run.
"""

import contextlib
import io
import re
import tempfile
import textwrap

import yaml

from pathlib import Path
from typing import Any, Dict

from tutorials.figures.figure_utilities import is_snapshot_folder, read_run_configuration
from vision_training.configuration_processing.configuration_loader import (load_configuration,
                                                                         load_experiment_configuration)

# Listings of the checks scenes, by the name of their file in listings/: the name of the configuration written with
# the mistakes, shown in the title of the printed block, the fact counting its errors, and the mistakes, the dotted
# keys of the saved configuration of the SimCLR run with the values written in their place
CHECK_LISTINGS = {
    "configuration_checks": {
        "file_name": "configuration_wrong.yaml", "fact_name": "checks.error_count",
        "mistakes": {"Data.data_augmentation.activated": False,
                     "Data.data_augmentation.types.random_crop.probability": 0.5,
                     "ProjectionHead.method": "byol", "ExperimentConfiguration.batch_size": 1}},
    "dino_configuration_checks": {
        "file_name": "configuration_switched_to_dino.yaml", "fact_name": "checks.dino_error_count",
        "mistakes": {"ProjectionHead.method": "dino"}}}

# Width of the lines of the listing, in characters of the monospace font of the scene
LISTING_WIDTH = 104

# Pattern of the escape sequences of the colours and links of the console
ESCAPE_SEQUENCE_PATTERN = re.compile(pattern=r"\x1b\[[0-9;]*m|\x1b\]8;;[^\x1b]*\x1b\\")


def write_wrong_configuration(configuration: Dict[str, Any], output_path: Path, mistakes: Dict[str, Any]) -> None:
    """
    Writes the saved configuration of the run with the mistakes of a checks listing, which the self-supervised checks
    refuse: for instance the data augmentation turned off, or the method switched to "dino" on a file made for SimCLR.

    Args:
        configuration (Dict[str, Any]): The saved configuration of the self-supervised run, changed in place.
        output_path (Path): The YAML file written, its folder created if missing.
        mistakes (Dict[str, Any]): The dotted keys of the configuration with the values written in their place.

    Raises:
        KeyError: If a mistake names a key the saved configuration does not hold.
    """
    for dotted_key, wrong_value in mistakes.items():
        # Section holding the key, every part of the path having to exist in the saved configuration
        *section_names, key = dotted_key.split(".")
        section = configuration
        for section_name in section_names:
            section = section[section_name]
        if key not in section:
            raise KeyError(f"No key {dotted_key} in the saved configuration of the self-supervised run.")
        section[key] = wrong_value
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(data=yaml.safe_dump(data=configuration, sort_keys=False), encoding="utf-8")


def make_check_listing(output_folder: Path, run_folder: Path, listing_name: str) -> Dict[str, Any]:
    """
    Loads the configuration with the mistakes of a listing of CHECK_LISTINGS through the loader of every training and
    keeps what its checks print, as the listing listings/<listing name>.txt, every error message wrapped and its
    continuation lines indented.

    Args:
        output_folder (Path): The figures folder of the series.
        run_folder (Path): The folder of the self-supervised run.
        listing_name (str): The name of the listing in CHECK_LISTINGS, "configuration_checks" for the checks scene of
            chapter 1 or "dino_configuration_checks" for the launch requirements of the DINO method in chapter 4.

    Returns:
        Dict[str, Any]: The number of errors listed, under the fact name of the listing (checks.error_count or
            checks.dino_error_count).

    Raises:
        ValueError: If the loader accepted the configuration, the checks having changed.
    """
    listing = CHECK_LISTINGS[listing_name]
    # The configuration with mistakes, written with the dataset paths the run saved
    configuration_path = output_folder / "checks" / listing["file_name"]
    write_wrong_configuration(configuration=load_configuration(configuration_path=run_folder /
                                                               "training_configuration.yaml"),
                              output_path=configuration_path, mistakes=listing["mistakes"])

    # The block printed by the loader before it stops the launch; a run read from the snapshots is checked from a copy
    # whose dataset paths point at the committed dataset files, under the same file name in a temporary folder, so that
    # the printed block names the same file and no dataset of the machine is read
    printed_output = io.StringIO()
    stopped = False
    with tempfile.TemporaryDirectory() as temporary_folder:
        checked_path = configuration_path
        if is_snapshot_folder(folder=run_folder):
            checked_path = Path(temporary_folder) / listing["file_name"]
            write_wrong_configuration(configuration=read_run_configuration(run_folder=run_folder),
                                      output_path=checked_path, mistakes=listing["mistakes"])
        with contextlib.redirect_stdout(new_target=printed_output):
            try:
                load_experiment_configuration(configuration_path=checked_path)
            except SystemExit:
                stopped = True
    if not stopped:
        raise ValueError(f"The configuration {configuration_path} with mistakes was accepted: update "
                         f"{Path(__file__).name} to the current checks.")

    # Colours removed, the separators kept as long as the title, and every message wrapped under its dash
    printed_lines = ESCAPE_SEQUENCE_PATTERN.sub(repl="", string=printed_output.getvalue()).splitlines()
    listing_lines, error_count = [], 0
    for line in printed_lines:
        if set(line.strip()) == {"-"}:
            continue
        if line.lstrip().startswith("- "):
            error_count += 1
            listing_lines.append("")
            listing_lines += textwrap.wrap(text=line.strip(), width=LISTING_WIDTH, subsequent_indent="  ")
        elif line.strip():
            listing_lines.append(line.strip())
    listing_path = output_folder / "listings" / f"{listing_name}.txt"
    listing_path.parent.mkdir(parents=True, exist_ok=True)
    listing_path.write_text(data="\n".join(listing_lines) + "\n", encoding="utf-8")
    return {listing["fact_name"]: error_count}
