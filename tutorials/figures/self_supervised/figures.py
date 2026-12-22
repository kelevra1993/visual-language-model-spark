"""
Figures and facts of the self-supervised series of the tutorial videos, made by make_figures.py (python -m
tutorials.figures.make_figures --series self_supervised) at every build without any trained run, no run of a real size
existing yet for the task: from the launch file of the task named in tutorial_sources.yaml (repository file
self_supervised_configuration), the code of the repository and the star committed in the dataset files of the run
snapshots, the two global views of the star with the augmentations drawn for them, the listings of the configuration
checks (the mistakes of chapter 1, the requirements of the DINO method of chapter 3), the facts of the launch file
with the name its run gets, a made-up vote of the k-nearest neighbour evaluation of chapter 2, and the DINO figures of
chapters 3 to 5 (dino_figures.py). Every figure family is a module of this folder, which writes its figures into a
subfolder of the output folder and gives its facts, gathered here into the facts.json the storyboards quote as
{{self_supervised.<name>}}.
"""

from pathlib import Path
from typing import Any, Dict

from tutorials.figures.figure_utilities import merge_facts
from tutorials.figures.self_supervised.configuration_checks import CHECK_LISTINGS, make_check_listing
from tutorials.figures.self_supervised.dino_figures import make_dino_figures
from tutorials.figures.self_supervised.evaluation_facts import make_vote_example_facts
from tutorials.figures.self_supervised.ssl_sources import describe_launch_settings, read_launch_configuration
from tutorials.figures.self_supervised.view_figures import make_view_figures


def make_figures(output_folder: Path, experiments_folder: Path, force: bool) -> Dict[str, Any]:
    """
    Makes every figure of the self-supervised series into its output folder and gives their facts. The series reads no
    run, so the experiments folder and the reuse of expensive figures are left unused: every figure is drawn again from
    the launch file and the code, in a few seconds on the CPU.

    Args:
        output_folder (Path): The figures folder of the series in the cache of the build.
        experiments_folder (Path): The folder of the real runs, which this series does not read.
        force (bool): Whether the expensive figures are made again, the series having none.

    Returns:
        Dict[str, Any]: The facts of every figure family, keyed by their dotted names.
    """
    configuration = read_launch_configuration()
    return merge_facts(fact_groups=[
        make_view_figures(output_folder=output_folder, configuration=configuration),
        *[make_check_listing(output_folder=output_folder, configuration=configuration, listing_name=listing_name)
          for listing_name in CHECK_LISTINGS],
        make_dino_figures(output_folder=output_folder, configuration=configuration),
        make_vote_example_facts(),
        describe_launch_settings(configuration=configuration)])
