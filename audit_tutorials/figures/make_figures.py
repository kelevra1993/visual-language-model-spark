"""
Runner of the figure scripts of the audit tutorials, started by the audit tutorial build (build-tutorials of
tutorial-video-builder) with the Python of the repository environment, from the repository root, as
`python -m audit_tutorials.figures.make_figures` (figures_module of audit_tutorials/tutorial_project.yaml): the facts of
a series are read by the make_figures function of audit_tutorials/figures/<series>/figures.py from its audit report of
documentation/task_audit (the experiments folder of the build), with the shared reader audit_reader.py, and written to
facts.json in the figures folder of the cache, where the storyboards of the series quote them as {{<series>.<name>}}.
"""

import argparse
import importlib
import json

from pathlib import Path


def parse_arguments() -> argparse.Namespace:
    """
    Reads the series to make and the folders given by the audit tutorial build, the experiments folder being the folder
    of the audit reports.

    Returns:
        argparse.Namespace: The series, output folder, experiments folder and force flag.
    """
    parser = argparse.ArgumentParser(description="Reads the facts of one audit tutorial series from its audit report.")
    parser.add_argument("--series", required=True, help="Series, the name of a folder of audit_tutorials/figures.")
    parser.add_argument("--output-folder", required=True, help="Folder receiving facts.json.")
    parser.add_argument("--experiments-folder", required=True, help="Folder of the audit reports.")
    parser.add_argument("--force", action="store_true", help="Make again the figures the scripts would reuse.")
    return parser.parse_args()


def main() -> None:
    """
    Reads the facts of the series and writes its facts.json, sorted so that a change of a fact shows in a diff.
    """
    arguments = parse_arguments()
    output_folder = Path(arguments.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    # The figure script of the series reads its report and returns the facts its storyboards quote
    figure_module = importlib.import_module(name=f"audit_tutorials.figures.{arguments.series}.figures")
    facts = figure_module.make_figures(output_folder=output_folder,
                                       experiments_folder=Path(arguments.experiments_folder), force=arguments.force)
    (output_folder / "facts.json").write_text(data=json.dumps(obj=facts, indent=2, sort_keys=True), encoding="utf-8")
    print(f"{arguments.series}: {len(facts)} facts in {output_folder}")


if __name__ == "__main__":
    main()
