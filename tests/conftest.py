"""
Fixtures shared by every test of the repository: the '.env' file the configuration loader reads the values of the
path placeholders from (vision_training/configuration_processing/environment_paths.py) is replaced by a file of the
test session, so that the tests loading the tracked configurations of vision_training/configurations, whose paths are
'${DATA_ROOT}/...' and '${EXPERIMENTS_ROOT}/...', give the same results on every machine, with or without a '.env' in
the repository, and never read the datasets nor write in the experiment folders of the machine; the tests loading a
synthetic configuration take a data root holding the label mapping files of the synthetic datasets
(synthetic_data_root).
"""

import json
import pytest

from pathlib import Path

from vision_training.configuration_processing import environment_paths
from vision_training.data.synthetic.create_synthetic_dataset import TASK_DEFAULT_SUBFOLDERS, build_task_label_mapping


@pytest.fixture(scope="session")
def session_environment_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Writes the '.env' file of the test session once, its DATA_ROOT and EXPERIMENTS_ROOT being folders of the session
    temporary directory that hold no dataset and no run.

    Args:
        tmp_path_factory (pytest.TempPathFactory): The pytest factory of the session temporary directories.

    Returns:
        Path: The '.env' file of the session.
    """
    session_folder = tmp_path_factory.mktemp(basename="session_environment")
    environment_file_path = session_folder / environment_paths.ENVIRONMENT_FILE_NAME
    environment_file_path.write_text(data=f"DATA_ROOT={session_folder / 'data'}\n"
                                          f"EXPERIMENTS_ROOT={session_folder / 'experiments'}\n", encoding="utf-8")
    return environment_file_path


@pytest.fixture(autouse=True)
def use_session_environment_file(session_environment_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Points the loader at the '.env' file of the test session for every test, a test of the '.env' handling itself
    pointing it at its own file afterwards with monkeypatch.

    Args:
        session_environment_file (Path): The '.env' file of the test session.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture restoring the module attribute after the test.
    """
    monkeypatch.setattr(target=environment_paths, name="ENVIRONMENT_FILE_PATH", value=session_environment_file)


@pytest.fixture
def synthetic_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    Gives the tests loading the synthetic configurations of the repository a data root holding the label mapping file
    of every synthetic dataset (build_task_label_mapping, the file create_synthetic_dataset writes), under the folders
    the configurations read (TASK_DEFAULT_SUBFOLDERS), and points the loader at a '.env' naming it, so that they load
    without the datasets of the machine.

    Args:
        tmp_path (Path): The pytest temporary directory of the test, holding the data root, the experiments root and
            the '.env'.
        monkeypatch (pytest.MonkeyPatch): The pytest fixture restoring the module attribute after the test.

    Returns:
        Path: The data root.
    """
    data_root = tmp_path / "synthetic_data"
    for task, subfolder in TASK_DEFAULT_SUBFOLDERS.items():
        (data_root / subfolder).mkdir(parents=True, exist_ok=True)
        (data_root / subfolder / "label_mapping.json").write_text(
            data=json.dumps(obj=build_task_label_mapping(task=task)), encoding="utf-8")
    environment_file_path = tmp_path / environment_paths.ENVIRONMENT_FILE_NAME
    environment_file_path.write_text(data=f"DATA_ROOT={data_root}\nEXPERIMENTS_ROOT={tmp_path / 'experiments'}\n",
                                     encoding="utf-8")
    monkeypatch.setattr(target=environment_paths, name="ENVIRONMENT_FILE_PATH", value=environment_file_path)
    return data_root
