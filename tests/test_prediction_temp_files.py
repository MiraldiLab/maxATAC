"""The BED operations of maxatac predict leave no temporary files behind.

pybedtools writes its intermediate files to the temp directory and deletes them only when the process exits. Pool
workers are terminated without running exit handlers, so make_stranded_predictions removes its own files.
"""
import glob
import multiprocessing
import os
import shutil

import numpy as np
import pandas as pd
import pytest

pybedtools = pytest.importorskip("pybedtools")
pytest.importorskip("tensorflow")
prediction_tools = pytest.importorskip("maxatac.utilities.prediction_tools")

pytestmark = pytest.mark.skipif(shutil.which("bedtools") is None, reason="bedtools is not installed")

N_WINDOWS = 6


class FakeModel:
    def predict(self, generator):
        return np.arange(N_WINDOWS * 32, dtype=float).reshape(N_WINDOWS, 32)


@pytest.fixture
def temp_dir(tmp_path, monkeypatch):
    """A private pybedtools temp directory, so that the test sees only its own files"""
    directory = tmp_path / "pybedtools_tmp"
    directory.mkdir()
    monkeypatch.setattr(pybedtools.helpers.tempfile, "tempdir", str(directory))
    # Inherited by forked Pool workers
    monkeypatch.setattr(prediction_tools, "load_model", lambda *args, **kwargs: FakeModel())
    monkeypatch.setattr(prediction_tools, "PredictionDataGenerator", lambda **kwargs: None)
    return directory


def pybedtools_files(directory):
    return glob.glob(os.path.join(str(directory), "pybedtools.*.tmp"))


def roi_pool():
    starts = np.arange(N_WINDOWS) * 256
    return pd.DataFrame({"chr": "chr1", "start": starts, "stop": starts + 1024})


def predict_args():
    return (roi_pool(), "signal.bw", "genome.2bit", "model.h5", 8, False, "chr1")


def check_result(result):
    # 32 bins of 32 bp per window; windows overlap, so each bin is the mean of the predictions that cover it
    assert list(result.columns) == ["chr", "start", "stop", "score"]
    assert (result["stop"] - result["start"] == 32).all()
    assert result["start"].min() == 0 and result["stop"].max() == (N_WINDOWS - 1) * 256 + 1024
    assert result["score"].notna().all()


def test_no_temporary_files_are_left_in_the_process(temp_dir):
    result = prediction_tools.make_stranded_predictions(*predict_args())

    check_result(result)
    assert pybedtools_files(temp_dir) == []


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="needs the fork start method")
def test_no_temporary_files_are_left_by_pool_workers(temp_dir):
    # Pool workers are terminated when the pool ends, so their exit handlers never run
    with multiprocessing.get_context("fork").Pool(2) as pool:
        results = pool.starmap(prediction_tools.make_stranded_predictions, [predict_args(), predict_args()])

    for result in results:
        check_result(result)
    assert pybedtools_files(temp_dir) == []


def test_files_that_pybedtools_did_not_create_are_kept(temp_dir, tmp_path):
    # The cleanup only removes files that pybedtools made: user inputs and other outputs stay
    user_bed = tmp_path / "regions.bed"
    user_bed.write_text("chr1\t0\t1024\n")
    other_file = temp_dir / "other_program.tmp"
    other_file.write_text("not from pybedtools")

    prediction_tools.make_stranded_predictions(*predict_args())
    pybedtools.BedTool(str(user_bed)).sort().to_dataframe()
    pybedtools.cleanup()

    assert user_bed.read_text() == "chr1\t0\t1024\n"
    assert other_file.read_text() == "not from pybedtools"
    assert pybedtools_files(temp_dir) == []
