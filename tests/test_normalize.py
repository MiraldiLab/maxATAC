import os
from types import SimpleNamespace

import numpy as np
import pytest

pyBigWig = pytest.importorskip("pyBigWig")

from maxatac.analyses import normalize
from maxatac.analyses.normalize import run_normalization
from maxatac.utilities import normalization_tools
from maxatac.utilities.normalization_tools import (get_genomic_stats, log1p_normalize_array, sqrt_normalize_array,
                                                   three_fourth_normalize_array, three_eighths_normalize_array,
                                                   _merge_value_counts, _value_counts_percentile)

CHROM_SIZES = {"chr1": 100, "chr2": 100}


def _write_bigwig(path, values_per_chrom):
    """Write a bigWig with one entry per chromosome in values_per_chrom, like bedGraphToBigWig: a chromosome
    without values is not in the file"""
    with pyBigWig.open(str(path), "w") as bigwig:
        bigwig.addHeader([(chrom, CHROM_SIZES[chrom]) for chrom in values_per_chrom], maxZooms=0)
        for chrom, values in values_per_chrom.items():
            bigwig.addEntries(chroms=chrom, starts=0, ends=CHROM_SIZES[chrom], span=1, step=1,
                              values=[float(x) for x in values])


@pytest.fixture
def inputs(tmp_path):
    """A two-chromosome signal track (chr1 = 0..99, chr2 = 0..99), an empty blacklist and a chrom.sizes file"""
    signal = tmp_path / "signal.bw"
    blacklist = tmp_path / "blacklist.bw"
    chrom_sizes = tmp_path / "chrom.sizes"

    _write_bigwig(signal, {"chr1": np.arange(100), "chr2": np.arange(100)})
    _write_bigwig(blacklist, {"chr1": np.zeros(100), "chr2": np.zeros(100)})
    chrom_sizes.write_text("".join(f"{chrom}\t{size}\n" for chrom, size in CHROM_SIZES.items()))

    return SimpleNamespace(signal=signal, blacklist=blacklist, chrom_sizes=chrom_sizes, out=tmp_path / "out")


def _args(inputs, **overrides):
    args = SimpleNamespace(signal=str(inputs.signal),
                           name="normalized",
                           output_dir=str(inputs.out),
                           method="min-max",
                           chromosomes=list(CHROM_SIZES),
                           chrom_sizes=str(inputs.chrom_sizes),
                           blacklist_bw=str(inputs.blacklist),
                           min=None,
                           max=None,
                           max_percentile=99,
                           clip=False,
                           max_zooms=0)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _output_files(inputs):
    return sorted(os.listdir(inputs.out)) if inputs.out.exists() else []


@pytest.mark.parametrize("function", [log1p_normalize_array, sqrt_normalize_array,
                                      three_fourth_normalize_array, three_eighths_normalize_array])
def test_non_negative_methods_reject_negative_values(function):
    assert function(np.array([0.0, 1.0, 4.0])).shape == (3,)

    with pytest.raises(Exception, match="negative values"):
        function(np.array([0.0, -1.0, 4.0]))


def test_minmax_with_both_min_and_max_scales_the_signal(inputs):
    run_normalization(_args(inputs, min=0, max=99))

    with pyBigWig.open(str(inputs.out / "normalized.bw")) as bigwig:
        values = np.array(bigwig.values("chr1", 0, 100))

    assert values[0] == pytest.approx(0.0)
    assert values[99] == pytest.approx(1.0)
    assert values[50] == pytest.approx(50 / 99, rel=1e-5)


def test_minmax_without_min_and_max_takes_them_from_the_track(inputs):
    run_normalization(_args(inputs))

    assert "normalized.bw" in _output_files(inputs)


def test_minmax_with_only_one_of_min_and_max_is_an_error(inputs):
    with pytest.raises(ValueError, match="Only one of --min and --max"):
        run_normalization(_args(inputs, max=10))

    with pytest.raises(ValueError, match="Only one of --min and --max"):
        run_normalization(_args(inputs, min=0))

    assert "normalized.bw" not in _output_files(inputs)


def test_other_methods_ignore_min_and_max(inputs):
    # A lone --max is only an error for min-max
    run_normalization(_args(inputs, method="arcsinh", max=10))

    assert "normalized.bw" in _output_files(inputs)


@pytest.mark.parametrize("min_value, max_value, message", [(5, 5, "the same"), (10, 5, "minimum value > maximum")])
def test_bad_minmax_values_fail_before_anything_is_written(inputs, min_value, max_value, message):
    with pytest.raises(ValueError, match=message):
        run_normalization(_args(inputs, min=min_value, max=max_value))

    assert "normalized.bw" not in _output_files(inputs)
    assert "normalized.bw.tmp" not in _output_files(inputs)


def test_negative_values_on_a_later_chromosome_leave_no_partial_output(inputs):
    # chr1 is fine, chr2 has a negative value: chr1 is written before the error is raised
    _write_bigwig(inputs.signal, {"chr1": np.arange(100), "chr2": np.arange(-1, 99)})

    with pytest.raises(Exception, match="negative values"):
        run_normalization(_args(inputs, method="log1p"))

    assert "normalized.bw" not in _output_files(inputs)
    assert "normalized.bw.tmp" not in _output_files(inputs)


def test_a_failed_run_keeps_an_existing_output(inputs):
    run_normalization(_args(inputs, method="log1p"))
    before = (inputs.out / "normalized.bw").read_bytes()

    _write_bigwig(inputs.signal, {"chr1": np.arange(100), "chr2": np.arange(-1, 99)})
    with pytest.raises(Exception, match="negative values"):
        run_normalization(_args(inputs, method="log1p"))

    assert (inputs.out / "normalized.bw").read_bytes() == before


def test_a_track_without_positive_values_is_reported(inputs):
    _write_bigwig(inputs.signal, {"chr1": np.zeros(100), "chr2": np.zeros(100)})

    with pytest.raises(Exception, match="empty or corrupted"):
        run_normalization(_args(inputs))

    assert "normalized.bw" not in _output_files(inputs)


def test_a_chromosome_missing_from_the_signal_track_counts_as_zero(inputs):
    # bedGraphToBigWig only writes chromosomes with signal: chr2 is not in this file at all
    _write_bigwig(inputs.signal, {"chr1": np.arange(100)})

    run_normalization(_args(inputs))

    with pyBigWig.open(str(inputs.out / "normalized.bw")) as bigwig:
        # The maximum is the 99th percentile of the positive values (1..99), so the last base is above 1
        assert bigwig.values("chr1", 0, 100)[99] == pytest.approx(99 / np.percentile(np.arange(1, 100), 99), rel=1e-5)
        assert np.array(bigwig.values("chr2", 0, 100)).tolist() == [0.0] * 100


def test_genomic_stats_use_the_positive_non_blacklisted_values(inputs):
    # chr1 = 0..99 with 90..99 blacklisted, chr2 = 0..99
    blacklist = np.zeros(100)
    blacklist[90:] = 1
    _write_bigwig(inputs.blacklist, {"chr1": blacklist, "chr2": np.zeros(100)})
    inputs.out.mkdir()

    min_value, max_value, median, mean, std = get_genomic_stats(bigwig_path=str(inputs.signal),
                                                                chrom_sizes_dict=CHROM_SIZES,
                                                                blacklist_path=str(inputs.blacklist),
                                                                max_percentile=99,
                                                                name="stats",
                                                                output_dir=str(inputs.out))

    # Reference: the positive values of both chromosomes, without chr1 90..99
    positive = np.concatenate([np.arange(1, 90), np.arange(1, 100)]).astype(float)

    assert min_value == 0
    assert max_value == pytest.approx(np.percentile(positive, 99))
    assert median == pytest.approx(np.median(positive))
    assert mean == pytest.approx(positive.mean())
    assert std == pytest.approx(positive.std())


@pytest.mark.parametrize("percentile", [0, 1, 25, 50, 90, 99, 99.9, 100])
def test_value_counts_percentile_is_np_percentile(percentile):
    rng = np.random.default_rng(percentile if isinstance(percentile, int) else 7)
    values = np.round(rng.random(5000) * 20, 1)  # many repeated values
    distinct, counts = np.unique(values, return_counts=True)

    assert _value_counts_percentile(distinct, counts, percentile) == pytest.approx(np.percentile(values, percentile))
    assert _value_counts_percentile(distinct, counts, 50) == pytest.approx(np.median(values))


def test_merge_value_counts_adds_the_counts_of_equal_values():
    values, counts = _merge_value_counts(np.array([1.0, 3.0]), np.array([2, 5]), np.array([2.0, 3.0]), np.array([7, 1]))

    assert values.tolist() == [1.0, 2.0, 3.0]
    assert counts.tolist() == [2, 7, 6]


@pytest.mark.parametrize("chunk_size", [1, 7, 33, 100, 10_000_000])
def test_genomic_stats_do_not_depend_on_the_chunk_size(inputs, monkeypatch, chunk_size):
    # Signal like ATAC-seq: few distinct values, many zeros, some blacklisted bases and a negative value
    rng = np.random.default_rng(3)
    signal = {chrom: rng.poisson(0.7, 100) * 17.5 for chrom in CHROM_SIZES}
    signal["chr2"][5] = -2.0
    blacklist = {chrom: (rng.random(100) < 0.1).astype(float) for chrom in CHROM_SIZES}
    _write_bigwig(inputs.signal, signal)
    _write_bigwig(inputs.blacklist, blacklist)
    inputs.out.mkdir()
    monkeypatch.setattr(normalization_tools, "STATS_CHUNK_SIZE", chunk_size)

    min_value, max_value, median, mean, std = get_genomic_stats(bigwig_path=str(inputs.signal),
                                                                chrom_sizes_dict=CHROM_SIZES,
                                                                blacklist_path=str(inputs.blacklist),
                                                                max_percentile=95,
                                                                name="stats",
                                                                output_dir=str(inputs.out))

    # Reference: every non-blacklisted value in an array
    kept = {chrom: signal[chrom][blacklist[chrom] != 1] for chrom in CHROM_SIZES}
    positive = np.concatenate([values[values > 0] for values in kept.values()])

    assert min_value == min(values.min() for values in kept.values())
    assert max_value == pytest.approx(np.percentile(positive, 95))
    assert median == pytest.approx(np.median(positive))
    assert mean == pytest.approx(positive.mean())
    assert std == pytest.approx(positive.std())

    with open(inputs.out / "stats_chromosome_min_max.txt") as chromosome_stats:
        rows = [line.split("\t") for line in chromosome_stats.read().splitlines()[1:]]
    for chrom, low, high, chrom_median in rows:
        values = kept[chrom]
        assert float(low) == pytest.approx(values.min())
        assert float(high) == pytest.approx(values.max())
        assert float(chrom_median) == pytest.approx(np.median(values[values > 0]))


@pytest.mark.parametrize("method", ["min-max", "log1p", "arcsinh"])
def test_output_does_not_depend_on_the_write_chunk_size(inputs, monkeypatch, method):
    # Signal like ATAC-seq with blacklisted bases: a chunk of 7 bases cuts both of them at many places
    rng = np.random.default_rng(5)
    signal = {chrom: rng.poisson(0.7, 100) * 17.5 for chrom in CHROM_SIZES}
    blacklist = {chrom: (rng.random(100) < 0.15).astype(float) for chrom in CHROM_SIZES}
    _write_bigwig(inputs.signal, signal)
    _write_bigwig(inputs.blacklist, blacklist)

    run_normalization(_args(inputs, method=method, name="whole"))
    monkeypatch.setattr(normalize, "WRITE_CHUNK_SIZE", 7)
    run_normalization(_args(inputs, method=method, name="chunked"))

    with pyBigWig.open(str(inputs.out / "whole.bw")) as whole, pyBigWig.open(str(inputs.out / "chunked.bw")) as chunked:
        for chrom, size in CHROM_SIZES.items():
            whole_values = np.array(whole.values(chrom, 0, size))
            assert np.array(chunked.values(chrom, 0, size)) == pytest.approx(whole_values)
            assert (whole_values[blacklist[chrom] == 1] == 0).all()
            assert whole_values.max() > 0
