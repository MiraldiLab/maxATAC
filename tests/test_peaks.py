import pytest


def test_peaks_arguments_match_run_call_peaks():
    # run_call_peaks reads args.prefix and args.output: the parser must store the options under those names
    parser_module = pytest.importorskip("maxatac.utilities.parser")

    args = parser_module.parse_arguments(["peaks", "-i", "GM12878_CTCF.bw", "-cutoff_file", "CTCF_cross_celltype.tsv",
                                          "--prefix", "GM12878_CTCF", "-o", "peaks_out"])

    assert args.prefix == "GM12878_CTCF"
    assert args.output == "peaks_out"


def test_peaks_defaults():
    parser_module = pytest.importorskip("maxatac.utilities.parser")

    args = parser_module.parse_arguments(["peaks", "-i", "GM12878_CTCF.bw", "-cutoff_file", "CTCF_cross_celltype.tsv"])

    # No prefix: run_call_peaks falls back to the input filename without .bw
    assert args.prefix is None
    assert args.output == "./peaks"


def test_model_version_defaults_to_v2():
    parser_module = pytest.importorskip("maxatac.utilities.parser")

    predict = parser_module.parse_arguments(["predict", "--tf_name", "CTCF", "--signal", "GM12878.bw",
                                             "--name", "GM12878_CTCF"])
    peaks = parser_module.parse_arguments(["peaks", "-i", "GM12878_CTCF.bw", "-cutoff_file", "CTCF.tsv"])
    peaks_v1 = parser_module.parse_arguments(["peaks", "-i", "GM12878_CTCF.bw", "-cutoff_file", "CTCF.tsv",
                                              "--model_version", "v1", "-cutoff_type", "log2FC",
                                              "-cutoff_value", "2"])

    assert predict.model_version == "v2"
    assert peaks.model_version == "v2"
    assert (peaks_v1.model_version, peaks_v1.cutoff_type) == ("v1", "log2FC")


class _StubBigWig:
    """pyBigWig stand-in: one chromosome of 32 bp bins with fixed max values"""

    def __init__(self, bin_values, bin_size=32):
        self.bin_values = bin_values
        self.length = len(bin_values) * bin_size

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def chroms(self, chrom=None):
        return {"chr1": self.length} if chrom is None else ({"chr1": self.length}.get(chrom))

    def stats(self, chrom, start, end, type, nBins, exact):
        return list(self.bin_values)


def _stub_bigwig(monkeypatch, bin_values):
    from maxatac.utilities import peak_tools
    monkeypatch.setattr(peak_tools, "load_bigwig", lambda path: _StubBigWig(bin_values))
    return peak_tools


def test_called_bins_are_half_open_intervals(monkeypatch):
    peak_tools = _stub_bigwig(monkeypatch, [0.1, 0.9, 0.8, 0.1, 0.7])

    bins = peak_tools.call_peaks_per_chromosome("pred.bw", "chr1", 0.5, bin_size=32)

    # [start, start + 32): adjacent bins touch but do not overlap, as predict's 32 bp prediction bins do
    assert bins[["start", "end"]].values.tolist() == [[32, 64], [64, 96], [128, 160]]
    assert bins["score"].tolist() == [0.9, 0.8, 0.7]


def test_call_peaks_merges_adjacent_bins_and_keeps_the_max(monkeypatch):
    pytest.importorskip("pybedtools")
    peak_tools = _stub_bigwig(monkeypatch, [0.1, 0.9, 0.8, 0.1, 0.7])

    peaks = peak_tools.call_peaks("pred.bw", ["chr1", "chr2"], 0.5, bin_size=32)

    # chr2 is not in the bigwig: skipped instead of failing
    assert peaks[["chr", "start", "end"]].values.tolist() == [["chr1", 32, 96], ["chr1", 128, 160]]
    assert peaks["score"].tolist() == pytest.approx([0.9, 0.7])


def test_call_peaks_with_no_bin_above_the_threshold(monkeypatch, tmp_path):
    peak_tools = _stub_bigwig(monkeypatch, [0.1, 0.2])

    peaks = peak_tools.call_peaks("pred.bw", ["chr1"], 0.5)
    peak_tools.write_peaks(peaks, tmp_path / "peaks.bed")

    assert peaks.empty
    assert (tmp_path / "peaks.bed").read_text() == ""
