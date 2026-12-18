"""maxatac prepare passes absolute paths to the bulk script: the script changes into the output directory"""
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("pysam")
pytest.importorskip("pyBigWig")

from maxatac.analyses import prepare  # noqa: E402


@pytest.mark.parametrize("skip_dedup", [False, True])
def test_bulk_script_gets_absolute_paths(tmp_path, monkeypatch, skip_dedup):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "in.bam").write_bytes(b"")
    (tmp_path / "out").mkdir()
    # Relative to the working directory, like `maxatac prepare -i data/in.bam -o out`
    monkeypatch.chdir(tmp_path)

    calls = []
    monkeypatch.setattr(prepare, "check_prepare_packages_installed", lambda: None)
    monkeypatch.setattr(prepare.pysam, "view", lambda *a, **k: "100")
    monkeypatch.setattr(prepare.subprocess, "run", lambda cmd, **k: calls.append(cmd))
    monkeypatch.setattr(prepare.os.path, "exists", lambda p: True)
    monkeypatch.setattr(prepare, "run_normalization", lambda args: None)

    args = SimpleNamespace(input="data/in.bam", output_dir="out", name="s", chromosomes=["chr1"],
                           chrom_sizes="ref/chrom.sizes", blacklist="ref/blacklist.bed", slop=20,
                           rpm_factor=20_000_000, threads=1, skip_dedup=skip_dedup)
    prepare.run_prepare(args)

    assert len(calls) == 1
    script_args = calls[0]
    bam, out_dir, blacklist, chrom_sizes = script_args[2], script_args[4], script_args[6], script_args[7]
    for path in (bam, out_dir, blacklist, chrom_sizes):
        assert os.path.isabs(path), path
    assert bam == str(tmp_path / "data" / "in.bam")
    assert blacklist == str(tmp_path / "ref" / "blacklist.bed")
    assert chrom_sizes == str(tmp_path / "ref" / "chrom.sizes")
