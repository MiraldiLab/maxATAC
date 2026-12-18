#!/usr/bin/env python3
"""Output checks for the prepare/normalize end-to-end test (tests/e2e/run_prepare.sh)

Subcommands:
    prepared    the files `maxatac prepare` writes for a bulk BAM exist, and their numbers follow from the input:
                the scale factor, the insertion sites, the slopped Tn5 sites, the signal total and the min-max track
    stats       genome-wide statistics of a prepared track, recomputed from the track (max = 99th percentile ...)
    ratio       the signal totals of two tracks have the expected ratio (or are at least some ratio)
    reads       the number of reads of two BAM files has the expected relation
    header      a bigWig holds exactly the given chromosomes
    equal       two bigWigs have the same values in the test windows
    log1p       a log1p-normalized track is log1p of the raw track in the test windows
    empty       a directory has no files
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyBigWig
import pysam

# The windows of chr1 and chr22 that the test BAM was sampled from (1 Mb each, the rest of the genome has no reads)
WINDOWS = [("chr1", 30_000_000, 31_000_000), ("chr22", 30_000_000, 31_000_000)]
AUTOSOMES = [f"chr{i}" for i in range(1, 23)]


def fail(message):
    # ::error:: is shown as an annotation on GitHub Actions and is plain text elsewhere
    print(f"::error::{message}")
    sys.exit(1)


def ok(message):
    print(f"OK  {message}")


def count_reads(bam_path, flags=()):
    return int(pysam.view("-c", *flags, bam_path))


def track_sum(path, chroms=None):
    """Sum of all the values of a bigWig, computed from the data and not from the zoom levels"""
    total = 0.0
    with pyBigWig.open(path) as bigwig:
        for chrom, length in bigwig.chroms().items():
            if chroms is None or chrom in chroms:
                total += bigwig.stats(chrom, 0, length, type="sum", exact=True)[0] or 0.0

    return total


def window_values(path, chrom, start, end):
    with pyBigWig.open(path) as bigwig:
        if bigwig.chroms(chrom) is None:
            return np.zeros(end - start)

        return np.nan_to_num(np.array(bigwig.values(chrom, start, end), dtype=float))


def parse_stats(path):
    """Read a *_genome_stats.txt file into a dictionary"""
    stats = {}
    with open(path) as stats_file:
        for line in stats_file:
            name, value = line.rsplit(":", 1)
            stats[name.strip()] = float(value)

    return stats


def check_prepared(args):
    out, prefix, slop = args.out, args.prefix, args.slop
    chromosomes = sorted(args.chromosomes)
    stem = f"{prefix}_IS_slop{slop}_RP20M"
    expected_files = [f"{prefix}_final.bam", f"{prefix}_final.bam.bai", f"{prefix}_IS.bed.gz",
                      f"{prefix}_IS_slop{slop}.bed.gz", f"{stem}.bw", f"{stem}_minmax01.bw",
                      f"{stem}_minmax01_chromosome_min_max.txt", f"{stem}_minmax01_genome_stats.txt"]

    for name in expected_files:
        path = os.path.join(out, name)
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            fail(f"prepare did not write {path}")
    ok(f"all {len(expected_files)} output files exist")

    # The working files of the processing script are removed
    leftovers = [name for name in os.listdir(out) if name.endswith((".bg", ".tmp", "_deduped.bam", "_fixmate.bam",
                                                                    "_filtered.bam"))]
    if leftovers:
        fail(f"prepare left working files behind: {leftovers}")
    ok("no working files left behind")

    # Scale factor: reads of the input BAM (primary, mapped) -> reads per rpm_factor
    reads = count_reads(args.bam, ("-F", "260"))
    scale = args.rpm_factor / reads
    ok(f"{reads} reads in the input, scale factor {scale:.6f}")

    # Insertion sites: one per read of the final BAM, minus the blacklisted ones
    final_reads = count_reads(os.path.join(out, f"{prefix}_final.bam"))
    insertion_sites = pd.read_csv(os.path.join(out, f"{prefix}_IS.bed.gz"), sep="\t", header=None, usecols=[0, 1, 2])
    if not ((insertion_sites[2] - insertion_sites[1]) == 1).all():
        fail("an insertion site is not 1 bp long")
    if not (0.99 * final_reads <= len(insertion_sites) <= final_reads):
        fail(f"{len(insertion_sites)} insertion sites for {final_reads} reads of the final BAM")
    ok(f"{len(insertion_sites)} insertion sites for {final_reads} reads of the final BAM")

    # Tn5 sites: the insertion sites extended by slop on both sides (shorter at a chromosome end)
    tn5_sites = pd.read_csv(os.path.join(out, f"{prefix}_IS_slop{slop}.bed.gz"), sep="\t", header=None,
                            usecols=[0, 1, 2])
    lengths = tn5_sites[2] - tn5_sites[1]
    if lengths.max() != 2 * slop + 1:
        fail(f"the longest Tn5 site is {lengths.max()} bp, expected {2 * slop + 1}")
    ok(f"{len(tn5_sites)} Tn5 sites of {2 * slop + 1} bp")

    # Signal: every Tn5 site adds `scale` to each of its bases
    expected_total = float(lengths.sum()) * scale
    total = track_sum(os.path.join(out, f"{stem}.bw"))
    if abs(total - expected_total) > 1e-3 * expected_total:
        fail(f"signal total {total:.2f}, expected {expected_total:.2f} (Tn5 site bases x scale factor)")
    ok(f"signal total {total:.2f} = Tn5 site bases x scale factor")

    # The min-max track holds the chromosomes asked for, scaled by the genome statistics
    minmax_path = os.path.join(out, f"{stem}_minmax01.bw")
    with pyBigWig.open(minmax_path) as bigwig:
        header = sorted(bigwig.chroms())
    if header != chromosomes:
        fail(f"the min-max track has the chromosomes {header}, expected {chromosomes}")
    ok(f"the min-max track has {len(chromosomes)} chromosomes")

    stats = parse_stats(os.path.join(out, f"{stem}_minmax01_genome_stats.txt"))
    low, high = stats["Genomic minimum value"], stats["Genomic max value"]
    if not high > low:
        fail(f"genomic minimum {low} and maximum {high}")

    for chrom, start, end in WINDOWS:
        if chrom not in chromosomes:
            continue
        raw = window_values(os.path.join(out, f"{stem}.bw"), chrom, start, end)
        normalized = window_values(minmax_path, chrom, start, end)
        not_blacklisted = window_values(args.blacklist_bw, chrom, start, end) != 1
        if not_blacklisted.sum() < 0.9 * len(raw):
            fail(f"{chrom}:{start}-{end} is mostly blacklisted")
        if not np.allclose(normalized[not_blacklisted], (raw[not_blacklisted] - low) / (high - low),
                           rtol=1e-4, atol=1e-6):
            fail(f"{chrom}:{start}-{end}: the min-max track is not (signal - min) / (max - min)")
        if (normalized[~not_blacklisted] != 0).any():
            fail(f"{chrom}:{start}-{end}: blacklisted bases are not 0")
        if (normalized < 0).any():
            fail(f"{chrom}:{start}-{end}: negative values in the min-max track")
    ok("min-max track = (signal - min) / (max - min), blacklist is 0, no negative values")


def check_stats(args):
    """Recompute the genome-wide statistics from the signal track and compare them with the written ones"""
    stem = f"{args.prefix}_IS_slop{args.slop}_RP20M"
    stats = parse_stats(os.path.join(args.out, f"{stem}_minmax01_genome_stats.txt"))

    positive = []
    with pyBigWig.open(os.path.join(args.out, f"{stem}.bw")) as signal, pyBigWig.open(args.blacklist_bw) as blacklist:
        for chrom in sorted(args.chromosomes):
            if signal.chroms(chrom) is None:
                continue
            values = np.nan_to_num(signal.values(chrom, 0, signal.chroms(chrom), numpy=True))
            values = values[blacklist.values(chrom, 0, len(values), numpy=True) != 1]
            positive.append(values[values > 0])

    positive = np.concatenate(positive)
    expected = {"Genomic max value": np.percentile(positive, args.max_percentile),
                "Genomic median (non-zero)": np.median(positive),
                "Genomic mean": positive.mean(),
                "Genomic standard deviation": positive.std()}
    for name, value in expected.items():
        if abs(stats[name] - value) > 1e-4 * abs(value):
            fail(f"{name}: written {stats[name]}, recomputed {value}")
    ok(f"genome statistics match the track ({len(positive)} positive bases, "
       f"max = {args.max_percentile}th percentile = {expected['Genomic max value']:.4f})")


def check_ratio(args):
    ratio = track_sum(args.a) / track_sum(args.b)
    if args.expected is not None and abs(ratio - args.expected) > args.tol * args.expected:
        fail(f"signal total ratio {ratio:.6f}, expected {args.expected}")
    if args.at_least is not None and ratio < args.at_least:
        fail(f"signal total ratio {ratio:.6f}, expected at least {args.at_least}")
    ok(f"signal total ratio {ratio:.6f}")


def check_reads(args):
    a, b = count_reads(args.a), count_reads(args.b)
    if args.relation == "ge" and not a >= b:
        fail(f"{args.a} has {a} reads, expected at least the {b} reads of {args.b}")
    if args.relation == "le" and not a <= b:
        fail(f"{args.a} has {a} reads, expected at most the {b} reads of {args.b}")
    ok(f"{a} reads vs {b} reads")


def check_header(args):
    with pyBigWig.open(args.bw) as bigwig:
        header = sorted(bigwig.chroms())
    if header != sorted(args.chromosomes):
        fail(f"{args.bw} has the chromosomes {header}, expected {sorted(args.chromosomes)}")
    ok(f"{os.path.basename(args.bw)} has exactly {len(header)} chromosomes")


def check_equal(args):
    for chrom, start, end in WINDOWS:
        a, b = window_values(args.a, chrom, start, end), window_values(args.b, chrom, start, end)
        if not np.allclose(a, b, rtol=1e-6, atol=1e-9):
            fail(f"{chrom}:{start}-{end} differs between {args.a} and {args.b}")
        if not (a > 0).any():
            fail(f"{chrom}:{start}-{end} is empty in {args.a}: nothing was compared")
    ok(f"{os.path.basename(args.a)} == {os.path.basename(args.b)} in the test windows")


def check_log1p(args):
    for chrom, start, end in WINDOWS:
        raw = window_values(args.raw, chrom, start, end)
        normalized = window_values(args.norm, chrom, start, end)
        not_blacklisted = window_values(args.blacklist_bw, chrom, start, end) != 1
        if not np.allclose(normalized[not_blacklisted], np.log1p(raw[not_blacklisted]), rtol=1e-4, atol=1e-6):
            fail(f"{chrom}:{start}-{end} is not log1p of the signal")
    ok("log1p track = natural log of (1 + signal)")


def check_empty(args):
    files = os.listdir(args.dir) if os.path.isdir(args.dir) else []
    if files:
        fail(f"{args.dir} should have no files, found {files}")
    ok(f"{args.dir} has no files")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepared = subparsers.add_parser("prepared")
    prepared.add_argument("--out", required=True)
    prepared.add_argument("--prefix", required=True)
    prepared.add_argument("--bam", required=True, help="The input BAM file given to prepare")
    prepared.add_argument("--slop", type=int, default=20)
    prepared.add_argument("--rpm_factor", type=float, default=20000000)
    prepared.add_argument("--chromosomes", nargs="+", default=AUTOSOMES)
    prepared.add_argument("--blacklist_bw", required=True)
    prepared.set_defaults(func=check_prepared)

    stats = subparsers.add_parser("stats")
    stats.add_argument("--out", required=True)
    stats.add_argument("--prefix", required=True)
    stats.add_argument("--slop", type=int, default=20)
    stats.add_argument("--chromosomes", nargs="+", default=AUTOSOMES)
    stats.add_argument("--max_percentile", type=float, default=99)
    stats.add_argument("--blacklist_bw", required=True)
    stats.set_defaults(func=check_stats)

    ratio = subparsers.add_parser("ratio")
    ratio.add_argument("--a", required=True)
    ratio.add_argument("--b", required=True)
    ratio.add_argument("--expected", type=float)
    ratio.add_argument("--tol", type=float, default=1e-3)
    ratio.add_argument("--at_least", type=float)
    ratio.set_defaults(func=check_ratio)

    reads = subparsers.add_parser("reads")
    reads.add_argument("--a", required=True)
    reads.add_argument("--b", required=True)
    reads.add_argument("--relation", choices=["ge", "le"], required=True)
    reads.set_defaults(func=check_reads)

    header = subparsers.add_parser("header")
    header.add_argument("--bw", required=True)
    header.add_argument("--chromosomes", nargs="+", required=True)
    header.set_defaults(func=check_header)

    equal = subparsers.add_parser("equal")
    equal.add_argument("--a", required=True)
    equal.add_argument("--b", required=True)
    equal.set_defaults(func=check_equal)

    log1p = subparsers.add_parser("log1p")
    log1p.add_argument("--raw", required=True)
    log1p.add_argument("--norm", required=True)
    log1p.add_argument("--blacklist_bw", required=True)
    log1p.set_defaults(func=check_log1p)

    empty = subparsers.add_parser("empty")
    empty.add_argument("--dir", required=True)
    empty.set_defaults(func=check_empty)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
