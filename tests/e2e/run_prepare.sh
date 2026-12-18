#!/usr/bin/env bash
# End-to-end test of `maxatac prepare` and `maxatac normalize`, on a paired-end ATAC-seq BAM
#
# Input: data/E006146_subset.bam of https://github.com/MiraldiLab/maxATAC-v2_test_data (Git LFS): 1,124,326
# reads of a THP-1 ATAC-seq sample, 1 Mb of each autosome (complete read pairs, hg38).
#
# prepare cases:
#   default     deduplication, slop 20, RP20M, all autosomes; the numbers of every output file are recomputed
#   skipdedup   --skip_deduplication: at least as many reads as the deduplicated run
#   rpm         --rpm_factor 1000000: the signal is 1/20 of the default signal
#   slop        --slop 10 --max_zooms 0 --chromosomes chr1 chr2: only those chromosomes in the min-max track
#   badinput    an input that is not a BAM or a TSV is reported and nothing is written
# normalize cases (on the signal of the default run, chr1 and chr22):
#   min-max from the track, with --min and --max (the same values), with one of them (error),
#   min = max and min > max (errors), --max_percentile, log1p, and --max with another method (ignored)
#
# Used by .github/workflows/prepare.yml; runs the same way on a workstation:
#   TEST_DATA=/path/to/maxATAC-v2_test_data/data bash tests/e2e/run_prepare.sh
# It needs samtools, bedtools, pigz and bedGraphToBigWig on the PATH, and `maxatac data` (hg38) installed.
#
# Environment (all optional):
#   TEST_DATA   directory with the test inputs         Default: test_data/data
#   OUT         output directory                       Default: prepare_out
#   THREADS     threads for prepare                    Default: 2
#   SKIP_DATA   1 = reuse the installed data, skip `maxatac data`
#   DATA_VERSION  data repository tag/branch for `maxatac data --data_version`  Default: matches the code version
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TEST_DATA="${TEST_DATA:-test_data/data}"
OUT="${OUT:-prepare_out}"
THREADS="${THREADS:-2}"
GENOME=hg38
DATA_DIR="${HOME}/opt/maxatac/data"
BAM="${TEST_DATA}/E006146_subset.bam"
BLACKLIST_BW="${DATA_DIR}/${GENOME}/${GENOME}_maxatac_blacklist.bw"

CHECK="python ${HERE}/check_prepare.py"

mkdir -p "${OUT}"

# An LFS pointer is ~130 bytes: catch a clone made without git-lfs early
if [ ! -s "${BAM}" ] || [ "$(wc -c < "${BAM}")" -lt 1048576 ]; then
    echo "::error::Missing test input or unresolved Git LFS pointer: ${BAM}"
    exit 1
fi

for tool in samtools bedtools pigz bedGraphToBigWig; do
    command -v "${tool}" > /dev/null || { echo "::error::${tool} is not on the PATH"; exit 1; }
done

# A command that must fail: its output is kept in ${OUT}/<name>.log and has to contain the message
expect_failure() {
    local name="$1" message="$2"
    shift 2
    if "$@" > "${OUT}/${name}.log" 2>&1; then
        echo "::error::${name}: the command should have failed"
        cat "${OUT}/${name}.log"
        exit 1
    fi
    if ! grep -q -- "${message}" "${OUT}/${name}.log"; then
        echo "::error::${name}: no '${message}' in the output"
        cat "${OUT}/${name}.log"
        exit 1
    fi
    echo "OK  ${name}: failed as expected ('${message}')"
}

# Value of a line of a *_genome_stats.txt file, e.g. "Genomic max value"
stat() {
    sed -n "s/^$2: //p" "$1"
}

echo "::group::maxatac data"
if [ "${SKIP_DATA:-0}" != "1" ]; then
    maxatac data --genome "${GENOME}" --yes ${DATA_VERSION:+--data_version "${DATA_VERSION}"}
fi
for file in "${DATA_DIR}/${GENOME}/${GENOME}.chrom.sizes" "${DATA_DIR}/${GENOME}/${GENOME}_maxatac_blacklist.bed" \
            "${BLACKLIST_BW}" "${DATA_DIR}/scripts/ATAC/ATAC_bowtie2_pipeline.sh"; do
    [ -s "${file}" ] || { echo "::error::maxatac data did not install ${file}"; exit 1; }
done
echo "::endgroup::"

DEFAULT="${OUT}/default"
DEFAULT_SIGNAL="${DEFAULT}/default_IS_slop20_RP20M.bw"

echo "::group::prepare: default (deduplication, slop 20, RP20M, chr1-22)"
maxatac prepare -i "${BAM}" -o "${DEFAULT}" -prefix default --threads "${THREADS}"
${CHECK} prepared --out "${DEFAULT}" --prefix default --bam "${BAM}" --blacklist_bw "${BLACKLIST_BW}"
${CHECK} stats --out "${DEFAULT}" --prefix default --blacklist_bw "${BLACKLIST_BW}"
echo "::endgroup::"

echo "::group::prepare: --skip_deduplication"
maxatac prepare -i "${BAM}" -o "${OUT}/skipdedup" -prefix skipdedup --threads "${THREADS}" \
    --skip_deduplication --chromosomes chr1 chr22
${CHECK} prepared --out "${OUT}/skipdedup" --prefix skipdedup --bam "${BAM}" --blacklist_bw "${BLACKLIST_BW}" \
    --chromosomes chr1 chr22
# The test BAM has no duplicates left, so skipping the step cannot lose reads
${CHECK} reads --a "${OUT}/skipdedup/skipdedup_final.bam" --b "${DEFAULT}/default_final.bam" --relation ge
${CHECK} ratio --a "${OUT}/skipdedup/skipdedup_IS_slop20_RP20M.bw" --b "${DEFAULT_SIGNAL}" --at_least 0.999
echo "::endgroup::"

echo "::group::prepare: --rpm_factor 1000000"
maxatac prepare -i "${BAM}" -o "${OUT}/rpm" -prefix rpm --threads "${THREADS}" \
    --rpm_factor 1000000 --chromosomes chr1 chr22
${CHECK} prepared --out "${OUT}/rpm" --prefix rpm --bam "${BAM}" --blacklist_bw "${BLACKLIST_BW}" \
    --rpm_factor 1000000 --chromosomes chr1 chr22
# The same reads, a 20 times smaller factor
${CHECK} ratio --a "${OUT}/rpm/rpm_IS_slop20_RP20M.bw" --b "${DEFAULT_SIGNAL}" --expected 0.05
echo "::endgroup::"

echo "::group::prepare: --slop 10 --max_zooms 0 --chromosomes chr1 chr2"
maxatac prepare -i "${BAM}" -o "${OUT}/slop" -prefix slop --threads "${THREADS}" \
    --slop 10 --max_zooms 0 --chromosomes chr1 chr2
${CHECK} prepared --out "${OUT}/slop" --prefix slop --bam "${BAM}" --blacklist_bw "${BLACKLIST_BW}" \
    --slop 10 --chromosomes chr1 chr2
${CHECK} header --bw "${OUT}/slop/slop_IS_slop10_RP20M_minmax01.bw" --chromosomes chr1 chr2
echo "::endgroup::"

echo "::group::prepare: an input that is not a BAM or a TSV"
echo "not a bam" > "${OUT}/input.txt"
maxatac prepare -i "${OUT}/input.txt" -o "${OUT}/badinput" -prefix badinput > "${OUT}/badinput.log" 2>&1 || true
grep -q "not specific a correct input file type" "${OUT}/badinput.log" \
    || { echo "::error::no message for an input that is not a BAM or a TSV"; cat "${OUT}/badinput.log"; exit 1; }
${CHECK} empty --dir "${OUT}/badinput"
echo "::endgroup::"

echo "::group::normalize: min-max with and without --min and --max"
NORMALIZE="${OUT}/normalize"
maxatac normalize -i "${DEFAULT_SIGNAL}" -o "${NORMALIZE}" -n from_track --chromosomes chr1 chr22
MAX="$(stat "${NORMALIZE}/from_track_genome_stats.txt" "Genomic max value")"
MIN="$(stat "${NORMALIZE}/from_track_genome_stats.txt" "Genomic minimum value")"
echo "from the track: min ${MIN}, max ${MAX}"

# The values the first run found, given by the user: the same track
maxatac normalize -i "${DEFAULT_SIGNAL}" -o "${NORMALIZE}" -n given --chromosomes chr1 chr22 --min "${MIN}" --max "${MAX}"
${CHECK} equal --a "${NORMALIZE}/from_track.bw" --b "${NORMALIZE}/given.bw"
[ ! -e "${NORMALIZE}/given_genome_stats.txt" ] || { echo "::error::statistics were computed although --min and --max were given"; exit 1; }

# A lower percentile gives a lower maximum
maxatac normalize -i "${DEFAULT_SIGNAL}" -o "${NORMALIZE}" -n p50 --chromosomes chr1 chr22 --max_percentile 50
P50="$(stat "${NORMALIZE}/p50_genome_stats.txt" "Genomic max value")"
python -c "import sys; sys.exit(0 if float('${P50}') < float('${MAX}') else 1)" \
    || { echo "::error::50th percentile maximum ${P50} is not below the 99th percentile maximum ${MAX}"; exit 1; }
echo "OK  50th percentile ${P50} < 99th percentile ${MAX}"
echo "::endgroup::"

echo "::group::normalize: errors"
expect_failure only_max "Only one of --min and --max" \
    maxatac normalize -i "${DEFAULT_SIGNAL}" -o "${NORMALIZE}" -n only_max --chromosomes chr1 chr22 --max 5
expect_failure only_min "Only one of --min and --max" \
    maxatac normalize -i "${DEFAULT_SIGNAL}" -o "${NORMALIZE}" -n only_min --chromosomes chr1 chr22 --min 0
expect_failure same "the same" \
    maxatac normalize -i "${DEFAULT_SIGNAL}" -o "${NORMALIZE}" -n same --chromosomes chr1 chr22 --min 5 --max 5
expect_failure reversed "minimum value > maximum" \
    maxatac normalize -i "${DEFAULT_SIGNAL}" -o "${NORMALIZE}" -n reversed --chromosomes chr1 chr22 --min 10 --max 5
# Nothing is left behind by a failed run
for name in only_max only_min same reversed; do
    [ ! -e "${NORMALIZE}/${name}.bw" ] && [ ! -e "${NORMALIZE}/${name}.bw.tmp" ] \
        || { echo "::error::${name}: a failed run left an output file"; exit 1; }
done
echo "::endgroup::"

echo "::group::normalize: other methods"
maxatac normalize -i "${DEFAULT_SIGNAL}" -o "${NORMALIZE}" -n log1p --chromosomes chr1 chr22 --method log1p
${CHECK} log1p --raw "${DEFAULT_SIGNAL}" --norm "${NORMALIZE}/log1p.bw" --blacklist_bw "${BLACKLIST_BW}"
# --max is only for min-max: it is ignored, not an error
maxatac normalize -i "${DEFAULT_SIGNAL}" -o "${NORMALIZE}" -n sqrt_max --chromosomes chr1 chr22 --method sqrt --max 5 \
    2>&1 | tee "${OUT}/sqrt_max.log"
grep -q "only used with --method min-max" "${OUT}/sqrt_max.log" \
    || { echo "::error::no warning that --max is ignored with --method sqrt"; exit 1; }
[ -s "${NORMALIZE}/sqrt_max.bw" ] || { echo "::error::no output for --method sqrt"; exit 1; }
echo "::endgroup::"

echo "All prepare and normalize checks passed"
