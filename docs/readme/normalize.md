# Normalize

The `normalize` function will normalize an input bigwig file based on the following approaches:

* `min-max`: Find the genomic min and max values, then scale the signal so that the min becomes 0 and the max becomes 1; the output range cannot be changed. The max value can be calculated as (1) the absolute max value across the genome (traditional definition of min-max) or (2) you can set a percentile cutoff to use as the max value. Option 2 improved robustness to outlying high ATAC-seq signal and maxATAC prediction accuracy. Specifically, we use the 99th-percentile max value (calculated over the non-zero, non-blacklisted values of the chosen chromosomes) instead of the absolute max value, and, given important performance ramifications, is the default. Values above the max are greater than 1 unless `--clip` is used. This is the normalization applied to the **ATAC-seq input** by `maxatac prepare`.
* `zscore`: Set the mean value to 0 with a standard deviation of 1.
* Variance-stabilizing transforms, provided for preparing **quantitative ChIP-seq target tracks** for `--quant` training and benchmarking:
  * `arcsinh`: inverse hyperbolic sine, `arcsinh(x)`
  * `log1p`: natural log of one plus the value, `log(1 + x)`
  * `sqrt`: square root, `x^(1/2)`
  * `three_fourths`: `x^(3/4)`
  * `three_eighths`: `x^(3/8)`

In every method, blacklisted regions are set to 0 in the output.

## Example

```bash
maxatac normalize -i GM12878_RP20M.bw -n GM12878_minmax -o ./test --method min-max --max_percentile 99
```

## Required Arguments

### `-i`, `--signal`

The input bigwig file to be normalized.

### `-n`, `--name`, `--prefix`

The name used to build the output filename. This can be any string; `.bw` is appended.

## Optional Arguments

### `--method`

The method to use for normalization: `min-max`, `zscore`, `arcsinh`, `log1p`, `sqrt`, `three_fourths` or `three_eighths` (see above). Default: `min-max`

### `--max_percentile`

If method is `min-max` this argument will set the percentile value to use as the reported max value. It must be an integer and is ignored when `--max` is given. The default is `99`, so that default will be consistent with the ATAC-seq processing for the maxATAC models, where the 99th percentile value was used as the max value.

### `--min`

The minimum value for `min-max` normalization, as an integer. It is only used together with `--max`; without `--max`, the minimum is the lowest non-blacklisted value in the chosen chromosomes. Default: `0`

### `--max`

The maximum value for `min-max` normalization, as an integer. Default: `False`, so that max is calculated from the input signal track (see `--max_percentile`).

### `--clip`

Flag. Clip the `min-max` normalized values to the range 0 to 1: values above the max become 1 and values below the min become 0. Default: `False`

### `-c`, `--chroms`, `--chromosomes`

Define the chromosomes that are normalized. Only the chromosomes in this list will be written to the output file. The current default list of chromosomes are restricted to the autosomal chromosomes:

```pre
chr1, chr2, chr3, chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr20, chr21, chr22
```

### `-cs`, `--chrom_sizes`, `--chromosome_sizes`

Define the chromosome sizes file. The current default file are the chromosome sizes for hg38.

### `--blacklist_bw`

The path to the blacklist bigwig file. This file is used to remove all the regions that are considered to have high technical noise. Default: maxATAC publication-defined blacklist.

### `--max_zooms`

The number of zoom levels to compute for the normalized bigWig file. Zoom levels are pre-computed summary statistics that let genome browsers (IGV, UCSC Genome Browser) zoom in and out of a region quickly; fewer levels mean slower loading in browsers, more levels mean more memory during writing. Valid range: `0`-`10`. Default: `1`. Note: a value of `0` produces a bigWig that is not compatible with other bigWig tools (e.g. deepTools) and cannot be visualized in IGV or the UCSC Genome Browser. See the [pyBigWig README](https://github.com/deeptools/pyBigWig/blob/master/README.md) for details.

### `-o`, `--output`, `--output_dir`

Define the output directory. Default: the current working directory.

### `--genome`

The reference genome build. It is used to resolve the default `--chrom_sizes` and `--blacklist_bw`, which are looked up in `~/opt/maxatac/data/<genome>/` (see [`maxatac data`](./data.md)). It can be given before or after the subcommand. Only hg38 has been tested extensively. Default: `hg38`

### `--loglevel`

Logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.
