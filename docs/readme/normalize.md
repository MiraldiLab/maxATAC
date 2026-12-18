# Normalize

The `normalize` function will normalize an input bigWig file using one of the following approaches:

* `min-max`: Find the genomic minimum and maximum values, then scale the signal so that the minimum becomes 0 and the maximum becomes 1; the output range cannot be changed.
  > The maximum value can be calculated as (1) the absolute maximum value across the genome (traditional definition of min-max), or (2) a percentile cutoff to use as the max value. Option 2 improved robustness to outlying high ATAC-seq signal and maxATAC prediction accuracy. Specifically, we use the 99th-percentile maximum value (calculated over the non-zero, non-blacklisted values of the chosen chromosomes) instead of the absolute maximum value. Given important performance ramifications, this is the default. Values above the maximum are greater than 1 unless `--clip` is used.
  
  > This is the default normalization strategy applied to the **ATAC-seq input** by `maxatac prepare`.
  
* Variance-stabilizing transformations, provided for preparing **quantitative ChIP-seq target tracks** for `--quant` training and benchmarking:
  * `arcsinh`: inverse hyperbolic sine (`arcsinh(x)`)
  * `log1p`: natural log of one plus the value (`ln(1 + x)`)
  * `sqrt`: square root (`x^(1/2)`)
  * `three_fourths`: `x^(3/4)`
  * `three_eighths`: `x^(3/8)`

In every method, blacklisted regions are set to 0 in the output.

## Example

```bash
maxatac normalize -i GM12878_RP20M.bw -n GM12878_minmax -o ./test --method min-max --max_percentile 99
```

### Outputs

| Filename                                                          | Description                                                                                 |
|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| `*_chromosome_min_max.txt` | The minimum and maximum values per chromosome.                                      |
| `*_genome_stats.txt`      | The minimum, maximum, median, and other statistics of the input file.               |
| `*_minmax01.bw`            | The output file that is to be used for training/prediction. This file has been min-max normalized.   |
| `*_RP20M.bw`               | The read-depth normalized signal track.                                                    |

## Required Arguments

### `-i`, `--signal`

The input bigWig file to be normalized.

### `-n`, `--name`, `--prefix`

The prefix string used to build the output filename. This can be any string.

## Optional Arguments

### `--blacklist_bw`

The path to the blacklist bigWig file. This file is used to remove all regions that are considered to have high technical noise. Default: `maxATAC hg38 blacklist bigWig file`.

### `-c`, `--chroms`, `--chromosomes`

The chromosomes that should be normalized. Only the chromosomes in this list will be written to the output file. The current default list of chromosomes are restricted to the human autosomal chromosomes:

```pre
chr1, chr2, chr3, chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr20, chr21, chr22
```

> Note: this argument MUST be specified in conjunction with `--genome` and `--chrom_sizes` if the input file was aligned to a genome build other than hg38.

### `--clip`

This flag determines whether to clip the values above the maximum value used in `min-max` normalization to the range 0 to 1 or to leave them as their real value. Default: `False`

> Note: if this flag is set, values above the maximum become 1 and values below the minimum become 0. 

### `-cs`, `--chrom_sizes`, `--chromosome_sizes`

The path to the chromosome sizes file. Default: `hg38.chrom.sizes` 

### `--genome`

The genome build that was used for alignment of the input file. It is used to resolve the default `--chrom_sizes` and `--blacklist_bw`, which are looked up in `~/opt/maxatac/data/<genome>/` (see [`maxatac data`](./data.md)). It can be given before or after the subcommand. Only hg38 has been tested extensively. Default: `hg38`

### `--loglevel`

The logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.

### `--max`

The maximum value for `min-max` normalization. Default: `None` (the maximum is calculated based on the ATAC-seq signal track; see the  `--max_percentile` argument).

> Note: this option is only used with `--method min-max` (it is ignored, with a warning, for the other methods), and it MUST be given together with `--min`.

### `--max_percentile`

The percentile value to use as the reported maximum value if the specified method is `min-max`. Default: `99` (consistent with ATAC-seq processing for the maxATAC models, where the 99th percentile value was used as the maximum value)

> Note: the specified value must be an integer and is ignored when `--min` and `--max` are given. 

### `--max_zooms`

The number of zoom levels that should be computed for the normalized bigWig file. Zoom levels are pre-computed summary statistics that enable fast zooming into/out of a genomic region in a bigWig file when a visualization tool (e.g., IGV, UCSC Genome Browser). Lower values of this parameter result in slower loading of bigWig files in visualization tools, while higher values of this parameter result in a large memory overhead. The range of potential parameter values is (0-10). Default: 1. 

> Note: if this argument is set to 0, the resulting bigWig files cannot be visualized using tools like IGV and the UCSC Genome Browser. Please see: https://github.com/deeptools/pyBigWig/blob/master/README.md for additional details.

### `--method`

The method to use for normalization: `min-max`, `arcsinh`, `log1p`, `sqrt`, `three_fourths`, or `three_eighths` (see above). Default: `min-max`

### `--min`

The minimum value for `min-max` normalization. Default: `None`

> Note: this option is only used with `--method min-max`, together with `--max`, and MUST be specified if `--max` is specified. If `--max` is not specified, the minimum is the lowest non-blacklisted value in the chosen chromosomes. 

### `-o`, `--output`, `--output_dir`

The path to the output directory. Default: `the current working directory`
