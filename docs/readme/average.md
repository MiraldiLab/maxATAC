# Average

The `average` function averages multiple bigWig files into a single bigWig file. Typical uses:

* Averaging replicate ATAC-seq signal tracks before prediction.
* Building the **null-model track** for quantitative benchmarking (i.e., `maxatac benchmark --quant_gs_null`). This is the average of the quantitative ChIP-seq gold standard tracks across all **training** cell types for a TF model.
* Averaging quantitative prediction tracks (e.g., across models or replicates).

## Example

An example command using required flags:

```bash
maxatac average -i *.bw -n IMR-90
```

Building a per-TF null model from quantitative ChIP-seq tracks, rounded to 2 decimals:

```bash
maxatac average --quant --decimal_points 2 -i CTCF_*_signal.bw -n CTCF_signal_all_celltypes_avg
```

## Required Arguments

### `-i`

The input bigWig files. You can use a `*.bw` wildcard to make a list of bigWig files as input or provide the path to each file.

### `-n`, `--name`, `--prefix`

The output filename prefix to use. The extension `.bw` will be added to the filename.

## Optional Arguments

### `-c`, `--chroms`, `--chromosomes`

The chromosomes that will be averaged together and written to output. Only the chromosomes in this list will be written to the output file. The current default list of chromosomes are restricted to the human autosomal chromosomes:

```bash
chr1 chr2 chr3 chr4 chr5 chr6 chr7 chr8 chr9 chr10 chr11 chr12 chr13 chr14 chr15 chr16 chr17 chr18 chr19 chr20 chr21 chr22
```

### `-cs`, `--chrom_sizes`, `--chromosome_sizes`

The path to the chromosome sizes file for the reference genome used during alignment. Default: `hg38.chrom.sizes`.

### `--decimal_points`

The number of decimals to round to when `--quant` is set. Default: `2`

### `--genome`

The genome build that was used for the prediction file. It is used to resolve the default `--chrom_sizes`, which are looked up in `~/opt/maxatac/data/<genome>/` (see [`maxatac data`](./data.md)). It can be given before or after the subcommand. Only hg38 has been tested extensively. Default: `hg38`

### `--loglevel`

The logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.

### `--max_zooms`

The number of zoom levels to compute for the averaged bigWig file. Zoom levels are pre-computed summary statistics that let genome browsers (IGV, UCSC Genome Browser) zoom in and out of a region quickly; fewer levels mean slower loading in browsers, more levels mean more memory during writing. Valid range: `0`-`10`. Default: `1`. 

> Note: a value of `0` produces a bigWig file that cannot be visualized in IGV or the UCSC Genome Browser. See the [pyBigWig README](https://github.com/deeptools/pyBigWig/blob/master/README.md) for details.

### `-o`, `--output`, `--output_dir`

The path to the output directory. Default: `the current working directory`

### `-q`, `--quant`

A flag to round the averaged values to `--decimal_points` decimals. This argument is intended for quantitative prediction or ChIP-seq signal tracks, where full float precision inflates the output bigWig without adding information. Default: `False` (no rounding)
