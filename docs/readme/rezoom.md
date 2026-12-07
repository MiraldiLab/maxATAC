# Rezoom

The `rezoom` function rewrites a bigWig file with a different number of pre-computed zoom levels, for example to shrink a prediction or signal track (`--max_zooms 0` or `1`) or to make one load faster in a genome browser (up to `10`). The signal values are copied unchanged; missing values are written as `0`.

## Examples

Example command using only required flags:

```bash
maxatac rezoom -i U2OS.bw --prefix U2OS_maxZooms_0 --max_zooms 0
```

Example command using required and optional flags:

```bash
maxatac rezoom -i U2OS.bw --prefix U2OS_maxZooms_0 --max_zooms 0 -o ./test_rezoom --genome hg38 -c chr1 --chrom_sizes hg38.chrom.sizes
```

## Outputs

| Filename         | Description                                                  |
|------------------|--------------------------------------------------------------|
| `<prefix>.bw`    | The input bigWig, restricted to `--chromosomes`, with `--max_zooms` zoom levels |

## Required Arguments

### `-i`, `--input`

The path to the input bigWig file.

### `--prefix`

The output filename, without extension. `.bw` is added.

### `--max_zooms`

The number of zoom levels to compute for the output bigWig file. Zoom levels are pre-computed summary statistics that let genome browsers (IGV, UCSC Genome Browser) zoom in and out of a region quickly; fewer levels mean slower loading in browsers, more levels mean larger files and more memory during writing. Valid range: `0`-`10` (other quant-maxATAC commands default to `1`). Note: a value of `0` produces a bigWig that is not compatible with other bigWig tools (e.g. deepTools) and cannot be visualized in IGV or the UCSC Genome Browser. See the [pyBigWig README](https://github.com/deeptools/pyBigWig/blob/master/README.md) for details.

## Optional Arguments

### `-c`, `--chroms`, `--chromosomes`

The chromosomes to write to the output file. Default: the human autosomes `chr1`-`chr22`.

Note: for a genome build other than hg38, set this together with `--genome` and `--chrom_sizes`.

### `-cs`, `--chrom_sizes`

The chromosome sizes file of the genome build the input was aligned to. Default: the chromosome sizes of `--genome` installed by [`maxatac data`](./data.md).

### `--genome`

The genome build the input was aligned to, used to find the default `--chrom_sizes`. Default: `hg38`.

### `-o`, `--output`, `--output_dir`

The output directory. Default: the current working directory.

### `--loglevel`

Logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.
