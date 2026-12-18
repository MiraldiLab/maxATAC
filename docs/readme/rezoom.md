# Rezoom

The `rezoom` function rewrites a bigWig file to include a different number of pre-computed zoom levels. This can be used to e.g., shrink a bigWig prediction or signal track (`--max_zooms 0` or `1`) or to make a bigWig with fewer zoom levels load faster in a genome browser (up to `10`). The signal values are copied unchanged, and missing values are written as `0`.

> Note: it is time-consuming to "inflate" (i.e., increase the number of zoom levels of) a bigWig file, as the zoom levels must be computed by pyBigWig. As a result, re-inflation of a bigWig file processed with `rezoom` may take up to 30 minutes.

## Examples

Below is an example command:

```bash
maxatac rezoom -i U2OS.bw --prefix U2OS_maxZooms_0 --max_zooms 0
```

## Outputs

| Filename         | Description                                                  |
|------------------|--------------------------------------------------------------|
| `<prefix>.bw`    | The input bigWig signal file, restricted to `--chromosomes` (if specified) and with `--max_zooms` zoom levels. |

## Required Arguments

### `-i`, `--input`

The path to an input bigWig file.

### `--max_zooms`

The number of zoom levels to compute for the output bigWig file. Zoom levels are pre-computed summary statistics that allow genome browsers (IGV, UCSC Genome Browser) zoom in and out of a region quickly. Fewer levels mean slower loading in browsers, while more levels mean larger files and more memory during writing. Valid range: `0`-`10` (other maxATAC-v2 commands default to `1`). Note: a value of `0` produces a bigWig that cannot be visualized in IGV or the UCSC Genome Browser. See the [pyBigWig README](https://github.com/deeptools/pyBigWig/blob/master/README.md) for further details.

### `--prefix`

The prefix string used to build the output filename. The extension `.bw` will be added to the filename.

## Optional Arguments

### `-c`, `--chroms`, `--chromosomes`

The chromosomes to write to the output file. Default: `human autosomal chromosomes (chr1-chr22)`

> Note: this argument MUST be specified in conjunction with both `--genome` and `--chrom_sizes` if the input file was aligned to a genome build other than hg38.

### `-cs`, `--chrom_sizes`

The path to a chromosome sizes file matching the specified genome build. Default: `hg38.chrom.sizes`

### `--genome`

The genome build corresponding to the input bigWig file. Default: `hg38`

### `-o`, `--output`, `--output_dir`

The path to the output directory. Default: `the current working directory`

### `--loglevel`

The logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`
