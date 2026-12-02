# Rezooms

The `rezooms` function sets the number of pre-computed zoom levels in a bigWig file.

## Example

Example command using only required flags:

```bash
maxatac rezoom -i U2OS.bw --prefix U20S_maxZooms_0 -max_zooms 0
```
Example command using required and optional flags:

```bash
maxatac average -i U2OS.bw --prefix U20S_maxZooms_0 --max_zooms 0  -o ./test_rezoom --genome hg38 -c chr1 --chrom_sizes hg38.chrom.sizes
```

## Required Arguments

### `-i`

The path to an input bigwig file. 

### `--prefix`

The prefix string used to build the output filename. The extension `.bw` will be added to the filename.

### `--max_zooms`
The number of zoom levels that should be computed for the averaged bigWig file. Zoom levels are pre-computed summary statistics that enable fast zooming into/out of a genomic region in a bigWig file when a visualization tool (e.g., IGV, UCSC Genome Browser). Lower values of this parameter result in slower loading of bigWig files in visualization tools, while higher values of this parameter result in a large memory overhead. The range of potential parameter values is (0-10). Default: 1. Note: if this argument is set to 0, the resulting bigWig files are NOT compatible with other bigWig tools (e.g., deepTools) and cannot be visualized using tools like IGV and the UCSC Genome Browser. Please see: https://github.com/deeptools/pyBigWig/blob/master/README.md for additional details.

## Optional Arguments

### `-c`, `--chroms`, `--chromosomes`

The chromosomes that should be written to the output file. The current default list of chromosomes are restricted to the human autosomal chromosomes:

```bash
chr1 chr2 chr3 chr4 chr5 chr6 chr7 chr8 chr9 chr10 chr11 chr12 chr13 chr14 chr15 chr16 chr17 chr18 chr19 chr20 chr21 chr22
```

Note: this argument MUST be specified in conjunction with `--genome` and `--chrom_sizes` if the input file was aligned to a genome build other than hg38.

### `-cs`, `--chrom_sizes`

The chromosome sizes file for the reference genome used during alignment. The current default is set for hg38. 
Note: this argument MUST be specified in conjunction with `--genome` and `--chromosomes` if the input file was aligned to a genome build other than hg38.

### `--genome`

The genome build that was used for alignment of the input file. Default: hg38. 
Note: this argument MUST be specified in conjunction with `--chromosomes` and `--chrom_sizes` if the input file was aligned to a genome build other than hg38.

### `--loglevel`

Set the logging level. Currently, the only working logging level is `ERROR`.

### `-o`, `--output`, `--output_dir`

The path to the output directory. If an output directory path is not supplied, the file will be created in the current working directory.
