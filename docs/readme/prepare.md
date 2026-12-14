# Prepare

The `prepare` function will convert a BAM file to Tn5 cut sites that are smoothed with a specific slop size. The files are converted to bigWig signal tracks and then normalized (with min-max normalization by default). The `maxatac prepare` function requires `samtools`, `bedtools`, `pigz`, and `bedGraphToBigWig` to be installed on your `$PATH` to run.

> Note: ATAC-seq inputs are prepared identically for quantitative and binary models. The `*_minmax01.bw` output file is the signal track used by `maxatac predict` and should be specified in the `ATAC_Signal_File` column in the `maxatac train` meta file (see: [`maxatac train`](./train.md)).

## Examples

### For bulk ATAC-seq:
```bash
maxatac prepare -i GM12878.bam -o ./output -prefix GM12878
```

### For pseudobulk scATAC-seq:
```bash
maxatac prepare -i GM12878_scatac_1M.tsv -o ./output -prefix GM12878
```

### Outputs

There are multiple outputs from the `prepare` function. The outputs are shown below with brief descriptions.

For an example bulk ATAC-seq input file with the output filename `-prefix GM12878_bulk`, using 99th-percentile min-max normalization and a slop size of 20:

| Filename                                                          | Description                                                                                 |
|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| GM12878_bulk_final.bam                                       | The sorted and deduplicated BAM file. This file is also filtered to include only the alignments corresponding to the autosomal chromosomes. |
| GM12878_bulk_final.bam.bai                                       | The index file corresponding to the generated BAM file (with suffix `*final.bam`).          |
| GM12878_bulk_IS_slop20_RP20M_minmax01_chromosome_min_max.txt | The minimum and maximum values per chromosome.                                      |
| GM12878_bulk_IS_slop20_RP20M_minmax01_genome_stats.txt       | The minimum, maximum, median, and other statistics on the input file.                                 |
| GM12878_bulk_IS_slop20_RP20M_minmax01.bw                     | The output file that is to be used for training/prediction. This file has been min-max normalized.   |
| GM12878_bulk_IS_slop20_RP20M.bw                              | The read-depth normalized signal track.                                                    |
| GM12878_bulk_IS_slop20.bed.gz                                | The compressed BED file of individual cut sites that have been corrected for the Tn5 shift *and* extended by 20bp on both sides. |
| GM12878_bulk_IS.bed.gz                                | The compressed BED file of individual cut sites that have been corrected for the Tn5 shift. |

For an example pseudobulk scATAC-seq input file with the output filename `-prefix GM12878_scatac_1M`, using 99th-percentile min-max normalization and a slop size of 20:

| Filename                                                          | Description                                                                                 |
|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
  | GM12878_scatac_1M_IS_slop20_RP20M_minmax01_chromosome_min_max.txt | The minimum and maximum values per chromosome.                                      |
| GM12878_scatac_1M_IS_slop20_RP20M_minmax01_genome_stats.txt       | The minimum, maximum, median, and other statistics on the input file.                                  |
| GM12878_scatac_1M_IS_slop20_RP20M_minmax01.bw                     | The output file that is to be used for prediction. This file has been min-max normalized.   |
| GM12878_scatac_1M_IS_slop20_RP20M.bw                              | The read-depth normalized signal track.                                                    |
| GM12878_scatac_1M_IS_slop20.bed.gz                                | The compressed BED file of individual cut sites that have been corrected for the Tn5 shift *and* extended by 20bp on both sides. |

Descriptions of filename parts:

* `IS` : Insertion sites
* `slop20`: Slop size of 20
* `RP20M`: Read-depth normalized to 20,000,000 reads
* `minmax01`: Min-max normalized, using the 99th percentile of the non-zero signal as the maximum. The values are not clipped, so signal above that percentile is greater than 1.

## Required Arguments

### `-i`, `--input`

The input file to be processed. This file can have one of two extension types:

* `.bam`: A bulk ATAC-seq BAM file.
* `.tsv`: A scATAC-seq fragments file (e.g., from 10X). Must end in `.tsv` or `.tsv.gz`.

### `-n`, `-name`, `--prefix`, `-prefix`

The prefix string used to build the output filename.

### `-o`, `--output`

The path to the output directory. 

## Optional Arguments

> The default values for the optional arguments are based on the testing performed in the maxATAC-v1 publication. See the [Methods](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010863#sec011) of the maxATAC-v1 publication for a detailed explanation of each parameter choice.

### `--blacklist`

The path to the blacklist BED file. Default: `maxATAC hg38 blacklist BED file`.

### `-c`, `-chroms`, `--chromosomes`

The chromosomes to use for the final output. Only the chromosomes in this list will be written to the output file. The current default list of chromosomes are restricted to the human autosomal chromosomes:

```pre
chr1, chr2, chr3, chr4, chr5, chr6, chr7, chr8, chr9, chr10, chr11, chr12, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr20, chr21, chr22
```

### `-cs`, `--chrom_sizes`, `--chromosome_sizes`

The path to the chromosome sizes file for the reference genome used during alignment. Default: `hg38.chrom.sizes`.

### `--genome`

The genome build used for the input file. It is used to resolve the default `--chrom_sizes` and `--blacklist`, which are looked up in `~/opt/maxatac/data/<genome>/` (see [`maxatac data`](./data.md)). It can be given before or after the subcommand. Only hg38 has been tested extensively. Default: `hg38`

### `--loglevel`

The logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.

### `--max_zooms`

The number of zoom levels to compute for the normalized output bigWig file. Zoom levels are pre-computed summary statistics that let genome browsers (IGV, UCSC Genome Browser) zoom in and out of a region quickly; fewer levels mean slower loading in browsers, more levels mean more memory during writing. Valid range: `0`-`10`. Default: `1`. 

> Note: a value of `0` produces a bigWig file that cannot be visualized in IGV or the UCSC Genome Browser. See the [pyBigWig README](https://github.com/deeptools/pyBigWig/blob/master/README.md) for details.

### `-rpm`, `--rpm_factor`

The Reads Per Million (RPM) factor used for read-depth normalization of the signal file. Default: `20000000`

> Note: most groups use RPM and therefore 1,000,000 as a scaling factor, but maxATAC uses RP20M and therefore 20,000,000 because it is approximately the median sequencing depth of the ATAC-seq data used for training. Changing from the default (20000000) is not problematic for maxATAC prediction, as this track is only used for visualization. Predictions are made on a min-max-like normalized signal track, which is also an output from `maxatac prepare`. 

### `-skip_dedup`, `--skip_deduplication`

A flag to **skip** deduplication for an already-deduplicated BAM file. This speeds up processing. Default: `False` (deduplication is performed)

> Note: it is important to remove PCR duplicates from your ATAC-seq data. Only set this flag if you are sure that the input BAM file has already been deduplicated.
 
### `-slop`, `--slop`

The slop size used to smooth sparse Tn5 cut sites' signal. Each Tn5 cut site will be extended +/- the slop size (in bp). Default: `20bp`

> Note: because maxATAC models were trained using slop size of 20bp (a value that approximates the size of the Tn5 transposase enzyme), **this parameter should not be changed from the default (20bp) when using the published models**. 

### `-t`, `-threads`

The number of threads to use. Default: `the available CPU count`
