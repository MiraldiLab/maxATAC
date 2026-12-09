# Variants

The `variants` function is intended for using a maxATAC model to predict TF binding in non-overlapping LD blocks. 
> *The function can perform whole-genome prediction, but has not been optimized for that yet.*

`maxatac variants` takes as input a BED file of variants and the nucleotide to use at that position. You must also provide the regions in which you want to make predictions. This function will then merge nearby ROI intervals (+/- 512bp) and create sliding windows (1024bp wide x 256bp step) along the ROI. Regions at the end of the interval will be trimmmed off if they are less than 1,024 bp long. 

## Example Command

```bash
maxatac variants -m ELF1_quant.h5 --signal GM12878_IS_slop20_RP20M_minmax01.bw -n GM12878_ELF1 -s hg38.2bit --chromosomes chr20 --variants_bed AD_risk_loci.bed
```

## Outputs

| Filename    | Description                                                     |
|-------------|-----------------------------------------------------------------|
| `<name>.bw` | Predicted TF binding with the variants applied, in 32 bp bins   |
| `<name>.bg` | The same values as a bedGraph text file                         |

Each prediction applies a single variant: a window that contains several variants is predicted once for each of them, and a window without a variant uses the reference sequence. Every 32 bp bin is the mean of all predictions covering it. With `-roi`, a merged region that touches the blacklist is dropped as a whole; without it, only the individual windows that touch the blacklist are dropped.

## Interpreting a Variant Effect

The effect of a variant is the difference in predicted signal between the alternate and the reference sequence. Run `variants` twice over the same regions, once with the reference allele and once with the alternate allele in column 4 of `--variants_bed`, and subtract the two output tracks. A [`maxatac predict`](./predict.md) track also uses the reference sequence, but its windows can start at different positions, so its difference from a `variants` track is not due to the variant alone.

## Required Arguments

### `-i`, `-bw`, `-signal`, `--signal`

The ATAC-seq bigWig signal track that will be used to make predictions of TF binding. 

### `-m, --model`

The trained maxATAC model that will be used to predict TF binding. This is a .h5 file produced from `maxatac train`. 

### `-n`, `--name`, `--prefix`

The output filename prefix to use.

### `--variants_bed`

The BED file of nucleotides to change. The first three columns should be the coordinates (i.e., standard BED columns) and the fourth column should be the nucleotide to use.

## Optional Arguments

### `--blacklist`

The path to a BED file with regions to be excluded from the specified genome build. Default: maxATAC-defined blacklist for `--genome`.

### `-c`, `-chroms`, `--chromosomes`

The chromosomes on which predictions should be made. Default: all human chromosomes (chr1-22, X, Y)

### `-cs`, `--chrom_sizes`, `-chromosome_sizes`

The path to a chromosome sizes file matching the specified genome build. This is used to generate the bigWig signal tracks. Default: hg38.chrom.sizes

### `--genome`

The genome build specified for this task (i.e. hg38). Used to resolve the default `--sequence`, `--blacklist` and `--chrom_sizes` arguments. Default: `hg38`

### `--loglevel`

The logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.

### `-o`, `--output`

The path to the output directory. Default: `./variants` (which is created in the current working directory)

### `-roi`

The BED file of intervals to use for prediction windows. Predictions will be limited to these specific regions. Only the first three columns of the file will be considered when making the prediction windows. Default: whole-genome prediction. 

### `-s`, `--sequence`

The path to the 2bit DNA sequence for the genome build of interest. Default: hg38.2bit

### `--step_size`

This option currently has no effect: the prediction windows always advance in steps of 256 bp.

