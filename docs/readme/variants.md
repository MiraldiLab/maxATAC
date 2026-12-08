# Variants

The `variants` function is intended for using a maxATAC model to predict TF binding in non-overlapping LD blocks. 
> *The function can perform whole-genome prediction, but has not been optimized for that yet.*

`maxatac variants` takes as input a BED file of variants and the nucleotide to use at that position. You must also provide the regions in which you want to make predictions. This function will then merge nearby ROI intervals (+/- 512bp) and create sliding windows (1024bp wide x 256bp step) along the ROI. Regions at the end of the interval will be trimmmed off if they are less than 1,024 bp long. 

## Example Command

```bash
maxatac variants -m ELF1_quant.h5 --signal GM12878_IS_slop20_RP20M_minmax01.bw -n GM12878_ELF1 -s hg38.2bit --chromosomes chr20 --variants_bed AD_risk_loci.bed
```

## Required Arguments

### `--genome`

The genome build specified for this task (i.e. hg38). 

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

The path to a bigWig file with regions to be excluded from the specified genome build. Default: maxATAC-defined hg38 blacklist.

### `-c`, `-chroms`, `--chromosomes`

The chromosomes on which predictions should be made. Default: all human chromosomes (chr1-22, X, Y)

### `-cs`, `--chrom_sizes`, `--chromosome_sizes`

The path to a chromosome sizes file matching the specified genome build. This is used to generate the bigWig signal tracks. Default: hg38.chrom.sizes

### `--loglevel`

Logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.

### `-o`, `--output_dir`

The path to the output directory. Default: `./variants` (which is created in the current working directory)

### `-roi`

The BED file of intervals to use for prediction windows. Predictions will be limited to these specific regions. Only the first three columns of the file will be considered when making the prediction windows. Default: whole-genome prediction. 

### `-s`, `--sequence`

The path to the 2bit DNA sequence for the genome build of interest. Default: hg38.2bit

### `-step_size`

The number of base pairs to overlap the 1024bp regions during prediction. This should be in multiples of 256. Default: 256

