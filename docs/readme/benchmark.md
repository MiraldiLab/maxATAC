# Benchmark

The `benchmark` function can be used to calculate the Area Under the Precision-Recall Curve (**AUPRC**) for a bigWig file compared to a gold standard in bigWig format. The user must provide predictions in bigWig format and specify the resolution of the evaluation (e.g., 200bp).

## Example

```bash
maxatac benchmark --prediction GM12878_CTCF_chr1.bw --gold_standard GM12878_CTCF_ENCODE_IDR.bw --chromosomes chr1 --bin_size 200
```

## Required Arguments

### `--gold_standard`

The input gold standard bigWig file. This file needs to be a binary signal track where:
- 0 corresponds to positions with no TFBS.
- 1 corresponds to positions with TFBS (e.g., from ChIP-seq)

### `--prediction`

The input bigWig file of transcription factor binding predictions. This file can also be any bigWig signal track that you want to compare against a gold standard.

### `--prefix`

The prefix string used to build the output filename. Default: `maxatac_benchmark`

## Optional Arguments

### `--agg`

The method to use for aggregating the single base-pair predictions into larger bins. Options include `max`, `min`, and `mean`. Default: `max` score found in the window

> See the [pyBigWig documentation](https://github.com/deeptools/pyBigWig#compute-summary-information-on-a-range) for more details.

### `--bin_size`

The size of the bin to use for aggregating the single base-pair predictions. Default: `200`  (the size used by the [ENCODE-DREAM in vivo TFBS Prediction Challenge](https://www.synapse.org/#!Synapse:syn6131484/wiki/402026))

### `--blacklist_bw`

The path to the blacklist bigWig signal track of regions that should be excluded. Default: `hg38_maxatac_blacklist.bw` (which contains regions that are specific to ATAC-seq).

### `--chromosomes`

The chromosomes for which predictions should be benchmarked. Default: `chr1` (a held-out test chromosome).

### `--genome`

The genome build that was used for the prediction file. Default: `hg38`.

### `--loglevel`

The logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.

### `--output_directory`

The path to the output directory where results will be written. Default: `./prediction_results` (which is created within the current working directory)

### `--round_predictions`

A flag that sets the precision of the prediction signal track. Provide an integer that represents the number of floats before rounding. Currently, the predictions go from `0 - .0000000001`. Default: `9` (the limit of precision from TensorFlow)
