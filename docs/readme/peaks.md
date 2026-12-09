# Peaks

The `peaks` function takes a maxATAC-v2 prediction `.bw` signal track and calls intervals of TFBS whose score meets a calibrated threshold. These TFBS intervals are written as a BED file that can be visualized and used for downstream analysis.

The threshold is looked up in a calibration table written by [`maxatac threshold`](./threshold.md) (`<prefix>_cross_celltype.tsv`), which maps precision, recall and F1 values to prediction-score thresholds. For quantitative models the thresholds are on the predicted-signal scale, so the table must have been calibrated on predictions from the same (or an equivalently scaled) model. To call peaks on a maxATAC v1 (binary) prediction with its v1 table (`*_validationPerformance_vs_thresholdCalibration.tsv`), add `--model_version v1`.

`maxatac predict` runs this step automatically when a calibration table is available, with the same code at 32 bp bins: `maxatac peaks --bin_size 32` with the same table and cutoff writes the same peaks as its `<name>_peaks.bed`. `maxatac peaks` lets you re-call peaks with a different cutoff or bin size without re-predicting. Chromosomes requested with `-chromosomes` that are not in the bigwig are skipped with a warning.

## Example

```bash
maxatac peaks -i GM12878_CTCF.bw -o ./peaks -bin 32 -cutoff_file CTCF_cross_celltype.tsv -cutoff_type Precision -cutoff_value 0.7
```

## Output

`<prefix>_<bin_size>bp.bed`: bins with a max score ≥ the threshold, merged into intervals. Column 4 holds the max score of the merged bins.

## Required Arguments

### `-i, --input_bigwig`

The input maxATAC-v2 prediction bigwig file.

### `-cutoff_file, --cutoff_file`

The threshold calibration table written by `maxatac threshold`, provided as `~/opt/maxatac/data/models-v2/<TF>/<TF>_cross_celltype.tsv` for the distributed TF models. It maps each target metric value to the prediction score threshold that achieves it. With `--model_version v1`, use the v1 table in `~/opt/maxatac/data/models-v1/<TF>/`.

## Optional Arguments

### `-cutoff_type, --cutoff_type`

The metric whose calibration grid is used to pick the threshold (`Precision`, `Recall`, `F1`, or `Peak_Recall`, the fraction of unique ChIP-seq peaks recovered). `Peak_Recall` needs a table written by a `maxatac threshold` version that includes it. With `--model_version v1`, the choices are `Precision`, `Recall`, `F1` and `log2FC`. Default: `F1`.

### `--model_version`

The format of `--cutoff_file`: `v2` for maxATAC-v2 tables (`<TF>_cross_celltype.tsv`), or `v1` for maxATAC v1 tables (`<TF>_validationPerformance_vs_thresholdCalibration.tsv`). See [`predict`](./predict.md#--model_version) for how a v1 table is read. Default: `v2`.

### `-cutoff_value, --cutoff_value`

The cutoff value for the cutoff type provided; precision, recall, and F1-scores range 0-1. Example: `.7`. Optional for `F1`, where omitting it selects the threshold with the highest F1. Among the calibration rows whose *achieved* value is at least the requested value, the one closest to it is used (ties go to the higher F1-score); if no row reaches it, `peaks` stops with an error. See [`--model_version`](./predict.md#--model_version) for how a v1 table is read.

### `-n, --name, -prefix, --prefix`

The prefix to use for the output file name. Default: the input bigwig filename without `.bw`.

### `-bin, --bin_size`

The bin size (TFBS interval length) used for calling peaks. Default: `32` bp, the resolution of the maxATAC models.

### `-o, --output`

The path to the output directory to write the BED file. Default: `./peaks`

### `-c`, `--chroms`, `--chromosomes`, `-chromosomes`

The chromosomes to limit peak calling to, each over its whole length. Chromosomes that are not in the prediction bigWig are skipped with a warning. `all` means chr1-22; it does not include chrX or chrY. Default: autosomal chromosomes chr1-22.

### `--loglevel`

Logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.
