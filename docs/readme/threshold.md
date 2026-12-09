# Threshold

The `threshold` function calibrates prediction-score thresholds for a model against binary gold standards and writes the **threshold calibration table** (`<prefix>_cross_celltype.tsv`) that [`maxatac predict`](./predict.md) and [`maxatac peaks`](./peaks.md) use to turn a requested precision, recall, or F1-score into a cutoff on the prediction track.

Because quantitative models output predicted ChIP-seq signal rather than probabilities, the calibrated thresholds are on the predicted-signal scale of the model used. A table must therefore be generated from predictions of the model (or an equivalently scaled model) to which the thresholds will be applied. The tables distributed with the maxATAC-v2 models live in `~/opt/maxatac/data/models-v2/<TF>/` and are downloaded as part of the maxATAC data repository when `maxatac data` is called.

`maxatac threshold` writes tables in the maxATAC-v2 format. These tables are read by `maxatac predict` and `maxatac peaks` with the default argument: `--model_version v2`. The maxATAC-v1 tables (`<TF>_validationPerformance_vs_thresholdCalibration.tsv` in `models-v1/<TF>/`) come with the v1 models and are read with `--model_version v1`.

> Note: `maxatac threshold` no longer generates maxATAC-v1-style calibration tables.

## Approach

For every cell type listed in the meta file:

1. The prediction bigWig and the binary gold standard bigWig signal tracks are binned at `--bin_size` (max per bin) on the single held-out chromosome given by `--chromosomes`, excluding blacklisted bins.
2. A precision-recall curve is computed from the binned prediction scores against the binned gold standard. This yields, for every threshold, the precision, recall, F1, and log2(precision / random precision) **actually achieved at that threshold**.
3. A threshold is dropped when a lower threshold reaches the same or a higher precision, because that lower threshold also has at least the recall (and Peak_Recall; see below for further details). On the kept rows, precision rises and recall falls as the threshold increases, and every row is a real threshold with the metrics it achieves. No value is carried over from another threshold. The final point of a precision-recall curve (Precision = 1, Recall = 0) belongs to no threshold and is not included, so a precision of 1 only appears if some threshold really reaches it.
4. Along with the bin-level "Recall", a peak-level **Peak_Recall** is computed per kept threshold. Peak_Recall is defined as the fraction of unique ChIP-seq peaks with at least one non-blacklisted bin whose prediction is ≥ the threshold. Peaks are the unique intervals of the optional `ChIP_peaks` BED file, or runs of consecutive gold-standard bins when it is not given. Fully blacklisted peaks are not counted.
5. The curve is re-binned on a 0.01 grid of Precision, Recall, and Peak_Recall values, keeping the highest-F1 row in each bin.

The per-cell-type grids are then combined into the cross-cell-type table:

* Each cell type's grid is first extended to every bin from 0.00 to 1.00, so that all cell types cover the same bins. Bins between two values the curve reaches are linearly interpolated. Bins beyond the curve's range repeat its nearest real row, so their `Precision`/`Recall` columns show what the cell type actually reaches, not the bin value.
* Per bin, the median `Precision`, `Recall`, `Threshold`, and `Peak_Recall` across cell types is taken (only these per-threshold values are aggregated, never raw signal), and the F1-score is recomputed from the median precision and recall. A row therefore describes a typical cell type, not one particular cell type.
* The F1 grid is built from the Recall table by re-binning its rows on F1.

The `predict`/`peaks` functions look up a threshold by the **achieved** value of the requested metric, not by the bin label. Among the rows of `--cutoff_type` whose achieved `Precision`, `Recall`, `F1`, or `Peak_Recall` is ≥ `--cutoff_value`, the one closest to the request is used (ties go to the higher F1-score). If no row reaches the value, they stop with an error naming the highest value the table reaches. With `--cutoff_type F1` and no `--cutoff_value` specified, the max-F1 row is used.

## Meta File

A tab-separated file with one row per cell type:

| Column Name    | Description                                                                                          |
| -------------- | ---------------------------------------------------------------------------------------------------- |
| `Prediction`   | The path to the prediction bigWig signal track for this cell type (from `maxatac predict`, quantitative or binary)    |
| `Binding_File` | The path to the binary gold standard bigWig signal track for this cell type (1 = TF bound, 0 = unbound)               |
| `ChIP_peaks`   | *(Optional)* The path to a ChIP-seq peak BED file for this cell type, defining the unique peaks counted by `Peak_Recall`. If the column is missing or a cell is empty, runs of consecutive gold-standard bins are used as peaks. Peaks less than one bin apart then merge. |

Additional columns (e.g. `Cell_Line`, `TF`) are ignored. An example command is shown below:

> Use validation cell types and a chromosome that were not used to train the model.

## Example

```bash
maxatac threshold --prefix CTCF --meta_file CTCF_threshold_meta.tsv --chromosomes chr2 --bin_size 200 --output ./threshold
```

## Outputs

| Filename                                            | Description                                                                                                              |
|-----------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|
| `<prefix>_cross_celltype.tsv`                       | The calibration table used by the `predict`/`peaks` functions. Columns: `Metric` (`Precision`, `Recall`, `F1`, or `Peak_Recall`), `Bin` (position on the 0.01 grid of that metric), `Precision`, `Recall`, `Threshold`, `F1`, `Peak_Recall` (fraction of unique ChIP-seq peaks recovered at that threshold). The `Precision`/`Recall`/`F1`/`Peak_Recall` columns are the values achieved at `Threshold`; past the range a curve reaches, they can be lower than `Bin`. |
| `<prediction basename>.tsv`                         | The same table for each individual cell type in the meta file.                                                            |
| `<prefix>_peak_recovery.tsv`                        | Per cell type, the peak source, number of unique peaks, and `Peak_Recall` at that cell type's own max-F1 threshold and at the cross-cell-type max-F1 threshold |
| `*_validationPerformance_vs_thresholdCalibration.png` | The precision, recall, F1-score, and fraction of unique peaks recovered vs. threshold for every cell type, with the cross-cell-type median in black |

## Required Arguments

### `--meta_file`

The path to a meta file formatted as above.

### `--prefix`

The output filename prefix. For the distributed models, this should be the TF name, so that `maxatac predict -tf <TF>` can find `<TF>_cross_celltype.tsv` in `~/opt/maxatac/data/models-v2/<TF>/`.

## Optional Arguments

### `--bin_size`

The bin size (bp) at which predictions and gold standards are compared. Default: `200`

### `--blacklist_bed`

The path to a blacklist BED file of regions to exclude, used to count the non-blacklisted bins. Default: the `.bed` file with the same basename as `--blacklist_bw`, in the same directory.

### `--blacklist_bw`

The path to a blacklist bigWig signal file of regions to exclude. Unless `--blacklist_bed` is given, a BED file with the same basename must be in the same directory. Default: the maxATAC-defined blacklist for hg38.

### `--chromosomes`

The single held-out chromosome used to calibrate the thresholds. Exactly one chromosome must be given; `threshold` exits with an error otherwise. Default: `chr2`.

### `--chrom_sizes`

The path to a chromosome sizes file. Default: hg38.chrom.sizes.

### `--genome`

The reference genome build. It is used to resolve the default `--chrom_sizes` and `--blacklist_bw`, which are looked up in `~/opt/maxatac/data/<genome>/` (see [`maxatac data`](./data.md)). It can be given before or after the subcommand. Only hg38 has been tested extensively. Default: `hg38`

### `--loglevel`

The logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.

### `--output`

The path to the output directory. Default: `./threshold` (which is created in the current working directory)
