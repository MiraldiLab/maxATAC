# Benchmark

The `benchmark` function compares a prediction bigWig file against a gold standard at a chosen resolution (e.g., 200bp bins). It has two modes:

* **Binary benchmark (default):** precision-recall analysis (AUPRC) of the prediction against a **binary** gold standard (1 = TF bound, 0 = unbound). This works for both binary and quantitative predictions, since only the ranking of the prediction scores matters.
* **Quantitative benchmark (`--quant`):** regression metrics of the prediction against a **quantitative** gold standard (e.g. ChIP-seq signal on the same scale as the model's training targets). These include Mean Absolute Error (MAE) and the Pearson correlation, plus an observed-vs-predicted scatter plot. The Spearman correlation is reported only when `--whitelist_bw` restricts the benchmark to a domain (see [`--whitelist_bw`](#--whitelist_bw)).

## Examples

Binary benchmark (AUPRC):

```bash
maxatac benchmark --bw GM12878_CTCF_chr1.bw --gold_standard GM12878_CTCF_ENCODE_IDR.bw --chromosomes chr1 --bin_size 200 -n GM12878_CTCF
maxatac benchmark --bw primary.bw --alternative_prediction secondary.bw --prediction_combine_operation max --gold_standard GM12878_CTCF_ENCODE_IDR.bw --chromosomes chr1 --bin_size 200 -n GM12878_CTCF_combined
```

Random baselines for the peak-based benchmark (no prediction needed):

```bash
maxatac benchmark --peak_based --random --gold_standard GM12878_CTCF_ENCODE_IDR.bw --chromosomes chr1 --bin_size 200 -n GM12878_CTCF
```

Quantitative benchmark:

```bash
maxatac benchmark --quant --bw GM12878_CTCF_chr1.bw --gold_standard GM12878_CTCF_ENCODE_IDR.bw --quant_gold_standard GM12878_CTCF_signal.bw --chromosomes chr1 --bin_size 32 --agg mean -n GM12878_CTCF
```

## Outputs

Binary benchmark, per chromosome:

| Filename                                | Description                                                                                                                   |
|-----------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| `<prefix>_<chr>_<bin_size>bp_PRC.tsv`   | The precision, recall, and threshold for every point on the PR curve, with `AUPRC`, `Total_GoldStandard_Bins`, `Random_AUPRC`, `log2FC_AUPRC_Random_AUPRC`, and `Precision_at_10_Percent_Recall` columns |
| `<prefix>_<chr>_<bin_size>bp_PRC.png`   | The PR curve (only provided when `--plot` is specified)                                                                                                 |
| `<prefix>_<chr>_<bin_size>bp_random_UCPeR.tsv`| Only with `--random`, in place of the files above: `Random_AUPRC` and `Random_Precision_at_10_Percent_Recall` |

> With `--peak_based`, `_PRC.tsv` also has the `Total_GoldStandard_Peaks`, `Random_Precision_at_10_Percent_Recall`, and `log2FC_Precision_at_10_Percent_Recall_Random` columns. The `AUPRC` and `Random_AUPRC` columns then hold the peak-based area (AUPUCPR, Area Under Precision vs. Unique-Peak Recall) and its expected value for a random ranking.

Quantitative benchmark, per chromosome:

| Filename                                                   | Description                                                                                  |
|------------------------------------------------------------|----------------------------------------------------------------------------------------------|
| `<prefix>_<chr>_<bin_size>_quant_metrics.tsv`              | The table containing the `MAE`, `pearson`, and `pearson_pval` metrics, plus `spearman` and `spearman_pval` only when `--whitelist_bw` is specified |
| `<prefix>_<chr>_<bin_size>_quant_metrics_scatterPlot.png`  | The observed (x) vs. predicted (y) scatterplot with a best-fit line through the origin     |
| `<prefix>_<chr>_<bin_size>_quant_metrics_scatterPlot_df.tsv` | The per-bin table (`chrom`, `start`, `end`, `y_pred`, `y_obs`) used to generate the scatterplot      |
| `<prefix>_<chr>_<bin_size>_Slope_df.tsv`                   | The table containing the slope of the best-fit line (`Slope`)                                |

## Required Arguments

### `--bw, --bigwig, -bw`

The path to the prediction bigwig signal track file. *Any* bigWig signal track can be compared against a gold standard this way, not only maxATAC predictions. A bigWig file is not needed if the `--random` argument is specified.

### `--gold_standard`

The path to the gold standard bigWig file. This should be a binary signal track where:
* 1 corresponds to regions with TFBS (e.g., from ChIP-seq peaks)
* 0 corresponds to regions with *no* TFBS.

This option is required in both modes. If the `--quant` option is specified, it only supplies the chromosome lengths.

### `-n, --name, --prefix`

The output filename prefix to use (without extension). This string should not contain periods (".").

## Quantitative Benchmark Arguments

### `--quant`

A flag to specify that quantitative benchmarking should be done, generating quantitative metrics (MAE, Pearson, scatterplot, and Spearman with `--whitelist_bw`) instead of precision-recall analysis. Default: `False`

> Note: this option requires the `--quant_gold_standard` argument to be specified.

### `--quant_gold_standard`

The path to the quantitative gold standard bigWig file (e.g. ChIP-seq signal). It must be on the same scale as the model's training targets (see: [Quantitative vs. binary targets](./train.md#quantitative-vs-binary-targets)).

## Optional Arguments

### `--agg`

The method used to aggregate the single base-pair values into bins, applied to both the prediction and the gold standard(s). Options: `max`, `mean`, `min`, or `sum`. Default: `max` (the binary default)

> `mean` is usually more appropriate for quantitative tracks.

In the binary benchmark, a gold-standard bin is positive if its `max`, `mean`, or `min` value is greater than 0. With `sum`, the label is set by `--agg_threshold`, and the binned prediction is also divided by the bin size (except when two predictions are combined with `rank_max`).

> See the [pyBigWig documentation](https://github.com/deeptools/pyBigWig#compute-summary-information-on-a-range) for more details.

### `--agg_threshold`

The threshold for bin values to be set to `1.0` when  `--agg sum` is selected; all other bin values become `0.0`. It is available only for the binary benchmark. Default: `0.5`.

> The summed gold standard value is divided by the bin size and then converted to a binary label.

### `--alternative_prediction`

The path to an optional second prediction bigWig file to benchmark together with the primary prediction. This option works in both modes. Default: `none`

> Before metrics are computed, the binned values of both files are combined per bin (see `--prediction_combine_operation`). If only one file provides a value for a bin, that value is used. 

### `--bin_size`

The size of the bin to use for aggregating the single base-pair predictions. Default: `200` (the size used by the [ENCODE-DREAM in vivo TFBS Prediction Challenge](https://www.synapse.org/#!Synapse:syn6131484/wiki/402026)). 

> For quantitative benchmarking, `32` (the model resolution) is a natural choice.

### `--blacklist_bw`

The path to the blacklist bigWig signal track of regions that should be excluded. Default: `maxATAC hg38 blacklist bigWig file` (which contains regions that are specific to ATAC-seq)

### `-c, --chroms, --chromosomes`

The chromosomes on which predictions should be benchmarked. Default: `chr1 chr8` (the held-out test chromosomes)

### `--genome`

The genome build used for the input file. It is used to resolve the default `--blacklist_bw`, which is looked up in `~/opt/maxatac/data/<genome>/` (see [`maxatac data`](./data.md)). It can be given before or after the subcommand. Only hg38 has been tested extensively. Default: `hg38`

### `--loglevel`

The logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.

### `-o, --output_directory`

The path to the output directory. Default: `./benchmarking_results` (which is created in the current working directory) 

> Note: folder names in this path should not contain periods (".").

### `--peak_based`

This flag specifies that a precision-recall curve should be computed using gold-standard *peak membership* (a peak counts as recovered once any of its bins is predicted at or above the threshold) instead of per bin. A "peak" is a run of consecutive positive bins; each negative bin counts on its own. It is only available for binary benchmarking. Default: `False`

> Note: this option adds columns to the results (see [Outputs](#outputs)). 

### `--plot`

This flag specifies whether the PR curve should be plotted, thus generating a PNG file in addition to the TSV file of results. It is available only for binary benchmarking, as the quantitative benchmark always creates a scatterplot. Default: `False`

### `--prediction_combine_operation`

A flag that specifies how `--bw` and `--alternative_prediction` should be combined. Options are: `mean`, `max`, or `rank_max`. Default: `mean`

* `mean`, `max`: combine the values of bins where both files provide one.
* `rank_max` (binary benchmark only): convert each track to percentile ranks over all bins of the chromosome (zero and missing bins get 0), then take the higher of the two.
 > Use `rank_max` when the tracks are on different scales. The thresholds in the results then represent percentiles.

### `--random`

This flag specifies that only the random baselines of the peak-based benchmark should be computed from the gold standard, bin size, and blacklist/whitelist files. Thus, the prediction is not read. Default: `False`

> Note: this option must be specified with `--peak_based` and cannot be combined with `--quant`. 

### `--round_predictions`

The number of decimal places to which the binned prediction values should be rounded. This option is only available for binary benchmarking. Default: `9`

### `--whitelist_bw`

The path to a whitelist bigWig signal track of regions that should be included. It works in both modes. Default: `none`

> Note: when this option is specified, benchmarking is restricted to bins that overlap the whitelist track *and* that exclude the regions specified in the blacklist track. A bin is kept if the maximum value of the whitelist track in it is greater than 0, so the track should be a simple 0/1 peak track (the values are not used as weights). In the quantitative benchmark, the Spearman correlation (`spearman`, `spearman_pval`) is reported only when this option is specified.

**Making a whitelist from a BED or narrowPeak file.** The whitelist has to be a bigWig, so convert the peaks to a bedGraph with the value `1`, then to a bigWig. This requires `bedtools` and `bedGraphToBigWig`:

```bash
CHROM_SIZES=~/opt/maxatac/data/hg38/hg38.chrom.sizes

# keep the contigs that are in the chromosome sizes file, sort, merge overlapping peaks, set the value to 1
awk 'NR==FNR{ok[$1];next} $1 in ok' ${CHROM_SIZES} peaks.bed \
  | sort -k1,1 -k2,2n | bedtools merge -i - \
  | awk 'BEGIN{OFS="\t"} {print $1,$2,$3,1}' > whitelist.bedGraph

bedGraphToBigWig whitelist.bedGraph ${CHROM_SIZES} whitelist.bw
```

* Only columns 1-3 of the peak file are used, so narrowPeak files work as they are. Regions without an entry are excluded, so no `0` intervals are needed.
* The filtering and the merge are required: `bedGraphToBigWig` stops on contigs that are not in the chromosome sizes file and on overlapping intervals.
* The whitelist needs at least one region on every chromosome passed to `--chromosomes`.
* Do not build a whitelist from a signal track directly: every bin with a value above 0 would be kept, so call peaks first.

**Use case 1, binary benchmark: motif scanning restricted to ATAC-seq peak regions.** Evaluate the scores of a motif scan (or any other score track) only where the chromatin is accessible. The whitelist is the bigWig of the ATAC-seq peaks, and `--peak_based` reports the area under the precision vs. unique-peak recall curve (AUPUCPR) and the precision at 10% unique-peak recall:

```bash
maxatac benchmark --bw motif_scan_scores.bw --gold_standard GM12878_CTCF_ENCODE_IDR.bw --whitelist_bw GM12878_ATAC_peaks.bw --peak_based --chromosomes chr1 --bin_size 200 -n GM12878_CTCF_motif_in_ATAC_peaks
```

> To compare two methods, such as the motif scan and a maxATAC prediction, run both with the same `--whitelist_bw` so that they are evaluated on the same bins.

**Use case 2, quantitative benchmark: metrics within a domain.** Calculate the quantitative metrics only in a domain of interest, for example (a) the ATAC-seq peak regions or (b) the ChIP-seq peak regions of the TF. Each run reports `MAE`, `pearson`, and `spearman`. Over a whole chromosome most bins are background, so the Spearman correlation is only reported for these restricted runs. Run without `--whitelist_bw` for the whole-chromosome (genome-wide) comparison:

```bash
# (a) within the ATAC-seq peaks
maxatac benchmark --quant --bw GM12878_CTCF_chr1.bw --gold_standard GM12878_CTCF_ENCODE_IDR.bw --quant_gold_standard GM12878_CTCF_signal.bw --whitelist_bw GM12878_ATAC_peaks.bw --chromosomes chr1 --bin_size 32 --agg mean -n GM12878_CTCF_ATAC_domain

# (b) within the CTCF ChIP-seq peak collection
maxatac benchmark --quant --bw GM12878_CTCF_chr1.bw --gold_standard GM12878_CTCF_ENCODE_IDR.bw --quant_gold_standard GM12878_CTCF_signal.bw --whitelist_bw CTCF_ChIP_peaks.bw --chromosomes chr1 --bin_size 32 --agg mean -n CTCF_ChIP_domain
```
