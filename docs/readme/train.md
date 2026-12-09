# Train

The `train` function will train a maxATAC-v2 model using the supplied ATAC-seq and ChIP-seq inputs. The inputs are organized by a tab-delimited meta file described below:

| Column Name        | Description                                                                                                                                         |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Cell_Line`        | The sample cell type                                                                                                                                |
| `TF`               | The gene symbol for the TF                                                                                                                          |
| `ATAC_Signal_File` | The path to the maxATAC-normalized ATAC-seq bigWig signal track (with the`*_minmax01.bw` extension from `maxatac prepare`)                          |
| `Binding_File`     | The path to the ChIP-seq bigWig signal track used as the training target. **`--quant` models:** use a quantitative ChIP-seq signal track. **Binary models** use a 0/1 peak track. |
| `ATAC_Peaks`       | The path to the ATAC-seq peak BED file                                                                                                              |
| `CHIP_Peaks`       | The path to the ChIP-seq peak BED file                                                                                                              |
| `Train_Test_Label` | The `Train` or `Test` label. `Train` means that the model will utilize the data from this cell type during model training. `Test` means that the model will NOT use this data during model training. |

<!-- TODO: state the ChIP-seq track type/units used for the released quant models (e.g. MACS2 fold-enrichment,
RP20M, `maxatac normalize --method ...`) and the --target_scale_factor they were trained with. -->

> **Note: maxATAC was built with version 2.5.0 of tensorflow -- newer versions of tensorflow may not be compatible. Therefore, if you experience errors in running `train`, check the version of tensorflow installed in your environment.**

## Approach

The meta file described above is used to locate all input files for the training datasets.

General Steps:

1) Initialize the training regions of interest pools.
2) Initialize a `Keras.Sequence` object. Each sequence object is specific for training or prediction. The object will then create random batches of Regions Of Interest (**ROI**) from the input ROI pool with the correct ATAC-seq and ChIP-seq signals.
3) Fit the model for the specified # of epochs
4) Select the best epoch and save the results of training.

### Quantitative vs. binary targets

Every 1,024 bp training example is split into 32 bins of 32 bp each. The per-bin target depends on the model type:

* **`--quant` (quantitative model):** the target is the *mean* ChIP-seq signal of `Binding_File` across the 32 bp, multiplied by `--target_scale_factor`. The model uses a `softplus` output layer and a regression loss (`--loss`, default `mse`). Predictions are therefore on the same (scaled) units as the ChIP-seq targets.
* **Binary model (default):** the target is `1` if more than half of the 32 bp overlap a ChIP-seq peak in `Binding_File` (the fraction is `BINARY_TARGET_MIN_PEAK_FRACTION = 0.5` in `maxatac/utilities/constants.py`; `Binding_File` must be a 0/1 peak track), else `0`. The model uses a `sigmoid` output layer and cross-entropy loss (maxATAC v1 behaviour).

### Model selection

* **`--quant`:** the epoch with the lowest validation loss is found first; among that epoch and later epochs, the one with the smallest `|train_loss - val_loss| / max(train_loss, val_loss)` is selected (which guards against overfitting of epochs). The training history plot (`<prefix>_model_loss_mse_coeff.png`) shows loss, R² (`coeff_determination`), Pearson correlation, and Spearman correlation per epoch.
* **Binary:** the epoch with the maximum validation dice coefficient is selected, and `<prefix>_model_dice_acc.png` is generated.

The path of the selected model is written to `best_epoch.txt` in the output directory.

### Training, validation, and test data splits

![maxATAC Training Approach Overview](../figs/example_training_schematic.svg)

1) For each TF model, all ATAC-seq and ChIP-seq peaks are pooled into training, validation, and test groups.
2) Each model is trained on 100 batches of 1,000 examples per epoch. Each batch is composed of randomly chosen peaks that are then randomly assigned to cell types.
   
> Training on ATAC-seq and ChIP-seq peaks is considered "peak-centric" training, while training on multiple cell types per batch with randomly assigned peaks is called "pan-cell" training.

3) For every TF model, one cell type and two chromosomes are held out for independent testing.

## Examples

Quantitative (maxATAC-v2-style) model:

```bash
maxatac train --quant --loss mse --target_scale_factor 1 --sequence hg38.2bit --meta_file CTCF_meta.tsv --output ./CTCF_quant --prefix CTCF_quant --shuffle_cell_type
```

Binary (maxATAC-v1-style) model:

```bash
maxatac train --arch DCNN_V2 --sequence hg38.2bit --meta_file CTCF_meta.tsv --output ./CTCF_DCNN --prefix CTCF_DCNN --shuffle_cell_type
```

## Required Arguments

### `--meta_file`

TThe path to the meta file that describes the training data available (described above).

## Optional Arguments

### `--arch`

The architecture to use for the neural network. Default: `DCNN_V2` (the only option currently supported)

### `--batches`

The number of training batches per epoch. Default: `100`

### `--batch_size`

The number of examples to use per training batch. Default: `1000`

### `--blacklist`

The BED file of regions that should be excluded from the training/validation ROI pools. Default: maxATAC-defined blacklist for `--genome`.

### `--chroms`

The list of chromosomes that should be used, which includes the training and validation chromosomes. Default: ```["chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr9", "chr10", "chr11", "chr12", "chr13", "chr14", "chr15", "chr16", "chr17", "chr18", "chr19", "chr20", "chr21", "chr22"]```

### `--chrom_sizes`

The path to a chromosome sizes file matching the specified genome build. Default: chromosome sizes for `--genome`.

### `--dense`

A flag to specify whether a dense layer should be used at the end of the neural network. Default: `False`

### `--epochs`

The number of epochs for which the model should be trained. Default: `100`

### `--genome`

The genome build specified for this task (i.e. hg38). Used to resolve the default `--sequence`, `--blacklist` and `--chrom_sizes` arguments. Default: `hg38`

### `--loglevel`

The logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.

### `--loss`

The loss function. Binary models only support `cross_entropy`. Quantitative models accept one of: `mse`, `pearsonr_mse`, `pearsonr_poisson`, `poisson`, `multinomialnll`, `multinomialnll_mse`, `multinomialnll_mse_reg`, `basenjipearsonr`, `r2`, `multinomialnll_mse_bpnet`, `poissonnll`, `kl_divergence`, `cauchy_lf` (see `maxatac/utilities/losses.py`). Default: `cross_entropy` for binary models, `poissonnll` for `--quant` models. A quantitative loss without `--quant` (or vice versa) is rejected and will cause an error.

> Note: only the `mse` and `poissonnll` losses have been extensively tested for the maxATAC-v2 publication.

### `--max_queue_size`

The maximum number of batches queued by the data-generator workers. Default: `2 * --threads`

### `--multiprocessing`

A flag to specify whether multiprocessing workers should be used for the data generators (`tf.keras` `OrderedEnqueuer`). Default: `False`

### `--output`

The path to the output directory where results should be saved. Default: `./training_results` (which is created in the current working directory)

### `--output_activation`

The activation function of the output layer (any Keras activation name). Default: `sigmoid` for binary models, `softplus` for `--quant` models. 

> No other options were evaluated for the maxATAC publications; test at your own risk.

### `--prefix`

The prefix used to build the output filenames (model `.h5` files, logs, and plots). Default: `maxatac_model`

### `--quant`

A flag to specify quantitative model training (see [Quantitative vs. binary targets](#quantitative-vs-binary-targets)). Without this flag, a binary model is trained. Default: `False`

### `--plot`

A flag to specify whether the model structure and training history should be plotted. Default: `True`

### `--rand_ratio`

The proportion of random regions to use per training and validation batch. This corresponds to the number of regions that are randomly selected from the genome as opposed to being created based on ATAC-seq or ChIP-seq peaks. Default: `0`

### `--rev_comp`

A flag that specifies the use of the reverse complement sequence in addition to the reference sequence for training. Default: `False`

### `--save_roi`

A flag to specify whether the training and validation ROI pools (and their statistics) should be written to the output directory. Default: `False`

### `--seed`

The seed to use for the model to ensure reproducibility. Default: `random.randint(1, 99999)`

### `--sequence`

The path to the 2bit DNA sequence for the genome build of interest. Default: the `.2bit` file for `--genome` installed by `maxatac data`.

### `--shuffle_cell_type`

A flag that specifies whether training ROI cell type labels should be shuffled. This is related to "pan-cell" training, as described in the maxATAC manuscript. Default: `True`

### `--target_scale_factor`

The multiplier applied to the per-bin mean ChIP-seq signal used as the training target (for `--quant` models only). Predictions are produced on the same scaled units, so any quantitative gold standard signal file used with [`maxatac benchmark --quant`](./benchmark.md) must be scaled identically. Default: `1`

### `--tchroms`

The list of chromosomes to use for training only. Default: ```["chr3", "chr4", "chr5", "chr6", "chr7", "chr9", "chr10", "chr11", "chr12", "chr13", "chr14", "chr15", "chr16", "chr17", "chr18", "chr20", "chr21", "chr22"]```

### `--threads`

The number of threads used for training. Default: the available CPU count

### `--train_roi`

The path to a BED file that defines the training ROIs. Setting this option means that regions will be randomly selected from this file for training instead of using the metadata file (specified by `--meta_file`) to build the training data pool.

### `--validate_roi`

The path to a BED file that defines the validation ROIs. Setting this option means that regions will be randomly selected from this file for validation instead of using the metadata file (specified by `--meta_file`) to build the validation data pool.

### `--val_batch_size`

The number of examples to use per validation batch. Default `1000`

### `--vchroms`

The list of chromosomes to use for validation only. Default: ```["chr2", "chr19"]```

### `--weights`

The weights to use to initialize a model. Default: `do not initialize with weights`
