<img width="2364" height="1253" alt="maxATAC_logo" src="https://user-images.githubusercontent.com/47329147/137503708-86d000ef-d6d4-4f75-99aa-39f8aab6dec5.png" />

# maxATAC-v2: genome-scale quantitative transcription-factor binding prediction from ATAC-seq with deep neural networks

[![Downloads](https://static.pepy.tech/personalized-badge/maxatac?period=total&units=international_system&left_color=black&right_color=blue&left_text=Downloads)](https://pepy.tech/project/maxatac) ![PyPI version](https://badge.fury.io/py/maxatac.svg)

## Introduction

maxATAC-v2 is a Python package for **quantitative** Transcription Factor (TF) binding prediction from (sc)ATAC-seq signal and DNA sequence in *human* cell types. While the original [maxATAC models](https://doi.org/10.1371/journal.pcbi.1010863) predicted the *probability* that a TF is bound, maxATAC-v2 models are trained to regress the **TF ChIP-seq signal** itself, so predictions reflect binding *strength*, rather than a binary bound/unbound call. Predictions are made at 32bp resolution and work with both population-level (bulk) ATAC-seq and pseudobulk ATAC-seq profiles derived from single-cell (sc)ATAC-seq.

Major Changes from maxATAC v1:

* **Model Output:** A `softplus` output layer and a regression loss (`poissonnll` by default) replace the sigmoid/cross-entropy head. Training targets are the mean ChIP-seq signal per 32bp bin; see [`train`](./docs/readme/train.md).
* **Prediction Tracks:** Predicted ChIP-seq signal (non-negative, unbounded), not 0–1 probabilities. Binary maxATAC v1 models can still run and output probabilities: `maxatac data` installs them in their own `models-v1/` folder, used with `--model_version v1` in calls to `maxatac predict`. The maxATAC-v2 models in `models-v2/` are the default.
* **Peak Calls:** Still available. [`maxatac threshold`](./docs/readme/threshold.md) calibrates prediction-score thresholds against binary gold standards and writes a `<TF>_cross_celltype.tsv` table that [`maxatac predict`](./docs/readme/predict.md) and [`maxatac peaks`](./docs/readme/peaks.md) use to pick a cutoff for a target precision, recall, or F1.
* **Benchmarking:** An additional quantitative mode (`maxatac benchmark --quant`) reports MAE, R², Pearson, and Spearman against a quantitative gold standard, alongside the original AUPRC analysis.

> **maxATAC-v2 was trained and evaluated on data generated using the hg38 reference genome. The default paths and files that are used for each function  reference hg38 files. If you want to use maxATAC-v2 with any other species or reference, you will need to provide the appropriate chromosome sizes, blacklist, and `.2bit` files specific to your data.**

___

## Installation

It is best to install maxATAC-v2 into a dedicated virtual environment.

maxATAC-v2 requires python 3.9 to 3.11 (the tests run on 3.10 and 3.11), `bedtools`, `samtools`, `pigz`, `wget`, `git`, `graphviz`, and `ucsc-bedgraphtobigwig` in order to run all functions.

> The total install data requirements for maxATAC is ~2 GB.

### Installing with conda

1. Create a conda environment for maxATAC-v2 using: `conda create -n maxATAC-v2 -c bioconda python=3.9 samtools wget bedtools ucsc-bedgraphtobigwig pigz git`.

> If you get an error regarding graphviz while training a model, re-install graphviz using `conda install graphviz`.

2. Activate the environment with `conda activate maxATAC-v2`, then install `ushuffle` from source before maxATAC-v2, because its PyPI release does not build. This needs `git` and a C compiler:

   ```bash
   pip install "setuptools<82" wheel
   pip install --no-build-isolation git+https://github.com/guma44/ushuffle.git@b54df34f60246ff236ec58bbccb40af3cea608ed
   ```

   > If the build fails, run `pip install "cython<3"` and repeat the last command.

3. Install maxATAC-v2 with `pip install git+https://github.com/MiraldiLab/maxATAC-v2.git@quant`.

4. Test installation with `maxatac -h`.

5. Download the reference data with `maxatac data`.

> If you have an error related to pybigwig (e.g., `TypeError: values() takes no keyword arguments`), reference issues [96](https://github.com/MiraldiLab/maxATAC/issues/96) and [87](https://github.com/MiraldiLab/maxATAC/issues/87#issue-1139117054).

### Installing with python virtualenv

1. Create a virtual environment for maxATAC-v2 with `virtualenv -p python3.9 maxatac`.

2. Install required packages and make sure they are in your `$PATH`: samtools, bedtools, bedGraphToBigWig, wget, git, pigz.

3. Activate the environment with `source maxatac/bin/activate`, then install `ushuffle` from source before maxATAC-v2, because its PyPI release does not build. This needs `git` and a C compiler:

   ```bash
   pip install "setuptools<82" wheel
   pip install --no-build-isolation git+https://github.com/guma44/ushuffle.git@b54df34f60246ff236ec58bbccb40af3cea608ed
   ```

   > If the build fails, run `pip install "cython<3"` and repeat the last command.

4. Install maxATAC-v2 with `pip install git+https://github.com/MiraldiLab/maxATAC-v2.git@quant`.

5. Test installation using `maxatac -h`.

6. Download reference data using `maxatac data`.

### Downloading required reference data

To run the distributed TF models, the following files are required and are installed by [`maxatac data`](./docs/readme/data.md):

* A hg38 reference genome `.2bit` file
* A hg38 chromosome sizes file
* A maxATAC extended blacklist file
* TF-specific `.h5` model files and threshold calibration tables, one folder per model set:
  * `models-v2/<TF>/`: maxATAC-v2 models with `<TF>_cross_celltype.tsv` tables (generated using [`maxatac threshold`](./docs/readme/threshold.md)), the default models
  * `models-v1/<TF>/`: maxATAC-v1 (binary) models with `<TF>_validationPerformance_vs_thresholdCalibration.tsv` tables, used with the `--model_version v1` option
* Bash scripts for preparing data (called by `maxatac prepare`)

Running `maxatac data` downloads the [maxATAC-v2_data](https://github.com/MiraldiLab/maxATAC-v2_data) repository and reference data into your `~/opt/` directory under `~/opt/maxatac`. Only the hg38 reference genome has been extensively tested. 

maxATAC-v2 will look for the models, hg38 reference annotations, etc... by default in the directory `~/opt/maxatac/data`. The maxATAC-v2 models are installed in `~/opt/maxatac/data/models-v2/` and used by default; the maxATAC-v1 (binary) models are kept separately in `~/opt/maxatac/data/models-v1/` and used with `--model_version v1` in `predict` and `peaks`. See [Data](./docs/readme/data.md) for details.

> If `~/opt/maxatac/data` already exists (e.g., from a maxATAC-v1 installation), `maxatac data` will prompt you before continuing because the models in `~/opt/maxatac` will be replaced. 

#### Using custom reference data

If you want to use your own references (e.g., hg19) or models, set the appropriate flags for each file with the path to your custom files. You can also adjust the relative paths in `constants.py` to be the default values for all functions.

___

## maxATAC-v2 Quick Start Overview

![maxATAC Quick Start Overview](./docs/figs/quickstart.svg)

>*Schematic: Overview of a typical maxATAC workflow. First, ATAC-seq data is prepared using the `maxatac prepare` function. The prepare function processes bulk and scATAC-seq into normalized signal files. The normalized signal track can then be used to predict TF ChIP-seq signal for the TF of interest. The IGV screenshot shows the maxATAC-normalized ATAC-seq signal (blue) and the predicted FOXP1 track (magenta); predictions are represented as signal tracks (.bw, bigwig) and, after thresholding, as TF binding sites (.bed files), the default outputs from `maxatac predict`.*

### Inputs

maxATAC-v2 prediction requires four inputs:

* DNA sequence, in [`.2bit`](https://genome.ucsc.edu/goldenPath/help/twoBit.html) file format.
* ATAC-seq signal, processed as described [below](#preparing-the-atac-seq-signal).
* A trained maxATAC-v2 TF model, in [`.h5`](https://www.tensorflow.org/tutorials/keras/save_and_load) file format.
* Genome files corresponding to the genome build of the sequence and signal information (e.g., hg38, see below note).
  
### Outputs

* Predicted TF ChIP-seq signal tracks at 32bp resolution in [`.bw`](https://genome.ucsc.edu/FAQ/FAQformat.html#format6.1) file format. Values are on the (scaled) ChIP-seq signal units the model was trained on and are NOT probabilities.
* [`.bed`](https://genome.ucsc.edu/FAQ/FAQformat.html#format1) file of TF binding sites, obtained by thresholding the prediction track with the model's calibration table at a user-supplied confidence cut off (a target precision, recall, or F1 value; default: the threshold with the maximum F1 score).

## ATAC-seq data requirements

As described in the [maxATAC-v1 publication](https://doi.org/10.1371/journal.pcbi.1010863), **maxATAC processing of ATAC-seq signal is critical to prediction**. Users can use any processing pipeline to generate a BAM file of aligned reads; the [`maxatac prepare`](./docs/readme/prepare.md#Prepare) function performs additional processing steps from this input BAM file. Key processing steps include identification of Tn5 cut sites from ATAC-seq fragments, ATAC-seq signal smoothing, filtering with an extended "maxATAC" blacklist, and robust, min-max-like normalization. The ATAC-seq input is prepared identically for quantitative and binary models.

The models were trained on paired-end human ATAC-seq data. For this reason, we recommend paired-end sequencing with sufficient sequencing depth (e.g., ~20M reads for bulk ATAC-seq). Until these models are benchmarked in other species, we recommend limiting their use to human ATAC-seq datasets.

### Preparing the ATAC-seq signal

#### Bulk ATAC-seq

The function `maxatac prepare` converts a BAM file into a normalized bigWig file for use with downstream functions (e.g., `maxatac predict`, which requires a normalized ATAC-seq bigWig signal file). See [the prepare documentation](./docs/readme/prepare.md) for more details about the expected outputs and filename descriptions. An example command is shown below:

```bash
maxatac prepare -i SRX2717911.bam -o ./output -prefix SRX2717911
```

This function took 38 minutes for a sample with 52,657,164 reads in the BAM file. It was tested on a 2019 Macbook Pro with a 2.6 GHz 6-Core Intel Core i7 and 16 GB of memory.

#### Pseudobulk scATAC-seq

First, convert the `.tsv.gz` output fragments file from Cell Ranger into pseudobulk-specific fragments files (if applicable). Then, use `maxatac prepare` with each of the fragment files to generate a normalized bigWig file that serves as input for `maxatac predict`. An example command is shown below:

```bash
maxatac prepare -i HighLoading_GM12878.tsv -o ./output -prefix HighLoading_GM12878
```

The prediction parameters and steps are the same for scATAC-seq data after normalization.

## Predicting TF binding from ATAC-seq

Following maxATAC-specific processing of ATAC-seq signal inputs, use the [`maxatac predict`](./docs/readme/predict.md#Predict) function to predict TF ChIP-seq signal with a maxATAC model.

Predictions can be made genome-wide, for a single chromosome, or in specific genomic intervals.

### Whole-genome prediction

Below is an example command for prediction across the whole genome. If data has been installed with `maxatac data`, `-tf` selects the distributed model for the TF and its threshold calibration table, so a thresholded BED file of binding sites is written alongside the signal track:

```bash
maxatac predict -tf CTCF --signal GM12878_IS_slop20_RP20M_minmax01.bw -n GM12878_CTCF -o outputdir/
```

To request a specific confidence level for the BED output, e.g. an estimated precision of 0.7, specify the `--cutoff_value` argument, as shown below:

```bash
maxatac predict -tf CTCF --signal GM12878_IS_slop20_RP20M_minmax01.bw -n GM12878_CTCF --cutoff_type Precision --cutoff_value 0.7
```

To predict with the maxATAC-v1 (binary) model and its v1 calibration table instead, specify `--model_version v1`, as shown below (see [`predict`](./docs/readme/predict.md#--model_version)):

```bash
maxatac predict -tf CTCF --model_version v1 --signal GM12878_IS_slop20_RP20M_minmax01.bw -n GM12878_CTCF_v1
```

With your own model file, pass its calibration table with `--cutoff_file`, as shown below:
> Note: without one, only the signal track is written (`--skip_call_peaks` also disables peak calling).

```bash
maxatac predict -m CTCF_quant.h5 --cutoff_file CTCF_cross_celltype.tsv --signal GM12878_IS_slop20_RP20M_minmax01.bw -n GM12878_CTCF
```

### Prediction on a specific chromosome(s)

Predictions on a single chromosome or subset of chromosomes can be specified using the `--chromosomes` argument, as shown below:

```bash
maxatac predict -tf CTCF --signal GM12878_IS_slop20_RP20M_minmax01.bw -n GM12878_CTCF --chromosomes chr3 chr5
```

### Prediction in a specific genomic region(s)

Predictions within specific regions of the genome (e.g., within a specific chromosome) can be specified by supplying a `BED` file of genomic intervals specifying `roi` (regions of interest), as shown below:

```bash
maxatac predict -tf CTCF --signal GM12878_IS_slop20_RP20M_minmax01.bw -n GM12878_CTCF --roi ROI.bed
```

### Calling peaks with a different cutoff

The prediction track can be re-thresholded without re-running `maxatac predict` using [`maxatac peaks`](./docs/readme/peaks.md). An example command is provided below:

```bash
maxatac peaks -i GM12878_CTCF.bw -cutoff_file CTCF_cross_celltype.tsv -cutoff_type Recall -cutoff_value 0.5
```

## Training a maxATAC-v2 model

[`maxatac train --quant`](./docs/readme/train.md) trains a quantitative model from a meta file that pairs, per cell type, a maxATAC-normalized ATAC-seq track with a **quantitative ChIP-seq signal track** (`Binding_File`), plus ATAC-seq and ChIP-seq peak files. An example command is provided below:

```bash
maxatac train --quant --loss mse --sequence hg38.2bit --meta_file CTCF_meta.tsv --output ./CTCF_quant --prefix CTCF_quant --shuffle_cell_type
```

Afterwards, [`maxatac threshold`](./docs/readme/threshold.md) builds a calibration table from validation-cell-type predictions, and [`maxatac benchmark --quant`](./docs/readme/benchmark.md) evaluates predictions against quantitative gold standards.

## Prediction bigWig file sizes 

Each whole-genome prediction bigWig file is on the order of several hundred MB per TF, and the BED files ~60 MB. Thus, a complete set of maxATAC predictions (for 144 TFs) on a single bigWig signal track can require ~90 GB of space. The `rezoom` function can reduce the size of bigWig files by >80% at the cost of visualization (see the [`maxatac rezoom` documentation](./docs/readme/rezoom.md)).

> Note: it only makes sense to generate predictions for TFs expressed in your cell type / conditions of interest.

___

## maxATAC-v2 functions

| Subcommand                                            | Description                                                                                      |
|-------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| [`average`](./docs/readme/average.md#Average)         | Average bigWig signal tracks (ATAC-seq, ChIP-seq, or prediction)                                 |
| [`benchmark`](./docs/readme/benchmark.md#Benchmark)   | Benchmark predictions against ChIP-seq using AUPRC (for binary gold standards) or MAE/R²/Pearson/Spearman (for quantitative gold standards) |
| [`data`](./docs/readme/data.md#Data)                  | Download reference data and models                                                               |
| [`normalize`](./docs/readme/normalize.md#Normalize)   | Normalize / transform bigWig signal tracks (min-max, arcsinh, log, sqrt, power)         |
| [`peaks`](./docs/readme/peaks.md#Peaks)               | Call "peaks" on prediction tracks using a calibrated threshold                                   |
| [`predict`](./docs/readme/predict.md#Predict)         | Predict TF ChIP-seq signal and, optionally, thresholded binding sites                            |
| [`prepare`](./docs/readme/prepare.md#Prepare)         | Prepare input ATAC-seq data                                                                      |
| [`rezoom`](./docs/readme/rezoom.md#Rezoom)            | Change the number of zoom levels of a bigWig signal track (ATAC-seq, ChIP-seq, or prediction)    |
| [`threshold`](./docs/readme/threshold.md#Threshold)   | Calibrate prediction-score thresholds and write a `*_cross_celltype.tsv` table per TF model      |
| [`train`](./docs/readme/train.md#Train)               | Train a quantitative (or binary) maxATAC model                                                   |
| [`variants`](./docs/readme/variants.md#Variants)      | Predict sequence-specific TF binding                                                             |
___

## Publication

The original maxATAC manuscript is available in [PLoS Computational Biology](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010863).

```pre
Tareian Cazares, Faiz W. Rizvi, Balaji Iyer, Xiaoting Chen, Michael Kotliar, Joseph A. Wayman, Anthony Bejjani, Omer Donmez, Benjamin Wronowski, Sreeja Parameswaran, Leah C. Kottyan, Artem Barski, Matthew T. Weirauch, VB Surya Prasath, Emily R. Miraldi (2023) maxATAC: Genome-scale transcription-factor binding prediction from ATAC-seq with deep neural networks. PLoS Comput Biol 19(1): e1010863. https://doi.org/10.1371/journal.pcbi.1010863
```
