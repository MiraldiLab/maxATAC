![maxATAC_logo](https://user-images.githubusercontent.com/47329147/137503708-86d000ef-d6d4-4f75-99aa-39f8aab6dec5.png)

# maxATAC: genome-scale transcription-factor binding prediction from ATAC-seq with deep neural networks

[![Downloads](https://static.pepy.tech/personalized-badge/maxatac?period=total&units=international_system&left_color=black&right_color=blue&left_text=Downloads)](https://pepy.tech/project/maxatac) ![PyPI version](https://badge.fury.io/py/maxatac.svg)

[Introduction](#Introduction) | [Installation](#Installation) | [Quick Start](#maxATAC-v2-Quick-Start-Overview) | [Functions](#maxATAC-v2-Functions) | [Citations](#Publications)

## Introduction

maxATAC is a Python package for transcription factor (**TF**) binding prediction from ATAC-seq signal and DNA sequence in *human* cell types. maxATAC version 2 (**maxATAC-v2**), the most current software, enables genome-wide prediction of ChIP-seq *signal* and thresholded (discrete) TFBS regions from population-level (bulk) ATAC-seq and pseudobulk single-cell (**sc**)ATAC-seq profiles. maxATAC requires three inputs:

* DNA sequence, in [`.2bit`](https://genome.ucsc.edu/goldenPath/help/twoBit.html) file format.
* ATAC-seq signal, processed as described [below](#preparing-the-atac-seq-signal).
* Trained maxATAC TF Models, in [`.h5`](https://www.tensorflow.org/tutorials/keras/save_and_load) file format.
 
**The maxATAC-v2 models significantly outperform the maxATAC-v1 models**, due to:

* **Improved and expanded training data** While the [maxATAC-v1 training data](https://zenodo.org/records/6761768) enabled model construction for 127 human TFs, the [maxATAC-v2 training data](location TBD) enables model construction for 143 human TFs. [New ChIP-seq and ATAC-seq data generation](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE361134) and curation efforts enabled construction of 19 new TF models (IRF8, KLF3, NFKB1, RBPJ, RUNX3, TP53, E2F1, E2F7, ELK4, KDM2B, PAX5, SOX2, STAT3, TBX3, TP73, ZBTB48, ZC3H8, ZHX1, ZNF75A) and enhancement of 38 "maxATAC-v1 TF" models. In addition, several ChIP-seq and ATAC-seq datasets used for maxATAC-v1 training were newly identified as low quality, contaminated or confounded by a cross-reactive antibody. While some datasets were replaced with high-quality data, maxATAC-v1 TFs CREM, ZNF143 and ZNF569 are no longer included in the maxATAC-v2 release, due to removal of impacted ChIP-seq training data. 
* **Improved modeling from ChIP-seq data** While the original [maxATAC-v1 models](https://doi.org/10.1371/journal.pcbi.1010863) were trained on TF ChIP-seq peak calls and predict TFBS *probability*, [maxATAC-v2 models](https://doi.org/TBD) were trained on *TF ChIP-seq signal* (linear fold-change (**LFC**)) tracks and predict TF ChIP-seq signal, leading to higher resolution and more accurate predictions. 

Technical highlights of maxATAC-v2:

* **maxATAC-v1 models are still available from the maxATAC-v2 software:** Due to improved performance, the maxATAC-v2 models are used for prediction by default, but the maxATAC-v1 models are available via maxATAC-v2 software. `maxatac data` installs trained maxATAC-v2 models in `models-v2/` and the maxATAC-v1 models in `models-v1/` folder. The maxATAC-v1 models can be accessed by `maxatac predict`  with `--model_version v1`. We recommend running the maxATAC-v1 models from the actively maintained maxATAC-v2 software.
* **maxATAC-v2 models:** In maxATAC-v2, a softplus output layer and Poisson negative loglikelihood loss function replace the final sigmoid output layer and cross-entropy loss head of the maxATAC-v1 models. Upstream deep convolutional neural network (and the training routines) are otherwise identical between maxATAC-v2 and maxATAC-v1. maxATAC-v2 training targets are the LFC ChIP-seq signal per 32bp bin, averaged across replicates (when available); see [`train`](./docs/readme/train.md).
* **maxATAC-v2 prediction tracks:** maxATAC-v2 predicts LFC ChIP-seq signal, which is nonnegative and unbounded, while maxATAC-v1 predicts logistic scores, which range 0–1.
* **maxATAC-v2 signal thresholding to identify discrete TFBS regions:** Mirroring maxATAC-v1, [`maxatac threshold`](./docs/readme/threshold.md) calibrates maxATAC-v2 ChIP-seq LFC signal predictions to tangible expected performance metrics (precision, recall, F1-score), estimated using validation performance. The calibration results are contained within a `<TF>_cross_celltype.tsv` look-up table, associated with each model (stored in `models-v2` alongside `.h5` files). [`maxatac predict`](./docs/readme/predict.md) and [`maxatac peaks`](./docs/readme/peaks.md) use the look-up table to select a cutoff that corresponds to a target precision, recall or F1-score, resulting in discrete TFBS regions achieving that target threshold.
* **Benchmarking:** An additional quantitative mode (`maxatac benchmark --quant`) reports genome-wide Pearson and MAE performance of predicted versus observed ChIP-seq signal, in addition to precision-recall of ChIP-seq peak regions.

> **maxATAC-v2 was trained and evaluated on data generated using the hg38 reference genome, and, by default, paths point to reference hg38 files. maxATAC-v2 application to other species or reference requires user-supplied chromosome sizes, blacklist, and `.2bit` files.**

___

## Installation

It is best to install maxATAC-v2 into a dedicated virtual environment.

maxATAC-v2 requires python 3.10 or 3.11 (3.11 is recommended: the end-to-end tests and the releases use it), `bedtools`, `samtools`, `pigz`, `wget`, `git`, `graphviz` and `ucsc-bedgraphtobigwig` in order to run all functions.

> The total install data requirements for maxATAC is ~2 GB.

### Installing with conda

1. Create a conda environment for maxATAC-v2 using: `conda create -n maxATAC-v2 -c bioconda python=3.11 samtools wget bedtools ucsc-bedgraphtobigwig pigz git`.

> If you get an error regarding graphviz while training a model, re-install graphviz using `conda install graphviz`.

2. Activate the environment with `conda activate maxATAC-v2`, then install `ushuffle` from source before maxATAC-v2, because its PyPI release does not build. This needs `git` and a C compiler:

   ```bash
   pip install "setuptools<82" wheel
   pip install --no-build-isolation git+https://github.com/guma44/ushuffle.git@b54df34f60246ff236ec58bbccb40af3cea608ed
   ```

   > If the build fails, run `pip install "cython<3"` and repeat the last command.

3. Install maxATAC-v2 with `pip install git+https://github.com/MiraldiLab/maxATAC.git@maxATAC-v2`.

4. Test installation with `maxatac -h`.

5. Download the reference data with `maxatac data`.

> If you have an error related to pybigwig (e.g., `TypeError: values() takes no keyword arguments`), reference issues [96](https://github.com/MiraldiLab/maxATAC/issues/96) and [87](https://github.com/MiraldiLab/maxATAC/issues/87#issue-1139117054).

### Installing with python virtualenv

1. Create a virtual environment for maxATAC-v2 with `virtualenv -p python3.11 maxatac`.

2. Install required packages and make sure they are in your `$PATH`: samtools, bedtools, bedGraphToBigWig, wget, git, pigz.

3. Activate the environment with `source maxatac/bin/activate`, then install `ushuffle` from source before maxATAC-v2, because its PyPI release does not build. This needs `git` and a C compiler:

   ```bash
   pip install "setuptools<82" wheel
   pip install --no-build-isolation git+https://github.com/guma44/ushuffle.git@b54df34f60246ff236ec58bbccb40af3cea608ed
   ```

   > If the build fails, run `pip install "cython<3"` and repeat the last command.

4. Install maxATAC-v2 with `pip install git+https://github.com/MiraldiLab/maxATAC.git@maxATAC-v2`.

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

As described above, maxATAC-v2 prediction requires three inputs:

* DNA sequence, in [`.2bit`](https://genome.ucsc.edu/goldenPath/help/twoBit.html) file format.
* ATAC-seq signal, processed as described [below](#preparing-the-atac-seq-signal).
* A trained maxATAC-v2 TF model, in [`.h5`](https://www.tensorflow.org/tutorials/keras/save_and_load) file format.
  
### Outputs

* Predicted TF ChIP-seq signal tracks at 32bp resolution in [`.bw`](https://genome.ucsc.edu/FAQ/FAQformat.html#format6.1) file format. Values are on the (scaled) ChIP-seq signal units the model was trained on and are NOT probabilities.
* [`.bed`](https://genome.ucsc.edu/FAQ/FAQformat.html#format1) file of TF binding sites, obtained by thresholding the prediction track with the model's calibration table at a user-supplied confidence cut off (a target precision, recall, or F1 value; default: the threshold with the maximum F1 score).

### ATAC-seq data requirements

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

### Predicting TF binding from ATAC-seq

Following maxATAC-specific processing of ATAC-seq signal inputs, use the [`maxatac predict`](./docs/readme/predict.md#Predict) function to predict TF ChIP-seq signal with a maxATAC model.

Predictions can be made genome-wide, for a single chromosome, or in specific genomic intervals.

#### Whole-genome prediction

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

#### Prediction on a specific chromosome(s)

Predictions on a single chromosome or subset of chromosomes can be specified using the `--chromosomes` argument, as shown below:

```bash
maxatac predict -tf CTCF --signal GM12878_IS_slop20_RP20M_minmax01.bw -n GM12878_CTCF --chromosomes chr3 chr5
```

#### Prediction in a specific genomic region(s)

Predictions within specific regions of the genome (e.g., within a specific chromosome) can be specified by supplying a `BED` file of genomic intervals specifying `roi` (regions of interest), as shown below:

```bash
maxatac predict -tf CTCF --signal GM12878_IS_slop20_RP20M_minmax01.bw -n GM12878_CTCF --roi ROI.bed
```

#### Calling peaks with a different cutoff

The prediction track can be re-thresholded without re-running `maxatac predict` using [`maxatac peaks`](./docs/readme/peaks.md). An example command is provided below:

```bash
maxatac peaks -i GM12878_CTCF.bw -cutoff_file CTCF_cross_celltype.tsv -cutoff_type Recall -cutoff_value 0.5
```

### Training a maxATAC-v2 model

[`maxatac train --quant`](./docs/readme/train.md) trains a quantitative model from a meta file that pairs, per cell type, a maxATAC-normalized ATAC-seq track with a **quantitative ChIP-seq signal track** (`Binding_File`), plus ATAC-seq and ChIP-seq peak files. An example command is provided below:

```bash
maxatac train --quant --loss mse --sequence hg38.2bit --meta_file CTCF_meta.tsv --output ./CTCF_quant --prefix CTCF_quant --shuffle_cell_type
```

Afterwards, [`maxatac threshold`](./docs/readme/threshold.md) builds a calibration table from validation-cell-type predictions, and [`maxatac benchmark --quant`](./docs/readme/benchmark.md) evaluates predictions against quantitative gold standards.

### Prediction bigWig file sizes 

Each whole-genome prediction bigWig file is on the order of several hundred MB per TF, and the BED files ~60 MB. Thus, a complete set of maxATAC predictions (for 144 TFs) on a single bigWig signal track can require >100 GB of space. The `rezoom` function can reduce the size of bigWig files by >80% at the cost of visualization (see the [`maxatac rezoom` documentation](./docs/readme/rezoom.md)).

> Note: it only makes sense to generate predictions for TFs expressed in your cell type / conditions of interest.

___

## maxATAC-v2 Functions

| Subcommand                                            | Description                                                                                      |
|-------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| [`average`](./docs/readme/average.md#Average)         | Average bigWig signal tracks (ATAC-seq, ChIP-seq, or prediction)                                 |
| [`benchmark`](./docs/readme/benchmark.md#Benchmark)   | Benchmark predictions against ChIP-seq using AUPRC (for binary gold standards) or MAE/Pearson (and Spearman with `--whitelist_bw`) (for quantitative gold standards) |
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

## Publications

The maxATAC-v2 manuscript is available from [TBD](https://).

```pre
Akshata N. Rudrapatna*, Faiz W. Rizvi*, Xiaoting Chen*, Phuc Nguyen, Molly Shook, Carmy Forney, Zi F. Yang, Daniella Lu, Omer Donmez, Andrew VonHandorf, Michael Kotliar, Adenike Shittu, Artem Barski, Makiko Iwafuchi, Minji Byun, Leah C. Kottyan, Matthew T. Weirauch, Emily R. Miraldi (2026) maxATAC-v2: quantitative modeling of ChIP-seq signal and new training data improve transcription factor binding prediction from ATAC-seq. [https://TBD]
```

The maxATAC-v1 manuscript is available from [PLoS Computational Biology](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010863). 

```pre
Tareian Cazares, Faiz W. Rizvi, Balaji Iyer, Xiaoting Chen, Michael Kotliar, Joseph A. Wayman, Anthony Bejjani, Omer Donmez, Benjamin Wronowski, Sreeja Parameswaran, Leah C. Kottyan, Artem Barski, Matthew T. Weirauch, VB Surya Prasath, Emily R. Miraldi (2023) maxATAC: Genome-scale transcription-factor binding prediction from ATAC-seq with deep neural networks. PLoS Comput Biol 19(1): e1010863. https://doi.org/10.1371/journal.pcbi.1010863
```
