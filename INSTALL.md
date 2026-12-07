# quant-maxATAC: deep neural network models for quantitative transcription factor binding prediction from ATAC-seq

<!-- TODO: `pip install maxatac` installs the binary maxATAC v1 release from PyPI. Replace the git install commands
below with the PyPI package name/version once quant-maxATAC is published. -->

<!-- TODO: update the Docker image version below with each release. -->

## Install Instructions

The reference data and models are installed with `maxatac data` once quant-maxATAC is installed (step 4). To install them by hand instead, follow steps 1-3.

### 1. Download the data repository located on github: [quant-maxATAC_data](https://github.com/MiraldiLab/quant-maxATAC_data)

This replaces the maxATAC v1 [maxATAC_data](https://github.com/MiraldiLab/maxATAC_data) repository. The quant-maxATAC models are in its `models-v2/` folder (the default); the maxATAC v1 (binary) models are in `models-v1/`, used with `--model_version v1`. If you have an existing `~/opt/maxatac/data`, move it out of the way first.

### 2. Clone it into the location quant-maxATAC looks in by default:

```bash
mkdir -p ~/opt/maxatac
git clone --depth 1 https://github.com/MiraldiLab/quant-maxATAC_data.git ~/opt/maxatac/data
```

To match a quant-maxATAC release, clone the data tag of the same name, e.g. `git clone --depth 1 --branch v2.0.0b1 ...`. `maxatac data` does this for you.

### 3. Then download the hg38.2bit file from UCSC next to the hg38 reference files

```bash
wget https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit -O ~/opt/maxatac/data/hg38/hg38.2bit
```

### 4. Installing maxATAC

#### Installing with Conda

1. Create a conda environment for maxATAC with `conda create -n maxatac python=3.9 samtools wget bedtools ucsc-bedgraphtobigwig pigz`

> If you get an error installing ucsc-bedgraphtobigwig try `conda install -c bioconda ucsc-bedgraphtobigwig`

2. Install quant-maxATAC with `pip install git+https://github.com/MiraldiLab/quant-maxATAC.git@quant`

3. Test installation with `maxatac -h`

4. Download reference data with `maxatac data`

#### Installing with python virtualenv

1. Create a virtual environment for maxATAC with `virtualenv -p python3.9 maxatac`.

2. Install required packages and make sure they are on your PATH: samtools, bedtools, bedGraphToBigWig, wget, git, pigz.

3. Install quant-maxATAC with `pip install git+https://github.com/MiraldiLab/quant-maxATAC.git@quant`

4. Test installation with `maxatac -h`

#### Running quant-maxATAC with Docker

Every quant-maxATAC release publishes a CPU Docker image, built from the release after its tests pass: `ghcr.io/miraldilab/quant-maxatac:<version>`, for example `2.0.0rc1`. The [release notes](https://github.com/MiraldiLab/maxATAC/releases) list the image of each release. `:latest` points to the newest final release; pre-releases (`b`, `rc`) are only available by version.

The image contains quant-maxATAC and the tools it calls (bedtools, samtools, pigz, bedGraphToBigWig, git, wget), but no reference data or models: keep those on your machine in `~/opt/maxatac` and mount that folder into the container.

1. Install and start [Docker](https://docs.docker.com/get-docker/)
2. Pull the image:

   ```bash
   docker pull ghcr.io/miraldilab/quant-maxatac:2.0.0rc1
   ```

3. Download the reference data and models once into `~/opt/maxatac` (later runs reuse them):

   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -v ~/opt/maxatac:/home/maxatac/opt/maxatac ghcr.io/miraldilab/quant-maxatac:2.0.0rc1 maxatac data
   ```

4. Run quant-maxATAC with the data folder and your working directory mounted, for example:

   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -v ~/opt/maxatac:/home/maxatac/opt/maxatac -v "$PWD":/work ghcr.io/miraldilab/quant-maxatac:2.0.0rc1 maxatac predict --tf_name CTCF --signal sample.bw --prefix sample_CTCF
   ```

   Inside the container, `/work` is your current directory, so input and output paths are relative to it. For an interactive shell instead, use `docker run --rm -ti` with the same mounts and `/bin/bash` in place of the `maxatac` command.

On HPC clusters, use [Apptainer/Singularity](https://apptainer.org/), which mounts your home directory, and so `~/opt/maxatac`, by default:

```bash
apptainer exec docker://ghcr.io/miraldilab/quant-maxatac:2.0.0rc1 maxatac predict --tf_name CTCF --signal sample.bw --prefix sample_CTCF
```

