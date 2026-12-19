# maxATAC-v2: deep neural network models for quantitative transcription factor binding prediction from ATAC-seq

## Install Instructions

The reference data and models are installed with `maxatac data` once maxATAC-v2 is installed (step 4). To install them by hand instead, follow steps 1-3.

### 1. Download the data repository located on github: [maxATAC-v2_data](https://github.com/MiraldiLab/maxATAC-v2_data)

This replaces the maxATAC v1 [maxATAC_data](https://github.com/MiraldiLab/maxATAC_data) repository. The maxATAC-v2 models are in its `models-v2/` folder (the default); the maxATAC v1 (binary) models are in `models-v1/`, used with `--model_version v1`. If you have an existing `~/opt/maxatac/data`, move it out of the way first.

### 2. Clone it into the location maxATAC-v2 looks in by default:

```bash
mkdir -p ~/opt/maxatac
git clone --depth 1 https://github.com/MiraldiLab/maxATAC-v2_data.git ~/opt/maxatac/data
```

To match a maxATAC-v2 release, clone the data tag of the same name, e.g. `git clone --depth 1 --branch v2.0.0b1 ...`. `maxatac data` does this for you.

### 3. Then download the hg38.2bit file from UCSC next to the hg38 reference files

```bash
wget https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit -O ~/opt/maxatac/data/hg38/hg38.2bit
```

### 4. Installing maxATAC

#### Installing with Conda

1. Create a conda environment for maxATAC with `conda create -n maxatac -c bioconda python=3.11 samtools wget bedtools ucsc-bedgraphtobigwig pigz git`

> Python 3.11 is recommended: the end-to-end tests and the releases use it. 3.10 is also tested. Python 3.9 is not tested, and the TensorFlow version maxATAC-v2 needs has no packages for 3.12, so `pip` refuses both.

2. Activate the environment with `conda activate maxatac`, then install `ushuffle` from source before maxATAC-v2, because its PyPI release does not build. This needs `git` and a C compiler:

   ```bash
   pip install "setuptools<82" wheel
   pip install --no-build-isolation git+https://github.com/guma44/ushuffle.git@b54df34f60246ff236ec58bbccb40af3cea608ed
   ```

   > If the build fails, run `pip install "cython<3"` and repeat the last command.

3. Install maxATAC-v2 with `pip install git+https://github.com/MiraldiLab/quant-maxATAC.git@quant`

4. Test installation with `maxatac -h`

5. Download reference data with `maxatac data`

#### Installing with python virtualenv

1. Create a virtual environment for maxATAC with `virtualenv -p python3.11 maxatac`.

2. Install required packages and make sure they are on your PATH: samtools, bedtools, bedGraphToBigWig, wget, git, pigz.

3. Activate the environment with `source maxatac/bin/activate`, then install `ushuffle` from source before maxATAC-v2, because its PyPI release does not build. This needs `git` and a C compiler:

   ```bash
   pip install "setuptools<82" wheel
   pip install --no-build-isolation git+https://github.com/guma44/ushuffle.git@b54df34f60246ff236ec58bbccb40af3cea608ed
   ```

   > If the build fails, run `pip install "cython<3"` and repeat the last command.

4. Install maxATAC-v2 with `pip install git+https://github.com/MiraldiLab/quant-maxATAC.git@quant`

5. Test installation with `maxatac -h`

#### Reproducing the tested package versions

`pip install` picks the newest version of most dependencies. Each release attaches `constraints-py3.11.txt`, the package versions its end-to-end test passed with on Python 3.11, next to the wheel. After installing `ushuffle` (step 3 above), install the release wheel with the constraints, for example for release `v2.0.0rc5`:

```bash
R=https://github.com/MiraldiLab/maxATAC/releases/download/v2.0.0rc5
pip install -c $R/constraints-py3.11.txt $R/maxatac-2.0.0rc5-py3-none-any.whl
```

The release page lists the exact wheel name. Replace the tag and version with the release you want.

The Docker image below is the other fully tested option.

#### Running maxATAC-v2 with Docker

Every maxATAC-v2 release publishes a CPU Docker image, built from the release after its tests pass: `ghcr.io/miraldilab/quant-maxatac:<version>`, for example `2.0.0rc5`. The [release notes](https://github.com/MiraldiLab/maxATAC/releases) list the image of each release. `:latest` points to the newest final release; pre-releases (`b`, `rc`) are only available by version.

The image contains maxATAC-v2 and the tools it calls (bedtools, samtools, pigz, bedGraphToBigWig, git, wget), but no reference data or models: keep those on your machine in `~/opt/maxatac` and mount that folder into the container.

1. Install and start [Docker](https://docs.docker.com/get-docker/)
2. Pull the image:

   ```bash
   docker pull ghcr.io/miraldilab/quant-maxatac:2.0.0rc5
   ```

3. Download the reference data and models once into `~/opt/maxatac` (later runs reuse them):

   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -v ~/opt/maxatac:/home/maxatac/opt/maxatac ghcr.io/miraldilab/quant-maxatac:2.0.0rc5 maxatac data
   ```

4. Run maxATAC-v2 with the data folder and your working directory mounted, for example:

   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -v ~/opt/maxatac:/home/maxatac/opt/maxatac -v "$PWD":/work ghcr.io/miraldilab/quant-maxatac:2.0.0rc5 maxatac predict --tf_name CTCF --signal sample.bw --prefix sample_CTCF
   ```

   Inside the container, `/work` is your current directory, so input and output paths are relative to it. For an interactive shell instead, use `docker run --rm -ti` with the same mounts and `/bin/bash` in place of the `maxatac` command.

On HPC clusters, use [Apptainer/Singularity](https://apptainer.org/), which mounts your home directory, and so `~/opt/maxatac`, by default:

```bash
apptainer exec docker://ghcr.io/miraldilab/quant-maxatac:2.0.0rc5 maxatac predict --tf_name CTCF --signal sample.bw --prefix sample_CTCF
```

#### Running maxATAC-v2 as a single file (Linux AppImage)

For Linux machines without conda or Docker, a release can have an AppImage: one executable file with Python, maxATAC-v2 and the tools it calls (bedtools, samtools, pigz, bedGraphToBigWig, git, wget). It needs a 64-bit Linux with glibc 2.28 or newer (Debian 10, Ubuntu 18.10, RHEL 8 or later) and is about 700 MB. If the release page lists a `maxatac-<version>-x86_64.AppImage`:

```bash
chmod +x maxatac-2.0.0-x86_64.AppImage
./maxatac-2.0.0-x86_64.AppImage data
./maxatac-2.0.0-x86_64.AppImage predict --tf_name CTCF --signal sample.bw --prefix sample_CTCF
```

Without FUSE (some clusters and containers), run it with `APPIMAGE_EXTRACT_AND_RUN=1` in front, or extract it once with `--appimage-extract` and run `squashfs-root/AppRun`. The AppImage is not built automatically with a release: the maintainers build it with the [Portable (AppImage)](.github/workflows/portable.yml) workflow, or locally with `bash packaging/portable/linux/build_appimage.sh <tag>` (needs Docker).

