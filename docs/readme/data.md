# Data

The `data` function downloads the reference data and models that other maxATAC functions look for (by default, under `~/opt/maxatac/data`). Two sets of files are downloaded:

* The [maxATAC-v2_data](https://github.com/MiraldiLab/maxATAC-v2_data) repository (blacklists, chromosome sizes, TF models with their threshold calibration tables, and the `maxatac prepare` shell scripts), cloned into `~/opt/maxatac/data`. The models are kept in two folders, so neither set overwrites the other:
  * `models-v2/<TF>/`: includes the maxATAC-v2 models and `<TF>_cross_celltype.tsv` tables, which are used by default (`--model_version v2` in [`predict`](./predict.md#--model_version))
  * `models-v1/<TF>/`: includes the maxATAC-v1 (binary) models and `<TF>_validationPerformance_vs_thresholdCalibration.tsv` tables, used with the argument `--model_version v1`
    
* The UCSC `.2bit` genome sequence for each requested genome, downloaded into `~/opt/maxatac/data/<genome>/`.

> Note: `git` and `wget` must be on your `$PATH`.

## Overwriting existing data and maxATAC v1 models

maxATAC-v2 uses its own data repository instead of the maxATAC-v1 [maxATAC_data](https://github.com/MiraldiLab/maxATAC_data) repository. If `~/opt/maxatac/data` already exists, `maxatac data` lists what is installed there (the source repository and how many models are in `models-v2/`, `models-v1/`, and any old `models/` folder) and asks before replacing it. The following message is provided in this scenario:

```
The download will overwrite ~/opt/maxatac/data. Continue? [y/N]
```

If `yes` is selected, the whole directory is replaced, **including any models it contains**. Answer *anything other than* `y` to leave it untouched.

* The new data is cloned into a temporary directory first, and the old directory is only removed once the clone has succeeded.
* `.2bit` files already present are kept, so they are not downloaded again.
* Without a Terminal to answer the prompt (e.g., in a script or Docker build), `maxatac data` stops with an error unless `--yes` is given.

> To use the maxATAC v1 models from `models-v1/`, run `maxatac predict` and `maxatac peaks` with `--model_version v1`.

## Examples

```bash
maxatac data
maxatac data --genome hg38 hg19
maxatac data --yes
maxatac data --data_version v2.0.0b1
maxatac data --data_version latest
```

## Optional Arguments

### `--data_repo`

The Git repository from which the reference data and models should be installed, e.g., a fork or mirror of maxATAC-v2_data. Default: `https://github.com/MiraldiLab/maxATAC-v2_data.git`

### `--data_version`

The tag or branch of the data repository to install, e.g., `v2.0.0b1`, or `latest` for the newest commit on its default branch. Default: `the data tag matching the installed maxATAC-v2 version` (`maxatac --version`), so code and models from the same release are used together. 
> Note: development installs (versions ending in `.dev0`) and versions without a matching tag install the latest data with a warning.

Releases are tagged with the same name in both repositories, following [PEP 440](https://peps.python.org/pep-0440/): `v2.0.0b1`, `v2.0.0b2`, … for previews, `v2.0.0rc1` for release candidates and `v2.0.0` for the release.

### `--genome`

The genome build(s) for which `.2bit` sequence(s) should be downloaded, or `all` for `hg38 hg19 mm10`. Only hg38 has been tested extensively. Default: `hg38`

### `--loglevel`

The logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`

### `-o`, `--output`

The path to the base directory where data will be placed, specifically at the following path: `<output>/maxatac/data`. Default: `~/opt`

### `-y`, `--yes`

A flag to overwrite an existing data directory, including any models it contains, without asking for confirmation. Default: `False`
