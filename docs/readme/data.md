# Data

The `data` function downloads the reference data and models that the other functions look for by default under `~/opt/maxatac/data`:

* the [quant-maxATAC_data](https://github.com/MiraldiLab/quant-maxATAC_data) repository (blacklists, chromosome sizes, TF models with their threshold calibration tables, and the `prepare` shell scripts), cloned into `~/opt/maxatac/data`. The models are kept in two folders, so neither set overwrites the other:
  * `models-v2/<TF>/`: the quant-maxATAC models and `<TF>_cross_celltype.tsv` tables, used by default (`--model_version v2` in [`predict`](./predict.md#--model_version))
  * `models-v1/<TF>/`: the maxATAC v1 (binary) models and `<TF>_validationPerformance_vs_thresholdCalibration.tsv` tables, used with `--model_version v1`
* the UCSC `.2bit` genome sequence for each requested genome, downloaded into `~/opt/maxatac/data/<genome>/`

`git` and `wget` must be on your PATH.

## Overwriting existing data and maxATAC v1 models

quant-maxATAC uses its own data repository instead of the maxATAC v1 [maxATAC_data](https://github.com/MiraldiLab/maxATAC_data) repository. If `~/opt/maxatac/data` already exists, `maxatac data` lists what is installed there (the source repository and how many models are in `models-v2/`, `models-v1/` and any old `models/` folder) and asks before replacing it:

```
The download will overwrite ~/opt/maxatac/data. Continue? [y/N]
```

The whole directory is replaced, **including any models it contains**. Answer anything other than `y` to leave it untouched.

* The new data is cloned into a temporary directory first; the old directory is only removed once the clone has succeeded.
* `.2bit` files already present are kept, so they are not downloaded again.
* Without a terminal to answer the prompt (e.g. in a script or Docker build), `maxatac data` stops with an error unless `--yes` is given.

To use the maxATAC v1 models from `models-v1/`, run `predict` and `peaks` with `--model_version v1`.

## Example

```bash
maxatac data
maxatac data --genome hg38 hg19
maxatac data --yes
maxatac data --data_version v2.0.0b1
maxatac data --data_version latest
```

## Optional Arguments

### `--genome`

One or more genome builds to download the `.2bit` sequence for, or `all` for `hg38 hg19 mm10`. Only hg38 has been tested extensively. Default: `hg38`

### `-o`, `--output`

Base directory to install into; data is placed in `<output>/maxatac/data`. Default: `~/opt`

### `--data_repo`

Git repository to install the reference data and models from, e.g. a fork or mirror of quant-maxATAC_data. Default: `https://github.com/MiraldiLab/quant-maxATAC_data.git`

### `--data_version`

Tag or branch of the data repository to install, e.g. `v2.0.0b1`, or `latest` for the newest commit on its default branch. Default: the data tag matching the installed quant-maxATAC version (`maxatac --version`), so code and models from the same release are used together. Development installs (versions ending in `.dev0`) and versions without a matching tag install the latest data, with a warning.

Releases are tagged with the same name in both repositories, following [PEP 440](https://peps.python.org/pep-0440/): `v2.0.0b1`, `v2.0.0b2`, … for previews, `v2.0.0rc1` for release candidates and `v2.0.0` for the release.

### `-y`, `--yes`

Overwrite an existing data directory, including any models it contains, without asking for confirmation.

### `--loglevel`

Logging level (`fatal`, `error`, `warning`, `info`, `debug`). Default: `info`.
