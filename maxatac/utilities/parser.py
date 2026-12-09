import argparse
import random
import os
from os import getcwd
from yaml import dump

from maxatac.utilities.system_tools import (get_version,
                                            get_absolute_path,
                                            get_cpu_count,
                                            Mute,
                                            update_reference_genome_paths
                                            )

with Mute():
    from maxatac.analyses.average import run_averaging
    from maxatac.analyses.predict import run_prediction
    from maxatac.analyses.train import run_training
    from maxatac.analyses.normalize import run_normalization
    from maxatac.analyses.benchmark import run_benchmarking
    from maxatac.analyses.peaks import run_call_peaks
    from maxatac.analyses.variants import run_variants
    from maxatac.analyses.prepare import run_prepare
    from maxatac.analyses.threshold import run_thresholding
    from maxatac.analyses.data import run_data
    from maxatac.analyses.rezoom import change_bigWig_maxZooms_level

from maxatac.utilities.constants import (DEFAULT_TRAIN_VALIDATE_CHRS,
                                         LOG_LEVELS,
                                         DEFAULT_LOG_LEVEL,
                                         DEFAULT_TRAIN_EPOCHS,
                                         DEFAULT_MAX_ZOOMS,
                                         DEFAULT_TRAIN_BATCHES_PER_EPOCH,
                                         BATCH_SIZE,
                                         VAL_BATCH_SIZE,
                                         INPUT_LENGTH,
                                         DEFAULT_TRAIN_CHRS,
                                         DEFAULT_VALIDATE_CHRS,
                                         DEFAULT_THRESHOLD_CHR,
                                         DEFAULT_PREDICT_THREADS,
                                         DEFAULT_ROUND,
                                         DEFAULT_TEST_CHRS,
                                         DEFAULT_BENCHMARKING_AGGREGATION_FUNCTION,
                                         DEFAULT_BENCHMARKING_AGGREGATION_THRESHOLD,
                                         DEFAULT_BENCHMARKING_BIN_SIZE,
                                         ALL_CHRS,
                                         AUTOSOMAL_CHRS,
                                         BINARY_OUTPUT_ACTIVATION,
                                         QUANT_OUTPUT_ACTIVATION,
                                         BINARY_LOSS,
                                         QUANT_LOSS,
                                         QUANT_LOSSES,
                                         QUANT_TARGET_SCALE_FACTOR,
                                         MAXATAC_DATA_REPO,
                                         MODEL_VERSIONS,
                                         DEFAULT_MODEL_VERSION,
                                         MODEL_DIRS
                                         )


def normalize_args(args, skip_list=[], cwd_abs_path=None):
    """
    Converts all relative path arguments to absolute
    ones relatively to the cwd_abs_path or current working directory.
    Skipped arguments and None will be returned unchanged.
    """
    cwd_abs_path = getcwd() if cwd_abs_path is None else cwd_abs_path
    normalized_args = {}
    for key, value in args.__dict__.items():
        if key not in skip_list and value is not None:
            if isinstance(value, list):
                for v in value:
                    normalized_args.setdefault(key, []).append(
                        get_absolute_path(v, cwd_abs_path)
                    )
            else:
                normalized_args[key] = get_absolute_path(value, cwd_abs_path)
        else:
            normalized_args[key] = value
    return argparse.Namespace(**normalized_args)


class NotImplementedOption(argparse.Action):
    """
    An option that is not implemented: passing it stops the run with an error.

    It is hidden from --help, and args.<dest> keeps its default. Defining it is what makes passing it an error,
    because parse_arguments uses parse_known_args and would silently ignore an unknown option.
    """

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs="?", help=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} is not implemented.")


def get_parser():
    """Build parsers with user input.
    
    There are currently parsers for the following subcommands:
    average, train, predict, normalize, data, variants, benchmark,
    threshold, peaks, prepare, rezoom
    
    Returns:
        argparse object
    """
    # Parent (general) parser
    parent_parser = argparse.ArgumentParser(add_help=False)

    general_parser = argparse.ArgumentParser(description="maxATAC-v2: deep neural networks predicting quantitative TF ChIP-seq signal "
                                                     "from ATAC-seq signal and DNA sequence",
                                         allow_abbrev=False)

    # Add subparsers to the general parser and require that one is provided
    subparsers = general_parser.add_subparsers()
    subparsers.required = True

    general_parser.add_argument("--version",
                                action="version",
                                version=get_version(),
                                help="Print version information and exit"
                                )

    general_parser.add_argument("--genome",
                                dest="genome",
                                type=str,
                                default="hg38",
                                required=False,
                                help="The reference genome build to use. Can be given before or after the subcommand. "
                                     "Default: hg38"
                                )

    #############################################
    # Data subparser
    #############################################
    data_parser = subparsers.add_parser("data",
                                        parents=[parent_parser],
                                        help="Download and install reference data."
                                        )

    # Set the default function
    data_parser.set_defaults(func=run_data)

    # Add arguments to the parser
    # default=SUPPRESS: a subparser default would overwrite --genome given before the subcommand
    # (the top-level default is hg38; parse_arguments turns it into a list for data)
    data_parser.add_argument("--genome",
                             dest="genome",
                             type=str,
                             nargs="+",
                             default=argparse.SUPPRESS,
                             required=False,
                             help="The reference genome build(s) to download, or all. Default: hg38"
                             )

    data_parser.add_argument("--output", "-o",
                             dest="output",
                             type=str,
                             default=os.path.join(os.path.expanduser('~'), "opt"),
                             required=False,
                             help="Output results directory."
                             )

    data_parser.add_argument("--data_repo",
                             dest="data_repo",
                             type=str,
                             default=MAXATAC_DATA_REPO,
                             required=False,
                             help="Git repository to install the reference data and models from. "
                                  "Default: " + MAXATAC_DATA_REPO
                             )

    data_parser.add_argument("--data_version",
                             dest="data_version",
                             type=str,
                             default=None,
                             required=False,
                             help="Tag or branch of the data repository to install (e.g. v2.0.0b1), or 'latest' "
                                  "for the newest commit on its default branch. Default: the tag matching this "
                                  "maxATAC-v2 version (" + get_version() + "); development versions and "
                                  "versions without a matching tag install the latest data."
                             )

    data_parser.add_argument("-y", "--yes",
                             dest="yes",
                             action="store_true",
                             default=False,
                             help="Overwrite an existing data directory, including any maxATAC v1 models, "
                                  "without asking for confirmation."
                             )

    data_parser.add_argument("--loglevel",
                             dest="loglevel",
                             type=str,
                             default="info",
                             choices=LOG_LEVELS.keys(),
                             help="Logging level. Default: " + DEFAULT_LOG_LEVEL
                             )

    #############################################
    # Average subparser
    #############################################
    # Add a subparser for the average function
    average_parser = subparsers.add_parser("average",
                                           parents=[parent_parser],
                                           help="Average bigwig files together."
                                           )

    # Set the default function
    average_parser.set_defaults(func=run_averaging)

    # Add required arguments to the parser
    average_parser.add_argument("-i",
                                dest="bigwig_files",
                                type=str,
                                nargs="+",
                                required=True,
                                help="Input bigwig files."
                                )

    average_parser.add_argument("-n", "--name", "--prefix",
                                dest="name",
                                type=str,
                                required=True,
                                help="Output filename base. The extension .bw will be added to the name."
                                )

    average_parser.add_argument("-q", "--quant",
                                dest="quant",
                                action='store_true',
                                required=False,
                                help="Round the averaged values to --decimal_points decimals (default 2). Intended for "
                                     "quantitative prediction or ChIP-seq signal tracks."
                                )


    # Add optional arguments to the parser
    # dest must be chrom_sizes: update_reference_genome_paths fills that attribute from --genome when unset
    average_parser.add_argument("-cs", "--chrom_sizes", "--chromosome_sizes",
                                dest="chrom_sizes",
                                type=str,
                                help="Input chromosome sizes file. Default: the chromosome sizes of --genome"
                                )

    average_parser.add_argument("-c", "--chroms", "--chromosomes",
                                dest="chromosomes",
                                type=str,
                                nargs="+",
                                default=AUTOSOMAL_CHRS,
                                help="Chromosomes for averaging. Default: 1-22"
                                )

    average_parser.add_argument("--genome",
                                dest="genome",
                                type=str,
                                default=argparse.SUPPRESS,
                                required=False,
                                help="The reference genome build to which the input file was aligned."
                                )
  
    average_parser.add_argument("--max_zooms",
                                dest="max_zooms",
                                type=int,
                                default=DEFAULT_MAX_ZOOMS,
                                required=False,
                                help="The number of zoom levels that should be computed for the averaged bigWig file. "
                                     "Default: " + str(DEFAULT_MAX_ZOOMS)
                                )
    
    average_parser.add_argument("-o", "--output", "--output_dir",
                                dest="output_dir",
                                type=str,
                                default=os.getcwd(),
                                help="Output directory. Default: Output to current working directory."
                                )

    average_parser.add_argument("--loglevel",
                                dest="loglevel",
                                type=str,
                                default="info",
                                choices=LOG_LEVELS.keys(),
                                help="Logging level. Default: " + DEFAULT_LOG_LEVEL
                                )

    average_parser.add_argument("--decimal_points",
                                dest="decimal_points",
                                type=int,
                                default=2,
                                help="Number of decimals to round the averaged values to when --quant is set. Default: 2"
                                )

    #############################################
    # Predict subparser
    #############################################
    predict_parser = subparsers.add_parser("predict",
                                           parents=[parent_parser],
                                           help="Predict transcription factor binding.",
                                           )

    # Set the default function
    predict_parser.set_defaults(func=run_prediction)

    # Add arguments to the parser
    group = predict_parser.add_mutually_exclusive_group(required=True)

    group.add_argument("-tf", "--tf_name",
                       dest="TF",
                       type=str,
                       help="The TF name for prediction"
                       )

    group.add_argument("-m", "--model",
                       dest="model",
                       type=str,
                       help="Trained maxATAC model .h5 file."
                       )

    predict_parser.add_argument("--model_version",
                                dest="model_version",
                                type=str,
                                choices=MODEL_VERSIONS,
                                default=DEFAULT_MODEL_VERSION,
                                help="Model set to use. v2: maxATAC-v2 models and <TF>_cross_celltype.tsv "
                                     "calibration tables, from " + MODEL_DIRS["v2"] + "/ in the data directory. "
                                     "v1: maxATAC v1 (binary) models and "
                                     "<TF>_validationPerformance_vs_thresholdCalibration.tsv tables, from " +
                                     MODEL_DIRS["v1"] + "/. Decides where --tf_name looks and how --cutoff_file "
                                     "is read. Default: " + DEFAULT_MODEL_VERSION
                                )

    # Deprecated no-op kept so older command lines still parse: whether a prediction is
    # quantitative follows from the model given via --tf_name/--model, not from a flag.
    predict_parser.add_argument("--quant",
                                dest="quant",
                                action='store_true',
                                default=False,
                                help=argparse.SUPPRESS
                                )

    predict_parser.add_argument("--seq", "--sequence",
                                dest="sequence",
                                type=str,
                                help="Genome sequence 2bit file."
                                )
    
    predict_parser.add_argument("--genome",
                                dest="genome",
                                type=str,
                                default=argparse.SUPPRESS,
                                required=False,
                                help="The reference genome build to which the input file was aligned."
                               )
  
    predict_parser.add_argument("--max_zooms",
                                dest="max_zooms",
                                type=int,
                                default=DEFAULT_MAX_ZOOMS,
                                required=False,
                                help="The number of zoom levels that should be computed for the output bigWig file. "
                                     "Default: " + str(DEFAULT_MAX_ZOOMS)
                                )

    predict_parser.add_argument("-i", "-s", "--signal",
                                dest="signal",
                                type=str,
                                required=True,
                                help="Input ATACseq bigwig file."
                                )

    predict_parser.add_argument("--ablation_type",
                                dest="ablation_type",
                                type=str,
                                choices=["none", "signal", "sequence"],
                                default="none",
                                help="Ablate part of the input before prediction. 'signal' replaces the "
                                     "ATAC-seq signal channel with a fixed value (see --ablation_value); "
                                     "'sequence' dinucleotide-shuffles the DNA sequence channels. "
                                     "Default: none (no ablation)."
                                )

    predict_parser.add_argument("--ablation_value",
                                dest="ablation_value",
                                type=float,
                                default=0.0,
                                help="Fixed value to substitute into the ATAC-seq signal channel when "
                                     "--ablation_type signal is used. Default: 0.0"
                                )

    predict_parser.add_argument("-o", "--output",
                                dest="output_directory",
                                type=str,
                                default="./prediction_results",
                                help="Folder for prediction results. Default: ./prediction_results"
                                )

    predict_parser.add_argument("-bl", "--blacklist",
                                dest="blacklist",
                                type=str,
                                help="The blacklisted regions to exclude in BED format"
                                )

    predict_parser.add_argument("--bed", "--peaks", "--regions", "--roi", "-roi",
                                dest="roi",
                                default=False,
                                required=False,
                                help="Bed file with ranges for input sequences to be used in prediction. \
                                      Default: None, predictions are done on the whole chromosome."
                                )

    predict_parser.add_argument("--windows", "-w",
                                dest="windows",
                                required=False,
                                help="Bed file with ranges to use for windows. These windows must 1,024 bp wide and \
                                    generated with an uniform step size. These will replace windows generated de novo."
                                )

    predict_parser.add_argument("--loglevel",
                                dest="loglevel",
                                type=str,
                                default="info",
                                choices=LOG_LEVELS.keys(),
                                help="Logging level. Default: " + DEFAULT_LOG_LEVEL
                                )

    predict_parser.add_argument("--batch_size",
                                dest="batch_size",
                                type=int,
                                default=10000,
                                help="Number of regions to predict on at a time"
                                )

    predict_parser.add_argument("--step_size",
                                dest="step_size",
                                type=int,
                                default=int(INPUT_LENGTH / 4),
                                help="Step size to use to build sliding window regions"
                                )

    predict_parser.add_argument("-n", "--name", "--prefix",
                                dest="name",
                                required=True,
                                type=str,
                                help="String to use for filename. This should not include extensions. \
                                      Example: GM12878_CTCF"
                                )

    predict_parser.add_argument("-cs", "-chrom_sizes", "--chrom_sizes", "--chromosome_sizes",
                                dest="chrom_sizes",
                                type=str,
                                help="Chromosome sizes file"
                                )

    predict_parser.add_argument("-c", "-chroms", "--chromosomes",
                                dest="chromosomes",
                                type=str,
                                nargs="+",
                                default=AUTOSOMAL_CHRS,
                                help="Chromosomes from --chromosomes fixed for prediction. \
                                      Default: All chromosomes chr1-22"
                                )

    predict_parser.add_argument("-ct", "-cutoff_type", "--cutoff_type",
                                dest="cutoff_type",
                                default="F1",
                                type=str,
                                choices=["Precision", "Recall", "F1", "Peak_Recall", "log2FC"],
                                help="Metric whose calibration grid is used to pick the peak calling \
                                      threshold. Peak_Recall is the fraction of unique ChIP-seq peaks \
                                      recovered (v2 tables only); log2FC is log2(precision / random \
                                      precision) (v1 tables only). Default: F1"
                                )

    predict_parser.add_argument("-cv", "-cutoff_value", "--cutoff_value",
                                dest="cutoff_value",
                                type=float,
                                help="Cutoff value for the cutoff type provided. Optional for F1, where \
                                      omitting it selects the threshold with the highest F1."
                                )

    predict_parser.add_argument("-cf", "-cutoff_file", "--cutoff_file",
                                dest="cutoff_file",
                                type=str,
                                help="Threshold calibration table used to turn --cutoff_type/--cutoff_value \
                                      into a peak calling threshold on the prediction-score scale: \
                                      <prefix>_cross_celltype.tsv from `maxatac threshold` for v2, or a v1 \
                                      <TF>_validationPerformance_vs_thresholdCalibration.tsv with \
                                      --model_version v1. Resolved from the bundled table of --model_version \
                                      when --tf_name is used; an explicit path always wins. Without it, peak \
                                      calling is skipped."
                                )

    predict_parser.add_argument("-skip_call_peaks", "--skip_call_peaks",
                                dest="skip_call_peaks",
                                action="store_true",
                                default=False,
                                required=False,
                                help="Skip calling peaks on prediction tracks"
                                )
    
    predict_parser.add_argument("--threads",
                                dest="threads",
                                type=int,
                                default=DEFAULT_PREDICT_THREADS,
                                help="Maximum number of chromosomes to predict in parallel. Each process loads "
                                     "the full model and genome, so lower this if you run out of memory. "
                                     "Capped by the number of chromosomes and available CPUs. Default: "
                                     + str(DEFAULT_PREDICT_THREADS)
                                )

    #############################################
    # Train parser
    #############################################
    train_parser = subparsers.add_parser("train",
                                         parents=[parent_parser],
                                         help="Train a maxATAC model."
                                         )

    # Set the default function
    train_parser.set_defaults(func=run_training)

    # Add arguments to the parser
    train_parser.add_argument("--quant",
                              dest="quant",
                              action='store_true',
                              default=False,
                              help="Train a quantitative model: targets are the mean ChIP-seq signal per 32 bp bin "
                                   "and a regression loss is used. Without this "
                                   "flag a binary (0/1 per bin, cross-entropy) model is trained."
                              )

    train_parser.add_argument("--loss",
                              dest="loss",
                              type=str,
                              default=None,
                              choices=[BINARY_LOSS] + QUANT_LOSSES,
                              help="Loss function. Binary models only support " + BINARY_LOSS + ". Quantitative "
                                   "(--quant) models accept: " + ", ".join(QUANT_LOSSES) + ". "
                                   "Default: " + BINARY_LOSS + " for binary models, " + QUANT_LOSS + " for --quant models."
                              )

    train_parser.add_argument("--target_scale_factor",
                              dest="target_scale_factor",
                              action=NotImplementedOption,
                              default=QUANT_TARGET_SCALE_FACTOR
                              )

    train_parser.add_argument("--genome",
                              dest="genome",
                              type=str,
                              default=argparse.SUPPRESS,
                              required=False,
                              help="The reference genome build to which the input file was aligned."
                              )

    train_parser.add_argument("--sequence",
                              dest="sequence",
                              type=str,
                              help="Genome sequence 2bit file"
                              )

    train_parser.add_argument("--meta_file",
                              dest="meta_file",
                              type=str,
                              required=True,
                              help="Meta file containing ATAC Signal and peak path for all cell lines (.tsv format)"
                              )

    train_parser.add_argument("--train_roi",
                              dest="train_roi",
                              type=str,
                              required=False,
                              help="Optional BED format file that will be used as the training regions of interest "
                                   "instead of using the peak files to build training regions"
                              )

    train_parser.add_argument("--validate_roi",
                              dest="validate_roi",
                              type=str,
                              required=False,
                              help="Optional BED format file that will be used as the validation regions of interest "
                                   "instead of using the peak files to build validation regions"
                              )

    train_parser.add_argument("--output_activation",
                              dest="output_activation",
                              type=str,
                              required=False,
                              default=None,
                              help="Activation function used for model output layer (any Keras activation name). "
                                   "Default: " + BINARY_OUTPUT_ACTIVATION + " for binary models, "
                                   + QUANT_OUTPUT_ACTIVATION + " for --quant models."
                              )

    train_parser.add_argument("--chroms",
                              dest="chroms",
                              type=str,
                              nargs="+",
                              required=False,
                              default=DEFAULT_TRAIN_VALIDATE_CHRS,
                              help="Chromosome list to use for training and validation."
                              )

    train_parser.add_argument("--tchroms",
                              dest="tchroms",
                              type=str,
                              nargs="+",
                              required=False,
                              default=DEFAULT_TRAIN_CHRS,
                              help="Chromosome list to use for training."
                              )

    train_parser.add_argument("--vchroms",
                              dest="vchroms",
                              type=str,
                              nargs="+",
                              required=False,
                              default=DEFAULT_VALIDATE_CHRS,
                              help="Chromosome list to use for validation"
                              )

    train_parser.add_argument("--arch",
                              dest="arch",
                              type=str,
                              required=False,
                              default="DCNN_V2",
                              choices=["DCNN_V2"],
                              help="Specify the model architecture. Currently only DCNN_V2 is supported. "
                                   "Default: DCNN_V2"
                              )

    train_parser.add_argument("--rand_ratio",
                              dest="rand_ratio",
                              type=float,
                              required=False,
                              default=0,
                              help="Ratio for controlling fraction of random sequences in each training batch. "
                                   "Default: 0 "
                              )

    train_parser.add_argument("--seed",
                              dest="seed",
                              type=int,
                              default=random.randint(1, 99999),
                              help="Seed for pseudo-random generanor. Default: random int [1, 99999]"
                              )

    train_parser.add_argument("--weights",
                              dest="weights",
                              type=str,
                              help="Weights to initialize model before training. Default: do not load"
                              )

    train_parser.add_argument("--epochs",
                              dest="epochs",
                              type=int,
                              default=DEFAULT_TRAIN_EPOCHS,
                              help="Number of training epochs. Default: " + str(DEFAULT_TRAIN_EPOCHS)
                              )

    train_parser.add_argument("--batches",
                              dest="batches",
                              type=int,
                              default=DEFAULT_TRAIN_BATCHES_PER_EPOCH,
                              help="Number of training batches per epoch. Default: " + str(
                                  DEFAULT_TRAIN_BATCHES_PER_EPOCH)
                              )

    train_parser.add_argument("--batch_size",
                              dest="batch_size",
                              type=int,
                              default=BATCH_SIZE,
                              help="Number of examples per batch. Default: " + str(BATCH_SIZE)
                              )

    train_parser.add_argument("--val_batch_size",
                              dest="val_batch_size",
                              type=int,
                              default=VAL_BATCH_SIZE,
                              help="Number of examples per batch. Default: " + str(VAL_BATCH_SIZE)
                              )

    train_parser.add_argument("--prefix",
                              dest="prefix",
                              type=str,
                              default="maxatac_model",
                              help="Output prefix for the model (.h5) and log files. Default: maxatac_model"
                              )

    train_parser.add_argument("--output",
                              dest="output",
                              type=str,
                              default="./training_results",
                              help="Folder for training results. Default: ./training_results"
                              )

    train_parser.add_argument("--plot",
                              dest="plot",
                              action="store_true",
                              default=True,
                              help="Plot model structure and training history. Default: True"
                              )

    train_parser.add_argument("--dense",
                              dest="dense",
                              action="store_true",
                              default=False,
                              help="If True, then make a dense layer before model output. Default: False"
                              )

    train_parser.add_argument("--threads",
                              dest="threads",
                              type=int,
                              default=get_cpu_count(),
                              help="Number of processes to run training in parallel. Default: available CPU count"
                              )

    train_parser.add_argument("--loglevel",
                              dest="loglevel",
                              type=str,
                              default="info",
                              choices=LOG_LEVELS.keys(),
                              help="Logging level. Default: " + DEFAULT_LOG_LEVEL
                              )

    train_parser.add_argument("--shuffle_cell_type",
                              dest="shuffle_cell_type",
                              action="store_true",
                              default=True,
                              help="If shuffle_cell_type, then shuffle training ROI cell type label"
                              )

    train_parser.add_argument("--rev_comp",
                              dest="rev_comp",
                              action="store_true",
                              default=False,
                              help="If rev_comp, then use the reverse complement in training"
                              )

    train_parser.add_argument("--multiprocessing",
                              dest="multiprocessing",
                              action="store_true",
                              default=False,
                              help="If multiprocessing, then use multiprocessing with tf.keras.fit()"
                              )

    train_parser.add_argument("--max_queue_size",
                              dest="max_queue_size",
                              help="The max number of workers to spin up. These workers will load data and wait for fit."
                              )

    train_parser.add_argument("--save_roi",
                              dest="save_roi",
                              action="store_true",
                              default=False,
                              help="Saves ROI file and stats generated for training"
                              )

    train_parser.add_argument("--blacklist",
                              dest="blacklist",
                              type=str,
                              help="Blacklist regions to exclude in BED format"
                              )

    train_parser.add_argument("--chrom_sizes",
                              dest="chrom_sizes",
                              type=str,
                              help="Chromosome sizes file"
                              )

    #############################################
    # Normalize parser
    #############################################
    # Add a subparser for the normalize function
    normalize_parser = subparsers.add_parser("normalize",
                                             parents=[parent_parser],
                                             help="Normalize bigwig signal tracks."
                                             )

    # Set the default function
    normalize_parser.set_defaults(func=run_normalization)

    # Add arguments to the parser
    normalize_parser.add_argument("-i", "--signal",
                                  dest="signal",
                                  type=str,
                                  required=True,
                                  help="Input .bigwig file."
                                 )

    normalize_parser.add_argument("-n", "--name", "--prefix",
                                  required=True,
                                  dest="name",
                                  type=str,
                                  help="Name to use for filename"
                                 )

    normalize_parser.add_argument("-cs", "--chrom_sizes", "--chromosome_sizes",
                                  dest="chrom_sizes",
                                  type=str,
                                  help="Chrom sizes file"
                                 )

    normalize_parser.add_argument("-c", "--chroms", "--chromosomes",
                                  dest="chromosomes",
                                  type=str,
                                  nargs="+",
                                  default=AUTOSOMAL_CHRS,
                                  help="Chromosomes for normalization. Default: 1-22 from the hg38 genome"
                                  )

    normalize_parser.add_argument("--genome",
                                  dest="genome",
                                  type=str,
                                  default=argparse.SUPPRESS,
                                  required=False,
                                  help="The reference genome build to use."
                                )

    normalize_parser.add_argument("-o", "--output", "--output_dir",
                                  dest="output_dir",
                                  type=str,
                                  default=os.getcwd(),
                                  help="Output directory. Default: Output to current working directory."
                                 )

    normalize_parser.add_argument("--min",
                                  dest="min",
                                  required=False,
                                  type=int,
                                  default=0,
                                  help="The minimum value to use for normalization"
                                 )

    normalize_parser.add_argument("--max",
                                  dest="max",
                                  type=int,
                                  required=False,
                                  default=False,
                                  help="The maximum value to use for normalization"
                                 )

    normalize_parser.add_argument("--clip",
                                  dest="clip",
                                  action="store_true",
                                  default=False,
                                  help="Clip min-max normalized values to the range [0, 1]. Default: False"
                                  )

    normalize_parser.add_argument("--method",
                                  dest="method",
                                  type=str,
                                  default="min-max",
                                  choices=["min-max", "zscore", "arcsinh", "log1p", "sqrt",
                                           "three_fourths", "three_eighths"],
                                  help="The method to use for normalization. min-max is the ATAC-seq input "
                                       "normalization used by maxATAC; the variance-stabilizing transforms "
                                       "(arcsinh, log1p, sqrt, three_fourths, three_eighths) are provided "
                                       "for preparing quantitative ChIP-seq target tracks. Default: min-max"
                                  )

    normalize_parser.add_argument("--max_zooms",
                                  dest="max_zooms",
                                  type=int,
                                  default=DEFAULT_MAX_ZOOMS,
                                  required=False,
                                  help="The number of zoom levels that should be computed for the normalized bigWig file. "
                                       "Default: " + str(DEFAULT_MAX_ZOOMS)
                                  )

    normalize_parser.add_argument("--max_percentile",
                                  dest="max_percentile",
                                  type=int,
                                  default=99,
                                  help="The maximum percentile to use for normalization"
                                 )

    normalize_parser.add_argument("--loglevel",
                                  dest="loglevel",
                                  type=str,
                                  default="info",
                                  choices=LOG_LEVELS.keys(),
                                  help="Logging level. Default: " + DEFAULT_LOG_LEVEL
                                 )

    normalize_parser.add_argument("--blacklist_bw",
                                  dest="blacklist_bw",
                                  type=str,
                                  help="The blacklisted regions to exclude (BigWig file format)"
                                 )

    #############################################
    # Benchmark subparser
    #############################################
    benchmark_parser = subparsers.add_parser("benchmark",
                                             parents=[parent_parser],
                                             help="Benchmark predictions against a gold standard."
                                             )

    # Set the default function
    benchmark_parser.set_defaults(func=run_benchmarking)

    # Add arguments to the parser
    # Add arguments to the parser
    # Required unless --random (checked in parse_arguments): the random baselines do not read the prediction
    benchmark_parser.add_argument("--bw", "--bigwig", "-bw",
                                  dest="prediction",
                                  type=str,
                                  help="Prediction bigWig file"
                                  )

    # BED predictions cannot be read; kept so that passing one gives a clear error instead of being ignored
    benchmark_parser.add_argument("-bed", "--bed",
                                  dest="prediction",
                                  action=NotImplementedOption
                                  )

    benchmark_parser.add_argument("--alternative_prediction",
                                  dest="alternative_prediction",
                                  type=str,
                                  default=None,
                                  help="Optional second prediction bigWig file to combine with the primary prediction before benchmarking"
                                  )

    benchmark_parser.add_argument("--prediction_combine_operation",
                                  dest="prediction_combine_operation",
                                  type=str,
                                  choices=["mean", "max", "rank_max"],
                                  default="mean",
                                  help="How to combine bins from the primary and alternative prediction bigWig files. "
                                       "mean / max combine raw values where both provide one. rank_max converts each "
                                       "track to per-chromosome percentile ranks (zero and missing bins get 0) and "
                                       "takes the max; precision-recall benchmark only, not with --quant. Default: mean"
                                  )

    benchmark_parser.add_argument("--quant_gold_standard",
                                  dest="quant_gold_standard",
                                  type=str,
                                  help="Quantitative gold standard bigWig (e.g. ChIP-seq signal on the same scale as "
                                       "the model targets). Required with --quant."
                                  )

    benchmark_parser.add_argument("--quant_gs_null",
                                  dest="quant_gs_null",
                                  type=str,
                                  help="Null-model bigWig for the quantitative gold standard, typically the average of "
                                       "the quantitative gold standard tracks across all cell types for the TF "
                                       "(build it with `maxatac average --quant`). R2_pred = 1 - SSE(prediction) / "
                                       "SSE(null). Required with --quant."
                                  )

    benchmark_parser.add_argument("--gold_standard",
                                  dest="gold_standard",
                                  type=str,
                                  required=True,
                                  help="Binary gold standard bigWig (1 = TF bound, 0 = unbound). Used for the "
                                       "precision-recall benchmark; with --quant it only supplies chromosome sizes."
                                  )

    benchmark_parser.add_argument("--peak_based",
                                  dest="peak_based",
                                  action='store_true',
                                  default=False,
                                  help="Compute the precision-recall curve on gold-standard peak membership (a peak "
                                       "counts as recovered once any of its bins is predicted) instead of per bin. "
                                       "Binary benchmark only."
                                  )

    benchmark_parser.add_argument("--random",
                                  dest="random",
                                  action='store_true',
                                  default=False,
                                  help="With --peak_based, compute only the random baselines, Random AUP-UCPeR and "
                                       "Random P@10%%UCPeR, from the gold standard, bin size and blacklist/whitelist. "
                                       "The prediction is not read, so --bw is optional. Writes "
                                       "<prefix>_<chromosome>_<bin_size>bp_random_UCPeR.tsv instead of the PRC file."
                                  )

    benchmark_parser.add_argument("--quant",
                                  dest="quant",
                                  action='store_true',
                                  default=False,
                                  help="Benchmark a quantitative prediction: reports MAE, R2_pred, Pearson and "
                                       "Spearman correlation against --quant_gold_standard (using --quant_gs_null as "
                                       "the null model) and writes an observed-vs-predicted scatter plot, instead of "
                                       "the precision-recall / AUPRC analysis."
                                  )

    benchmark_parser.add_argument("-c", "--chroms", "--chromosomes",
                                  dest="chromosomes",
                                  type=str,
                                  nargs="+",
                                  default=DEFAULT_TEST_CHRS,
                                  help="Chromosomes list for analysis. Each chromosome is benchmarked over its whole "
                                       "length. Default: " + " ".join(DEFAULT_TEST_CHRS)
                                  )

    benchmark_parser.add_argument("--bin_size",
                                  dest="bin_size",
                                  type=int,
                                  default=DEFAULT_BENCHMARKING_BIN_SIZE,
                                  help="Bin size to split prediction and control data before running prediction. \
                                        Default: " + str(DEFAULT_BENCHMARKING_BIN_SIZE)
                                  )

    benchmark_parser.add_argument("--agg",
                                  dest="agg_function",
                                  type=str,
                                  default=DEFAULT_BENCHMARKING_AGGREGATION_FUNCTION,
                                  choices=["max", "mean", "min", "sum"],
                                  help="Aggregation function used to combine base-pair values into bins. max is the "
                                       "binary default; mean is usually more appropriate for quantitative tracks. "
                                       "Default: " + DEFAULT_BENCHMARKING_AGGREGATION_FUNCTION
                                  )

    benchmark_parser.add_argument("--agg_threshold",
                                  dest="agg_threshold",
                                  type=float,
                                  default=DEFAULT_BENCHMARKING_AGGREGATION_THRESHOLD,
                                  help="Threshold used when --agg sum is selected (binary benchmark only). The summed \
                                        gold standard value is divided by the bin size and binarized to 1.0 when it \
                                        is greater than or equal to this value. Default: " + str(DEFAULT_BENCHMARKING_AGGREGATION_THRESHOLD)
                                  )

    benchmark_parser.add_argument("--genome",
                                  dest="genome",
                                  type=str,
                                  default=argparse.SUPPRESS,
                                  required=False,
                                  help="The reference genome build to which the input file was aligned."
                                 )
    
    benchmark_parser.add_argument("--round_predictions",
                                  dest="round_predictions",
                                  type=int,
                                  default=DEFAULT_ROUND,
                                  help="Round binned prediction values to this number of decimal places (binary "
                                       "benchmark only). Default: " + str(DEFAULT_ROUND)
                                  )

    benchmark_parser.add_argument("-n", "--name", "--prefix",
                                  dest="prefix",
                                  type=str,
                                  required=True,
                                  help="Prefix for the file name"
                                  )

    benchmark_parser.add_argument("-o", "--output_directory",
                                  dest="output_directory",
                                  type=str,
                                  default="./benchmarking_results",
                                  help="Folder for benchmarking results. Default: ./benchmarking_results"
                                  )

    benchmark_parser.add_argument("--loglevel",
                                  dest="loglevel",
                                  type=str,
                                  default="info",
                                  choices=LOG_LEVELS.keys(),
                                  help="Logging level. Default: " + DEFAULT_LOG_LEVEL
                                  )

    benchmark_parser.add_argument("--blacklist_bw",
                                  dest="blacklist_bw",
                                  type=str,
                                  help="The blacklisted regions to exclude in BigWig format"
                                  )

    benchmark_parser.add_argument("--whitelist_bw",
                                  dest="whitelist_bw",
                                  type=str,
                                  default=None,
                                  help="The whitelisted regions to include in BigWig format"
                                  )

    benchmark_parser.add_argument("--plot",
                                  dest="plot",
                                  action="store_true",
                                  default=False,
                                  required=False,
                                  help="Write a precision-recall curve PNG next to the results TSV (binary benchmark "
                                       "only; the quantitative benchmark always writes a scatter plot)."
                                  )

    # Deprecated upstream flag kept as a no-op so older command lines still parse (plotting is off by default)
    benchmark_parser.add_argument("-skip_plot", "--skip_plot",
                                  dest="skip_plot",
                                  action="store_true",
                                  default=False,
                                  required=False,
                                  help=argparse.SUPPRESS
                                  )
    #############################################
    # Peaks subparser
    #############################################
    peaks_parser = subparsers.add_parser("peaks",
                                         parents=[parent_parser],
                                         help="Call peaks on a maxATAC prediction bigwig."
                                         )

    # Set the default function
    peaks_parser.set_defaults(func=run_call_peaks)

    # Add arguments to the parser
    # dest values must match run_call_peaks: args.prefix and args.output
    peaks_parser.add_argument("-n", "--name", "-prefix", "--prefix",
                              dest="prefix",
                              type=str,
                              required=False,
                              help="Output prefix filename. Defaults: remove .bw extension."
                              )

    peaks_parser.add_argument("-bin", "--bin_size",
                              dest="BIN_SIZE",
                              type=int,
                              default=32,
                              help="Bin size to use for peak calling"
                              )

    peaks_parser.add_argument("-o", "--output",
                              dest="output",
                              type=str,
                              default="./peaks",
                              help="Output directory."
                              )

    peaks_parser.add_argument("-i", "--input_bigwig",
                              dest="input_bigwig",
                              type=str,
                              required=True,
                              help="Input bigwig"
                              )

    peaks_parser.add_argument("-cutoff_type", "--cutoff_type",
                              dest="cutoff_type",
                              default="F1",
                              type=str,
                              choices=["Precision", "Recall", "F1", "Peak_Recall", "log2FC"],
                              help="Metric whose calibration grid is used to pick the peak calling \
                                    threshold. Peak_Recall is the fraction of unique ChIP-seq peaks \
                                    recovered (v2 tables only); log2FC is log2(precision / random \
                                    precision) (v1 tables only). Default: F1"
                              )

    peaks_parser.add_argument("-cutoff_value", "--cutoff_value",
                              dest="cutoff_value",
                              type=float,
                              help="Cutoff value for the cutoff type provided. Optional for F1, where \
                                    omitting it selects the threshold with the highest F1."
                              )

    peaks_parser.add_argument("-cutoff_file", "--cutoff_file",
                              required=True,
                              dest="cutoff_file",
                              type=str,
                              help="Threshold calibration table: <TF>_cross_celltype.tsv (v2, in " +
                                   MODEL_DIRS["v2"] + "/<TF>/ of the data directory) or, with --model_version "
                                   "v1, <TF>_validationPerformance_vs_thresholdCalibration.tsv (in " +
                                   MODEL_DIRS["v1"] + "/<TF>/)"
                              )

    peaks_parser.add_argument("--model_version",
                              dest="model_version",
                              type=str,
                              choices=MODEL_VERSIONS,
                              default=DEFAULT_MODEL_VERSION,
                              help="Format of --cutoff_file: v2 for maxATAC-v2 tables, v1 for maxATAC v1 "
                                   "tables. Default: " + DEFAULT_MODEL_VERSION
                              )

    peaks_parser.add_argument("-c", "--chroms", "--chromosomes", "-chromosomes",
                              dest="chromosomes",
                              type=str,
                              nargs="+",
                              default=AUTOSOMAL_CHRS,
                              help="Chromosomes list for analysis. Each chromosome is used over its whole length. "
                                   "'all' means chr1-22. Default: chr1-22"
                              )

    peaks_parser.add_argument("--loglevel",
                              dest="loglevel",
                              type=str,
                              default="info",
                              choices=LOG_LEVELS.keys(),
                              help="Logging level. Default: " + DEFAULT_LOG_LEVEL
                              )

    #############################################
    # Variants subparser
    #############################################
    variants_parser = subparsers.add_parser("variants",
                                            parents=[parent_parser],
                                            help="Predict sequence specific transcription factor binding."
                                            )

    # Set the default function
    variants_parser.set_defaults(func=run_variants)

    # Add arguments to the parser
    variants_parser.add_argument("-m", "--model",
                                 dest="model",
                                 type=str,
                                 required=True,
                                 help="maxATAC model"
                                 )

    variants_parser.add_argument("-i", "-bw", "-signal", "--signal",
                                 dest="input_bigwig",
                                 type=str,
                                 required=True,
                                 help="Input ATAC-seq signal"
                                 )

    variants_parser.add_argument("-o", "--output",
                                 dest="output_dir",
                                 type=str,
                                 default="./variants",
                                 help="Output directory."
                                 )

    variants_parser.add_argument("-n", "--name", "--prefix",
                                 dest="name",
                                 type=str,
                                 required=True,
                                 help="Output filename without extension. Example: Tcell_chr1_rs1234_CTCF"
                                 )

    variants_parser.add_argument("--genome",
                                 dest="genome",
                                 type=str,
                                 default=argparse.SUPPRESS,
                                 required=False,
                                 help="The reference genome build to which the input file was aligned."
                                 )

    variants_parser.add_argument("-s", "--sequence",
                                 dest="sequence",
                                 type=str,
                                 help="Input 2bit DNA sequence"
                                 )

    variants_parser.add_argument("-c", "-chroms", "--chromosomes",
                                 dest="chromosomes",
                                 nargs="+",
                                 default=ALL_CHRS,
                                 help="Chromosomes to limit prediction to"
                                 )

    variants_parser.add_argument("-variants_bed", "--variants_bed",
                                 dest="variants_bed",
                                 required=True,
                                 help="The variant start position in BED format with the nucleotide at that position"
                                 )

    variants_parser.add_argument("-roi", "--roi",
                                 dest="roi",
                                 required=False,
                                 help="A bed file of LD blocks to predict in specifically"
                                 )

    variants_parser.add_argument("--loglevel",
                                 dest="loglevel",
                                 type=str,
                                 default="info",
                                 choices=LOG_LEVELS.keys(),
                                 help="Logging level. Default: " + DEFAULT_LOG_LEVEL
                                 )

    variants_parser.add_argument("--blacklist",
                                 dest="blacklist",
                                 type=str,
                                 help="The blacklisted regions to exclude in bed format."
                                 )

    variants_parser.add_argument("-cs", "--chrom_sizes", "-chromosome_sizes",
                                 dest="chrom_sizes",
                                 type=str,
                                 help="Chrom sizes file. Default: hg38 chrom sizes"
                                 )

    variants_parser.add_argument("--step_size",
                                 dest="step_size",
                                 type=int,
                                 default=256,
                                 help="Step size to use to stagger prediction windows. Default: 256 bp (i.e. 1,024/4)"
                                 )

    #############################################
    # Prepare subparser
    #############################################
    prepare_parser = subparsers.add_parser("prepare",
                                           parents=[parent_parser],
                                           help="Prepare ATAC-seq data for maxATAC."
                                           )

    # Set the default function
    prepare_parser.set_defaults(func=run_prepare)

    # Add arguments to the parser
    prepare_parser.add_argument("-i", "--input",
                                dest="input",
                                type=str,
                                required=True,
                                help="Input BAM or scATAC fragments file"
                                )

    prepare_parser.add_argument("-o", "--output",
                                dest="output_dir",
                                type=str,
                                required=True,
                                help="Output directory path"
                                )

    prepare_parser.add_argument("-prefix", "--prefix", "-name", "-n",
                                dest="name",
                                type=str,
                                required=True,
                                help="Filename prefix to use as the basename"
                                )

    prepare_parser.add_argument("-cs", "--chrom_sizes", "--chromosome_sizes",
                                dest="chrom_sizes",
                                type=str,
                                help="Chrom sizes file. Default: hg38 chrom sizes"
                                )

    prepare_parser.add_argument("-slop", "--slop",
                                dest="slop",
                                type=int,
                                default=20,
                                help="The slop size to use around the Tn5 cut sites."
                                )

    prepare_parser.add_argument("-rpm", "--rpm_factor",
                                dest="rpm_factor",
                                type=int,
                                default=20000000,
                                help="The RPM factor to use for scaling your read depth normalized signal."
                                )

    prepare_parser.add_argument("--blacklist",
                                dest="blacklist",
                                type=str,
                                help="The blacklisted regions to exclude in bed format."
                                )

    prepare_parser.add_argument("--blacklist_bw",
                                dest="blacklist_bw",
                                type=str,
                                help="The blacklisted regions to exclude in bigwig format."
                                )

    prepare_parser.add_argument("-c", "-chroms", "--chromosomes",
                                dest="chromosomes",
                                type=str,
                                nargs="+",
                                default=AUTOSOMAL_CHRS,
                                help="The chromosomes to include in the final output."
                                )

    prepare_parser.add_argument("--genome",
                                dest="genome",
                                type=str,
                                default=argparse.SUPPRESS,
                                required=False,
                                help="The reference genome build to which the input file was aligned."
                                )

    prepare_parser.add_argument("--max_zooms",
                                dest="max_zooms",
                                type=int,
                                default=DEFAULT_MAX_ZOOMS,
                                required=False,
                                help="The number of zoom levels that should be computed for the normalized output "
                                     "bigWig file. Default: " + str(DEFAULT_MAX_ZOOMS)
                                )

    prepare_parser.add_argument("-t", "-threads", "--threads",
                                dest="threads",
                                type=int,
                                default=get_cpu_count(),
                                help="The number of threads to use"
                                )

    prepare_parser.add_argument("-skip_dedup", "--skip_deduplication",
                                dest="skip_dedup",
                                default=False,
                                action="store_true",
                                help="Whether to perform deduplication"
                                )

    prepare_parser.add_argument("--loglevel",
                                dest="loglevel",
                                type=str,
                                default="info",
                                choices=LOG_LEVELS.keys(),
                                help="Logging level. Default: " + DEFAULT_LOG_LEVEL
                                )
    #############################################
    # Threshold subparser
    #############################################
    threshold_parser = subparsers.add_parser("threshold",
                                             parents=[parent_parser],
                                             help="Calibrate prediction-score thresholds against a binary gold standard "
                                                  "and write the <prefix>_cross_celltype.tsv table used by "
                                                  "`maxatac predict` and `maxatac peaks`."
                                             )

    # Set the default function
    threshold_parser.set_defaults(func=run_thresholding)

    # Add arguments to the parser
    threshold_parser.add_argument("--prefix",
                                  dest="prefix",
                                  type=str,
                                  required=True,
                                  help="Output prefix."
                                  )

    threshold_parser.add_argument("--chrom_sizes",
                                  dest="chrom_sizes",
                                  type=str,
                                  help="Input chromosome sizes file. Default is hg38."
                                  )

    threshold_parser.add_argument("--chromosomes",
                                  dest="chromosomes",
                                  type=str,
                                  nargs="+",
                                  default=[DEFAULT_THRESHOLD_CHR],
                                  help="The single held-out chromosome used to calibrate thresholds. Exactly one "
                                       "chromosome must be given. Default: "
                                       + DEFAULT_THRESHOLD_CHR
                                  )

    threshold_parser.add_argument("--bin_size",
                                  dest="bin_size",
                                  type=int,
                                  default=DEFAULT_BENCHMARKING_BIN_SIZE,
                                  help="Bin size (bp) used to compare predictions with the gold standard. Default: "
                                       + str(DEFAULT_BENCHMARKING_BIN_SIZE)
                                  )

    threshold_parser.add_argument("--output",
                                  dest="output_dir",
                                  type=str,
                                  default="./threshold",
                                  help="Output directory."
                                  )

    threshold_parser.add_argument("--loglevel",
                                  dest="loglevel",
                                  type=str,
                                  default="info",
                                  choices=LOG_LEVELS.keys(),
                                  help="Logging level. Default: " + DEFAULT_LOG_LEVEL
                                  )
    
    threshold_parser.add_argument("--genome",
                                  dest="genome",
                                  type=str,
                                  default=argparse.SUPPRESS,
                                  required=False,
                                  help="The reference genome build to which the input BAM file was aligned."
                                 )

    threshold_parser.add_argument("--blacklist_bw",
                                  dest="blacklist_bw",
                                  type=str,
                                  help="The blacklisted regions to exclude in bigwig format."
                                  )
    
    threshold_parser.add_argument("--blacklist_bed",
                                  dest="blacklist_bed",
                                  type=str,
                                  help="The blacklisted regions to exclude in BED format. Default: the .bed file "
                                       "next to --blacklist_bw."
                                  )

    threshold_parser.add_argument("--meta_file",
                                  dest="meta_file",
                                  type=str,
                                  required=True,
                                  help="Tab-separated meta file with one row per cell type and columns 'Prediction' "
                                       "(prediction bigWig, quantitative or binary) and 'Binding_File' (binary gold "
                                       "standard bigWig). Optional column 'ChIP_peaks' (ChIP-seq peak BED) defines the "
                                       "unique peaks for the Peak_Recall (%% of peaks recovered) metric; without it, "
                                       "runs of consecutive gold-standard bins are used."
                                  )

    #############################################
    # Rezoom subparser
    #############################################
    rezoom_parser = subparsers.add_parser("rezoom",
                                          parents = [parent_parser],
                                          help = "Change the maxZooms parameter value of a maxATAC-generated bigWig file."
                                          )

    # Set the default function to be run when "rezoom" is invoked.
    rezoom_parser.set_defaults(func = change_bigWig_maxZooms_level)

    # Add arguments to the parser.
    rezoom_parser.add_argument("-i", "--input",
                               dest = "input_bigWig",
                               type = str,
                               required = True,
                               help = "The path to the bigWig file to be adjusted."
                               )

    rezoom_parser.add_argument("-cs", "--chrom_sizes",
                               dest = "chrom_sizes",
                               type = str,
                               required = False,
                               help = "The path to a chromosome sizes file matching the genome build of the input bigWig file (default: hg38 chrom.sizes file)."
                               )
    
    rezoom_parser.add_argument("-c", "--chroms", "--chromosomes",
                               dest = "chroms",
                               nargs = "+",
                               type = str,
                               default = AUTOSOMAL_CHRS,
                               required = False,
                               help = "The chromosomes that should be included in the output bigWig file (default: all human autosomal chromosomes)."
                              )
    
    rezoom_parser.add_argument("-o", "--output", "--output_dir",
                               dest = "output_dir",
                               type = str,
                               default = os.getcwd(),
                               required = False,
                               help = "The path to the desired output directory (default: the current working directory)."
                              )
    
    rezoom_parser.add_argument("--prefix",
                               dest = "prefix",
                               type = str,
                               required = True,
                               help = "The desired output filename."
                              )
    
    rezoom_parser.add_argument("--max_zooms", 
                               dest = "max_zooms",
                               type = int,
                               required = True,
                               help = "The number of zoom levels that should be computed for the input bigWig file. See: https://github.com/deeptools/pyBigWig/blob/master/README.md for additional details."
                              )

    # default=SUPPRESS: a subparser default would overwrite --genome given before the subcommand (top-level default: hg38)
    rezoom_parser.add_argument("--genome",
                               dest = "genome",
                               type = str,
                               default = argparse.SUPPRESS,
                               required = False,
                               help = "The genome build corresponding to the input bigWig file (default: hg38)."
                              )
    
    rezoom_parser.add_argument("--loglevel",
                               dest = "loglevel",
                               type = str,
                               default = "info",
                               choices = LOG_LEVELS.keys(),
                               help = "The logging level (default: " + DEFAULT_LOG_LEVEL + ")."
                              )
  
    return general_parser


def print_args(args, logger, header="Arguments:\n", excl=["func"]):
    """Print the arguments list
    """
    filtered = {
        k: v for k, v in args.__dict__.items()
        if k not in excl
    }
    logger(header + dump(filtered))


# we need to cwd_abs_path parameter only for running unit tests
def parse_arguments(argsl, cwd_abs_path=None):
    """Parse user arguments

    This function will parse, append, and modify the user inputs with consideration for reference genome. This function
    will also prepare the path names for easier testing.

    Args:
        argsl ([type]): list of user inputs
        cwd_abs_path ([type], optional): [description]. Defaults to None.

    Returns:
        Arguments list
    """
    cwd_abs_path = getcwd() if cwd_abs_path is None else cwd_abs_path

    if len(argsl) == 0:
        argsl.append("")  # otherwise fails with error if empty

    # Create the parser
    parser = get_parser()
    args, _ = parser.parse_known_args(argsl)

    # Update the reference genome paths
    args = update_reference_genome_paths(args)

    if args.func == run_data and isinstance(args.genome, str):
        # --genome given before the subcommand is a single name; data takes a list of genomes
        args.genome = [args.genome]

    if args.func == run_training:
        # Output activation and loss depend on the model type unless given explicitly
        if args.output_activation is None:
            args.output_activation = QUANT_OUTPUT_ACTIVATION if args.quant else BINARY_OUTPUT_ACTIVATION

        if args.loss is None:
            args.loss = QUANT_LOSS if args.quant else BINARY_LOSS

        if not args.quant and args.loss != BINARY_LOSS:
            parser.error(f"--loss {args.loss} requires --quant; binary models only support {BINARY_LOSS}")

        if args.quant and args.loss == BINARY_LOSS:
            parser.error(f"--loss {BINARY_LOSS} is for binary models; choose one of {', '.join(QUANT_LOSSES)} with --quant")

    if args.func == run_thresholding and len(args.chromosomes) != 1:
        # parse_known_args would otherwise silently drop the extras with nargs=1
        parser.error("threshold calibrates on exactly one chromosome; got --chromosomes "
                     + " ".join(args.chromosomes))

    if args.func == run_benchmarking:
        if args.random and not args.peak_based:
            parser.error("--random requires --peak_based")

        if args.quant and args.prediction_combine_operation == "rank_max":
            parser.error("--prediction_combine_operation rank_max is for the precision-recall benchmark; "
                         "it cannot be combined with --quant")

        if args.random and args.quant:
            parser.error("--random is for the peak-based binary benchmark; it cannot be combined with --quant")

        if not args.random and not args.prediction:
            parser.error("the argument --bw/--bigwig/-bw is required")

    if args.func == run_benchmarking and args.quant:
        missing = [flag for flag, value in (("--quant_gold_standard", args.quant_gold_standard),
                                            ("--quant_gs_null", args.quant_gs_null)) if not value]
        if missing:
            parser.error("--quant requires " + " and ".join(missing))

    if args.func == run_training:
        args = normalize_args(
            args,
            [
                "func", "loglevel", "threads", "seed",
                "proportion", "vchroms", "tchroms", "multiprocessing",
                "chroms", "keep", "epochs", "batches", "max_queue_size",
                "prefix", "plot", "lrate", "decay", "bin",
                "minimum", "test_cell_lines", "rand_ratio",
                "train_tf", "arch", "quant","batch_size", "save_roi",
                "val_batch_size", "target_scale_factor", "blacklist", "chrom_sizes",
                "output_activation", "dense", "shuffle_cell_type", "rev_comp", "genome", "loss", "pred_gs_meta",
                "peak_based"
            ],
            cwd_abs_path
        )

    return args
