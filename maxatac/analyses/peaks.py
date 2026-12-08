import os
from maxatac.utilities.peak_tools import call_peaks, write_peaks, get_threshold
from maxatac.utilities.system_tools import get_dir
import logging
import multiprocessing


def run_call_peaks(args):
    """Call peaks on a maxATAC signal track

    Args:
        input_bigwig: The path to the maxATAC bigwig file
        chromosomes: The list of chromosomes to call peaks for
        BIN_SIZE: The size of the bin to use for peak calling
        prefix: The prefix for the output filename
        cutoff_type: Choose between Precision, Recall, F1, and Peak_Recall (v2) or log2FC (v1) to choose your cutoffs
        cutoff_value: The value associated to cutoff type, i.e. Precision 0.75
        cutoff_file: Threshold calibration table, i.e.
            ~/opt/maxatac/data/models-v2/YOUR_TF/YOUR_TF_cross_celltype.tsv (v2), or
            ~/opt/maxatac/data/models-v1/YOUR_TF/YOUR_TF_validationPerformance_vs_thresholdCalibration.tsv (v1)
        model_version: Format of cutoff_file, v2 (default) or v1
        output: The output directory to write the bed file
    
    Return:
        Write BED file
    """
    if args.prefix:
        prefix = args.prefix

    else:
        prefix = os.path.basename(args.input_bigwig).replace(".bw", "")

    # call peaks on all chromosomes
    if args.chromosomes[0] == 'all':
        from maxatac.utilities.constants import AUTOSOMAL_CHRS as all_chr
        args.chromosomes = all_chr

    output_dir = get_dir(args.output)

    results_filename = os.path.join(output_dir, prefix + "_" + str(args.BIN_SIZE) + "bp.bed")

    thresh = get_threshold(cutoff_file=args.cutoff_file,
                           cutoff_type=args.cutoff_type,
                           cutoff_val=args.cutoff_value,
                           model_version=args.model_version)

    logging.info(f"Input filename: {args.input_bigwig}" +
                 f"\n Target chroms: {args.chromosomes}" +
                 f"\n Bin size: {args.BIN_SIZE}" +
                 f"\n Cutoff type for Threshold: {args.cutoff_type}" +
                 f"\n Cutoff value: {args.cutoff_value}" +
                 f"\n Corresponding Threshold for Cutoff Type and Value discovered: {thresh}" +
                 f"\n Filename prefix: {prefix}" +
                 f"\n Output directory: {output_dir}" +
                 f"\n Output filename: {results_filename}")

    # Same peak calling as `maxatac predict`: bins >= threshold, merged, max score kept
    peaks_df = call_peaks(args.input_bigwig, args.chromosomes, thresh, bin_size=args.BIN_SIZE,
                          processes=multiprocessing.cpu_count())

    logging.info(f"Writing {len(peaks_df)} peaks to output {results_filename}.")

    write_peaks(peaks_df, results_filename)

    logging.info(f"Done!")
