import logging
import timeit
import numpy as np
import pyBigWig
import os

from maxatac.utilities.system_tools import get_dir, Mute
from maxatac.utilities.genome_tools import build_chrom_sizes_dict
from maxatac.utilities.normalization_tools import minmax_normalize_array, get_genomic_stats, \
    arcsinh_normalize_array, log1p_normalize_array, sqrt_normalize_array, three_fourth_normalize_array, \
    three_eighths_normalize_array

# Number of bases that are read, normalized and written at a time
WRITE_CHUNK_SIZE = 10_000_000


def run_normalization(args):
    """
    Normalize a bigwig file
    
    This function will normalize a bigwig array based on the desired method:

    - min-max
    - arcsinh
    - log1p
    - sqrt
    - three_fourths
    - three_eighths

    The code will loop through each chromosome and find the min and max values. It will then create a dataframe of
    the values per chromosome. It will then scale all other values.

    Workflow Overview

    1) Create directories and set up filenames
    2) Build a dictionary of the chromosomes sizes.
    3) Find the genomic min and max values by looping through each chromosome
    5) Loop through each chromosome and minmax normalize the values based on the genomic values.

    :param args: signal, output_dir, chromosome_sizes, chromosomes, max_percentile, method, blacklist, max_zooms

    :return: A minmax normalized bigwig file
    """
    # Start Timer
    startTime = timeit.default_timer()

    # Set up the output directory
    output_dir = get_dir(args.output_dir)

    # Set up the output filename.
    output_filename = os.path.join(output_dir, args.name + ".bw")

    logging.info("Normalizing" +
                  "\n  Input bigwig file: " + args.signal +
                  "\n  Output filename: " + output_filename +
                  "\n  Output directory: " + output_dir +
                  "\n  Using " + args.method + " normalization"
                  )

    # Build a dictionary of chrom sizes to use to write the bigwig
    chromosome_length_dictionary = build_chrom_sizes_dict(args.chromosomes, args.chrom_sizes)

    # --min and --max are only used by min-max normalization
    if args.method == "min-max" and (args.min is None) != (args.max is None):
        raise ValueError("Only one of --min and --max is specified, but both must be specified if using "
                         "user-specified values for min-max normalization.")

    if args.method != "min-max" and (args.min is not None or args.max is not None):
        logging.warning("--min and --max are only used with --method min-max and are ignored for --method " + args.method)

    # If the user provides a min and a max to normalize to, use those values
    if args.method == "min-max" and args.min is not None and args.max is not None:
        logging.info("Using provided minimum and maximum values for normalization")
        logging.info("Minimum value: " + str(args.min) + "\n" + "Maximum value: " + str(args.max))
        max_value = args.max
        min_value = args.min

    else:
        logging.info("Calculating stats per chromosome")

        min_value, max_value, median, mean_value, std_value = get_genomic_stats(bigwig_path=args.signal,
                                                                                chrom_sizes_dict=chromosome_length_dictionary,
                                                                                blacklist_path=args.blacklist_bw,
                                                                                max_percentile=args.max_percentile,
                                                                                name=args.name,
                                                                                output_dir=output_dir)

        logging.info("Sample Statistics" +
                      "\n  Genomic minimum value: " + str(min_value) +
                      "\n  Genomic max value: " + str(max_value) +
                      "\n  Genomic median (non-zero): " + str(median) +
                      "\n  Genomic mean: " + str(mean_value) +
                      "\n  Genomic standard deviation: " + str(std_value))

    # Check the min-max values before any file is written
    if args.method == "min-max":
        if min_value == max_value:
            raise ValueError("Error: the minimum and maximum values are the same.")
        elif min_value > max_value:
            raise ValueError("Error: the minimum value > maximum value.")

    logging.info("Normalize and Write BigWig file")

    # Write to a temporary file and rename it when every chromosome is done, so that an error part-way
    # (e.g. negative values on a later chromosome) never leaves a half-written bigWig under the final name
    temporary_filename = output_filename + ".tmp"

    try:
        _write_normalized_bigwig(args, chromosome_length_dictionary, temporary_filename, min_value, max_value)
        os.replace(temporary_filename, output_filename)
    except BaseException:
        if os.path.exists(temporary_filename):
            os.remove(temporary_filename)
        raise

    # Measure time of averaging
    stopTime = timeit.default_timer()
    totalTime = stopTime - startTime

    # Output running time in a nice format.
    mins, secs = divmod(totalTime, 60)
    hours, mins = divmod(mins, 60)

    logging.info("Total normalization time: %d:%d:%d.\n" % (hours, mins, secs))

    logging.info("Results saved to: " + output_dir)


def _normalize_values(args, values, min_value, max_value):
    """
    Normalize an array of signal values with the method of the arguments

    :param args: method, clip
    :param values: Array of signal values
    :param min_value: Minimum value for min-max normalization
    :param max_value: Maximum value for min-max normalization

    :return: The normalized values
    """
    if args.method == "min-max":
        return minmax_normalize_array(values, min_value, max_value, clip=args.clip)

    elif args.method == "arcsinh":
        return arcsinh_normalize_array(values)

    elif args.method == "log1p":
        return log1p_normalize_array(values)

    elif args.method == "sqrt":
        return sqrt_normalize_array(values)

    elif args.method == "three_fourths":
        return three_fourth_normalize_array(values)

    elif args.method == "three_eighths":
        return three_eighths_normalize_array(values)

    else:
        raise NameError('Wrong normalization')


def _write_normalized_bigwig(args, chromosome_length_dictionary, output_filename, min_value, max_value):
    """
    Normalize every chromosome of the input signal and write the result to a bigWig file

    The chromosomes are read, normalized and written WRITE_CHUNK_SIZE bases at a time: a whole chromosome as a Python
    list is more than 8 GB for chr1, a chunk is a few hundred MB.

    :param args: signal, chromosomes, method, clip, blacklist_bw, max_zooms
    :param chromosome_length_dictionary: Chromosome sizes of the chromosomes to normalize
    :param output_filename: bigWig file to write
    :param min_value: Minimum value for min-max normalization
    :param max_value: Maximum value for min-max normalization
    """
    # With the files for input and output open write the header to the output file
    with pyBigWig.open(args.signal) as input_bw, pyBigWig.open(args.blacklist_bw) as blacklist_bw, \
            pyBigWig.open(output_filename, "w") as output_bw:
        header = [(x, chromosome_length_dictionary[x]) for x in sorted(args.chromosomes)]

        output_bw.addHeader(header, maxZooms = args.max_zooms)

        # For every chromosome in header, perform normalization
        for chrom_name, chrom_length in header:
            # bedGraphToBigWig only writes chromosomes that have signal: a chromosome without any is all 0
            has_signal = input_bw.chroms(chrom_name) is not None

            for chunk_start in range(0, chrom_length, WRITE_CHUNK_SIZE):
                chunk_end = min(chunk_start + WRITE_CHUNK_SIZE, chrom_length)

                if has_signal:
                    chr_vals = np.nan_to_num(input_bw.values(chrom_name, chunk_start, chunk_end, numpy=True))
                else:
                    chr_vals = np.zeros(chunk_end - chunk_start)

                normalized_signal = _normalize_values(args, chr_vals, min_value, max_value)

                # Convert all blacklisted regions to 0 (the blacklist bigWig is 1 in them)
                normalized_signal[blacklist_bw.values(chrom_name, chunk_start, chunk_end, numpy=True) == 1] = 0

                output_bw.addEntries(chroms=chrom_name,
                                     starts=chunk_start,
                                     ends=chunk_end,
                                     span=1,
                                     step=1,
                                     values=normalized_signal.tolist()
                                     )
