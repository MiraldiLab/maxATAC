import logging
import os
import numpy as np
import pandas as pd
import pyBigWig
from scipy import stats

# Number of bases read from a bigWig at a time when the statistics are calculated
STATS_CHUNK_SIZE = 10_000_000


def _merge_value_counts(values_a, counts_a, values_b, counts_b):
    """Merge two tables of (distinct value, number of bases with that value) into one, sorted by value"""
    values = np.concatenate([values_a, values_b])
    counts = np.concatenate([counts_a, counts_b])
    unique_values, inverse = np.unique(values, return_inverse=True)

    return unique_values, np.bincount(inverse, weights=counts).astype(np.int64)


def _value_counts_percentile(values, counts, percentile):
    """Percentile of a table of (distinct value, number of bases with that value), sorted by value

    The same result as np.percentile (linear interpolation) of the array that repeats every value `counts` times,
    without making that array.
    """
    cumulative = np.cumsum(counts)
    position = (cumulative[-1] - 1) * percentile / 100
    low, high = int(np.floor(position)), int(np.ceil(position))
    # The value at index i of the sorted array is the first one whose cumulative count is above i
    value_low = values[np.searchsorted(cumulative, low, side="right")]
    value_high = values[np.searchsorted(cumulative, high, side="right")]

    return value_low + (value_high - value_low) * (position - low)


def get_genomic_stats(bigwig_path: str,
                      chrom_sizes_dict: dict,
                      blacklist_path: str,
                      max_percentile: int,
                      name: str,
                      output_dir: str):
    """Find the genomic minimum and maximum values in the chromosomes of interest

    Additional statistics for standard deviation, mean, and median are calculated genome-wide.

    Args:
        output_dir (str): Output directory
        bigwig_path (str): Path to the input bigwig file
        chrom_sizes_dict (dict): A dictionary of chromosome sizes filtered for the chroms of interest
        blacklist_path (str): Path to the input blacklist file in bigwig format
        max_percentile (int): Percentile value to use as the max for normalization
        name (str): File prefix

    Returns:
        Any: Genomic minimum and maximum values
    """
    # Create filename for the stats txt output
    chromosome_stats = os.path.join(output_dir, name + "_chromosome_min_max.txt")
    genome_stats = os.path.join(output_dir, name + "_genome_stats.txt")

    # The genome-wide statistics only use the values > 0. ATAC-seq signal has a few distinct values over billions of
    # bases, so the signal is read in chunks and kept as a table of (value, number of bases): the memory use does not
    # grow with the genome size (an array of all the values of hg38 is about 23 GB)
    genome_values = np.zeros(0)
    genome_counts = np.zeros(0, dtype=np.int64)

    # Create an empty list to store results
    minmax_results = []

    with pyBigWig.open(bigwig_path) as input_bigwig, pyBigWig.open(blacklist_path) as blacklist_bigwig:
        for chromosome in chrom_sizes_dict:
            logging.info(f"Calculating statistics for {chromosome}")

            # bedGraphToBigWig only writes chromosomes that have signal: a chromosome without any is all 0
            chromosome_length = input_bigwig.chroms(chromosome)
            has_signal = chromosome_length is not None
            if not has_signal:
                chromosome_length = chrom_sizes_dict[chromosome]

            chromosome_min, chromosome_max = np.inf, -np.inf
            chromosome_values = np.zeros(0)
            chromosome_counts = np.zeros(0, dtype=np.int64)

            for chunk_start in range(0, chromosome_length, STATS_CHUNK_SIZE):
                chunk_end = min(chunk_start + STATS_CHUNK_SIZE, chromosome_length)

                # Get the values. Convert nan to 0.
                if has_signal:
                    chunk = np.nan_to_num(input_bigwig.values(chromosome, chunk_start, chunk_end, numpy=True))
                else:
                    chunk = np.zeros(chunk_end - chunk_start)

                # The bases that are not in the blacklist
                chunk = chunk[blacklist_bigwig.values(chromosome, chunk_start, chunk_end, numpy=True) != 1]

                if chunk.size:
                    chromosome_min = min(chromosome_min, chunk.min())
                    chromosome_max = max(chromosome_max, chunk.max())

                    chunk_values, chunk_counts = np.unique(chunk[chunk > 0], return_counts=True)
                    chromosome_values, chromosome_counts = _merge_value_counts(chromosome_values, chromosome_counts,
                                                                               chunk_values, chunk_counts)

            # Per-chromosome stats over non-blacklisted bases; median is of the non-zero signal,
            # matching the genome-wide median below, and 0 for a chromosome with no signal at all
            minmax_results.append([chromosome,
                                   chromosome_min if chromosome_min != np.inf else 0.0,
                                   chromosome_max if chromosome_max != -np.inf else 0.0,
                                   _value_counts_percentile(chromosome_values, chromosome_counts, 50)
                                   if chromosome_values.size else 0.0
                                   ])

            genome_values, genome_counts = _merge_value_counts(genome_values, genome_counts,
                                                               chromosome_values, chromosome_counts)

    logging.info("Calculating genome-wide statistics.")

    # Create a dataframe from the minmax results
    minmax_results_df = pd.DataFrame(minmax_results)

    # Add column names to the dataframe of stats
    minmax_results_df.columns = ["chromosome", "min", "max", "median"]

    # Write genome stats to text file
    minmax_results_df.to_csv(chromosome_stats, sep="\t", index=False)

    # Find the max value based on percentile, as long as there is at least one positive value in the file.
    # Otherwise, throw an exception.
    if genome_values.size == 0:
        raise(Exception("Please check the input bigWig file! The file may be empty or corrupted."))

    max_value = _value_counts_percentile(genome_values, genome_counts, max_percentile)

    number_of_bases = genome_counts.sum()

    mean_value = np.sum(genome_values * genome_counts) / number_of_bases

    std_value = np.sqrt(np.sum(genome_counts * (genome_values - mean_value) ** 2) / number_of_bases)

    # Find the median value
    median_value = _value_counts_percentile(genome_values, genome_counts, 50)

    # Find the min value based on genome min.
    min_value = minmax_results_df["min"].min()

    with open(genome_stats, 'w') as f:
        f.write("Genomic minimum value: " + str(min_value) +
                "\nGenomic max value: " + str(max_value) +
                "\nGenomic median (non-zero): " + str(median_value) +
                "\nGenomic mean: " + str(mean_value) +
                "\nGenomic standard deviation: " + str(std_value))

    return min_value, max_value, median_value, mean_value, std_value


def minmax_normalize_array(array: np.array, min_value: int, max_value: int, clip: bool=False):
    """MinMax normalize the numpy array based on the genomic min and max

    Args:
        array (np.array): Input array of bigwig values
        min_value (int): Max value for normalization
        max_value (int): Min value for normalization
        clip (bool, optional): Clip the values above the max value. Defaults to False.

    Returns:
        min-max normalized array: An array that has been min-max normalized
        
    Examples:
    
    >>> normalized_array = minmax_normalize_array(chr1_array, 0, 1, False)
    """
    normalized_array = (array - min_value) / (max_value - min_value)

    if clip:
        normalized_array = np.clip(normalized_array, 0, 1)

    return normalized_array


def arcsinh_normalize_array(array):
    """
    Arcsinh normalize the numpy array

    :param array: Input array of bigwig values

    :return: Arcsinh normalized array
    """
    return np.arcsinh(array)

def log1p_normalize_array(array):
    """
    log1p()normalize the numpy array

    :param array: Input array of bigwig values (must have only non-negative values, otherwise an exception will be thrown)

    :return: Return the natural logarithm of one plus the input array, element-wise. Calculates ln(1 + x).
    """
    if np.all(array >= 0):
      return np.log1p(array)
    else:
      raise(Exception("Please check the input bigWig file! There are negative values in the file."))

def sqrt_normalize_array(array):
    """
    Square Root normalize the numpy array

    :param array: Input array of bigwig values (must have only non-negative values, otherwise an exception will be thrown)

    :return: Square root normalized array
    """
    if np.all(array >= 0):
      return np.sqrt(array)
    else:
      raise(Exception("Please check the input bigWig file! There are negative values in the file."))

def three_fourth_normalize_array(array):
    """
    Fractional Root (x^3/4) normalize the numpy array

    :param array: Input array of bigwig values (must have only non-negative values, otherwise an exception will be thrown)

    :return: array raised to the (3/4) power
    """
    if np.all(array >= 0):
      return array**(3/4)
    else:
      raise(Exception("Please check the input bigWig file! There are negative values in the file."))

def three_eighths_normalize_array(array):
    """
    Fractional Root (x^3/8) normalize the numpy array

    :param array: Input array of bigwig values (must have only non-negative values, otherwise an exception will be thrown)

    :return: array raised to the (3/8) power
    """
    if np.all(array >= 0):
      return array**(3/8)
    else:
      raise(Exception("Please check the input bigWig file! There are negative values in the file."))
      
