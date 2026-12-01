import pandas as pd
import numpy as np
from maxatac.utilities.genome_tools import load_bigwig
from maxatac.utilities.constants import BP_RESOLUTION
from multiprocessing import Pool
import pybedtools
import logging

PEAK_COLUMNS = ["chr", "start", "end", "score"]

def call_peaks_per_chromosome(bigwig_path, chrom_name, threshold, bin_size=200):
    """Call peaks on a maxATAC prediction signal track

    Args:
        signal_stream (str): Loaded bigwig signal stream.
        chrom_name (str): Name of the chromosome of interest.
        threshold (float): The threshold value to use to call peaks.
        bin_size (int, optional): The size of the bins to use in base pairs. Defaults to 200.

    Returns:
        Dataframe: A dataframe of genomic regions that above the given threshold
        
    Example:
    bed_regions_df = call_peaks(signal_stream, "chr19", .75)
    """
    with load_bigwig(bigwig_path) as signal_stream:
        # Get the chromosome lengths
        chrom_length = signal_stream.chroms(chrom_name)
        
        # Get the number of bins per chromosome
        bin_count = int(int(chrom_length) / int(bin_size))
        
        logging.info(
        "Start loading chromosome " + chrom_name +
        "\n  Input signal: " + bigwig_path +
        "\n  Binning: " + str(bin_count) + " bins * " + str(bin_size) + " bp"
        )
        
        # Get the chromosome valies into an np array.
        chrom_vals = np.nan_to_num(np.array(signal_stream.stats(chrom_name,
                                                                0,
                                                                chrom_length,
                                                                type="max",
                                                                nBins=bin_count,
                                                                exact=True),
                                            dtype=float  # need it to have NaN instead of None
                                            ))
        
        # Find threshold around the given recall or precision
        target_bin_idx_list = np.argwhere(chrom_vals >= threshold)
                
        # Create an empty list to hold the results
        BIN_list = []

        # Loop over bin list and convert to genomic regions
        for prediction_bin in target_bin_idx_list:
            
            start = prediction_bin * bin_size
            
            # Half-open BED interval: the bin covers [start, start + bin_size)
            BIN_list.append([chrom_name,
                            start[0],
                            start[0] + bin_size,
                            chrom_vals[prediction_bin][0]
                            ])

    return pd.DataFrame(BIN_list, columns=PEAK_COLUMNS)


def call_peaks(bigwig_path, chromosomes, threshold, bin_size=BP_RESOLUTION, processes=1):
    """Call peaks on a prediction bigwig: bins of bin_size bp whose max score is >= threshold, with overlapping
    and adjacent bins merged into one peak that keeps the max score.

    `maxatac predict` and `maxatac peaks` both call peaks through this function, so the same prediction track,
    threshold and bin size give the same peaks.

    Args:
        bigwig_path (str): Prediction bigwig
        chromosomes (list): Chromosomes to call peaks on. Those missing from the bigwig are skipped.
        threshold (float): Minimum bin score
        bin_size (int): Bin size in bp. Default: BP_RESOLUTION (32), the prediction resolution
        processes (int): Number of chromosomes to process in parallel

    Returns:
        pd.DataFrame: chr, start, end, score of each peak, sorted
    """
    with load_bigwig(bigwig_path) as signal_stream:
        available = signal_stream.chroms()

    missing = [chromosome for chromosome in chromosomes if chromosome not in available]
    if missing:
        logging.warning(f"{bigwig_path} has no data for {', '.join(missing)}; no peaks are called there")

    jobs = [(bigwig_path, chromosome, threshold, bin_size) for chromosome in chromosomes if chromosome in available]

    if processes > 1 and len(jobs) > 1:
        with Pool(min(processes, len(jobs))) as p:
            bins = p.starmap(call_peaks_per_chromosome, jobs)
    else:
        bins = [call_peaks_per_chromosome(*job) for job in jobs]

    bins_df = pd.concat(bins, ignore_index=True) if bins else pd.DataFrame(columns=PEAK_COLUMNS)

    if bins_df.empty:
        logging.warning(f"No bin of {bigwig_path} reaches the threshold {threshold}: no peaks called")
        return pd.DataFrame(columns=PEAK_COLUMNS)

    merged = pybedtools.BedTool.from_dataframe(bins_df[PEAK_COLUMNS]).sort().merge(c=4, o="max").to_dataframe()
    merged.columns = PEAK_COLUMNS

    return merged


def write_peaks(peaks_df, filename):
    """Write peaks from call_peaks() as a 4-column BED file (an empty file when there are none)"""
    peaks_df[PEAK_COLUMNS].to_csv(filename, sep="\t", index=False, header=False)


CUTOFF_TYPES = ("Precision", "Recall", "F1", "Peak_Recall")

# maxATAC v1 tables (<TF>_validationPerformance_vs_thresholdCalibration.tsv): one row per threshold
V1_THRESHOLD_COLUMN = "Standard_Thresh"
V1_CUTOFF_COLUMNS = {"Precision": "Monotonic_Avg_Precision",
                     "Recall": "Monotonic_Avg_Recall",
                     "log2FC": "Monotonic_Avg_log2FC",
                     "F1": "Avg_F1"}


def get_threshold(cutoff_file, cutoff_type, cutoff_val, model_version="v2"):
    """Look up the prediction-score threshold calibrated to a target metric value.

    Args:
        cutoff_file (str): Threshold calibration table. v2: written by `maxatac threshold`
            (`<prefix>_cross_celltype.tsv` or a per-sample `<sample>.tsv`), with columns
            Metric/Bin/Precision/Recall/Threshold/F1 (+ Peak_Recall). v1: a maxATAC v1
            `<TF>_validationPerformance_vs_thresholdCalibration.tsv`, see get_threshold_v1().
        cutoff_type (str): Which metric's bin grid to look the threshold up on.
            One of Precision, Recall, F1, Peak_Recall (fraction of unique ChIP-seq peaks
            recovered); for v1 tables Precision, Recall, F1 or log2FC.
        cutoff_val (float): Target value of that metric. The row used must achieve it in its
            metric column (not only in its Bin label). Optional for F1, where omitting it
            selects the threshold with the highest F1.
        model_version (str): "v2" (default) or "v1", the format of cutoff_file.

    Returns:
        float: The threshold to apply to prediction scores.
    """
    df = pd.read_csv(cutoff_file, sep='\t')

    if model_version == "v1":
        return get_threshold_v1(df, cutoff_file, cutoff_type, cutoff_val)

    if "Metric" not in df.columns:
        hint = (" It looks like a maxATAC v1 table: use --model_version v1."
                if V1_THRESHOLD_COLUMN in df.columns else "")
        raise ValueError(
            f"{cutoff_file} is not a quant-maxATAC (v2) threshold calibration table: no 'Metric' "
            f"column.{hint} Otherwise regenerate the table with `maxatac threshold`."
        )

    if cutoff_type not in CUTOFF_TYPES:
        raise ValueError(f"Unknown cutoff type {cutoff_type} for v2 tables. "
                         f"Choose one of {', '.join(CUTOFF_TYPES)}.")

    rows = df[df["Metric"] == cutoff_type]

    if rows.empty:
        hint = (" Tables written before Peak_Recall was added lack these rows; regenerate it with "
                "`maxatac threshold`.") if cutoff_type == "Peak_Recall" else ""
        raise ValueError(f"{cutoff_file} has no {cutoff_type} rows to calibrate a threshold against.{hint}")

    if cutoff_type == "F1" and cutoff_val is None:
        selected = rows.loc[rows["F1"].idxmax()]

    else:
        if cutoff_val is None:
            raise ValueError(f"A cutoff value is required for cutoff type {cutoff_type}.")

        # The achieved value must meet the request: grid bins past a curve's range hold its
        # nearest real row, so the Bin label alone can promise a value no threshold reaches.
        reachable = rows[rows[cutoff_type] >= cutoff_val]

        if reachable.empty:
            raise ValueError(
                f"{cutoff_file} does not reach {cutoff_type} {cutoff_val}; "
                f"the highest {cutoff_type} it reaches is {rows[cutoff_type].max():.3f}."
            )

        # Closest to the request; ties go to the higher F1
        selected = reachable.sort_values([cutoff_type, "F1"], ascending=[True, False]).iloc[0]

    achieved_peak_recall = (f"\n Achieved Peak_Recall: {selected['Peak_Recall']}"
                            if "Peak_Recall" in selected.index else "")
    logging.info(f"Threshold calibrated on {cutoff_type} bin {selected['Bin']}: {selected['Threshold']}" +
                 f"\n Achieved Precision: {selected['Precision']}" +
                 f"\n Achieved Recall: {selected['Recall']}" +
                 f"\n Achieved F1: {selected['F1']}" +
                 achieved_peak_recall)

    return float(selected["Threshold"])


def get_threshold_v1(df, cutoff_file, cutoff_type, cutoff_val):
    """Threshold lookup in a maxATAC v1 calibration table, for --model_version v1.

    The table has one row per threshold (Standard_Thresh) with the average metrics across cell
    types: Monotonic_Avg_Precision (rises with the threshold), Monotonic_Avg_Recall (falls),
    Monotonic_Avg_log2FC (rises) and Avg_F1.

    Precision and log2FC: the lowest threshold that reaches the value, which keeps the most
    recall. Recall: the highest threshold that still reaches it, which keeps the most
    precision. F1: the max-F1 threshold, or with a value the threshold whose F1 is closest
    above it.

    Args:
        df (pd.DataFrame): The table read from cutoff_file
        cutoff_file (str): Path of the table, for messages
        cutoff_type (str): Precision, Recall, F1 or log2FC
        cutoff_val (float): Target value. Optional for F1.

    Returns:
        float: The threshold to apply to prediction scores.
    """
    if V1_THRESHOLD_COLUMN not in df.columns:
        hint = " It looks like a quant-maxATAC (v2) table: use --model_version v2." if "Metric" in df.columns else ""
        raise ValueError(f"{cutoff_file} is not a maxATAC v1 threshold calibration table: no "
                         f"'{V1_THRESHOLD_COLUMN}' column.{hint}")

    if cutoff_type not in V1_CUTOFF_COLUMNS:
        raise ValueError(f"Cutoff type {cutoff_type} is not available in maxATAC v1 tables. "
                         f"Choose one of {', '.join(V1_CUTOFF_COLUMNS)}.")

    column = V1_CUTOFF_COLUMNS[cutoff_type]

    if column not in df.columns:
        raise ValueError(f"{cutoff_file} has no {column} column for cutoff type {cutoff_type}.")

    df = df.sort_values(V1_THRESHOLD_COLUMN)

    if cutoff_type == "F1" and cutoff_val is None:
        selected = df.loc[df[column].idxmax()]

    else:
        if cutoff_val is None:
            raise ValueError(f"A cutoff value is required for cutoff type {cutoff_type}.")

        reachable = df[df[column] >= cutoff_val]

        if reachable.empty:
            raise ValueError(f"{cutoff_file} does not reach {cutoff_type} {cutoff_val}; "
                             f"the highest {cutoff_type} it reaches is {df[column].max():.3f}.")

        if cutoff_type == "Recall":
            selected = reachable.iloc[-1]

        elif cutoff_type == "F1":
            selected = reachable.loc[reachable[column].idxmin()]

        else:
            selected = reachable.iloc[0]

    logging.info(f"Threshold calibrated on maxATAC v1 {cutoff_type} {cutoff_val}: {selected[V1_THRESHOLD_COLUMN]}" +
                 "".join(f"\n Achieved {name}: {selected[col]}" for name, col in V1_CUTOFF_COLUMNS.items()
                         if col in selected.index))

    return float(selected[V1_THRESHOLD_COLUMN])
