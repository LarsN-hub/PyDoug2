"""
Utilities for segmenting images.
"""

from typing import Annotated, Any, Literal

import numpy as np

__all__ = ["calc_thresholds"]


def calc_thresholds(
    imarray: np.ndarray,
    Method: Literal[
        "Isodata", "Li", "Mean", "Minimum", "Otsu", "Triangle", "Yen"
    ] = "Otsu",
    Otsu_Classes: Annotated[int, {"min": 2}] = 2,
    Bin_Count: Annotated[int, {"min": 1}] = 256,
    Max_Iteration_Count: Annotated[int, {"min": 1, "max": 100000}] = 10000,
) -> Any:
    """
    Calculate segmentation thresholds for an image using histogram-based algorithms.

    Parameters
    ----------
    imarray: np.ndarray
        The image array to segment.
    Method: Literal["Isodata", "Li", "Mean", "Minimum", "Otsu", "Triangle", "Yen"]
        The algorithm to use for identifying the threshold value(s). Default is Otsu.
    Otsu_Classes: int
        The number of classes to segmented if "Method" is "Otsu".
        Ignored for other methods.
    Bin_Count: int
        The number of bins to use for calculating the histogram.
        Ignored for integer dtypes.
    Max_Iteration_Count: int
        The maximum number of iterations to use for smoothing the histogram.
        Only applied if "Method" is "Minimum".

    Returns
    -------
    thresh_vals: float | int | np.ndarray
        The threshold value(s).
    """

    if imarray.size == 0:
        return 0

    thresh_vals: Any = None
    if Method == "Isodata":
        from skimage.filters import threshold_isodata

        thresh_vals = threshold_isodata(imarray, Bin_Count)
    if Method == "Li":
        from skimage.filters import threshold_li

        thresh_vals = threshold_li(imarray)
    if Method == "Mean":
        from skimage.filters import threshold_mean

        thresh_vals = threshold_mean(imarray)
    if Method == "Minimum":
        from skimage.filters import threshold_minimum

        thresh_vals = threshold_minimum(imarray, Bin_Count, Max_Iteration_Count)
    if Method == "Otsu":
        if Otsu_Classes > 2:
            if np.unique(imarray).size < Otsu_Classes:
                from skimage.filters import threshold_otsu

                thresh_vals = threshold_otsu(imarray, Bin_Count)
            else:
                from skimage.filters import threshold_multiotsu

                thresh_vals = threshold_multiotsu(imarray, Otsu_Classes, Bin_Count)
        else:
            from skimage.filters import threshold_otsu

            thresh_vals = threshold_otsu(imarray, Bin_Count)
    if Method == "Triangle":
        from skimage.filters import threshold_triangle

        thresh_vals = threshold_triangle(imarray, Bin_Count)
    if Method == "Yen":
        from skimage.filters import threshold_yen

        thresh_vals = threshold_yen(imarray, Bin_Count)

    return thresh_vals
