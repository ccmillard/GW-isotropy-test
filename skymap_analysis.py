import re
from collections import defaultdict

import numpy as np
import pandas as pd

from astropy.table import Table
import ligo.skymap.moc as moc

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from pathlib import Path

from astropy.coordinates import ICRS, Galactic, SkyCoord
import astropy.units as u
from astropy_healpix import HEALPix

from ligo.skymap.io import read_sky_map
import ligo.skymap.plot
from ligo.skymap.postprocess import find_greedy_credible_levels

import healpy as hp

from scipy.spatial.transform import Rotation

import os
import pickle

# PART 1: Build a registry linking each gravitational-wave event and waveform model 
# to its corresponding sky-map FITS file.
def build_skymap_registry(fits_files):
    """
    Build a registry linking each gravitational-wave event and waveform
    model to its corresponding sky-map FITS file.
    
    Supports O4, O3, O2 and O1 filename conventions.

    Returns
    -------
    skymap_registry : dict
        {event_name: {waveform_name: file_path}}

    unmatched_files : list
        Filenames that could not be parsed.
    """

    registry = defaultdict(dict)
    unmatched_files = []

    # Event identifiers:
    # GW191103_012549 (date + time)
    # GW190412       (date only)
    event_pattern = re.compile(
        r"(GW\d{6}(?:_\d{6})?)"
    )

    # O4 naming convention
    o4_pattern = re.compile(
        r"-(GW\d{6}_\d{6})-(.+?)_Skymap_PEDataRelease\.fits(?:\.gz)?$"
    )

    # O3/O2 naming convention with a C01, C02, etc. analysis label
    # The waveform can itself contain colons, so capture everything
    # after the first Cxx: marker.
    c01_pattern = re.compile(
        r"C\d+:(.+)\.fits$"
    )

    for path in fits_files:

        filename = path.name

        # --------------------------------------------------
        # 1. O4
        # --------------------------------------------------
        match = o4_pattern.search(filename)

        if match:
            event_name = match.group(1)
            waveform_name = match.group(2)

        else:

            # --------------------------------------------------
            # 2. Extract event identifier for O3, O2 and O1
            # --------------------------------------------------
            event_match = event_pattern.search(filename)

            if event_match is None:
                unmatched_files.append(filename)
                continue

            event_name = event_match.group(1)

            remainder = filename[event_match.end():]

            # --------------------------------------------------
            # 3. O3 and O2: filenames containing C01:, C02:, etc.
            # --------------------------------------------------
            match = c01_pattern.search(filename)

            if match:
                waveform_name = match.group(1)

            # --------------------------------------------------
            # 4. O2: filenames without C01:
            # --------------------------------------------------
            elif filename.endswith(".fits"):
                waveform_name = remainder.removesuffix(".fits")
                waveform_name = waveform_name.lstrip("_")

            # --------------------------------------------------
            # 5. O1: one sky map per event
            # --------------------------------------------------
            elif re.fullmatch(
                r"_skymap\.fits\.gz",
                remainder,
                re.IGNORECASE
            ):
                waveform_name = "default"

            else:
                unmatched_files.append(filename)
                continue

        # --------------------------------------------------
        # 6. Add file to registry
        # --------------------------------------------------
        if waveform_name in registry[event_name]:
            raise ValueError(
                f"Duplicate sky map for event {event_name}, "
                f"waveform {waveform_name}:\n"
                f"  {registry[event_name][waveform_name]}\n"
                f"  {path}"
            )

        registry[event_name][waveform_name] = path

    return dict(registry), unmatched_files

def inspect_skymap_metadata(skymap_registry):
    """
    Inspect the metadata of all waveform-specific FITS sky maps.

    Supports both multi-order (UNIQ) and fixed-resolution HEALPix maps.
    """

    metadata = []

    for event_name, models in skymap_registry.items():

        for waveform_name, path in models.items():

            skymap = Table.read(path, format="fits")

            # Handle column names irrespective of capitalisation
            columns_upper = {
                col.upper(): col for col in skymap.colnames
            }

            n_pixels = len(skymap)

            # Multi-order sky map
            if "UNIQ" in columns_upper:

                uniq = np.asarray(
                    skymap[columns_upper["UNIQ"]]
                )

                pixel_order = moc.uniq2order(uniq)

                min_order = int(np.min(pixel_order))
                max_order = int(np.max(pixel_order))
                map_type = "multi-order"

            # Fixed-resolution HEALPix sky map
            else:

                nside = skymap.meta.get("NSIDE")

                # Infer NSIDE from the number of pixels if possible
                if nside is None:
                    inferred_nside = np.sqrt(n_pixels / 12)

                    if (
                        inferred_nside.is_integer()
                        and int(inferred_nside) > 0
                        and (int(inferred_nside) & (int(inferred_nside) - 1)) == 0
                    ):
                        nside = int(inferred_nside)

                if nside is not None:
                    order = int(np.log2(nside))
                    min_order = order
                    max_order = order
                else:
                    min_order = np.nan
                    max_order = np.nan

                map_type = "fixed-resolution"

            metadata.append({
                "event": event_name,
                "waveform": waveform_name,
                "map_type": map_type,
                "coordsys": skymap.meta.get("COORDSYS"),
                "ordering": skymap.meta.get("ORDERING"),
                "n_pixels": n_pixels,
                "min_order": min_order,
                "max_order": max_order,
                "nside": skymap.meta.get("NSIDE"),
                "columns": ", ".join(skymap.colnames),
                "file_path": str(path),
            })

    return pd.DataFrame(metadata)

def rasterize_skymap(path, order):
    """
    Rasterize a GW sky map onto a fixed-resolution HEALPix grid.

    Supports:
        - Multi-order maps (MOC, identified by UNIQ).
        - Fixed-resolution maps (PROB or PROBDENSITY).

    All output maps are returned in NESTED ordering.

    Parameters
    ----------
    path : str or pathlib.Path
        Input FITS sky map.

    order : int
        Target HEALPix order.

    Returns
    -------
    prob_density : numpy.ndarray
        Probability density per steradian.

    pixel_probability : numpy.ndarray
        Probability mass per HEALPix pixel.
    """

    if not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError("order must be a non-negative integer.")

    skymap = Table.read(path, format="fits")

    # Case-insensitive column lookup
    columns = {name.upper(): name for name in skymap.colnames}

    target_nside = 2**order
    target_npix = hp.nside2npix(target_nside)

    # --------------------------------------------------
    # Case 1: Multi-order HEALPix map (MOC)
    # --------------------------------------------------

    if "UNIQ" in columns:

        rasterized = moc.rasterize(skymap, order=order)

        prob_density = np.asarray(
            rasterized["PROBDENSITY"],
            dtype=np.float64
        )

    # --------------------------------------------------
    # Case 2: Fixed-resolution HEALPix map
    # --------------------------------------------------

    else:

        # Identify probability column
        if "PROBDENSITY" in columns:
            prob_column = columns["PROBDENSITY"]
            is_density = True

        elif "PROB" in columns:
            prob_column = columns["PROB"]
            is_density = False

        else:
            raise ValueError(
                f"Cannot identify probability column in {path}. "
                f"Available columns: {skymap.colnames}"
            )

        values = np.asarray(
            skymap[prob_column],
            dtype=np.float64
        )

        # Identify original HEALPix resolution
        source_npix = len(values)

        source_nside = skymap.meta.get("NSIDE")

        if source_nside is None:
            source_nside = hp.npix2nside(source_npix)

        source_nside = int(source_nside)

        if hp.nside2npix(source_nside) != source_npix:
            raise ValueError(
                f"Inconsistent NSIDE and pixel count in {path}"
            )

        # Identify original pixel ordering
        ordering = skymap.meta.get("ORDERING", "RING")
        ordering = str(ordering).strip().upper()

        if ordering in ("NESTED", "NEST"):
            order_in = "NESTED"

        elif ordering == "RING":
            order_in = "RING"

        else:
            raise ValueError(
                f"Unknown HEALPix ordering '{ordering}' in {path}"
            )

        # Convert probability mass to probability density
        source_pixel_area = 4 * np.pi / source_npix

        if is_density:
            density_in = values
        else:
            density_in = values / source_pixel_area

        # Resample density onto the target grid.
        # Output is always NESTED ordered.
        prob_density = hp.ud_grade(
            density_in,
            nside_out=target_nside,
            order_in=order_in,
            order_out="NESTED",
            power=0,
        )

    # --------------------------------------------------
    # Final validation and pixel probabilities
    # --------------------------------------------------

    prob_density = np.asarray(
        prob_density,
        dtype=np.float64
    )

    if len(prob_density) != target_npix:
        raise ValueError(
            f"Unexpected pixel count in {path}: "
            f"expected {target_npix}, got {len(prob_density)}"
        )

    if (
        not np.all(np.isfinite(prob_density))
        or np.any(prob_density < 0)
    ):
        raise ValueError(
            f"Invalid probability density in {path}"
        )

    pixel_area_sr = 4 * np.pi / target_npix

    pixel_probability = prob_density * pixel_area_sr

    return prob_density, pixel_probability

def plot_skymap(
    skymap_registry,
    event_name,
    waveform_name,
    order=10,
    coordinate="galactic",
    figsize=(12, 6),
    cmap="cylon",
    show_contours=False,
    credible_levels=(0.5, 0.9),
    contour_color="white",
    contour_linewidth=1.5,
    show_colorbar=True,
):
    """
    Plot a rasterized GWTC HEALPix sky map.

    Parameters
    ----------
    skymap_registry : dict
        Nested dictionary:
            skymap_registry[event_name][waveform_name] = FITS filepath

    event_name : str
        GW event name.

    waveform_name : str
        Waveform / sky-map identifier.

    order : int
        Target HEALPix order (Nside = 2**order).

    coordinate : str
        "equatorial" or "galactic".

    figsize : tuple
        Figure size.

    cmap : str
        Colormap.

    show_contours : bool
        Whether to display credible-region contours.

    credible_levels : tuple
        Credible levels to display.

    contour_color : str
        Contour line color.

    contour_linewidth : float
        Contour line width.

    show_colorbar : bool
        Whether to display the colorbar.

    Returns
    -------
    fig, ax
        Matplotlib figure and axes.
    """

    # Coordinate system
    coordinate = coordinate.lower()

    coordinate_map = {
        "equatorial": "astro hours mollweide",
        "eq": "astro hours mollweide",
        "icrs": "astro hours mollweide",
        "galactic": "galactic mollweide",
        "gal": "galactic mollweide",
    }

    if coordinate not in coordinate_map:
        raise ValueError(
            "coordinate must be 'equatorial' or 'galactic'"
        )

    # Retrieve FITS file
    try:
        filepath = skymap_registry[event_name][waveform_name]
    except KeyError:
        raise KeyError(
            f"No sky map found for event={event_name!r}, "
            f"waveform={waveform_name!r}"
        )

    # Rasterize to fixed HEALPix resolution
    prob_density, pixel_probability = rasterize_skymap(
        filepath,
        order=order
    )

    # Create figure
    fig = plt.figure(figsize=figsize)
    ax = plt.axes(projection=coordinate_map[coordinate])

    # Plot probability density
    im = ax.imshow_hpx(
        prob_density,
        nested=True,
        cmap=cmap,
    )

    # Optional credible-region contours
    if show_contours:

        credible_levels = sorted(credible_levels)

        if any(level <= 0 or level >= 1 for level in credible_levels):
            raise ValueError(
                "Credible levels must be between 0 and 1."
            )

        # Calculate greedy credible levels
        cls = find_greedy_credible_levels(pixel_probability)

        # Plot contours
        ax.contour_hpx(
            cls,
            nested=True,
            levels=credible_levels,
            colors=contour_color,
            linewidths=contour_linewidth,
            linestyles=[
                "dashed" if level < max(credible_levels)
                else "solid"
                for level in credible_levels
            ],
        )

        # Contour legend
        handles = [
            Line2D(
                [0], [0],
                color=contour_color,
                linewidth=contour_linewidth,
                linestyle=(
                    "dashed" if level < max(credible_levels)
                    else "solid"
                ),
                label=f"{level:.0%} credible region",
            )
            for level in credible_levels
        ]

        ax.legend(
            handles=handles,
            loc="lower left",
            framealpha=0.8
        )

    # Grid and title
    ax.grid()

    ax.set_title(
        f"{event_name} — {waveform_name} (order={order})",
        fontsize=14
    )

    # Colorbar
    if show_colorbar:
        cbar = fig.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            pad=0.05
        )
        cbar.set_label("Probability density [sr$^{-1}$]")

    return fig, ax

# PART 2:  Construct a waveform-averaged sky map for a given gravitational-wave event.
def average_event_skymaps(
    event_name,
    skymap_registry,
    order,
    weights=None
):
    """
    Construct a waveform-averaged sky map for one gravitational-wave event.

    The averaging procedure is described in the notebook section:
    "Waveform averaging".

    Parameters:
        event_name (str): Gravitational-wave event identifier.

        skymap_registry (dict): Dictionary mapping event names to waveform-specific FITS paths.

        order (int): Target HEALPix resolution order.

        weights (dict, optional): Dictionary assigning a weight to each waveform model.
            If None, equal weights are assigned.

    Returns:
        probability_avg (numpy.ndarray): Normalised averaged pixel probability map.

        waveform_weights (dict): Normalised weight assigned to each waveform model.
    """

    # Check that the event exists in the registry
    if event_name not in skymap_registry:
        raise KeyError(f"Event not found: {event_name}")

    waveform_paths = skymap_registry[event_name]
    waveform_names = sorted(waveform_paths)

    if not waveform_names:
        raise ValueError(
            f"No waveform maps found for {event_name}"
        )

    # N_wave: number of available waveform models for this event
    n_waveforms = len(waveform_names)

    # Assign equal weights: w_k = 1 / N_wave
    if weights is None:
        waveform_weights = {
            name: 1.0 / n_waveforms
            for name in waveform_names
        }

    else:
        # Validate user-supplied waveform weights
        missing = set(waveform_names) - set(weights)
        unexpected = set(weights) - set(waveform_names)

        if missing:
            raise ValueError(
                f"Missing weights for waveform models: {missing}"
            )

        if unexpected:
            raise ValueError(
                f"Unknown waveform models in weights: {unexpected}"
            )

        waveform_weights = {
            name: float(weights[name])
            for name in waveform_names
        }

        # Weights must be finite and non-negative
        if any(
            not np.isfinite(weight) or weight < 0
            for weight in waveform_weights.values()
        ):
            raise ValueError(
                "Weights must be finite and non-negative."
            )

        # Normalise weights so that sum_k w_k = 1
        total_weight = sum(waveform_weights.values())

        if not np.isfinite(total_weight) or total_weight <= 0:
            raise ValueError(
                "Weights must have a finite, positive sum."
            )

        waveform_weights = {
            name: weight / total_weight
            for name, weight in waveform_weights.items()
        }

    # N_pix: number of pixels in the target HEALPix grid
    n_pixels = 12 * (2**order)**2

    # Initialise P_avg,j = 0 for every pixel j
    probability_avg = np.zeros(n_pixels, dtype=np.float64)

    # Loop over the N_wave available waveform models
    for waveform_name in waveform_names:

        # Rasterise the waveform-specific map onto the common grid.
        # pixel_probability corresponds to P_k,j:
        # probability mass in pixel j for waveform model k.
        _, pixel_probability = rasterize_skymap(
            waveform_paths[waveform_name],
            order=order
        )

        if len(pixel_probability) != n_pixels:
            raise ValueError(
                f"Unexpected pixel count for {event_name}, "
                f"{waveform_name}: {len(pixel_probability)}"
            )

        # Normalise the individual waveform map:
        # sum_j P_k,j = 1
        probability_sum = pixel_probability.sum()

        if (
            not np.isfinite(probability_sum)
            or probability_sum <= 0
        ):
            raise ValueError(
                f"Invalid probability normalisation for {waveform_name}"
            )

        pixel_probability = pixel_probability / probability_sum

        # Weighted contribution of waveform model k:
        # w_k * P_k,j
        #
        # Accumulate the contributions to obtain:
        # P_avg,j = sum_k (w_k * P_k,j)
        probability_avg += (
            waveform_weights[waveform_name] * pixel_probability
        )

    # Final normalisation:
    # sum_j P_avg,j should equal 1
    total_probability = probability_avg.sum()

    if (
        not np.isfinite(total_probability)
        or total_probability <= 0
    ):
        raise ValueError(
            f"Invalid averaged probability map for {event_name}"
        )

    probability_avg /= total_probability

    # Return P_avg,j and the corresponding waveform weights w_k
    return probability_avg, waveform_weights

def plot_average_skymap(
    probability_avg,
    event_name,
    waveform_weights=None,
    order=7,
    coordinate="equatorial",
    figsize=(12, 6),
    cmap="cylon",
    show_contours=False,
    credible_levels=(0.5, 0.9),
    contour_color="white",
    contour_linewidth=1.5,
    show_colorbar=True,
):
    """
    Plot a waveform-averaged GWTC HEALPix sky map.

    Parameters
    ----------
    probability_avg : numpy.ndarray
        Normalised averaged pixel probability map.

    event_name : str
        GW event name.

    waveform_weights : dict, optional
        Normalised weights assigned to the waveform models.
        Used only for displaying information in the title.

    order : int
        HEALPix resolution order (Nside = 2**order).

    coordinate : str
        "equatorial" or "galactic".

    figsize : tuple
        Figure size.

    cmap : str
        Colormap.

    show_contours : bool
        Whether to display credible-region contours.

    credible_levels : tuple
        Credible levels to display, e.g. (0.5, 0.9).

    contour_color : str
        Contour line color.

    contour_linewidth : float
        Contour line width.

    show_colorbar : bool
        Whether to display the colorbar.

    Returns
    -------
    fig, ax
        Matplotlib figure and axes.
    """

    # Coordinate system
    coordinate = coordinate.lower()

    coordinate_map = {
        "equatorial": "astro hours mollweide",
        "eq": "astro hours mollweide",
        "icrs": "astro hours mollweide",
        "galactic": "galactic mollweide",
        "gal": "galactic mollweide",
    }

    if coordinate not in coordinate_map:
        raise ValueError(
            "coordinate must be 'equatorial' or 'galactic'"
        )

    # Validate HEALPix map
    probability_avg = np.asarray(
        probability_avg,
        dtype=np.float64
    )

    n_pixels = 12 * (2**order)**2

    if len(probability_avg) != n_pixels:
        raise ValueError(
            f"Expected {n_pixels} pixels for order={order}, "
            f"but received {len(probability_avg)}."
        )

    if (
        not np.all(np.isfinite(probability_avg))
        or np.any(probability_avg < 0)
        or probability_avg.sum() <= 0
    ):
        raise ValueError("Invalid averaged probability map.")

    # Normalise probability map
    probability_avg = probability_avg / probability_avg.sum()

    # Convert pixel probability to probability density
    pixel_area_sr = 4 * np.pi / n_pixels

    prob_density = probability_avg / pixel_area_sr

    # Create figure
    fig = plt.figure(figsize=figsize)

    ax = plt.axes(
        projection=coordinate_map[coordinate]
    )

    # Plot probability density
    im = ax.imshow_hpx(
        prob_density,
        nested=True,
        cmap=cmap,
    )

    # Optional credible-region contours
    if show_contours:

        credible_levels = sorted(credible_levels)

        if (
            not credible_levels
            or any(level <= 0 or level >= 1
                   for level in credible_levels)
        ):
            raise ValueError(
                "Credible levels must be between 0 and 1."
            )

        # Calculate cumulative probability levels
        cls = find_greedy_credible_levels(
            probability_avg
        )

        # Plot contours
        ax.contour_hpx(
            cls,
            nested=True,
            levels=credible_levels,
            colors=contour_color,
            linewidths=contour_linewidth,
            linestyles=[
                "dashed" if level < max(credible_levels)
                else "solid"
                for level in credible_levels
            ],
        )

        # Contour legend
        handles = [
            Line2D(
                [0], [0],
                color=contour_color,
                linewidth=contour_linewidth,
                linestyle=(
                    "dashed" if level < max(credible_levels)
                    else "solid"
                ),
                label=f"{level:.0%} credible region",
            )
            for level in credible_levels
        ]

        ax.legend(
            handles=handles,
            loc="lower left",
            framealpha=0.8
        )

    # Grid
    ax.grid()

    # Title
    plot_title = f"{event_name} — Waveform-averaged sky map"

    if waveform_weights is not None:
        plot_title += f"\n{len(waveform_weights)} waveform models"

    ax.set_title(plot_title, fontsize=14)

    # Colorbar
    if show_colorbar:
        cbar = fig.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            pad=0.05
        )

        cbar.set_label(
            "Probability density [sr$^{-1}$]"
        )

    return fig, ax

def plot_waveform_comparison_overlay(
    event_name,
    skymap_registry,
    order=7,
    coordinate="equatorial",
    figsize=(12, 7),
    credible_levels=(0.5, 0.9),
    contour_colors=None,
    contour_linewidth=1.5,
):
    """
    Overlay credible-region contours from all waveform models
    on a single sky map.
    """

    # --------------------------------------------------
    # Validate inputs
    # --------------------------------------------------

    if event_name not in skymap_registry:
        raise KeyError(f"Event not found: {event_name}")

    waveform_paths = skymap_registry[event_name]
    waveform_names = sorted(waveform_paths)

    if not waveform_names:
        raise ValueError(f"No waveform maps found for {event_name}")

    coordinate = coordinate.lower()

    coordinate_map = {
        "equatorial": "astro hours mollweide",
        "eq": "astro hours mollweide",
        "icrs": "astro hours mollweide",
        "galactic": "galactic mollweide",
        "gal": "galactic mollweide",
    }

    if coordinate not in coordinate_map:
        raise ValueError(
            "coordinate must be 'equatorial' or 'galactic'"
        )

    credible_levels = sorted(credible_levels)

    if (
        not credible_levels
        or any(
            not np.isfinite(level) or level <= 0 or level >= 1
            for level in credible_levels
        )
    ):
        raise ValueError(
            "Credible levels must be between 0 and 1."
        )

    # --------------------------------------------------
    # Assign colours
    # --------------------------------------------------

    n_waveforms = len(waveform_names)

    if contour_colors is None:

        color_map = plt.get_cmap("tab10")

        contour_colors = [
            color_map(i % color_map.N)
            for i in range(n_waveforms)
        ]

    elif len(contour_colors) < n_waveforms:

        raise ValueError(
            "Not enough contour colours for all waveform models."
        )

    waveform_colors = dict(
        zip(waveform_names, contour_colors)
    )

    # --------------------------------------------------
    # Create figure
    # --------------------------------------------------

    fig = plt.figure(figsize=figsize)

    ax = fig.add_subplot(
        111,
        projection=coordinate_map[coordinate]
    )

    # --------------------------------------------------
    # Plot all waveform contours
    # --------------------------------------------------

    for waveform_name in waveform_names:

        print(f"Processing waveform: {waveform_name}")

        _, pixel_probability = rasterize_skymap(
            waveform_paths[waveform_name],
            order=order
        )

        # Normalize probability
        total_probability = np.sum(pixel_probability)

        if (
            not np.isfinite(total_probability)
            or total_probability <= 0
        ):
            raise ValueError(
                f"Invalid probability map: {waveform_name}"
            )

        pixel_probability = pixel_probability / total_probability

        # Calculate credible levels
        cls = find_greedy_credible_levels(
            pixel_probability
        )

        # Plot contours
        for level in credible_levels:

            linestyle = (
                "dashed"
                if level < max(credible_levels)
                else "solid"
            )

            ax.contour_hpx(
                cls,
                nested=True,
                levels=[level],
                colors=[waveform_colors[waveform_name]],
                linewidths=contour_linewidth,
                linestyles=[linestyle],
            )

    # --------------------------------------------------
    # Configure axes
    # --------------------------------------------------

    ax.grid()

    ax.set_title(
        f"{event_name} — Waveform sky-map comparison",
        fontsize=15,
        pad=20,
    )

    # --------------------------------------------------
    # Waveform legend
    # --------------------------------------------------

    waveform_handles = [
        Line2D(
            [0], [0],
            color=waveform_colors[name],
            linewidth=2,
            label=name,
        )
        for name in waveform_names
    ]

    # Credible-level legend
    level_handles = [
        Line2D(
            [0], [0],
            color="black",
            linewidth=1.5,
            linestyle=(
                "dashed"
                if level < max(credible_levels)
                else "solid"
            ),
            label=f"{level:.0%} credible region",
        )
        for level in credible_levels
    ]

    # --------------------------------------------------
    # Add legends
    # --------------------------------------------------

    legend1 = ax.legend(
        handles=waveform_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=min(n_waveforms, 4),
        frameon=False,
        fontsize=9,
    )

    ax.add_artist(legend1)

    ax.legend(
        handles=level_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=len(level_handles),
        frameon=False,
        fontsize=9,
    )

    # --------------------------------------------------
    # Layout
    # --------------------------------------------------

    fig.subplots_adjust(
        left=0.08,
        right=0.92,
        top=0.90,
        bottom=0.25,
    )

    return fig, ax

# PART 3: Event combined sky map
def plot_combined_skymap(
    combined_probability,
    event_names=None,
    order=10,
    coordinate="galactic",
    cmap="cylon",
    show_contours=True,
    credible_levels=(0.5, 0.9),
    contour_color="white",
    contour_linewidth=1.2,
    figsize=(12, 7),
):
    """
    Plot the combined probability sky map.

    Input probability is per-pixel probability mass.
    The map is assumed to use NESTED HEALPix ordering.
    """

    # --------------------------------------------------
    # Validate input
    # --------------------------------------------------

    nside = 2**order
    npix = 12 * nside**2

    combined_probability = np.asarray(
        combined_probability,
        dtype=np.float64
    )

    if combined_probability.shape != (npix,):
        raise ValueError(
            f"Expected {npix} pixels, "
            f"received {combined_probability.size}"
        )

    if (
        not np.all(np.isfinite(combined_probability))
        or np.any(combined_probability < 0)
    ):
        raise ValueError("Invalid probability array.")

    total_probability = combined_probability.sum()

    if total_probability <= 0:
        raise ValueError("Total probability must be positive.")

    # Normalize
    combined_probability = (
        combined_probability / total_probability
    )

    # --------------------------------------------------
    # Coordinate projection
    # --------------------------------------------------

    coordinate = coordinate.lower()

    coordinate_map = {
        "equatorial": "astro hours mollweide",
        "eq": "astro hours mollweide",
        "icrs": "astro hours mollweide",
        "galactic": "galactic mollweide",
        "gal": "galactic mollweide",
    }

    if coordinate not in coordinate_map:
        raise ValueError(
            "coordinate must be 'equatorial' or 'galactic'"
        )

    # --------------------------------------------------
    # Convert probability mass to density
    # --------------------------------------------------

    pixel_area_sr = 4 * np.pi / npix

    probability_density = (
        combined_probability / pixel_area_sr
    )

    # --------------------------------------------------
    # Calculate credible levels
    # --------------------------------------------------

    if show_contours:

        credible_levels = sorted(credible_levels)

        if (
            not credible_levels
            or any(
                not np.isfinite(level) or level <= 0 or level >= 1
                for level in credible_levels
            )
        ):
            raise ValueError(
                "Credible levels must be between 0 and 1."
            )

        cls = find_greedy_credible_levels(
            combined_probability
        )

    # --------------------------------------------------
    # Create figure
    # --------------------------------------------------

    fig = plt.figure(figsize=figsize)

    ax = fig.add_subplot(
        111,
        projection=coordinate_map[coordinate]
    )

    # Probability-density heat map
    im = ax.imshow_hpx(
        probability_density,
        nested=True,
        cmap=cmap,
    )

    # --------------------------------------------------
    # Credible contours
    # --------------------------------------------------

    if show_contours:

        ax.contour_hpx(
            cls,
            nested=True,
            levels=credible_levels,
            colors=contour_color,
            linewidths=contour_linewidth,
            linestyles=[
                "dashed" if level < max(credible_levels)
                else "solid"
                for level in credible_levels
            ],
        )

        from matplotlib.lines import Line2D

        handles = [
            Line2D(
                [0], [0],
                color=contour_color,
                linewidth=contour_linewidth,
                linestyle=(
                    "dashed"
                    if level < max(credible_levels)
                    else "solid"
                ),
                label=f"{level:.0%} credible region",
            )
            for level in credible_levels
        ]

        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=len(handles),
            frameon=False,
        )

    # --------------------------------------------------
    # Colorbar
    # --------------------------------------------------

    cbar = fig.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        pad=0.12,
        fraction=0.05,
    )

    cbar.set_label(
        "Probability density [sr$^{-1}$]",
        fontsize=11,
    )

    # --------------------------------------------------
    # Title
    # --------------------------------------------------

    n_events = (
        len(event_names)
        if event_names is not None
        else "Combined"
    )

    ax.set_title(
        f"Combined gravitational-wave sky map\n"
        f"{n_events} events | HEALPix order {order} | "
        f"{coordinate.capitalize()}",
        fontsize=14,
        pad=18,
    )

    ax.grid()

    fig.subplots_adjust(
        left=0.08,
        right=0.92,
        top=0.88,
        bottom=0.18,
    )

    return fig, ax


def calculate_dipole_direction(
    probability,
    nside,
    frame="icrs",
    chunk_size=250_000
):
    """
    Calculate the probability-weighted dipole direction
    of a HEALPix probability map.

    Parameters
    ----------
    probability : array-like
        HEALPix pixel probability masses, in NESTED ordering.

    nside : int
        HEALPix resolution parameter.

    frame : str
        Coordinate frame of the input map: "icrs" or "galactic".

    chunk_size : int
        Number of pixels processed per iteration.

    Returns
    -------
    dict
        Dipole vector, amplitude, and direction in ICRS
        and Galactic coordinates.
    """

    probability = np.asarray(probability, dtype=np.float64)

    # Validate input map
    if probability.ndim != 1:
        raise ValueError(
            "The probability map must be a one-dimensional array."
        )

    expected_npix = 12 * nside**2

    if len(probability) != expected_npix:
        raise ValueError(
            f"Expected {expected_npix} pixels for nside={nside}, "
            f"but received {len(probability)}."
        )

    if not np.all(np.isfinite(probability)):
        raise ValueError(
            "The probability map contains non-finite values."
        )

    if np.any(probability < 0):
        raise ValueError(
            "The probability map contains negative values."
        )

    if not np.isclose(
        probability.sum(), 1.0, rtol=1e-7, atol=1e-10
    ):
        raise ValueError(
            "The probability map must be normalized to one."
        )

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    # Select coordinate frame
    frame = frame.lower()

    if frame == "icrs":
        coordinate_frame = ICRS()

    elif frame == "galactic":
        coordinate_frame = Galactic()

    else:
        raise ValueError(
            "frame must be either 'icrs' or 'galactic'."
        )

    # Set up the HEALPix grid
    hpx = HEALPix(
        nside=nside,
        order="nested",
        frame=coordinate_frame
    )

    # Accumulate probability-weighted direction vector
    dipole_vector = np.zeros(3, dtype=np.float64)

    for start in range(0, len(probability), chunk_size):

        stop = min(start + chunk_size, len(probability))
        indices = np.arange(start, stop)

        coords = hpx.healpix_to_skycoord(indices)
        vectors = coords.cartesian.xyz.value.T

        dipole_vector += probability[start:stop] @ vectors

    # Calculate dipole amplitude
    dipole_amplitude = np.linalg.norm(dipole_vector)

    if (
        not np.isfinite(dipole_amplitude)
        or dipole_amplitude <= 0
    ):
        raise ValueError(
            "The dipole vector has zero or invalid amplitude."
        )

    # Normalize dipole vector
    dipole_unit_vector = dipole_vector / dipole_amplitude

    # Convert dipole direction into spherical coordinates
    longitude = np.degrees(
        np.arctan2(
            dipole_unit_vector[1],
            dipole_unit_vector[0]
        )
    ) % 360

    latitude = np.degrees(
        np.arcsin(
            np.clip(dipole_unit_vector[2], -1.0, 1.0)
        )
    )

    # Construct coordinates in the native map frame
    if frame == "icrs":

        dipole_icrs = SkyCoord(
            ra=longitude * u.deg,
            dec=latitude * u.deg,
            frame=ICRS()
        )

        dipole_galactic = dipole_icrs.galactic

    else:

        dipole_galactic = SkyCoord(
            l=longitude * u.deg,
            b=latitude * u.deg,
            frame=Galactic()
        )

        dipole_icrs = dipole_galactic.icrs

    return {
        "dipole_vector": dipole_vector,
        "dipole_amplitude": dipole_amplitude,
        "ra_deg": dipole_icrs.ra.deg,
        "dec_deg": dipole_icrs.dec.deg,
        "galactic_l_deg": dipole_galactic.l.deg,
        "galactic_b_deg": dipole_galactic.b.deg,
    }


def calculate_delta_p(probability, order):
    """
    Calculate the minimum, maximum and peak-to-peak
    probability density of a HEALPix probability map.

    Parameters:
        probability (array-like): Normalized HEALPix pixel probability masses.
        order (int): HEALPix order (nside = 2**order).

    Returns:
        (tuple) Delta_P, minimum density, maximum density (sr^-1).
    """
    probability = np.asarray(probability, dtype=np.float64)

    nside = 2**order
    n_pixels = 12 * nside**2

    if probability.ndim != 1 or len(probability) != n_pixels:
        raise ValueError("Probability map size does not match order.")

    if not np.all(np.isfinite(probability)):
        raise ValueError("Probability map contains non-finite values.")

    if np.any(probability < 0):
        raise ValueError("Probability map contains negative values.")

    if not np.isclose(probability.sum(), 1.0, atol=1e-6):
        raise ValueError("Probability map must be normalized.")

    pixel_area_sr = 4 * np.pi / n_pixels
    probability_density = probability / pixel_area_sr

    minimum = float(probability_density.min())
    maximum = float(probability_density.max())
    delta_p = maximum - minimum

    return delta_p, minimum, maximum

def calculate_dipole_delta_p(probability, order):
    """
    Calculate the maximum antipodal probability-density difference.
    For each HEALPix pixel at Galactic coordinates (l, b), the
    probability density is compared with the density at the
    antipodal position (l +/- 180 deg, -b):
        Delta_P_dipole =
            max |rho(l,b) - rho(l_antipodal,-b)|.

    Parameters:
        probability (array-like): Normalized HEALPix pixel probability masses.
        order (int): HEALPix order (nside = 2**order).

    Returns:
        float: Delta_P_dipole (sr^-1).
    """
    probability = np.asarray(probability, dtype=np.float64)

    nside = 2**order
    n_pixels = 12 * nside**2

    if probability.ndim != 1 or len(probability) != n_pixels:
        raise ValueError("Probability map size does not match order.")

    if not np.all(np.isfinite(probability)):
        raise ValueError("Probability map contains non-finite values.")

    if np.any(probability < 0):
        raise ValueError("Probability map contains negative values.")

    if not np.isclose(probability.sum(), 1.0, atol=1e-6):
        raise ValueError("Probability map must be normalized.")

    # Convert probability mass P_j to probability density rho_j.
    # rho_j = P_j / Delta_Omega
    pixel_area_sr = 4 * np.pi / n_pixels
    probability_density = probability / pixel_area_sr

    # HEALPix pixel centres in Galactic coordinates.
    hp = HEALPix(
        nside=nside,
        order="nested",
        frame=Galactic()
    )

    pixel_indices = np.arange(n_pixels)
    galactic_coords = hp.healpix_to_skycoord(pixel_indices)

    l = galactic_coords.l.deg
    b = galactic_coords.b.deg

    # Antipodal position:
    # l -> l + 180 deg for l < 180 deg
    # l -> l - 180 deg for l >= 180 deg
    # b -> -b
    l_antipodal = np.where(
        l < 180.0,
        l + 180.0,
        l - 180.0
    )

    b_antipodal = -b

    antipodal_coords = SkyCoord(
        l=l_antipodal * u.deg,
        b=b_antipodal * u.deg,
        frame=Galactic()
    )

    antipodal_indices = hp.skycoord_to_healpix(
        antipodal_coords
    )

    # rho(l,b) - rho(l_antipodal,-b)
    density_difference = (
        probability_density
        - probability_density[antipodal_indices]
    )

    delta_p_dipole = float(
        np.max(np.abs(density_difference))
    )

    return delta_p_dipole

# PART 4: Monte Carlo simulations with random rotations
def rotate_skymap(probability, rotation, nside, chunk_size=250_000):
    """
    Rotate a HEALPix probability map using spherical interpolation.

    Parameters:
        probability (array-like): Normalized HEALPix pixel probability masses.
        rotation (scipy.spatial.transform.Rotation): Random rotation to apply.
        nside (int):  HEALPix resolution parameter.
        chunk_size (int): Number of destination pixels processed per chunk.

    Returns:
        (numpy.ndarray) Rotated and normalized probability map.
    """
    probability = np.asarray(probability, dtype=np.float64)

    if probability.ndim != 1:
        raise ValueError("Probability map must be one-dimensional.")

    n_pixels = 12 * nside**2

    if len(probability) != n_pixels:
        raise ValueError("Probability map size does not match nside.")

    if not np.all(np.isfinite(probability)):
        raise ValueError("Probability map contains non-finite values.")

    if np.any(probability < 0):
        raise ValueError("Probability map contains negative values.")

    if not np.isclose(probability.sum(), 1.0, atol=1e-6):
        raise ValueError("Input probability map must be normalized.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    hp = HEALPix(nside=nside, order="nested", frame=ICRS())

    rotated = np.empty(n_pixels, dtype=np.float64)
    inverse_rotation = rotation.inv()

    for start in range(0, n_pixels, chunk_size):
        stop = min(start + chunk_size, n_pixels)
        indices = np.arange(start, stop)

        # Destination pixel coordinates
        destination_coords = hp.healpix_to_skycoord(indices)
        destination_vectors = destination_coords.cartesian.xyz.value.T

        # Apply the inverse rotation to find source positions
        source_vectors = inverse_rotation.apply(destination_vectors)

        source_ra = np.arctan2(
            source_vectors[:, 1],
            source_vectors[:, 0]
        )

        source_dec = np.arcsin(
            np.clip(source_vectors[:, 2], -1.0, 1.0)
        )

        source_coords = SkyCoord(
            ra=source_ra * u.rad,
            dec=source_dec * u.rad,
            frame=ICRS()
        )

        # Interpolate the original probability map
        rotated[start:stop] = hp.interpolate_bilinear_skycoord(
            source_coords,
            probability
        )

    if not np.all(np.isfinite(rotated)):
        raise ValueError("Rotated map contains non-finite values.")

    if np.any(rotated < 0):
        raise ValueError("Rotated map contains negative values.")

    total_probability = rotated.sum()

    if not np.isfinite(total_probability) or total_probability <= 0:
        raise ValueError("Invalid probability sum after rotation.")

    rotated /= total_probability

    return rotated

def plot_rotation_comparison(
    probability_original,
    probability_rotated,
    event_name="Event",
    rotation_label="Rotated map",
    cmap="cylon",
    figsize=(14, 6),
):
    """
    Plot original and rotated HEALPix probability maps
    side by side in Galactic coordinates.

    Assumes NESTED HEALPix ordering.
    """

    probability_original = np.asarray(
        probability_original, dtype=float
    )
    probability_rotated = np.asarray(
        probability_rotated, dtype=float
    )

    if probability_original.ndim != 1 or probability_rotated.ndim != 1:
        raise ValueError("Both maps must be one-dimensional.")

    if probability_original.shape != probability_rotated.shape:
        raise ValueError("The two maps must have the same size.")

    nside = hp.npix2nside(len(probability_original))

    if not np.all(np.isfinite(probability_original)) or not np.all(
        np.isfinite(probability_rotated)
    ):
        raise ValueError("Maps contain non-finite values.")

    if np.any(probability_original < 0) or np.any(probability_rotated < 0):
        raise ValueError("Maps contain negative values.")

    if not np.isclose(probability_original.sum(), 1.0):
        raise ValueError("Original map must be normalized.")

    if not np.isclose(probability_rotated.sum(), 1.0):
        raise ValueError("Rotated map must be normalized.")

    # Convert probability mass to probability density
    pixel_area = 4 * np.pi / len(probability_original)

    density_original = probability_original / pixel_area
    density_rotated = probability_rotated / pixel_area

    # Shared colour scale
    vmax = max(
        density_original.max(),
        density_rotated.max()
    )

    fig = plt.figure(figsize=figsize)

    # Original map: Galactic projection
    ax1 = fig.add_subplot(
        1, 2, 1,
        projection="galactic mollweide"
    )

    # Rotated map: Galactic projection
    ax2 = fig.add_subplot(
        1, 2, 2,
        projection="galactic mollweide"
    )

    im1 = ax1.imshow_hpx(
        density_original,
        nested=True,
        cmap=cmap,
        vmin=0,
        vmax=vmax,
    )

    ax2.imshow_hpx(
        density_rotated,
        nested=True,
        cmap=cmap,
        vmin=0,
        vmax=vmax,
    )

    ax1.set_title("Original skymap")
    ax2.set_title(rotation_label)

    ax1.grid()
    ax2.grid()

    fig.suptitle(
        f"{event_name} — Original vs Rotated (Galactic coordinates)",
        fontsize=15
    )

    # Shared colour bar
    cbar = fig.colorbar(
        im1,
        ax=[ax1, ax2],
        orientation="horizontal",
        fraction=0.05,
        pad=0.12,
    )

    cbar.set_label("Probability density [sr$^{-1}$]")

    fig.subplots_adjust(
        left=0.04,
        right=0.96,
        bottom=0.19,
        top=0.85,
        wspace=0.12,
    )

    return fig, (ax1, ax2)

def run_one_monte_carlo_simulation(
    rng,
    event_names,
    output_dir,
    order=8,
    chunk_size=250_000,
    return_map=False,
):
    """
    Generate one random-rotation Monte Carlo realisation.

    Each event map is independently rotated, then combined
    with equal event weights.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random-number generator used for the rotations.

    event_names : iterable
        Event names to include.

    output_dir : pathlib.Path
        Directory containing <event_name>.npy maps.

    order : int
        HEALPix order used for the Monte Carlo calculation.
        The stored event maps must have this same order.

    chunk_size : int
        Number of destination pixels processed per chunk.

    return_map : bool
        If True, also return the randomised combined skymap.

    Returns
    -------
    If return_map=False:
        (delta_p, delta_p_dipole,
         minimum_density, maximum_density)

    If return_map=True:
        (delta_p, delta_p_dipole,
         minimum_density, maximum_density,
         random_combined)
    """

    if len(event_names) == 0:
        raise ValueError("No events supplied.")

    nside = 2**order
    n_pixels = 12 * nside**2

    event_weight = 1.0 / len(event_names)

    # ------------------------------------------------------
    # Combined Monte Carlo map
    # ------------------------------------------------------

    random_combined = np.zeros(
        n_pixels,
        dtype=np.float64
    )

    for event_name in event_names:

        map_path = output_dir / f"{event_name}.npy"

        if not map_path.is_file():
            raise FileNotFoundError(
                f"Missing skymap for event {event_name}: {map_path}"
            )

        probability = np.load(
            map_path,
            mmap_mode="r"
        )

        # --------------------------------------------------
        # Validate stored map
        # --------------------------------------------------

        if probability.shape != (n_pixels,):
            raise ValueError(
                f"Unexpected map shape for {event_name}: "
                f"{probability.shape}. "
                f"Expected {(n_pixels,)}."
            )

        if not np.all(np.isfinite(probability)):
            raise ValueError(
                f"Non-finite probabilities in {event_name}."
            )

        if np.any(probability < 0):
            raise ValueError(
                f"Negative probabilities in {event_name}."
            )

        if not np.isclose(
            probability.sum(),
            1.0,
            atol=1e-6
        ):
            raise ValueError(
                f"Map for {event_name} is not normalized."
            )

        # --------------------------------------------------
        # Generate independent random rotation
        # --------------------------------------------------

        rotation = Rotation.random(
            random_state=rng
        )

        # --------------------------------------------------
        # Rotate event map
        # --------------------------------------------------

        rotated_probability = rotate_skymap(
            probability=probability,
            rotation=rotation,
            nside=nside,
            chunk_size=chunk_size
        )

        # --------------------------------------------------
        # Add event with equal weight
        # --------------------------------------------------

        random_combined += (
            event_weight * rotated_probability
        )

        del probability
        del rotated_probability

    # ------------------------------------------------------
    # Normalize combined map
    # ------------------------------------------------------

    total_probability = random_combined.sum()

    if (
        not np.isfinite(total_probability)
        or total_probability <= 0
    ):
        raise ValueError(
            "Invalid combined probability."
        )

    random_combined /= total_probability

    # ------------------------------------------------------
    # Calculate ΔP statistics
    # ------------------------------------------------------

    delta_p, minimum_density, maximum_density = (
        calculate_delta_p(
            random_combined,
            order=order
        )
    )

    delta_p_dipole = calculate_dipole_delta_p(
        random_combined,
        order=order
    )

    # ------------------------------------------------------
    # Return results
    # ------------------------------------------------------

    if return_map:
        return (
            delta_p,
            delta_p_dipole,
            minimum_density,
            maximum_density,
            random_combined
        )

    return (
        delta_p,
        delta_p_dipole,
        minimum_density,
        maximum_density
    )

def save_mc_checkpoint(
    results,
    completed_simulations,
    checkpoint_path,
    master_seed,
    order,
    target_simulations,
):
    """
    Save parallel Monte Carlo results atomically.

    Results columns:
        0: simulation number
        1: Delta P
        2: Delta P_dipole
        3: minimum density
        4: maximum density
    """

    results = np.asarray(results, dtype=np.float64)
    completed_simulations = np.asarray(
        completed_simulations,
        dtype=np.int64
    )

    if results.ndim != 2 or results.shape[1] != 5:
        raise ValueError("Results must have shape (N, 5).")

    if completed_simulations.ndim != 1:
        raise ValueError(
            "completed_simulations must be one-dimensional."
        )

    if len(results) != len(completed_simulations):
        raise ValueError(
            "Results and completed_simulations must have "
            "the same length."
        )

    if len(results) > 0:

        if not np.all(np.isfinite(results[:, 1:])):
            raise ValueError(
                "Monte Carlo results contain non-finite values."
            )

        result_sim_numbers = (
            results[:, 0].astype(np.int64)
        )

        if not np.array_equal(
            result_sim_numbers,
            completed_simulations
        ):
            raise ValueError(
                "Simulation numbers in results do not match "
                "completed_simulations."
            )

    if np.any(completed_simulations < 0):
        raise ValueError(
            "Invalid negative simulation number."
        )

    if np.any(
        completed_simulations >= target_simulations
    ):
        raise ValueError(
            "Simulation number exceeds target_simulations."
        )

    checkpoint_path = Path(checkpoint_path)

    temp_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + ".tmp"
    )

    checkpoint = {
        "results": results,
        "completed_simulations": completed_simulations,
        "master_seed": int(master_seed),
        "order": int(order),
        "target_simulations": int(target_simulations),
    }

    with open(temp_path, "wb") as f:
        pickle.dump(
            checkpoint,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )
        f.flush()
        os.fsync(f.fileno())

    os.replace(
        temp_path,
        checkpoint_path
    )

def load_mc_checkpoint(
    checkpoint_path,
    master_seed,
    order,
    target_simulations,
):
    """
    Load a parallel Monte Carlo checkpoint.
    """

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():

        print(
            "No existing checkpoint found. "
            "Starting fresh."
        )

        return (
            np.empty((0, 5), dtype=np.float64),
            np.empty(0, dtype=np.int64),
        )

    with open(checkpoint_path, "rb") as f:
        checkpoint = pickle.load(f)

    # Validate metadata
    if checkpoint["master_seed"] != master_seed:
        raise ValueError(
            "Master seed does not match checkpoint."
        )

    if checkpoint["order"] != order:
        raise ValueError(
            "HEALPix order does not match checkpoint."
        )

    if checkpoint["target_simulations"] > target_simulations:
        raise ValueError(
            "New target number is smaller than the checkpoint target."
        )

    results = np.asarray(
        checkpoint["results"],
        dtype=np.float64
    )

    completed_simulations = np.asarray(
        checkpoint["completed_simulations"],
        dtype=np.int64
    )

    if results.ndim != 2 or results.shape[1] != 5:
        raise ValueError(
            "Invalid Monte Carlo results format."
        )

    if completed_simulations.ndim != 1:
        raise ValueError(
            "Invalid completed_simulations format."
        )

    if len(results) != len(completed_simulations):
        raise ValueError(
            "Results and completed_simulations have "
            "different lengths."
        )

    if len(results) > target_simulations:
        raise ValueError(
            "Checkpoint contains too many simulations."
        )

    if len(results) > 0:

        if not np.all(np.isfinite(results[:, 1:])):
            raise ValueError(
                "Checkpoint contains non-finite results."
            )

        result_sim_numbers = (
            results[:, 0].astype(np.int64)
        )

        if not np.array_equal(
            result_sim_numbers,
            completed_simulations
        ):
            raise ValueError(
                "Checkpoint simulation numbers are inconsistent."
            )

    if len(np.unique(completed_simulations)) != len(
        completed_simulations
    ):
        raise ValueError(
            "Checkpoint contains duplicate simulation numbers."
        )

    print("Existing checkpoint loaded successfully.")
    print(
        f"Completed simulations: "
        f"{len(completed_simulations)}"
    )
    print(
        f"Remaining simulations: "
        f"{target_simulations - len(completed_simulations)}"
    )

    return (
        results,
        completed_simulations
    )

def run_parallel_monte_carlo_simulation(
    simulation_number,
    seed,
    event_names,
    output_dir,
    order=8,
    chunk_size=250_000,
):
    """
    Run one independent Monte Carlo realisation.
    """

    rng = np.random.default_rng(seed)

    (
        delta_p,
        delta_p_dipole,
        minimum,
        maximum
    ) = run_one_monte_carlo_simulation(
        rng=rng,
        event_names=event_names,
        output_dir=output_dir,
        order=order,
        chunk_size=chunk_size,
        return_map=False,
    )

    return (
        simulation_number,
        delta_p,
        delta_p_dipole,
        minimum,
        maximum,
    )

