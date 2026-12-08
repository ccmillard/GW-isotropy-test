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

import astropy.units as u

from scipy.spatial.transform import Rotation

import os
import pickle

def build_skymap_registry(fits_files):
    """
    Build a registry linking each gravitational-wave event and waveform
    model to its corresponding sky-map FITS file.

    Parameters:
        fits_files (iterable of pathlib.Path): Paths to the FITS sky-map files.

    Returns:
        skymap_registry (dict): Nested dictionary
            {event_name: {waveform_name: file_path}}

        unmatched_files (list): Filenames that do not match the expected naming convention.
    """

    registry = defaultdict(dict)

    pattern = re.compile(
        r"-(GW\d{6}_\d{6})-(.+?)_Skymap_PEDataRelease\.fits(?:\.gz)?$"
    )

    unmatched_files = []

    for path in fits_files:
        match = pattern.search(path.name)

        if match is None:
            unmatched_files.append(path.name)
            continue

        event_name = match.group(1)
        waveform_name = match.group(2)

        if waveform_name in registry[event_name]:
            raise ValueError(
                f"Duplicate sky map for event {event_name}, "
                f"waveform {waveform_name}"
            )

        registry[event_name][waveform_name] = path

    return dict(registry), unmatched_files

def inspect_skymap_metadata(skymap_registry):
    """
    Inspect the metadata of all waveform-specific FITS sky maps.

    Parameters:
        skymap_registry (dict): Nested dictionary:
            {event_name: {waveform_name: file_path}}

    Returns:
        metadata_df (pandas.DataFrame):
            One row per sky map, containing its metadata.
    """

    metadata = []

    for event_name, models in skymap_registry.items():

        for waveform_name, path in models.items():

            skymap = Table.read(path, format="fits")
            uniq = np.asarray(skymap["UNIQ"])

            pixel_order = moc.uniq2order(uniq)

            metadata.append({
                "event": event_name,
                "waveform": waveform_name,
                "coordsys": skymap.meta.get("COORDSYS"),
                "ordering": skymap.meta.get("ORDERING"),
                "n_pixels": len(skymap),
                "min_order": int(np.min(pixel_order)),
                "max_order": int(np.max(pixel_order)),
                "columns": ", ".join(skymap.colnames),
            })

    return pd.DataFrame(metadata)

def rasterize_skymap(path, order):
    """
    Rasterise a multi-order HEALPix sky map onto a fixed-resolution grid.

    Parameters:
        path (pathlib.Path): Path to the input FITS sky map.

        order (int): Target HEALPix order.

    Returns:
        prob_density (numpy.ndarray): Probability density per steradian.

        pixel_probability (numpy.ndarray): Probability mass associated with each HEALPix pixel.
    """

    skymap = Table.read(path, format="fits")

    rasterized = moc.rasterize(skymap, order=order)

    prob_density = np.asarray(
        rasterized["PROBDENSITY"],
        dtype=np.float64
    )

    n_pixels = len(prob_density)
    pixel_area_sr = 4 * np.pi / n_pixels

    pixel_probability = prob_density * pixel_area_sr

    if not np.all(np.isfinite(pixel_probability)):
        raise ValueError(f"Non-finite probabilities in {path}")

    if np.any(pixel_probability < 0):
        raise ValueError(f"Negative probabilities in {path}")

    return prob_density, pixel_probability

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

def plot_averaged_skymap(
    event_name,
    output_dir,
    pdf_dir,
    nside,
    save_pdf=True,
    n_lon=720,
    n_lat=360
):
    """
    Plot a waveform-averaged sky map in Galactic coordinates.

    The plotting style follows the earlier GWTC-5 comparison
    notebook, while retaining the probability maps produced
    by the new analysis workflow.

    Parameters:
        event_name (str): Gravitational-wave event identifier.

        output_dir (str or Path): Directory containing the saved probability maps.

        pdf_dir (str or Path): Directory for saved PDF figures.
            Directory for saved PDF figures.

        nside (int): HEALPix NSIDE of the saved probability maps.

        save_pdf (bool): If True, save the figure as a PDF and close it.
            If False, return the figure and axes.

        n_lon (int): Number of longitude intervals in the plotting grid.

        n_lat (int): Number of latitude samples in the plotting grid.

    Returns:
        If save_pdf is False:
            Returns (fig, ax).

        Otherwise:
            Returns the PDF file path.
    """

    output_dir = Path(output_dir)
    pdf_dir = Path(pdf_dir)

    map_path = output_dir / f"{event_name}.npy"

    if not map_path.is_file():
        raise FileNotFoundError(
            f"No saved map found for {event_name}: {map_path}"
        )

    # ---------------------------------------------------
    # 1. Load and validate the probability map
    # ---------------------------------------------------

    probability_avg = np.array(
        np.load(map_path, mmap_mode="r"),
        dtype=np.float64,
        copy=True
    )

    # N_pix = 12 * nside^2
    expected_npix = 12 * nside**2

    if probability_avg.shape != (expected_npix,):
        raise ValueError(
            f"Unexpected map shape for {event_name}: "
            f"{probability_avg.shape}"
        )

    if (
        not np.all(np.isfinite(probability_avg))
        or np.any(probability_avg < 0)
    ):
        raise ValueError(
            f"Invalid probability values for {event_name}."
        )

    # Ensure sum_j P_avg,j = 1
    total_probability = probability_avg.sum()

    if not np.isfinite(total_probability) or total_probability <= 0:
        raise ValueError(
            f"Invalid total probability for {event_name}."
        )

    probability_avg /= total_probability

    # Pixel solid angle:
    # Delta_Omega = 4*pi / N_pix
    pixel_area_sr = 4 * np.pi / expected_npix

    # Convert pixel probability mass to probability density:
    # rho_avg,j = P_avg,j / Delta_Omega
    prob_density_avg = probability_avg / pixel_area_sr

    # ---------------------------------------------------
    # 2. Construct the Galactic display grid
    # ---------------------------------------------------

    # Longitude increases to the left in the Mollweide plot.
    lon_plot = np.linspace(-180, 180, n_lon + 1)
    lat_plot = np.linspace(-90, 90, n_lat)

    LON, LAT = np.meshgrid(lon_plot, lat_plot)

    # Plot coordinates:
    # X = Galactic longitude l with the astronomical
    # convention that longitude increases to the left.
    X = np.deg2rad(LON)
    Y = np.deg2rad(LAT)

    # Corresponding Galactic sky coordinates:
    # l = -X, wrapped into the interval [0, 360).
    galactic_coords = SkyCoord(
        l=np.mod(-LON.ravel(), 360) * u.deg,
        b=LAT.ravel() * u.deg,
        frame=Galactic()
    )

    # The saved event maps are sampled in ICRS coordinates.
    icrs_coords = galactic_coords.icrs

    hp_icrs = HEALPix(
        nside=nside,
        order="nested",
        frame=ICRS()
    )

    # Find the source HEALPix pixel for each display-grid point.
    pixel_indices = hp_icrs.skycoord_to_healpix(icrs_coords)

    # Sample the probability density on the Galactic display grid.
    galactic_map = prob_density_avg[pixel_indices]
    Z = galactic_map.reshape(LON.shape)

    # ---------------------------------------------------
    # 3. Calculate highest-posterior-density thresholds
    # ---------------------------------------------------

    # Rank pixels from highest to lowest probability density.
    sorted_indices = np.argsort(prob_density_avg)[::-1]

    # Cumulative probability:
    # C_j = sum of the ranked pixel probabilities.
    cumulative_probability = np.cumsum(
        probability_avg[sorted_indices]
    )

    hpd_thresholds = {}

    for level in (0.50, 0.90):

        index = np.searchsorted(
            cumulative_probability,
            level,
            side="left"
        )

        index = min(index, len(sorted_indices) - 1)

        # Density threshold enclosing the requested probability.
        hpd_thresholds[level] = (
            prob_density_avg[sorted_indices[index]]
        )

    # ---------------------------------------------------
    # 4. Create the Galactic Mollweide plot
    # ---------------------------------------------------

    fig = plt.figure(figsize=(12, 7.5))

    ax = fig.add_subplot(
        111,
        projection="mollweide"
    )

    # Probability-density shading.
    image = ax.pcolormesh(
        X,
        Y,
        Z,
        shading="auto",
        cmap="viridis",
        vmin=0,
        vmax=np.max(Z)
    )

    # 90% credible contour: dashed white line.
    threshold90 = hpd_thresholds[0.90]

    if np.nanmin(Z) < threshold90 < np.nanmax(Z):
        ax.contour(
            X,
            Y,
            Z,
            levels=[threshold90],
            colors="white",
            linestyles="--",
            linewidths=1.5
        )

    # 50% credible contour: solid white line.
    threshold50 = hpd_thresholds[0.50]

    if np.nanmin(Z) < threshold50 < np.nanmax(Z):
        ax.contour(
            X,
            Y,
            Z,
            levels=[threshold50],
            colors="white",
            linestyles="-",
            linewidths=2.0
        )

    # ---------------------------------------------------
    # 5. Format axes and labels
    # ---------------------------------------------------

    tick_degrees = np.arange(-150, 151, 30)

    ax.set_xticks(np.deg2rad(tick_degrees))

    ax.set_xticklabels([
        f"{int((-t) % 360)}°"
        for t in tick_degrees
    ])

    ax.set_xlabel("Galactic longitude $l$")
    ax.set_ylabel("Galactic latitude $b$")

    ax.set_title(
        f"{event_name}: waveform-averaged sky localization",
        pad=16
    )

    ax.grid(True, alpha=0.35)

    # ---------------------------------------------------
    # 6. Add colour bar and credible-region legend
    # ---------------------------------------------------

    cbar = fig.colorbar(
        image,
        ax=ax,
        orientation="horizontal",
        pad=0.12,
        fraction=0.05
    )

    cbar.set_label(
        "Probability density [sr$^{-1}$]"
    )

    ax.legend(
        handles=[
            Line2D(
                [0], [0],
                color="white",
                linestyle="-",
                linewidth=2,
                label="50% credible contour"
            ),
            Line2D(
                [0], [0],
                color="white",
                linestyle="--",
                linewidth=1.5,
                label="90% credible contour"
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=2,
        frameon=False
    )

    fig.subplots_adjust(bottom=0.25)

    # ---------------------------------------------------
    # 7. Save or return the figure
    # ---------------------------------------------------

    if save_pdf:

        pdf_dir.mkdir(parents=True, exist_ok=True)

        pdf_path = pdf_dir / f"{event_name}.pdf"

        fig.savefig(
            pdf_path,
            format="pdf",
            bbox_inches="tight"
        )

        plt.close(fig)

        return pdf_path

    return fig, ax

def plot_waveform_comparison(
    event_name,
    skymap_registry,
    order,
    show=True,
    save=False,
    output_dir=None,
    n_lon=720,
    n_lat=360
):
    """
    Overlay the individual waveform-model sky-localization
    contours for one gravitational-wave event.

    Each waveform model is represented by a different colour.
    The 50% credible contour is solid, and the 90% contour
    is dashed.

    Parameters:
        event_name (str): Gravitational-wave event identifier.

        skymap_registry (dict): Registry mapping event names to waveform names and
            their corresponding sky-map file paths.

        order (int): Target HEALPix order used for rasterisation.

        show (bool): If True, display the figure.

        save (bool): If True, save the figure as a PNG.

        output_dir (str or Path, optional): Directory for the saved PNG figure.

        n_lon, n_lat (int): Resolution of the Galactic plotting grid.

    Returns:
        fig, ax
            Matplotlib figure and axes.
    """

    # ---------------------------------------------------
    # 1. Validate event and select waveform models
    # ---------------------------------------------------

    if event_name not in skymap_registry:
        available = list(skymap_registry.keys())

        raise KeyError(
            f"Unknown event {event_name!r}. "
            f"Available events include: {available[:10]}"
        )

    available_models = skymap_registry[event_name]

    if not available_models:
        raise ValueError(
            f"No waveform maps found for {event_name}."
        )

    selected_models = dict(sorted(available_models.items()))

    # ---------------------------------------------------
    # 2. Construct the Galactic display grid
    # ---------------------------------------------------

    # Longitude increases to the left.
    lon_plot = np.linspace(-180, 180, n_lon + 1)
    lat_plot = np.linspace(-90, 90, n_lat)

    LON, LAT = np.meshgrid(lon_plot, lat_plot)

    X = np.deg2rad(LON)
    Y = np.deg2rad(LAT)

    # Convert display-grid positions into Galactic coordinates.
    galactic_coords = SkyCoord(
        l=np.mod(-LON.ravel(), 360) * u.deg,
        b=LAT.ravel() * u.deg,
        frame=Galactic()
    )

    # The source sky maps use ICRS coordinates.
    icrs_coords = galactic_coords.icrs

    nside = 2**order
    n_pixels = 12 * nside**2

    hp_icrs = HEALPix(
        nside=nside,
        order="nested",
        frame=ICRS()
    )

    # Find the HEALPix source pixel for each display-grid position.
    pixel_indices = hp_icrs.skycoord_to_healpix(icrs_coords)

    # ---------------------------------------------------
    # 3. Create the comparison figure
    # ---------------------------------------------------

    fig = plt.figure(figsize=(12, 7.5))
    ax = fig.add_subplot(111, projection="mollweide")

    cmap = plt.get_cmap("tab20")

    model_handles = []
    failures = []

    # ---------------------------------------------------
    # 4. Plot the credible contours of each waveform
    # ---------------------------------------------------

    for model_index, (model_name, path) in enumerate(
        selected_models.items()
    ):

        color = cmap(model_index % cmap.N)

        try:

            # Rasterise the original multi-order sky map.
            # density[j] = probability density in pixel j.
            # pixel_probability[j] = probability mass in pixel j.
            density, pixel_probability = rasterize_skymap(
                path,
                order=order
            )

            if (
                density.size != n_pixels
                or pixel_probability.size != n_pixels
            ):
                raise ValueError(
                    f"Unexpected raster size for {model_name}."
                )

            if (
                not np.all(np.isfinite(density))
                or not np.all(np.isfinite(pixel_probability))
                or np.any(density < 0)
                or np.any(pixel_probability < 0)
            ):
                raise ValueError(
                    f"Invalid probability values for {model_name}."
                )

            # Normalise the probability mass.
            total_probability = pixel_probability.sum()

            if (
                not np.isfinite(total_probability)
                or total_probability <= 0
            ):
                raise ValueError(
                    f"Invalid total probability for {model_name}."
                )

            pixel_probability = (
                pixel_probability / total_probability
            )

            # Apply the same normalisation to the density.
            density = density / total_probability

            # ------------------------------------------------
            # Calculate 50% and 90% HPD density thresholds
            # ------------------------------------------------

            # Rank pixels from highest to lowest density.
            sorted_indices = np.argsort(density)[::-1]

            sorted_probability = pixel_probability[sorted_indices]

            cumulative_probability = np.cumsum(
                sorted_probability
            )

            thresholds = {}

            for level in (0.50, 0.90):

                index = np.searchsorted(
                    cumulative_probability,
                    level,
                    side="left"
                )

                index = min(index, len(sorted_indices) - 1)

                thresholds[level] = density[sorted_indices[index]]

            # ------------------------------------------------
            # Sample density on the Galactic display grid
            # ------------------------------------------------

            Z = density[pixel_indices].reshape(LON.shape)

            if not np.isfinite(Z).any():
                raise ValueError(
                    f"No finite densities for {model_name}."
                )

            zmin = np.nanmin(Z)
            zmax = np.nanmax(Z)

            # 90% credible contour: dashed.
            threshold90 = thresholds[0.90]

            if zmin < threshold90 < zmax:
                ax.contour(
                    X,
                    Y,
                    Z,
                    levels=[threshold90],
                    colors=[color],
                    linestyles=["--"],
                    linewidths=1.3
                )
            else:
                print(
                    f"Note: 90% contour unavailable for {model_name}."
                )

            # 50% credible contour: solid.
            threshold50 = thresholds[0.50]

            if zmin < threshold50 < zmax:
                ax.contour(
                    X,
                    Y,
                    Z,
                    levels=[threshold50],
                    colors=[color],
                    linestyles=["-"],
                    linewidths=1.6
                )
            else:
                print(
                    f"Note: 50% contour unavailable for {model_name}."
                )

            # One legend entry per waveform model.
            model_handles.append(
                Line2D(
                    [0], [0],
                    color=color,
                    linewidth=2,
                    label=model_name
                )
            )

        except Exception as exc:

            failures.append((model_name, str(exc)))

            print(
                f"Skipping {model_name}: {exc}"
            )

    # ---------------------------------------------------
    # 5. Finalise the figure
    # ---------------------------------------------------

    if not model_handles:
        plt.close(fig)

        raise RuntimeError(
            f"No waveform models could be plotted for {event_name}."
        )

    # Galactic longitude labels.
    tick_degrees = np.arange(-150, 151, 30)

    ax.set_xticks(np.deg2rad(tick_degrees))

    ax.set_xticklabels([
        f"{int((-t) % 360)}°"
        for t in tick_degrees
    ])

    ax.set_xlabel("Galactic longitude $l$")
    ax.set_ylabel("Galactic latitude $b$")

    ax.set_title(
        f"{event_name}: waveform-model sky-localization comparison",
        pad=16
    )

    ax.grid(True, alpha=0.35)

    # Model identity is encoded by colour.
    # Credible level is encoded by line style.
    legend_handles = model_handles + [
        Line2D(
            [0], [0],
            color="black",
            linestyle="-",
            linewidth=1.6,
            label="50% credible contour"
        ),
        Line2D(
            [0], [0],
            color="black",
            linestyle="--",
            linewidth=1.3,
            label="90% credible contour"
        )
    ]

    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        fontsize=8,
        frameon=False
    )

    fig.subplots_adjust(bottom=0.25)

    # ---------------------------------------------------
    # 6. Optionally save the figure
    # ---------------------------------------------------

    if save:

        if output_dir is None:
            raise ValueError(
                "Provide output_dir when save=True."
            )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        safe_event = re.sub(
            r"[^A-Za-z0-9_.-]",
            "_",
            event_name
        )

        output_path = (
            output_dir / f"{safe_event}_waveform_comparison.png"
        )

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        print(f"Saved: {output_path.resolve()}")

    # Report any individual maps that could not be plotted.
    if failures:
        print("\nWaveform models that could not be plotted:")

        for model_name, error in failures:
            print(f"  {model_name}: {error}")

    if show:
        plt.show()

    return fig, ax

def calculate_dipole_direction(probability, nside, chunk_size=250_000):
    """
    Calculate the probability-weighted dipole direction of a HEALPix map.

    Parameters:
        probability (array-like):
            HEALPix pixel probability masses, in NESTED ordering.
        nside (int):
            HEALPix resolution parameter.
        chunk_size (int, optional):
            Number of pixels processed per iteration.

    Returns:
        dict
            Dipole vector, amplitude, and direction in ICRS and Galactic
            coordinates.
    """

    probability = np.asarray(probability, dtype=np.float64)

    # Validate input map
    if probability.ndim != 1:
        raise ValueError("The probability map must be a one-dimensional array.")

    expected_npix = 12 * nside**2

    if len(probability) != expected_npix:
        raise ValueError(
            f"Expected {expected_npix} pixels for nside={nside}, "
            f"but received {len(probability)}."
        )

    if not np.all(np.isfinite(probability)):
        raise ValueError("The probability map contains non-finite values.")

    if np.any(probability < 0):
        raise ValueError("The probability map contains negative values.")

    if not np.isclose(probability.sum(), 1.0, rtol=1e-7, atol=1e-10):
        raise ValueError("The probability map must be normalized to one.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    # Set up the HEALPix grid in ICRS coordinates
    hp = HEALPix(nside=nside, order="nested", frame=ICRS())

    # Accumulate the probability-weighted direction vector
    dipole_vector = np.zeros(3, dtype=np.float64)

    for start in range(0, len(probability), chunk_size):

        stop = min(start + chunk_size, len(probability))
        indices = np.arange(start, stop)

        coords = hp.healpix_to_skycoord(indices)
        vectors = coords.cartesian.xyz.value.T

        dipole_vector += probability[start:stop] @ vectors

    # Calculate dipole amplitude
    dipole_amplitude = np.linalg.norm(dipole_vector)

    if not np.isfinite(dipole_amplitude) or dipole_amplitude <= 0:
        raise ValueError("The dipole vector has zero or invalid amplitude.")

    # Normalize the dipole vector
    dipole_unit_vector = dipole_vector / dipole_amplitude

    # Convert to ICRS coordinates
    ra = np.degrees(
        np.arctan2(
            dipole_unit_vector[1],
            dipole_unit_vector[0]
        )
    ) % 360

    dec = np.degrees(
        np.arcsin(np.clip(dipole_unit_vector[2], -1.0, 1.0))
    )

    dipole_icrs = SkyCoord(
        ra=ra * u.deg,
        dec=dec * u.deg,
        frame=ICRS()
    )

    # Convert to Galactic coordinates
    dipole_galactic = dipole_icrs.galactic

    return {
        "dipole_vector": dipole_vector,
        "dipole_amplitude": dipole_amplitude,
        "ra_deg": dipole_icrs.ra.deg,
        "dec_deg": dipole_icrs.dec.deg,
        "galactic_l_deg": dipole_galactic.l.deg,
        "galactic_b_deg": dipole_galactic.b.deg,
    }

def credible_region_area(probability, levels=(0.50, 0.90, 0.95)):
    """
    Calculate the area of highest-probability credible regions.

    Parameters:
        probability (array-like): Normalized HEALPix pixel probability masses.
        levels (tuple):  Credible levels to calculate.

    Returns:
        (dict) Credible-region areas in square degrees.
    """
    probability = np.asarray(probability, dtype=np.float64)

    if probability.ndim != 1:
        raise ValueError("Probability map must be one-dimensional.")

    n_pixels = len(probability)

    if n_pixels == 0 or n_pixels % 12 != 0:
        raise ValueError("Invalid HEALPix pixel count.")

    if not np.all(np.isfinite(probability)):
        raise ValueError("Probability map contains non-finite values.")

    if np.any(probability < 0):
        raise ValueError("Probability map contains negative values.")

    if not np.isclose(probability.sum(), 1.0, atol=1e-6):
        raise ValueError("Probability map must be normalized.")

    for level in levels:
        if not 0 < level <= 1:
            raise ValueError("Credible levels must be between 0 and 1.")

    pixel_area_deg2 = (4 * np.pi / n_pixels) * (180 / np.pi)**2

    sorted_probability = np.sort(probability)[::-1]
    cumulative_probability = np.cumsum(sorted_probability)

    areas = {}

    for level in levels:
        n_pixels_region = np.searchsorted(
            cumulative_probability, level
        ) + 1

        areas[level] = n_pixels_region * pixel_area_deg2

    return areas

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

def run_one_monte_carlo_simulation(
    rng,
    event_names,
    output_dir,
    order=8,
    input_order=10,
    chunk_size=250_000
):
    """
    Generate one random-rotation Monte Carlo realisation.

    Each event map is independently rotated, then combined
    with equal event weights.

    Returns:
        (tuple) delta_p, delta_p_dipole,
                minimum_density, maximum_density
    """

    if len(event_names) == 0:
        raise ValueError("No events supplied.")

    if order > input_order:
        raise ValueError("Output order cannot exceed input order.")

    nside = 2**order
    n_pixels = 12 * nside**2
    pixels_per_parent = 4**(input_order - order)

    random_combined = np.zeros(n_pixels, dtype=np.float64)
    event_weight = 1.0 / len(event_names)

    for event_name in event_names:

        map_path = output_dir / f"{event_name}.npy"

        probability_input = np.load(map_path, mmap_mode="r")

        expected_input_pixels = 12 * (2**input_order)**2

        if probability_input.shape != (expected_input_pixels,):
            raise ValueError(
                f"Unexpected map shape for {event_name}."
            )

        if not np.all(np.isfinite(probability_input)):
            raise ValueError(
                f"Non-finite probabilities in {event_name}."
            )

        if np.any(probability_input < 0):
            raise ValueError(
                f"Negative probabilities in {event_name}."
            )

        if not np.isclose(probability_input.sum(), 1.0, atol=1e-6):
            raise ValueError(
                f"Map for {event_name} is not normalized."
            )

        # Degrade the input map to the Monte Carlo resolution.
        probability_coarse = probability_input.reshape(
            -1, pixels_per_parent
        ).sum(axis=1)

        # Generate an independent random rotation for this event.
        rotation = Rotation.random(random_state=rng)

        rotated_probability = rotate_skymap(
            probability=probability_coarse,
            rotation=rotation,
            nside=nside,
            chunk_size=chunk_size
        )

        # Add the event with equal weight.
        random_combined += event_weight * rotated_probability

        del probability_input
        del probability_coarse
        del rotated_probability

    # Validate and normalize the combined map.
    total_probability = random_combined.sum()

    if not np.isfinite(total_probability) or total_probability <= 0:
        raise ValueError("Invalid combined probability.")

    random_combined /= total_probability

    # Original peak-to-peak statistic.
    delta_p, minimum_density, maximum_density = calculate_delta_p(
        random_combined,
        order=order
    )

    # New antipodal density-contrast statistic.
    delta_p_dipole = calculate_dipole_delta_p(
        random_combined,
        order=order
    )

    return (
        delta_p,
        delta_p_dipole,
        minimum_density,
        maximum_density
    )

def save_mc_checkpoint(
    results,
    rng,
    checkpoint_path,
    seed,
    order,
    target_simulations
):
    """Save Monte Carlo results and RNG state atomically."""

    results = np.asarray(results, dtype=np.float64)

    # Four columns:
    # 0: Delta P
    # 1: Delta P_dipole
    # 2: Minimum density
    # 3: Maximum density
    if results.ndim != 2 or results.shape[1] != 4:
        raise ValueError("Invalid Monte Carlo results format.")

    if not np.all(np.isfinite(results)):
        raise ValueError("Monte Carlo results contain non-finite values.")

    checkpoint_path = Path(checkpoint_path)
    temp_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + ".tmp"
    )

    checkpoint = {
        "results": results,
        "rng_state": rng.bit_generator.state,
        "seed": seed,
        "order": order,
        "target_simulations": target_simulations
    }

    with open(temp_path, "wb") as f:
        pickle.dump(checkpoint, f)
        f.flush()
        os.fsync(f.fileno())

    os.replace(temp_path, checkpoint_path)

def load_mc_checkpoint(
    checkpoint_path,
    seed,
    order,
    target_simulations
):
    """Load Monte Carlo results and restore RNG state."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        print("No existing checkpoint found. Starting fresh.")

        return (
            np.empty((0, 4), dtype=np.float64),
            np.random.default_rng(seed)
        )

    with open(checkpoint_path, "rb") as f:
        checkpoint = pickle.load(f)

    if checkpoint["seed"] != seed:
        raise ValueError("Random seed does not match checkpoint.")

    if checkpoint["order"] != order:
        raise ValueError("HEALPix order does not match checkpoint.")

    results = np.asarray(checkpoint["results"], dtype=np.float64)

    if results.ndim != 2 or results.shape[1] != 4:
        raise ValueError("Invalid Monte Carlo results format.")

    if len(results) > target_simulations:
        raise ValueError("Checkpoint contains too many simulations.")

    if not np.all(np.isfinite(results)):
        raise ValueError("Checkpoint contains non-finite results.")

    rng = np.random.default_rng()
    rng.bit_generator.state = checkpoint["rng_state"]

    print("Existing checkpoint loaded successfully.")
    print(f"Completed simulations: {len(results)}")
    print(f"Remaining simulations: {target_simulations - len(results)}")

    return results, rng

def run_parallel_monte_carlo_simulation(
    simulation_number,
    seed,
    event_names,
    output_dir,
    order=8,
    input_order=10,
    chunk_size=250_000
):
    """Run one Monte Carlo realisation using an independent random seed."""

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
        input_order=input_order,
        chunk_size=chunk_size
    )

    return (
        simulation_number,
        delta_p,
        delta_p_dipole,
        minimum,
        maximum
    )

