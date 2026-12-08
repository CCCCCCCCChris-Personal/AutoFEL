
"""
AutoFEL
Automated Free Energy Landscape Analysis
for Molecular Dynamics Simulations.
"""

from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import json
import numpy as np
import pandas as pd

from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MaxNLocator


# ============================================================
# CONSTANTS
# ============================================================

R_KJ = 0.00831446261815324

DEFAULT_TEMPERATURE = 310.15

PLOT_LOCK = RLock()

DEFAULT_PLOT_RESOLUTION = 600

DEFAULT_FIGURE_SIZE = (7.2, 6.0)

DEFAULT_PLOT_MARGIN = 0.04


# ============================================================
# FEL RESULT
# ============================================================

@dataclass
class FELResult:

    x_edges: np.ndarray
    y_edges: np.ndarray

    counts: np.ndarray
    probability: np.ndarray
    energy: np.ndarray

    temperature: float
    sigma: float
    unit: str

    frames: int
    dropped: int

    @property
    def x_centers(self):

        return (
            self.x_edges[:-1]
            + self.x_edges[1:]
        ) / 2.0

    @property
    def y_centers(self):

        return (
            self.y_edges[:-1]
            + self.y_edges[1:]
        ) / 2.0


# ============================================================
# FREE ENERGY LANDSCAPE CALCULATION
# ============================================================

def calculate_fel(
    x,
    y,
    *,
    bins=50,
    sigma=1.0,
    temperature=DEFAULT_TEMPERATURE,
    unit="kJ/mol"
):

    # Validate calculation parameters

    if (
        not isinstance(bins, (int, np.integer))
        or not 2 <= bins <= 1000
    ):
        raise ValueError(
            "Histogram bins must be between 2 and 1000."
        )

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(
            "Gaussian sigma must be non-negative."
        )

    if (
        not np.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError(
            "Temperature must be greater than zero."
        )

    # Energy conversion factors

    energy_scales = {
        "kJ/mol": R_KJ * temperature,
        "kcal/mol": R_KJ * temperature / 4.184,
        "kBT": 1.0
    }

    if unit not in energy_scales:
        raise ValueError(
            f"Unsupported free energy unit: {unit}"
        )

    # Validate input coordinates

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if (
        x.ndim != 1
        or y.ndim != 1
        or len(x) != len(y)
    ):
        raise ValueError(
            "X and Y must be equally long 1D arrays."
        )

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    dropped = int(
        len(x) - valid.sum()
    )

    x = x[valid]
    y = y[valid]

    if len(x) < 2:
        raise ValueError(
            "Insufficient valid data points."
        )

    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError(
            "Selected coordinates must be nonconstant."
        )

    # Two-dimensional histogram

    counts, x_edges, y_edges = np.histogram2d(
        x,
        y,
        bins=bins
    )

    # Gaussian smoothing

    if sigma > 0:

        smoothed = gaussian_filter(
            counts.astype(float),
            sigma=sigma,
            mode="reflect",
            truncate=4.0
        )

    else:

        smoothed = counts.astype(float).copy()

    # Probability normalization

    total = smoothed.sum()

    if not np.isfinite(total) or total <= 0:
        raise ValueError(
            "Invalid histogram probability."
        )

    probability = smoothed / total

    # Boltzmann transformation
    #
    # Relative free energy:
    #
    # G = -RT * ln(P / Pmax)
    #
    # Minimum relative free energy = 0.
    #
    # Zero-probability bins remain undefined.

    energy = np.full(
        probability.shape,
        np.nan,
        dtype=float
    )

    positive = probability > 0

    probability_max = probability.max()

    energy[positive] = (
        -energy_scales[unit]
        * (
            np.log(probability[positive])
            - np.log(probability_max)
        )
    )

    return FELResult(

        x_edges=x_edges,

        y_edges=y_edges,

        counts=counts,

        probability=probability,

        energy=energy,

        temperature=float(temperature),

        sigma=float(sigma),

        unit=unit,

        frames=len(x),

        dropped=dropped

    )


# ============================================================
# ENERGY UNIT DISPLAY
# ============================================================

def energy_unit_label(unit):

    if unit == "kBT":
        return r"$k_{\mathrm{B}}T$"

    return unit


# ============================================================
# CUSTOM COLORMAP
#
# All colormaps gradually transition to white
# at the highest relative free energy.
# ============================================================

def build_fel_cmap(
    name="turbo",
    levels=40,
    white_start=0.80
):

    if levels < 2:
        raise ValueError(
            "At least two color levels are required."
        )

    base_cmap = matplotlib.colormaps[name]

    positions = np.linspace(
        0.0,
        1.0,
        levels
    )

    colors = base_cmap(positions).copy()

    # Gradually blend high-energy colors into white.

    blend = np.clip(
        (positions - white_start)
        / (1.0 - white_start),
        0.0,
        1.0
    )

    colors[:, :3] = (
        colors[:, :3]
        * (1.0 - blend[:, None])
        + blend[:, None]
    )

    # Highest displayed energy must be pure white.

    colors[-1] = [
        1.0,
        1.0,
        1.0,
        1.0
    ]

    fel_cmap = ListedColormap(
        colors,
        name=f"{name}_white"
    )

    fel_cmap.set_bad("white")
    fel_cmap.set_over("white")

    return fel_cmap


# ============================================================
# HIGH-RESOLUTION VISUALIZATION GRID
#
# IMPORTANT:
#
# This interpolation is exclusively for visualization.
#
# It does not modify the calculated FEL matrix.
# Undefined bins remain NaN in exported numerical data.
#
# Undefined regions and the outer display margin are
# assigned the upper display limit for rendering only.
# ============================================================

def build_plot_grid(
    result,
    upper,
    resolution=DEFAULT_PLOT_RESOLUTION,
    margin=DEFAULT_PLOT_MARGIN
):

    z = np.asarray(
        result.energy,
        dtype=float
    )

    plot_z = z.copy()

    # Undefined bins are rendered as the white background.

    plot_z[~np.isfinite(plot_z)] = upper

    plot_z = np.clip(
        plot_z,
        0.0,
        upper
    )

    # Original histogram boundaries

    xmin = float(result.x_edges[0])
    xmax = float(result.x_edges[-1])

    ymin = float(result.y_edges[0])
    ymax = float(result.y_edges[-1])

    # Add display-only coordinate margins.

    x_margin = max(
        (xmax - xmin) * margin,
        2.0 * np.mean(np.diff(result.x_edges))
    )

    y_margin = max(
        (ymax - ymin) * margin,
        2.0 * np.mean(np.diff(result.y_edges))
    )

    # Extend bin-center coordinates to the original boundaries.

    xp = np.r_[
        xmin,
        result.x_centers,
        xmax
    ]

    yp = np.r_[
        ymin,
        result.y_centers,
        ymax
    ]

    zp = np.pad(
        plot_z.T,
        1,
        mode="edge"
    )

    # Add a white outer frame for visualization.

    xp = np.r_[
        xmin - x_margin,
        xp,
        xmax + x_margin
    ]

    yp = np.r_[
        ymin - y_margin,
        yp,
        ymax + y_margin
    ]

    zp = np.pad(
        zp,
        1,
        mode="constant",
        constant_values=upper
    )

    # Interpolate onto a high-resolution display grid.

    resolution = max(
        int(resolution),
        3 * max(z.shape)
    )

    x_dense = np.linspace(
        xp[0],
        xp[-1],
        resolution
    )

    y_dense = np.linspace(
        yp[0],
        yp[-1],
        resolution
    )

    xx, yy = np.meshgrid(
        x_dense,
        y_dense,
        indexing="xy"
    )

    interpolator = RegularGridInterpolator(
        (yp, xp),
        zp,
        method="linear",
        bounds_error=False,
        fill_value=upper
    )

    coordinates = np.column_stack(
        (
            yy.ravel(),
            xx.ravel()
        )
    )

    z_dense = interpolator(
        coordinates
    ).reshape(xx.shape)

    z_dense = np.clip(
        z_dense,
        0.0,
        upper
    )

    return (
        x_dense,
        y_dense,
        z_dense
    )


# ============================================================
# FEL PLOTTING AND DATA EXPORT
# ============================================================

def save_fel(
    result,
    output_dir,
    name,
    x_label,
    y_label,
    *,
    cmap="turbo",
    dpi=600,
    levels=40,
    vmax=None,
    source=None,
    plot_title=None,
    x_column=None,
    y_column=None
):

    if levels < 2 or dpi <= 0:
        raise ValueError(
            "Invalid plotting parameters."
        )

    out = Path(output_dir)

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    prefix = out / f"{name}_FEL"

    z = result.energy

    # Determine display energy range.

    upper = (
        float(np.nanmax(z))
        if vmax is None
        else float(vmax)
    )

    if not np.isfinite(upper) or upper < 0:
        raise ValueError(
            "Invalid maximum free energy."
        )

    if vmax is not None and upper == 0:
        raise ValueError(
            "Maximum display energy must be positive."
        )

    upper = max(
        upper,
        1e-9
    )

    # Figure labels

    title = str(
        plot_title or ""
    ).strip()

    x_label = (
        str(x_label or "").strip()
        or x_column
        or "X"
    )

    y_label = (
        str(y_label or "").strip()
        or y_column
        or "Y"
    )

    # High-resolution visualization grid

    x_plot, y_plot, z_plot = build_plot_grid(
        result,
        upper,
        resolution=DEFAULT_PLOT_RESOLUTION
    )

    # Customized white-ending colormap

    fel_cmap = build_fel_cmap(
        cmap,
        levels=levels
    )

    contour_levels = np.linspace(
        0.0,
        upper,
        levels + 1
    )

    norm = BoundaryNorm(
        contour_levels,
        ncolors=fel_cmap.N,
        clip=True
    )

    # Publication-quality plotting parameters

    with PLOT_LOCK, plt.rc_context({

        "font.family": "sans-serif",

        "font.sans-serif": [
            "Arial",
            "Liberation Sans",
            "DejaVu Sans"
        ],

        "font.size": 12,

        "axes.labelsize": 16,

        "axes.labelweight": "bold",

        "axes.titlesize": 16,

        "axes.titleweight": "bold",

        "axes.linewidth": 1.4,

        "axes.grid": False,

        "xtick.labelsize": 12,

        "ytick.labelsize": 12,

        "xtick.direction": "out",

        "ytick.direction": "out",

        "xtick.major.width": 1.2,

        "ytick.major.width": 1.2,

        "xtick.major.size": 5,

        "ytick.major.size": 5,

        "mathtext.fontset": "stix",

        "pdf.fonttype": 42,

        "ps.fonttype": 42,

        "figure.facecolor": "white",

        "axes.facecolor": "white",

        "savefig.facecolor": "white",

        "savefig.transparent": False

    }):

        fig = plt.figure(
            figsize=DEFAULT_FIGURE_SIZE,
            layout="constrained"
        )

        # Separate axes for FEL and colorbar.
        #
        # This prevents colorbar labels from
        # compressing or overlapping the main plot.

        gs = fig.add_gridspec(
            1,
            2,
            width_ratios=[1.0, 0.045],
            wspace=0.06
        )

        ax = fig.add_subplot(
            gs[0, 0]
        )

        cax = fig.add_subplot(
            gs[0, 1]
        )

        try:

            # Filled contour plot

            contour = ax.contourf(

                x_plot,

                y_plot,

                z_plot,

                levels=contour_levels,

                cmap=fel_cmap,

                norm=norm,

                extend="neither",

                antialiased=False

            )

            # Colorbar

            cbar = fig.colorbar(
                contour,
                cax=cax
            )

            unit_label = energy_unit_label(
                result.unit
            )

            cbar.set_label(

                f"Free Energy ({unit_label})",

                fontsize=14,

                fontweight="bold",

                labelpad=12

            )

            cbar.locator = MaxNLocator(
                nbins=6
            )

            cbar.update_ticks()

            cbar.ax.tick_params(

                labelsize=12,

                direction="out",

                width=1.2,

                length=4

            )

            cbar.outline.set_linewidth(
                1.2
            )

            # X and Y axis labels

            ax.set_xlabel(
                x_label,
                fontsize=16,
                fontweight="bold",
                labelpad=9
            )

            ax.set_ylabel(
                y_label,
                fontsize=16,
                fontweight="bold",
                labelpad=9
            )

            # Optional figure title

            if title:

                ax.set_title(
                    title,
                    fontsize=16,
                    fontweight="bold",
                    pad=12
                )

            # Full display range including margins

            ax.set_xlim(
                x_plot[0],
                x_plot[-1]
            )

            ax.set_ylim(
                y_plot[0],
                y_plot[-1]
            )

            # Axis settings

            ax.xaxis.set_major_locator(
                MaxNLocator(nbins=5)
            )

            ax.yaxis.set_major_locator(
                MaxNLocator(nbins=5)
            )

            ax.tick_params(
                axis="both",
                which="major",
                direction="out",
                length=5,
                width=1.2,
                labelsize=12,
                pad=5
            )

            for spine in ax.spines.values():

                spine.set_linewidth(
                    1.4
                )

                spine.set_color(
                    "black"
                )

            ax.grid(False)

            ax.set_facecolor(
                "white"
            )

            # Export complete figures with sufficient margins.

            for extension in ("png", "pdf"):

                fig.savefig(

                    f"{prefix}.{extension}",

                    dpi=dpi,

                    facecolor="white",

                    bbox_inches="tight",

                    pad_inches=0.22

                )

        finally:

            plt.close(fig)

    # ========================================================
    # EXPORT ORIGINAL NUMERICAL FEL DATA
    #
    # No visualization interpolation is applied here.
    # ========================================================

    xx, yy = np.meshgrid(
        result.x_centers,
        result.y_centers,
        indexing="ij"
    )

    i, j = np.indices(z.shape)

    grid_df = pd.DataFrame({

        "x_bin":
            i.ravel(),

        "y_bin":
            j.ravel(),

        "x_center":
            xx.ravel(),

        "y_center":
            yy.ravel(),

        "raw_count":
            result.counts.astype(int).ravel(),

        "smoothed_probability":
            result.probability.ravel(),

        "relative_free_energy":
            z.ravel()

    })

    grid_df.to_csv(

        f"{prefix}_grid.csv",

        index=False,

        na_rep="NaN"

    )

    # ========================================================
    # EXPORT CALCULATION METADATA
    # ========================================================

    metadata = {

        "source":
            str(source) if source else None,

        "figure_title":
            title,

        "x_column":
            x_column or x_label,

        "y_column":
            y_column or y_label,

        "x_label":
            x_label,

        "y_label":
            y_label,

        "temperature_K":
            result.temperature,

        "sigma_bins":
            result.sigma,

        "energy_unit":
            result.unit,

        "bins":
            list(z.shape),

        "frames":
            result.frames,

        "dropped_rows":
            result.dropped,

        "x_edges":
            result.x_edges.tolist(),

        "y_edges":
            result.y_edges.tolist(),

        "smoothing":
            "Gaussian histogram counts before "
            "normalization and Boltzmann transformation",

        "gaussian_boundary_mode":
            "reflect",

        "gaussian_truncate":
            4.0,

        "zero_probability":
            "Undefined (NaN)",

        "energy_formula":
            "-RT * ln(P/Pmax) or "
            "-ln(P/Pmax) in kBT",

        "plot_type":
            "High-resolution filled contour",

        "plot_interpolation":
            "Linear interpolation for visualization only",

        "plot_resolution":
            list(z_plot.shape),

        "plot_x_range": [
            float(x_plot[0]),
            float(x_plot[-1])
        ],

        "plot_y_range": [
            float(y_plot[0]),
            float(y_plot[-1])
        ],

        "plot_undefined_bins":
            "Rendered at the upper display limit; "
            "numerical values remain NaN",

        "plot_outer_margin":
            "Display-only white margin outside "
            "the original histogram range",

        "cmap":
            cmap,

        "highest_energy_color":
            "#FFFFFF",

        "dpi":
            dpi,

        "contour_intervals":
            levels,

        "display_vmax":
            upper,

        "figure_size_inches":
            list(DEFAULT_FIGURE_SIZE)

    }

    Path(
        f"{prefix}_metadata.json"
    ).write_text(

        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"

    )

    return prefix


# ============================================================
# AUTOMATIC NUMERIC COLUMN DETECTION
# ============================================================

def numeric_columns(df):

    result = []

    for col in df.columns:

        original = df[col].dropna()

        converted = pd.to_numeric(
            original,
            errors="coerce"
        )

        finite = np.isfinite(
            converted.to_numpy(dtype=float)
        )

        if (

            len(original) > 0

            and converted.notna().all()

            and finite.sum() >= 2

            and converted[finite].nunique() > 1

        ):

            result.append(col)

    return result
