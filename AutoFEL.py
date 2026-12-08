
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

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import FormatStrFormatter


# ============================================================
# CONSTANTS
# ============================================================

R_KJ = 0.00831446261815324

DEFAULT_TEMPERATURE = 310.15

PLOT_LOCK = RLock()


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

    # --------------------------------------------------------
    # Validate parameters
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Energy units
    # --------------------------------------------------------

    energy_scales = {

        "kJ/mol":
            R_KJ * temperature,

        "kcal/mol":
            R_KJ * temperature / 4.184,

        "kBT":
            1.0

    }

    if unit not in energy_scales:

        raise ValueError(
            f"Unsupported free energy unit: {unit}"
        )

    # --------------------------------------------------------
    # Input validation
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Two-dimensional histogram
    # --------------------------------------------------------

    counts, x_edges, y_edges = np.histogram2d(

        x,

        y,

        bins=bins

    )

    # --------------------------------------------------------
    # Gaussian smoothing
    # --------------------------------------------------------

    if sigma > 0:

        smoothed = gaussian_filter(

            counts.astype(float),

            sigma=sigma,

            mode="reflect",

            truncate=4.0

        )

    else:

        smoothed = counts.astype(float).copy()

    # --------------------------------------------------------
    # Probability normalization
    # --------------------------------------------------------

    total = smoothed.sum()

    if not np.isfinite(total) or total <= 0:

        raise ValueError(
            "Invalid histogram probability."
        )

    probability = smoothed / total

    # --------------------------------------------------------
    # Boltzmann transformation
    #
    # Relative free energy:
    #
    # G = -RT * ln(P / Pmax)
    #
    # Minimum relative free energy = 0
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Return results
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Validate plotting parameters
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Free energy display range
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Figure labels
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Publication-quality plotting settings
    # --------------------------------------------------------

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

        "axes.linewidth": 1.5,

        "axes.grid": False,

        "xtick.labelsize": 12,

        "ytick.labelsize": 12,

        "xtick.direction": "out",

        "ytick.direction": "out",

        "xtick.major.width": 1.3,

        "ytick.major.width": 1.3,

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

        fig, ax = plt.subplots(

            figsize=(6.4, 5.2),

            layout="constrained"

        )

        try:

            # ------------------------------------------------
            # Coordinate preparation
            # ------------------------------------------------

            xp = np.r_[

                result.x_edges[0],

                result.x_centers,

                result.x_edges[-1]

            ]

            yp = np.r_[

                result.y_edges[0],

                result.y_centers,

                result.y_edges[-1]

            ]

            zp = np.pad(

                z.T,

                1,

                mode="edge"

            )

            masked_energy = np.ma.masked_invalid(
                zp
            )

            contour_levels = np.linspace(

                0,

                upper,

                levels + 1

            )

            extend = (

                "max"

                if np.nanmax(z) > upper

                else "neither"

            )

            # ------------------------------------------------
            # Check whether contour interpolation is possible
            # ------------------------------------------------

            finite = np.isfinite(zp)

            valid_quad = (

                finite[:-1, :-1]

                & finite[1:, :-1]

                & finite[:-1, 1:]

                & finite[1:, 1:]

            )

            # ------------------------------------------------
            # Filled contour plot
            # ------------------------------------------------

            if result.sigma > 0 and valid_quad.any():

                contour = ax.contourf(

                    xp,

                    yp,

                    masked_energy,

                    levels=contour_levels,

                    cmap=cmap,

                    extend=extend,

                    corner_mask=False,

                    antialiased=True

                )

                plot_type = "Filled contour"

            else:

                # Preserve isolated sampled bins when
                # Gaussian smoothing is disabled or data
                # are too sparse for contour interpolation.

                contour = ax.pcolormesh(

                    result.x_edges,

                    result.y_edges,

                    np.ma.masked_invalid(z.T),

                    cmap=cmap,

                    vmin=0,

                    vmax=upper,

                    shading="flat"

                )

                plot_type = "Histogram heatmap"

            # ------------------------------------------------
            # Colorbar
            # ------------------------------------------------

            cbar = fig.colorbar(

                contour,

                ax=ax,

                fraction=0.046,

                pad=0.035,

                aspect=28,

                extend=extend

            )

            unit_label = energy_unit_label(
                result.unit
            )

            cbar.set_label(

                f"Free Energy ({unit_label})",

                fontsize=14,

                fontweight="bold",

                labelpad=10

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

            # ------------------------------------------------
            # Axis labels
            # ------------------------------------------------

            ax.set_xlabel(

                x_label,

                fontsize=16,

                fontweight="bold",

                labelpad=8

            )

            ax.set_ylabel(

                y_label,

                fontsize=16,

                fontweight="bold",

                labelpad=8

            )

            # ------------------------------------------------
            # Optional figure title
            # ------------------------------------------------

            if title:

                ax.set_title(

                    title,

                    fontsize=16,

                    fontweight="bold",

                    pad=12

                )

            # ------------------------------------------------
            # Independent coordinate ranges
            # --------------------------------------------------------

            ax.set_xlim(

                result.x_edges[0],

                result.x_edges[-1]

            )

            ax.set_ylim(

                result.y_edges[0],

                result.y_edges[-1]

            )

            # ------------------------------------------------
            # Axis ticks and borders
            # ------------------------------------------------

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

                width=1.3,

                labelsize=12,

                pad=5

            )

            for spine in ax.spines.values():

                spine.set_linewidth(
                    1.5
                )

                spine.set_color(
                    "black"
                )

            ax.grid(False)

            # ------------------------------------------------
            # Save figures
            # ------------------------------------------------

            for extension in ("png", "pdf"):

                fig.savefig(

                    f"{prefix}.{extension}",

                    dpi=dpi,

                    facecolor="white",

                    bbox_inches="tight",

                    pad_inches=0.12

                )

        finally:

            plt.close(fig)

    # --------------------------------------------------------
    # Export numerical FEL data
    # --------------------------------------------------------

    xx, yy = np.meshgrid(

        result.x_centers,

        result.y_centers,

        indexing="ij"

    )

    i, j = np.indices(
        z.shape
    )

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

        index=False

    )

    # --------------------------------------------------------
    # Export calculation metadata
    # --------------------------------------------------------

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

            plot_type,

        "cmap":

            cmap,

        "dpi":

            dpi,

        "contour_intervals":

            levels,

        "display_vmax":

            upper,

        "figure_size_inches":

            [6.4, 5.2]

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
# NUMERIC COLUMN DETECTION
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
