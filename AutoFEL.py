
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

from matplotlib.colors import (
    ListedColormap,
    LinearSegmentedColormap,
    BoundaryNorm
)

from matplotlib.ticker import (
    MaxNLocator,
    FuncFormatter
)


# ============================================================
# CONSTANTS
# ============================================================

R_KJ = 0.00831446261815324

DEFAULT_TEMPERATURE = 310.15

DEFAULT_COLORMAP = "AutoFEL Soft"

DEFAULT_PLOT_RESOLUTION = 600

DEFAULT_FIGURE_SIZE = (7.2, 6.0)

DEFAULT_PLOT_MARGIN = 0.08

DEFAULT_AXIS_PADDING = 0.06

WHITE_TRANSITION_START = 0.65

PLOT_LOCK = RLock()


# ============================================================
# AVAILABLE COLOR MAPS
# ============================================================

AVAILABLE_COLORMAPS = [

    "AutoFEL Soft",
    "AutoFEL Ocean",
    "AutoFEL Scientific",
    "turbo",
    "jet",
    "viridis",
    "plasma",
    "inferno",
    "cividis",
    "coolwarm",
    "Spectral",
    "RdYlBu_r"

]


# ============================================================
# CUSTOM COLOR PALETTES
# ============================================================

CUSTOM_PALETTES = {

    # --------------------------------------------------------
    # Default palette:
    # Deep purple-blue -> cyan -> green -> yellow -> white.
    # --------------------------------------------------------

    "AutoFEL Soft": [

        (0.00, "#211747"),
        (0.16, "#343B93"),
        (0.32, "#286BD0"),
        (0.46, "#22A9D4"),
        (0.57, "#43C5B0"),
        (0.66, "#C5DF75"),
        (0.73, "#F3CB73"),
        (0.80, "#F5DFB3"),
        (0.86, "#FAEAD6"),
        (0.92, "#FDF4E9"),
        (0.97, "#FFFAF5"),
        (1.00, "#FFFFFF")

    ],

    # --------------------------------------------------------
    # Ocean palette:
    # Navy -> blue -> turquoise -> pale cyan -> white.
    # --------------------------------------------------------

    "AutoFEL Ocean": [

        (0.00, "#101936"),
        (0.15, "#203A75"),
        (0.30, "#276CB0"),
        (0.45, "#299DC0"),
        (0.58, "#58C5CA"),
        (0.68, "#94DDDA"),
        (0.80, "#D3EFED"),
        (0.86, "#E3F5F4"),
        (0.92, "#EFFAFA"),
        (0.97, "#F9FDFD"),
        (1.00, "#FFFFFF")

    ],

    # --------------------------------------------------------
    # Scientific palette:
    # Blue -> cyan -> yellow -> muted orange -> white.
    # --------------------------------------------------------

    "AutoFEL Scientific": [

        (0.00, "#14245C"),
        (0.16, "#254C9B"),
        (0.30, "#3284C7"),
        (0.44, "#49C5D4"),
        (0.56, "#87D9AC"),
        (0.67, "#E7DF88"),
        (0.74, "#EAB47C"),
        (0.80, "#F2D2B4"),
        (0.86, "#F8E4D5"),
        (0.92, "#FDF2EA"),
        (0.97, "#FFFAF7"),
        (1.00, "#FFFFFF")

    ]

}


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

    # Validate calculation parameters.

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

    # Energy conversion factors.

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

    # Input data validation.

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

    valid = np.isfinite(x) & np.isfinite(y)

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

    # Two-dimensional histogram.

    counts, x_edges, y_edges = np.histogram2d(
        x,
        y,
        bins=bins
    )

    # Gaussian smoothing.

    if sigma > 0:

        smoothed = gaussian_filter(
            counts.astype(float),
            sigma=sigma,
            mode="reflect",
            truncate=4.0
        )

    else:

        smoothed = counts.astype(float).copy()

    # Probability normalization.

    total = smoothed.sum()

    if not np.isfinite(total) or total <= 0:
        raise ValueError(
            "Invalid histogram probability."
        )

    probability = smoothed / total

    # Boltzmann transformation.
    #
    # G = -RT * ln(P / Pmax)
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
# CUSTOM COLORMAP GENERATION
#
# High-energy colors progressively approach pure white.
#
# The highest color interval is always pure white.
# ============================================================

def build_fel_cmap(
    name=DEFAULT_COLORMAP,
    levels=40,
    white_start=WHITE_TRANSITION_START
):

    if levels < 2:
        raise ValueError(
            "At least two color levels are required."
        )

    if not 0 <= white_start < 1:
        raise ValueError(
            "Invalid white transition threshold."
        )

    positions = np.linspace(
        0.0,
        1.0,
        levels
    )

    # --------------------------------------------------------
    # Custom AutoFEL palettes
    # --------------------------------------------------------

    if name in CUSTOM_PALETTES:

        base_cmap = (
            LinearSegmentedColormap.from_list(

                name,

                CUSTOM_PALETTES[name],

                N=1024

            )
        )

        colors = base_cmap(
            positions
        ).copy()

    # --------------------------------------------------------
    # Standard Matplotlib palettes
    # --------------------------------------------------------

    else:

        base_cmap = matplotlib.colormaps[name]

        colors = base_cmap(
            positions
        ).copy()

        # Blend high-energy colors progressively into white.
        #
        # A quadratic transition ensures that multiple
        # high-energy intervals are already close to white.

        t = np.clip(

            (positions - white_start)
            / (1.0 - white_start),

            0.0,
            1.0

        )

        blend = 1.0 - (1.0 - t)**2

        colors[:, :3] = (

            colors[:, :3]
            * (1.0 - blend[:, None])

            + blend[:, None]

        )

    # --------------------------------------------------------
    # Ensure the uppermost energy interval is pure white.
    # --------------------------------------------------------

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

    fel_cmap.set_bad("#FFFFFF")

    fel_cmap.set_over("#FFFFFF")

    return fel_cmap


# ============================================================
# HIGH-RESOLUTION VISUALIZATION GRID
#
# Display interpolation does not modify numerical FEL data.
#
# Undefined regions remain NaN in exported data.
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

    # Undefined bins are assigned the upper display
    # value exclusively for visualization.

    plot_z[
        ~np.isfinite(plot_z)
    ] = upper

    plot_z = np.clip(
        plot_z,
        0.0,
        upper
    )

    # Original histogram boundaries.

    xmin = float(result.x_edges[0])
    xmax = float(result.x_edges[-1])

    ymin = float(result.y_edges[0])
    ymax = float(result.y_edges[-1])

    # Display-only transition margins.

    x_margin = max(

        (xmax - xmin) * margin,

        2.0 * np.mean(
            np.diff(result.x_edges)
        )

    )

    y_margin = max(

        (ymax - ymin) * margin,

        2.0 * np.mean(
            np.diff(result.y_edges)
        )

    )

    # Extend bin-center coordinates to histogram boundaries.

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

    # Add visualization-only high-energy transition regions.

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

    # Build a high-resolution visualization grid.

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
    cmap=DEFAULT_COLORMAP,
    dpi=600,
    levels=40,
    vmax=None,
    source=None,
    plot_title=None,
    x_column=None,
    y_column=None
):

    # Validate plotting parameters.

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
    # High-resolution visualization
    # --------------------------------------------------------

    x_plot, y_plot, z_plot = build_plot_grid(

        result,

        upper,

        resolution=DEFAULT_PLOT_RESOLUTION,

        margin=DEFAULT_PLOT_MARGIN

    )

    # --------------------------------------------------------
    # Generate customized color palette
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Independent white axis padding
    #
    # No colored contour should touch the axis borders.
    # --------------------------------------------------------

    x_range = (
        x_plot[-1] - x_plot[0]
    )

    y_range = (
        y_plot[-1] - y_plot[0]
    )

    x_padding = (
        x_range * DEFAULT_AXIS_PADDING
    )

    y_padding = (
        y_range * DEFAULT_AXIS_PADDING
    )

    axis_xmin = (
        x_plot[0] - x_padding
    )

    axis_xmax = (
        x_plot[-1] + x_padding
    )

    axis_ymin = (
        y_plot[0] - y_padding
    )

    axis_ymax = (
        y_plot[-1] + y_padding
    )

    # ========================================================
    # PUBLICATION-QUALITY FIGURE
    # ========================================================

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

            # ------------------------------------------------
            # Filled contour plot
            # ------------------------------------------------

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

            # ------------------------------------------------
            # Colorbar
            # ------------------------------------------------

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

            # Colorbar ticks.

            locator = MaxNLocator(
                nbins=5
            )

            ticks = locator.tick_values(
                0,
                upper
            )

            ticks = ticks[

                (ticks > 0)

                & (ticks < upper * 0.90)

            ]

            ticks = np.unique(

                np.r_[

                    0.0,

                    ticks,

                    upper

                ]

            )

            cbar.set_ticks(ticks)

            cbar.ax.yaxis.set_major_formatter(

                FuncFormatter(

                    lambda value, pos:
                        f"{value:.3g}"

                )

            )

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

                labelpad=9

            )

            ax.set_ylabel(

                y_label,

                fontsize=16,

                fontweight="bold",

                labelpad=9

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
            # Apply independent white margins
            # ------------------------------------------------

            ax.set_xlim(

                axis_xmin,

                axis_xmax

            )

            ax.set_ylim(

                axis_ymin,

                axis_ymax

            )

            # ------------------------------------------------
            # Axis ticks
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

                width=1.2,

                labelsize=12,

                pad=5

            )

            # ------------------------------------------------
            # Axis borders
            # ------------------------------------------------

            for spine in ax.spines.values():

                spine.set_linewidth(
                    1.4
                )

                spine.set_color(
                    "black"
                )

            ax.grid(False)

            ax.set_facecolor(
                "#FFFFFF"
            )

            # ------------------------------------------------
            # Export complete figures
            # ------------------------------------------------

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
    # ========================================================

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

        "plot_transition_margin_fraction":
            DEFAULT_PLOT_MARGIN,

        "plot_axis_padding_fraction":
            DEFAULT_AXIS_PADDING,

        "plot_x_range": [

            float(x_plot[0]),

            float(x_plot[-1])

        ],

        "plot_y_range": [

            float(y_plot[0]),

            float(y_plot[-1])

        ],

        "display_x_range": [

            float(axis_xmin),

            float(axis_xmax)

        ],

        "display_y_range": [

            float(axis_ymin),

            float(axis_ymax)

        ],

        "plot_undefined_bins":
            "Rendered at the upper display limit; "
            "numerical values remain NaN",

        "plot_outer_margin":
            "Artificial visualization-only transition "
            "outside the original histogram range",

        "plot_white_padding":
            "Blank background outside the contour domain; "
            "does not represent calculated free energy",

        "cmap":
            cmap,

        "custom_palette":
            CUSTOM_PALETTES.get(cmap),

        "highest_energy_color":
            "#FFFFFF",

        "standard_palette_white_transition_start":
            (
                None
                if cmap in CUSTOM_PALETTES
                else WHITE_TRANSITION_START
            ),

        "standard_palette_white_blending":
            (
                None
                if cmap in CUSTOM_PALETTES
                else "Quadratic"
            ),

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
