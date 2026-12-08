
"""AutoFEL: standalone interactive free-energy landscape analysis.

Dependencies: numpy, pandas, scipy, matplotlib.
Run: python AutoFEL.py
"""

from dataclasses import dataclass
from pathlib import Path
import json
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


R_KJ = 0.00831446261815324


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
            self.x_edges[:-1] +
            self.x_edges[1:]
        ) / 2

    @property
    def y_centers(self):

        return (
            self.y_edges[:-1] +
            self.y_edges[1:]
        ) / 2


# ============================================================
# FREE ENERGY LANDSCAPE CALCULATION
# ============================================================

def calculate_fel(
    x,
    y,
    *,
    bins=50,
    sigma=1.0,
    temperature=310.15,
    unit="kJ/mol"
):

    if not isinstance(bins, (int, np.integer)) or not 2 <= bins <= 1000:
        raise ValueError("bins must be an integer from 2 to 1000")

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Invalid Gaussian sigma")

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid temperature")

    scales = {
        "kJ/mol": R_KJ * temperature,
        "kcal/mol": R_KJ * temperature / 4.184,
        "kBT": 1.0
    }

    if unit not in scales:
        raise ValueError("Invalid energy unit")

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("x and y must be equally long 1D arrays")

    valid = np.isfinite(x) & np.isfinite(y)

    dropped = int(len(x) - valid.sum())

    x = x[valid]
    y = y[valid]

    if len(x) < 2:
        raise ValueError("Insufficient valid data")

    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("Selected coordinates must be nonconstant")

    # --------------------------------------------------------
    # 2D histogram
    # --------------------------------------------------------

    counts, xe, ye = np.histogram2d(
        x,
        y,
        bins=bins
    )

    # --------------------------------------------------------
    # Gaussian smoothing
    # --------------------------------------------------------

    if sigma > 0:

        smoothed = gaussian_filter(
            counts,
            sigma=sigma,
            mode="reflect",
            truncate=4.0
        )

    else:

        smoothed = counts.copy()

    # --------------------------------------------------------
    # Probability normalization
    # --------------------------------------------------------

    probability = smoothed / smoothed.sum()

    # --------------------------------------------------------
    # Boltzmann transformation
    # --------------------------------------------------------

    energy = np.full(
        probability.shape,
        np.nan
    )

    positive = probability > 0

    energy[positive] = (
        -scales[unit] *
        np.log(
            probability[positive] /
            probability.max()
        )
    )

    return FELResult(
        xe,
        ye,
        counts,
        probability,
        energy,
        float(temperature),
        float(sigma),
        unit,
        len(x),
        dropped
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
    source=None
):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    from matplotlib.ticker import MaxNLocator

    if levels < 2 or dpi <= 0:
        raise ValueError("Invalid plotting parameters")

    out = Path(output_dir)

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    prefix = out / f"{name}_FEL"

    z = result.energy

    upper = (
        float(np.nanmax(z))
        if vmax is None
        else float(vmax)
    )

    if vmax is not None:
        if not np.isfinite(upper) or upper <= 0:
            raise ValueError("Invalid maximum energy")

    upper = max(upper, 1e-9)

    # --------------------------------------------------------
    # Figure parameters
    # --------------------------------------------------------

    with plt.rc_context({

        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.linewidth": 1.2,
        "pdf.fonttype": 42

    }):

        fig, ax = plt.subplots(
            figsize=(6.4, 5.2),
            layout="constrained"
        )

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

        # ----------------------------------------------------
        # Contour plot
        # ----------------------------------------------------

        contour = ax.contourf(

            xp,
            yp,

            np.ma.masked_invalid(zp),

            levels=np.linspace(
                0,
                upper,
                levels + 1
            ),

            cmap=cmap,

            extend=(
                "max"
                if np.nanmax(z) > upper
                else "neither"
            ),

            corner_mask=False

        )

        # ----------------------------------------------------
        # Colorbar
        # ----------------------------------------------------

        cbar = fig.colorbar(
            contour,
            ax=ax,
            pad=0.04
        )

        unit_label = (
            r"$k_{\mathrm{B}}T$"
            if result.unit == "kBT"
            else result.unit
        )

        cbar.set_label(
            f"Relative free energy ({unit_label})"
        )

        cbar.locator = MaxNLocator(nbins=6)

        cbar.update_ticks()

        # ----------------------------------------------------
        # Axis settings
        # ----------------------------------------------------

        ax.set(

            xlabel=x_label,

            ylabel=y_label,

            xlim=(
                result.x_edges[0],
                result.x_edges[-1]
            ),

            ylim=(
                result.y_edges[0],
                result.y_edges[-1]
            ),

            title=name

        )

        ax.tick_params(
            direction="out",
            length=4,
            width=1
        )

        # ----------------------------------------------------
        # Save publication figures
        # ----------------------------------------------------

        for extension in ("png", "pdf"):

            fig.savefig(

                f"{prefix}.{extension}",

                dpi=dpi,

                facecolor="white"

            )

        plt.close(fig)

    # --------------------------------------------------------
    # Export numerical data
    # --------------------------------------------------------

    xx, yy = np.meshgrid(

        result.x_centers,

        result.y_centers,

        indexing="ij"

    )

    i, j = np.indices(z.shape)

    grid_df = pd.DataFrame({

        "x_bin": i.ravel(),

        "y_bin": j.ravel(),

        "x_center": xx.ravel(),

        "y_center": yy.ravel(),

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

        "x_label": x_label,

        "y_label": y_label,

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
            "Gaussian histogram counts before normalization and logarithm",

        "zero_probability":
            "Undefined (NaN)",

        "cmap": cmap,

        "dpi": dpi,

        "contour_intervals": levels,

        "display_vmax": upper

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

            len(original)

            and converted.notna().all()

            and finite.sum() >= 2

            and converted[finite].nunique() > 1

        ):

            result.append(col)

    return result


# ============================================================
# INTERACTIVE COLUMN SELECTION
# ============================================================

def choose(columns, prompt):

    while True:

        answer = input(prompt).strip()

        if answer in columns:
            return answer

        if answer.isdigit():

            index = int(answer) - 1

            if 0 <= index < len(columns):
                return columns[index]

        print("Choose a listed column name or number.")


def choose_pair(columns):

    if len(columns) < 2:

        raise ValueError(
            "Fewer than two usable numeric columns"
        )

    for i, col in enumerate(columns, 1):

        print(f"  [{i}] {col}")

    x = choose(
        columns,
        "X variable: "
    )

    while True:

        y = choose(
            columns,
            "Y variable: "
        )

        if x != y:
            return x, y

        print("Choose a different variable for Y.")


# ============================================================
# ENERGY UNIT SELECTION
# ============================================================

def choose_unit():

    units = [
        "kJ/mol",
        "kcal/mol",
        "kBT"
    ]

    print("\nSelect free energy unit:")

    for i, unit in enumerate(units, 1):

        print(f"  [{i}] {unit}")

    while True:

        answer = input(
            "Energy unit [1]: "
        ).strip()

        if not answer:

            return units[0]

        if answer.isdigit():

            index = int(answer) - 1

            if 0 <= index < len(units):

                return units[index]

        for unit in units:

            if answer.casefold() == unit.casefold():

                return unit

        print("Choose 1, 2 or 3.")


# ============================================================
# MAIN PROGRAM
# ============================================================

def main(argv=None):

    parser = argparse.ArgumentParser(
        description="AutoFEL: automated FEL analysis"
    )

    parser.add_argument(
        "directory",
        nargs="?"
    )

    parser.add_argument("--x")

    parser.add_argument("--y")

    parser.add_argument(
        "--per-file",
        action="store_true"
    )

    parser.add_argument(
        "--bins",
        type=int,
        default=50
    )

    parser.add_argument(
        "--sigma",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=310.15
    )

    parser.add_argument(
        "--unit",
        choices=[
            "kJ/mol",
            "kcal/mol",
            "kBT"
        ]
    )

    parser.add_argument(
        "--cmap",
        default="turbo"
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=600
    )

    parser.add_argument(
        "--levels",
        type=int,
        default=40
    )

    parser.add_argument(
        "--vmax",
        type=float
    )

    parser.add_argument("--xlabel")

    parser.add_argument("--ylabel")

    parser.add_argument("--output")

    args = parser.parse_args(argv)

    if (
        bool(args.x) != bool(args.y)
        or (args.x and args.x == args.y)
        or (args.per_file and args.x)
    ):

        parser.error(
            "Provide two different X/Y columns or use interactive selection."
        )

    print("=" * 60)

    print("AutoFEL")

    print("Automated Free Energy Landscape Analysis")

    print("=" * 60)

    try:

        raw = (
            args.directory
            or input("CSV directory: ")
        ).strip().strip('"').strip("'")

        directory = Path(raw).expanduser()

        paths = sorted(

            (
                p for p in directory.iterdir()

                if p.is_file()

                and p.suffix.lower() == ".csv"

            ),

            key=lambda p: p.name.lower()

        )

        if not paths:

            raise ValueError("No CSV files found")

        tables = []

        failures = 0

        # ----------------------------------------------------
        # Read CSV files
        # ----------------------------------------------------

        for path in paths:

            try:

                df = pd.read_csv(path)

                cols = numeric_columns(df)

                if len(cols) < 2:

                    raise ValueError(
                        "Fewer than two usable numeric columns"
                    )

                tables.append(
                    (path, df, cols)
                )

            except Exception as exc:

                failures += 1

                print(
                    f"[ERROR] {path.name}: {exc}",
                    file=sys.stderr
                )

        if not tables:

            return 1

        print(
            f"\nFound {len(tables)} usable CSV file(s)."
        )

        for path, df, cols in tables:

            print(
                f"{path.name}: "
                f"{len(df)} rows | "
                f"{', '.join(cols)}"
            )

        # ----------------------------------------------------
        # Select reaction coordinates
        # ----------------------------------------------------

        pair = (
            (args.x, args.y)
            if args.x
            else None
        )

        if pair is None and not args.per_file:

            common = [

                c for c in tables[0][2]

                if all(
                    c in t[2]
                    for t in tables
                )

            ]

            if len(common) >= 2:

                print(
                    "\nSelect two numeric columns:"
                )

                pair = choose_pair(common)

            else:

                print(
                    "No common pair. "
                    "Selecting columns separately."
                )

        # ----------------------------------------------------
        # Select free energy unit
        # ----------------------------------------------------

        if args.unit is None:

            args.unit = choose_unit()

        out = (

            Path(args.output)

            if args.output

            else directory / "FEL_results"

        )

        print("\nCalculation parameters:")

        print(
            f"Histogram: {args.bins} x {args.bins}"
        )

        print(
            f"Gaussian sigma: {args.sigma}"
        )

        print(
            f"Temperature: {args.temperature} K"
        )

        print(
            f"Energy unit: {args.unit}"
        )

        # ----------------------------------------------------
        # Independent FEL calculation
        # ----------------------------------------------------

        for path, df, cols in tables:

            try:

                if pair is None:

                    print(
                        f"\nSelect variables for {path.name}:"
                    )

                    x, y = choose_pair(cols)

                else:

                    x, y = pair

                if x not in cols or y not in cols:

                    raise ValueError(
                        "Selected columns not available"
                    )

                result = calculate_fel(

                    pd.to_numeric(df[x]),

                    pd.to_numeric(df[y]),

                    bins=args.bins,

                    sigma=args.sigma,

                    temperature=args.temperature,

                    unit=args.unit

                )

                prefix = save_fel(

                    result,

                    out / path.stem,

                    path.stem,

                    args.xlabel or x,

                    args.ylabel or y,

                    cmap=args.cmap,

                    dpi=args.dpi,

                    levels=args.levels,

                    vmax=args.vmax,

                    source=path

                )

                print(
                    f"[OK] {path.name}: "
                    f"{result.frames} frames -> "
                    f"{prefix}.png"
                )

            except Exception as exc:

                failures += 1

                print(
                    f"[ERROR] {path.name}: {exc}",
                    file=sys.stderr
                )

        print("\n" + "=" * 60)

        print("FEL calculation completed")

        print(
            f"Failed files: {failures}"
        )

        print(
            f"Output directory: {out.resolve()}"
        )

        print("=" * 60)

        return 1 if failures else 0

    except (
        OSError,
        ValueError,
        EOFError,
        KeyboardInterrupt
    ) as exc:

        print(
            f"Error: {exc or 'cancelled'}",
            file=sys.stderr
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
