
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
import streamlit as st

from AutoFEL import (
    calculate_fel,
    save_fel,
    numeric_columns
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="AutoFEL",

    page_icon="📈",

    layout="wide"

)

st.title("AutoFEL")

st.caption(
    "Automated Free Energy Landscape Analysis"
)

st.write(
    "Upload CSV files, select two numeric reaction "
    "coordinates, and calculate independent free "
    "energy landscapes."
)


# ============================================================
# CALCULATION PARAMETERS
# ============================================================

with st.sidebar:

    st.header("Calculation Settings")

    unit = st.selectbox(

        "Free Energy Unit",

        [
            "kJ/mol",
            "kcal/mol",
            "kBT"
        ]

    )

    temperature = st.number_input(

        "Temperature (K)",

        min_value=1.0,

        max_value=2000.0,

        value=300.0,

        step=1.0

    )

    bins = st.number_input(

        "Histogram Bins",

        min_value=10,

        max_value=300,

        value=50,

        step=10

    )

    sigma = st.number_input(

        "Gaussian Sigma",

        min_value=0.0,

        max_value=10.0,

        value=1.0,

        step=0.1

    )

    st.header("Plotting Settings")

    cmap = st.selectbox(

        "Color Map",

        [
            "turbo",
            "viridis",
            "jet",
            "plasma",
            "inferno",
            "cividis"
        ]

    )

    levels = st.number_input(

        "Contour Intervals",

        min_value=2,

        max_value=100,

        value=40

    )

    dpi = st.selectbox(

        "Resolution (DPI)",

        [300, 600],

        index=1

    )

    st.caption(
        "Gaussian smoothing is applied before "
        "the Boltzmann transformation."
    )


# ============================================================
# CSV UPLOAD
# ============================================================

files = st.file_uploader(

    "Upload CSV Files",

    type=["csv"],

    accept_multiple_files=True

)

if not files:

    st.info(
        "Please upload CSV files containing at least "
        "two nonconstant numeric columns."
    )

    st.stop()


if (
    len(files) > 20
    or sum(f.size for f in files) > 50 * 1024**2
):

    st.error(
        "Upload at most 20 CSV files and "
        "50 MB total per batch."
    )

    st.stop()


# ============================================================
# READ DATA
# ============================================================

tables = []

for i, file in enumerate(files):

    try:

        df = pd.read_csv(
            BytesIO(file.getvalue())
        )

        cols = numeric_columns(df)

        if len(cols) < 2:

            raise ValueError(
                "Insufficient numeric columns"
            )

        tables.append(

            (
                i,
                file.name,
                df,
                cols
            )

        )

    except Exception as exc:

        st.warning(
            f"{file.name}: {exc}"
        )


if not tables:

    st.stop()


# ============================================================
# SELECT REACTION COORDINATES
# ============================================================

st.subheader("Select Reaction Coordinates")

common = [

    c for c in tables[0][3]

    if all(
        c in t[3]
        for t in tables
    )

]

shared = st.checkbox(

    "Use the same columns for every file",

    value=len(common) >= 2,

    disabled=len(common) < 2

)

pairs = {}

if shared:

    a, b = st.columns(2)

    x = a.selectbox(

        "X coordinate",

        common,

        index=(
            common.index("RMSD_A")
            if "RMSD_A" in common
            else 0
        )

    )

    ycols = [
        c for c in common
        if c != x
    ]

    y = b.selectbox(

        "Y coordinate",

        ycols,

        index=(
            ycols.index("Rg_A")
            if "Rg_A" in ycols
            else 0
        )

    )

    pairs = {

        i: (x, y)

        for i, _, _, _ in tables

    }

else:

    for i, name, df, cols in tables:

        st.write(name)

        a, b = st.columns(2)

        x = a.selectbox(

            "X coordinate",

            cols,

            key=f"x{i}"

        )

        y = b.selectbox(

            "Y coordinate",

            [
                c for c in cols
                if c != x
            ],

            key=f"y{i}"

        )

        pairs[i] = (x, y)


# ============================================================
# DATA PREVIEW
# ============================================================

with st.expander("Input Data Preview"):

    st.dataframe(
        tables[0][2].head(10)
    )


st.caption(
    "Uploaded files are processed on the hosting server. "
    "Use the offline version for confidential data."
)


# ============================================================
# CALCULATE FEL
# ============================================================

if st.button(

    "Calculate FEL",

    type="primary"

):

    archive = BytesIO()

    progress = st.progress(0)

    results = []

    with TemporaryDirectory() as temp, ZipFile(

        archive,

        "w",

        ZIP_DEFLATED

    ) as z:

        for n, (i, name, df, _) in enumerate(

            tables,

            1

        ):

            try:

                x, y = pairs[i]

                result = calculate_fel(

                    pd.to_numeric(
                        df[x],
                        errors="coerce"
                    ),

                    pd.to_numeric(
                        df[y],
                        errors="coerce"
                    ),

                    bins=int(bins),

                    sigma=float(sigma),

                    temperature=float(
                        temperature
                    ),

                    unit=unit

                )

                safe = (
                    f"{i + 1:02d}_"
                    f"{Path(name).stem}"
                )

                out = Path(temp) / safe

                prefix = save_fel(

                    result,

                    out,

                    safe,

                    x,

                    y,

                    cmap=cmap,

                    dpi=int(dpi),

                    levels=int(levels),

                    source=name

                )

                png = Path(
                    f"{prefix}.png"
                ).read_bytes()

                pdf = Path(
                    f"{prefix}.pdf"
                ).read_bytes()

                results.append(

                    (
                        name,
                        png,
                        pdf,
                        result.frames,
                        result.dropped,
                        unit
                    )

                )

                for p in out.iterdir():

                    z.write(
                        p,
                        f"{safe}/{p.name}"
                    )

            except Exception as exc:

                st.error(
                    f"{name}: {exc}"
                )

            progress.progress(
                n / len(tables)
            )

    st.session_state[
        "fel_results"
    ] = results

    st.session_state[
        "fel_archive"
    ] = archive.getvalue()


# ============================================================
# DISPLAY AND DOWNLOAD RESULTS
# ============================================================

if st.session_state.get("fel_results"):

    st.subheader("Free Energy Landscapes")

    st.caption(
        "Results reflect the last calculation. "
        "Click Calculate FEL again after changing settings."
    )

    st.download_button(

        "Download All Results (ZIP)",

        st.session_state["fel_archive"],

        "AutoFEL_results.zip",

        "application/zip"

    )

    for i, (

        name,
        png,
        pdf,
        frames,
        dropped,
        result_unit

    ) in enumerate(

        st.session_state["fel_results"]

    ):

        st.markdown(
            f"**{name}**"
        )

        st.caption(
            f"Frames: {frames} | "
            f"Dropped: {dropped} | "
            f"Unit: {result_unit}"
        )

        st.image(
            png,
            width=680
        )

        a, b = st.columns(2)

        a.download_button(

            "Download PNG",

            png,

            f"{Path(name).stem}_FEL.png",

            "image/png",

            key=f"png{i}"

        )

        b.download_button(

            "Download PDF",

            pdf,

            f"{Path(name).stem}_FEL.pdf",

            "application/pdf",

            key=f"pdf{i}"

        )


# ============================================================
# REFERENCE
# ============================================================

st.divider()

st.subheader("Method Reference")

st.markdown(

    """
    Wei, C., Heh, C. H., & Chin, S. P.

    **Selective Stabilization of LRRK2 Kinase
    Conformations Reveals Distinct Modes of Action
    for Type I and II Inhibitors.**

    *Cell Biochemistry and Biophysics.*

    https://doi.org/10.1007/s12013-025-01877-1
    """

)

st.caption(

    "The current implementation applies Gaussian "
    "smoothing before calculating relative free energy. "
    "Please cite the reference when scientifically relevant."

)
