
"""
AutoFEL Web Application
Automated Free Energy Landscape Analysis
for Molecular Dynamics Simulations.
"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256

import re

import pandas as pd
import streamlit as st

from AutoFEL import (
    calculate_fel,
    save_fel,
    numeric_columns,
    energy_unit_label,
    DEFAULT_TEMPERATURE
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="AutoFEL",

    page_icon="📈",

    layout="wide",

    initial_sidebar_state="expanded"

)


# ============================================================
# ENERGY UNIT DISPLAY
# ============================================================

UNIT_LABELS = {

    "kJ/mol": "kJ/mol",

    "kcal/mol": "kcal/mol",

    "kBT": r"$k_{\mathrm{B}}T$"

}


# ============================================================
# FOOTER AND CITATION
# ============================================================

def render_footer():

    st.divider()

    st.markdown(

        "**Citation:** Wei et al. (2025). "
        "*Cell Biochemistry and Biophysics*, "
        "Supplementary Material, Table S1. "
        "[DOI: 10.1007/s12013-025-01877-1]"
        "(https://doi.org/10.1007/s12013-025-01877-1)."

    )

    st.caption(

        "AutoFEL | Free for non-commercial "
        "scientific research and education."

    )


# ============================================================
# PAGE TITLE
# ============================================================

st.title("AutoFEL")

st.caption(

    "Automated Free Energy Landscape Analysis "
    "for Molecular Dynamics Simulations"

)

st.write(

    "Upload CSV files, select two numerical reaction "
    "coordinates, customize calculation and visualization "
    "parameters, and generate independent free energy "
    "landscapes."

)


# ============================================================
# SIDEBAR: CALCULATION SETTINGS
# ============================================================

with st.sidebar:

    st.header(
        "Calculation Settings"
    )

    # --------------------------------------------------------
    # Free energy unit
    # --------------------------------------------------------

    unit = st.radio(

        "Free Energy Unit",

        options=[

            "kJ/mol",

            "kcal/mol",

            "kBT"

        ],

        index=0,

        format_func=lambda u: UNIT_LABELS[u],

        help="Select the desired free energy unit."

    )

    # --------------------------------------------------------
    # Temperature
    # --------------------------------------------------------

    temperature = st.number_input(

        "Temperature (K)",

        min_value=1.0,

        max_value=2000.0,

        value=DEFAULT_TEMPERATURE,

        step=0.01,

        format="%.2f",

        help=(

            "Absolute simulation temperature. "
            "Default: 310.15 K (37 degrees Celsius)."

        )

    )

    # --------------------------------------------------------
    # Histogram resolution
    # --------------------------------------------------------

    bins = st.number_input(

        "Histogram Bins",

        min_value=10,

        max_value=300,

        value=50,

        step=10,

        help=(

            "Number of histogram bins along each axis. "
            "50 corresponds to a 50 x 50 histogram."

        )

    )

    # --------------------------------------------------------
    # Gaussian smoothing
    # --------------------------------------------------------

    sigma = st.number_input(

        "Gaussian Sigma",

        min_value=0.0,

        max_value=10.0,

        value=1.0,

        step=0.1,

        format="%.2f",

        help=(

            "Gaussian smoothing standard deviation "
            "in units of histogram bins. "
            "Set to zero to disable smoothing."

        )

    )

    st.divider()

    # ========================================================
    # SIDEBAR: PLOTTING SETTINGS
    # ========================================================

    st.header(
        "Plotting Settings"
    )

    # --------------------------------------------------------
    # Color map
    # --------------------------------------------------------

    cmap = st.selectbox(

        "Color Map",

        [

            "turbo",

            "jet",

            "viridis",

            "plasma",

            "inferno",

            "cividis",

            "coolwarm",

            "Spectral",

            "RdYlBu_r"

        ],

        index=0

    )

    # --------------------------------------------------------
    # Contour resolution
    # --------------------------------------------------------

    levels = st.number_input(

        "Contour Intervals",

        min_value=2,

        max_value=100,

        value=40,

        step=1

    )

    # --------------------------------------------------------
    # Figure resolution
    # --------------------------------------------------------

    dpi = st.selectbox(

        "Resolution (DPI)",

        [

            300,

            600

        ],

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

    accept_multiple_files=True,

    help=(

        "Upload CSV files containing at least two "
        "nonconstant numerical columns. "
        "Maximum 20 files and 50 MB total per batch."

    )

)

st.caption(

    "Uploaded files are processed on the hosting server. "
    "Do not upload confidential or sensitive research "
    "data without authorization."

)


# ============================================================
# DOCUMENTATION AND USER GUIDE
# ============================================================

with st.expander(

    "Documentation and User Guide",

    expanded=not bool(files)

):

    readme_path = (

        Path(__file__).resolve().parent

        / "README.md"

    )

    if readme_path.exists():

        try:

            readme_content = readme_path.read_text(

                encoding="utf-8"

            )

            st.markdown(
                readme_content
            )

        except Exception as exc:

            st.warning(

                f"Unable to load documentation: {exc}"

            )

    else:

        st.warning(

            "Documentation is currently unavailable."

        )


# ============================================================
# WAIT FOR UPLOAD
# ============================================================

if not files:

    for key in (

        "fel_results",

        "fel_archive",

        "fel_signature",

        "fel_errors"

    ):

        st.session_state.pop(
            key,
            None
        )

    st.info(

        "Please upload CSV files containing at least "
        "two nonconstant numeric columns."

    )

    render_footer()

    st.stop()


# ============================================================
# UPLOAD SIZE VALIDATION
# ============================================================

if (

    len(files) > 20

    or sum(f.size for f in files) > 50 * 1024**2

):

    st.error(

        "Please upload at most 20 CSV files "
        "and 50 MB in total per batch."

    )

    render_footer()

    st.stop()


# ============================================================
# READ CSV FILES
# ============================================================

tables = []

for i, file in enumerate(files):

    try:

        raw_data = file.getvalue()

        file_hash = sha256(

            raw_data

        ).hexdigest()

        df = pd.read_csv(

            BytesIO(raw_data)

        )

        cols = numeric_columns(
            df
        )

        if len(cols) < 2:

            raise ValueError(

                "The CSV file must contain at least "
                "two nonconstant numeric columns."

            )

        tables.append({

            "id": i,

            "name": file.name,

            "data": df,

            "columns": cols,

            "hash": file_hash,

            "key": f"{i}_{file_hash[:16]}"

        })

    except Exception as exc:

        st.warning(

            f"{file.name}: {exc}"

        )


if not tables:

    st.error(

        "No usable CSV files were found."

    )

    render_footer()

    st.stop()


st.success(

    f"Successfully loaded {len(tables)} CSV file(s)."

)


# ============================================================
# SELECT REACTION COORDINATES
# ============================================================

st.subheader(

    "Select Reaction Coordinates"

)

st.caption(

    "Select two numerical variables for "
    "free energy landscape calculation."

)


# ------------------------------------------------------------
# Identify common numerical columns
# ------------------------------------------------------------

common = [

    col

    for col in tables[0]["columns"]

    if all(

        col in table["columns"]

        for table in tables

    )

]


# ------------------------------------------------------------
# Generate a batch identifier
# ------------------------------------------------------------

batch_key = sha256(

    repr([

        (

            table["name"],

            table["hash"]

        )

        for table in tables

    ]).encode("utf-8")

).hexdigest()[:16]


# ------------------------------------------------------------
# Common or independent coordinate selection
# ------------------------------------------------------------

if len(common) >= 2:

    shared = st.checkbox(

        "Use the same columns for every file",

        value=True,

        key=f"shared_{batch_key}"

    )

else:

    shared = False

    st.info(

        "The uploaded files do not share two usable "
        "numeric columns. Select coordinates separately."

    )


pairs = {}


# ------------------------------------------------------------
# Shared coordinate selection
# ------------------------------------------------------------

if shared:

    col_x, col_y = st.columns(2)

    x = col_x.selectbox(

        "X Coordinate",

        common,

        index=(

            common.index("RMSD_A")

            if "RMSD_A" in common

            else 0

        ),

        key=f"shared_x_{batch_key}"

    )

    y_options = [

        col

        for col in common

        if col != x

    ]

    y = col_y.selectbox(

        "Y Coordinate",

        y_options,

        index=(

            y_options.index("Rg_A")

            if "Rg_A" in y_options

            else 0

        ),

        key=f"shared_y_{batch_key}_{x}"

    )

    pairs = {

        table["id"]: (x, y)

        for table in tables

    }


# ------------------------------------------------------------
# Independent coordinate selection
# ------------------------------------------------------------

else:

    for table in tables:

        i = table["id"]

        name = table["name"]

        cols = table["columns"]

        widget_key = table["key"]

        with st.expander(

            f"Reaction Coordinates: {name}",

            expanded=True

        ):

            col_x, col_y = st.columns(2)

            x = col_x.selectbox(

                "X Coordinate",

                cols,

                index=(

                    cols.index("RMSD_A")

                    if "RMSD_A" in cols

                    else 0

                ),

                key=f"x_{widget_key}"

            )

            y_options = [

                col

                for col in cols

                if col != x

            ]

            y = col_y.selectbox(

                "Y Coordinate",

                y_options,

                index=(

                    y_options.index("Rg_A")

                    if "Rg_A" in y_options

                    else 0

                ),

                key=f"y_{widget_key}_{x}"

            )

            pairs[i] = (x, y)


# ============================================================
# FIGURE CUSTOMIZATION
# ============================================================

st.divider()

st.subheader(

    "Figure Customization"

)

st.caption(

    "All fields are optional. Leave the title blank "
    "for no title. Empty axis labels will use "
    "the original CSV column names."

)

figure_settings = {}


for table in tables:

    i = table["id"]

    name = table["name"]

    widget_key = table["key"]

    x, y = pairs[i]

    with st.expander(

        f"Figure Settings: {name}",

        expanded=True

    ):

        # ----------------------------------------------------
        # Figure title
        # ----------------------------------------------------

        figure_title = st.text_input(

            "Figure Title",

            value="",

            placeholder="Leave blank for no title",

            key=f"figure_title_{widget_key}"

        )

        # ----------------------------------------------------
        # Axis labels
        # ----------------------------------------------------

        col_x, col_y = st.columns(2)

        custom_x = col_x.text_input(

            "X-axis Label",

            value="",

            placeholder=x,

            key=f"custom_x_{widget_key}_{x}"

        )

        custom_y = col_y.text_input(

            "Y-axis Label",

            value="",

            placeholder=y,

            key=f"custom_y_{widget_key}_{y}"

        )

        figure_settings[i] = {

            "title":

                figure_title.strip(),

            "x_label":

                custom_x.strip() or x,

            "y_label":

                custom_y.strip() or y

        }


# ============================================================
# INPUT DATA PREVIEW
# ============================================================

with st.expander(

    "Input Data Preview",

    expanded=False

):

    selected_table = st.selectbox(

        "Select a CSV file",

        options=list(range(len(tables))),

        format_func=lambda n: tables[n]["name"],

        key=f"preview_{batch_key}"

    )

    preview = tables[selected_table]

    st.caption(

        f"File: {preview['name']} | "

        f"Rows: {len(preview['data']):,} | "

        f"Columns: {len(preview['data'].columns)}"

    )

    st.dataframe(

        preview["data"].head(10),

        use_container_width=True

    )


# ============================================================
# CALCULATION SIGNATURE
#
# Prevent outdated figures from being displayed
# after files or parameters have changed.
# ============================================================

calculation_signature = (

    tuple(

        (

            table["name"],

            table["hash"],

            pairs[table["id"]],

            figure_settings[table["id"]]["title"],

            figure_settings[table["id"]]["x_label"],

            figure_settings[table["id"]]["y_label"]

        )

        for table in tables

    ),

    float(temperature),

    int(bins),

    float(sigma),

    unit,

    cmap,

    int(levels),

    int(dpi)

)


# ============================================================
# CALCULATE FEL
# ============================================================

st.divider()

if st.button(

    "Calculate FEL",

    type="primary",

    use_container_width=True

):

    archive = BytesIO()

    progress = st.progress(0)

    status = st.empty()

    results = []

    errors = []

    # --------------------------------------------------------
    # Temporary output directory
    # --------------------------------------------------------

    with TemporaryDirectory() as temp, ZipFile(

        archive,

        "w",

        ZIP_DEFLATED

    ) as zip_file:

        # ----------------------------------------------------
        # Independent FEL calculation
        # ----------------------------------------------------

        for n, table in enumerate(

            tables,

            1

        ):

            i = table["id"]

            name = table["name"]

            df = table["data"]

            status.info(

                f"Processing {name} "
                f"({n}/{len(tables)})..."

            )

            try:

                x, y = pairs[i]

                settings = figure_settings[i]

                # --------------------------------------------
                # Calculate FEL
                # --------------------------------------------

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

                    temperature=float(temperature),

                    unit=unit

                )

                # --------------------------------------------
                # Safe output file name
                # --------------------------------------------

                file_stem = Path(name).stem

                file_stem = re.sub(

                    r"[^a-zA-Z0-9_.-]+",

                    "_",

                    file_stem

                ).strip("._")

                if not file_stem:

                    file_stem = "dataset"

                safe = (

                    f"{i + 1:02d}_{file_stem}"

                )

                out = Path(temp) / safe

                # --------------------------------------------
                # Generate FEL figure and data
                # --------------------------------------------

                prefix = save_fel(

                    result,

                    out,

                    safe,

                    settings["x_label"],

                    settings["y_label"],

                    cmap=cmap,

                    dpi=int(dpi),

                    levels=int(levels),

                    source=name,

                    plot_title=settings["title"],

                    x_column=x,

                    y_column=y

                )

                # --------------------------------------------
                # Read output files
                # --------------------------------------------

                png = Path(

                    f"{prefix}.png"

                ).read_bytes()

                pdf = Path(

                    f"{prefix}.pdf"

                ).read_bytes()

                grid_csv = Path(

                    f"{prefix}_grid.csv"

                ).read_bytes()

                metadata_json = Path(

                    f"{prefix}_metadata.json"

                ).read_bytes()

                # --------------------------------------------
                # Store results
                # --------------------------------------------

                results.append({

                    "name":

                        name,

                    "file_stem":

                        safe,

                    "png":

                        png,

                    "pdf":

                        pdf,

                    "grid_csv":

                        grid_csv,

                    "metadata_json":

                        metadata_json,

                    "frames":

                        result.frames,

                    "dropped":

                        result.dropped,

                    "unit":

                        result.unit,

                    "temperature":

                        result.temperature,

                    "bins":

                        int(bins),

                    "sigma":

                        result.sigma,

                    "title":

                        settings["title"],

                    "x_label":

                        settings["x_label"],

                    "y_label":

                        settings["y_label"]

                })

                # --------------------------------------------
                # Add files to ZIP archive
                # --------------------------------------------

                for p in sorted(out.iterdir()):

                    if p.is_file():

                        zip_file.write(

                            p,

                            f"{safe}/{p.name}"

                        )

            except Exception as exc:

                errors.append(

                    f"{name}: {exc}"

                )

            progress.progress(

                n / len(tables)

            )

    # --------------------------------------------------------
    # Save session results
    # --------------------------------------------------------

    st.session_state["fel_results"] = results

    st.session_state["fel_archive"] = archive.getvalue()

    st.session_state["fel_signature"] = calculation_signature

    st.session_state["fel_errors"] = errors

    status.empty()

    progress.empty()

    if results:

        st.success(

            f"Successfully generated {len(results)} "
            "free energy landscape(s)."

        )

    else:

        st.error(

            "No FEL figures could be generated."

        )


# ============================================================
# DISPLAY CALCULATION RESULTS
# ============================================================

if (

    st.session_state.get("fel_signature")

    == calculation_signature

):

    # --------------------------------------------------------
    # Display calculation errors
    # --------------------------------------------------------

    for error in st.session_state.get(

        "fel_errors",

        []

    ):

        st.error(error)

    # --------------------------------------------------------
    # Display successful results
    # --------------------------------------------------------

    if st.session_state.get("fel_results"):

        st.divider()

        st.header(

            "Free Energy Landscapes"

        )

        st.download_button(

            "Download All Results (ZIP)",

            data=st.session_state["fel_archive"],

            file_name="AutoFEL_results.zip",

            mime="application/zip",

            use_container_width=True

        )

        for i, result in enumerate(

            st.session_state["fel_results"]

        ):

            st.divider()

            st.subheader(

                result["name"]

            )

            unit_display = energy_unit_label(

                result["unit"]

            )

            st.caption(

                f"Frames: {result['frames']:,} | "

                f"Dropped rows: {result['dropped']:,} | "

                f"Temperature: "
                f"{result['temperature']:.2f} K | "

                f"Unit: {unit_display} | "

                f"Bins: {result['bins']} "
                f"x {result['bins']} | "

                f"Gaussian sigma: "
                f"{result['sigma']:.2f}"

            )

            # ------------------------------------------------
            # Display FEL figure
            # ------------------------------------------------

            st.image(

                result["png"],

                width=680

            )

            # ------------------------------------------------
            # Download buttons
            # ------------------------------------------------

            a, b, c, d = st.columns(4)

            a.download_button(

                "Download PNG",

                data=result["png"],

                file_name=(

                    f"{result['file_stem']}_FEL.png"

                ),

                mime="image/png",

                key=f"download_png_{i}",

                use_container_width=True

            )

            b.download_button(

                "Download PDF",

                data=result["pdf"],

                file_name=(

                    f"{result['file_stem']}_FEL.pdf"

                ),

                mime="application/pdf",

                key=f"download_pdf_{i}",

                use_container_width=True

            )

            c.download_button(

                "Download CSV",

                data=result["grid_csv"],

                file_name=(

                    f"{result['file_stem']}_FEL_grid.csv"

                ),

                mime="text/csv",

                key=f"download_csv_{i}",

                use_container_width=True

            )

            d.download_button(

                "Download JSON",

                data=result["metadata_json"],

                file_name=(

                    f"{result['file_stem']}_FEL_metadata.json"

                ),

                mime="application/json",

                key=f"download_json_{i}",

                use_container_width=True

            )


elif "fel_signature" in st.session_state:

    st.info(

        "The uploaded files or calculation settings "
        "have changed. Click Calculate FEL to generate "
        "updated results."

    )


# ============================================================
# FOOTER AND CITATION
# ============================================================

render_footer()
