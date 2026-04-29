import streamlit as st
import geopandas as gpd
import pandas as pd
import numpy as np
import folium
import tempfile
import zipfile
import os
import matplotlib.pyplot as plt

from shapely.geometry import Point
from shapely.ops import substring
from streamlit_folium import st_folium


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Road Accident Blackspot Dashboard",
    layout="wide"
)

st.title("🚦 Road Accident Blackspot / Hotspot Dashboard")


# ============================================================
# SESSION STATE
# ============================================================

if "reset_counter" not in st.session_state:
    st.session_state.reset_counter = 0

if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False

if "segments_result" not in st.session_state:
    st.session_state.segments_result = None

if "filtered_acc_result" not in st.session_state:
    st.session_state.filtered_acc_result = None


# ============================================================
# RESET BUTTON
# ============================================================

st.sidebar.markdown("## Dashboard Controls")

if st.sidebar.button("🔄 Start Over / Refresh Dashboard"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()


st.markdown("""
Upload a **road network file** and one or more **accident files**.

**Road network accepted formats:**
- GeoJSON / JSON
- zipped Shapefile containing `.shp`, `.shx`, `.dbf`, `.prj`

**Accident file accepted formats:**
- CSV with latitude and longitude columns
- GeoJSON / JSON with point geometry
""")


# ============================================================
# SAFE CSV READER
# ============================================================

def safe_read_csv(file):
    encodings = ["utf-8", "cp1252", "latin1"]

    for enc in encodings:
        try:
            if hasattr(file, "seek"):
                file.seek(0)
            return pd.read_csv(file, encoding=enc)
        except UnicodeDecodeError:
            continue

    if hasattr(file, "seek"):
        file.seek(0)

    return pd.read_csv(file, encoding="latin1", encoding_errors="ignore")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def drop_join_cols(gdf):
    return gdf.drop(columns=["index_right", "index_left"], errors="ignore")


def color_map(cat):
    return {
        "Blackspot": "red",
        "High Risk": "orange",
        "Moderate": "yellow",
        "Low": "green",
        "Very Low": "lightgreen",
        "Safe": "blue"
    }.get(cat, "gray")


def classify_period(t):
    if pd.isna(t):
        return "Unknown"

    if pd.Timestamp("06:00:00").time() <= t <= pd.Timestamp("19:00:00").time():
        return "Day"

    return "Night"


def split_segments(line, seg_len=500):
    segments = []
    total_length = line.length
    start = 0

    while start < total_length:
        end = min(start + seg_len, total_length)
        seg = substring(line, start, end)

        if not seg.is_empty:
            segments.append(seg)

        start += seg_len

    return segments


def classify(acc, death, th):
    if acc >= th["b_acc"] or death >= th["b_d"]:
        return "Blackspot"
    elif acc >= th["h_acc"] or death >= th["h_d"]:
        return "High Risk"
    elif acc >= th["m_acc"] or death >= th["m_d"]:
        return "Moderate"
    elif acc >= th["l_acc"] or death >= th["l_d"]:
        return "Low"
    elif acc >= th["vl_acc"] or death >= th["vl_d"]:
        return "Very Low"
    else:
        return "Safe"


# ============================================================
# READ ROAD FILE
# ============================================================

def read_uploaded_vector(uploaded_file):
    if uploaded_file is None:
        return None

    suffix = uploaded_file.name.lower()

    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = os.path.join(tmpdir, uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        if suffix.endswith(".zip"):
            unzip_dir = os.path.join(tmpdir, "unzipped")
            os.makedirs(unzip_dir, exist_ok=True)

            with zipfile.ZipFile(file_path, "r") as zip_ref:
                zip_ref.extractall(unzip_dir)

            shp_files = []

            for root, dirs, files in os.walk(unzip_dir):
                for file in files:
                    if file.lower().endswith(".shp"):
                        shp_files.append(os.path.join(root, file))

            if not shp_files:
                st.error("No .shp file found inside uploaded ZIP.")
                return None

            return gpd.read_file(shp_files[0])

        elif suffix.endswith(".geojson") or suffix.endswith(".json"):
            return gpd.read_file(file_path)

        else:
            st.error("Unsupported road file format.")
            return None


# ============================================================
# READ ACCIDENT FILES
# ============================================================

def read_single_accident_file(uploaded_file, col_map):
    """
    col_map is a dict with keys: lat, lon, date, time, death
    Each value is either a column name string or None.
    """
    suffix = uploaded_file.name.lower()

    lat_col = col_map.get("lat")
    lon_col = col_map.get("lon")
    date_col = col_map.get("date")
    time_col = col_map.get("time")
    death_col = col_map.get("death")

    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = os.path.join(tmpdir, uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        if suffix.endswith(".geojson") or suffix.endswith(".json"):
            gdf = gpd.read_file(file_path)
            gdf["source_file"] = uploaded_file.name

            # Store column mapping info for later use
            gdf["_date_col"] = date_col
            gdf["_time_col"] = time_col
            gdf["_death_col"] = death_col

            return gdf

        elif suffix.endswith(".csv"):
            df = safe_read_csv(file_path)

            if lat_col is None or lon_col is None:
                st.warning(f"Skipping {uploaded_file.name}: latitude/longitude not selected.")
                return None

            if lat_col not in df.columns or lon_col not in df.columns:
                st.warning(
                    f"Skipping {uploaded_file.name}: selected latitude/longitude columns not found."
                )
                return None

            df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
            df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")

            df = df.dropna(subset=[lat_col, lon_col]).copy()

            if df.empty:
                st.warning(f"Skipping {uploaded_file.name}: no valid coordinate rows found.")
                return None

            df["source_file"] = uploaded_file.name

            # Store column mapping info for later use
            df["_date_col"] = date_col
            df["_time_col"] = time_col
            df["_death_col"] = death_col

            gdf = gpd.GeoDataFrame(
                df,
                geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
                crs="EPSG:4326"
            )

            return gdf

        else:
            st.warning(f"Skipping unsupported file: {uploaded_file.name}")
            return None


def read_multiple_accident_files(uploaded_files, col_maps):
    """
    col_maps is a dict keyed by filename.
    Each value is a dict with keys: lat, lon, date, time, death
    """
    gdfs = []

    for uploaded_file in uploaded_files:
        file_key = uploaded_file.name
        col_map = col_maps.get(file_key, {})

        gdf = read_single_accident_file(uploaded_file, col_map)

        if gdf is not None and len(gdf) > 0:
            gdfs.append(gdf)

    if not gdfs:
        return None

    final = gpd.GeoDataFrame(
        pd.concat(gdfs, ignore_index=True),
        crs=gdfs[0].crs
    )

    return final


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_roads(roads):
    roads.columns = roads.columns.str.strip()

    if roads.crs is None:
        st.warning("Road CRS missing. Assuming EPSG:4326.")
        roads = roads.set_crs(epsg=4326)

    return roads


def prepare_accidents(acc):
    """
    Prepare accidents using per-file column mappings stored in _date_col, _time_col, _death_col.
    """
    acc.columns = acc.columns.str.strip()

    if acc.crs is None:
        st.warning("Accident CRS missing. Assuming EPSG:4326.")
        acc = acc.set_crs(epsg=4326)

    acc = acc[acc.geometry.notnull()].copy()
    acc = acc[acc.geometry.type == "Point"].copy()

    # Initialize columns
    acc["No_of_Deaths_Clean"] = 0
    acc["Date_DT"] = pd.NaT
    acc["Year_Clean"] = np.nan
    acc["Time_parsed"] = None
    acc["Hour"] = np.nan

    # Process each row based on its file's column mapping
    for idx, row in acc.iterrows():
        death_col = row.get("_death_col")
        date_col = row.get("_date_col")
        time_col = row.get("_time_col")

        # Death count
        if death_col and death_col in acc.columns:
            val = pd.to_numeric(row.get(death_col), errors="coerce")
            acc.at[idx, "No_of_Deaths_Clean"] = int(val) if pd.notna(val) else 0

        # Date
        if date_col and date_col in acc.columns:
            dt = pd.to_datetime(row.get(date_col), errors="coerce", dayfirst=True)
            acc.at[idx, "Date_DT"] = dt
            if pd.notna(dt):
                acc.at[idx, "Year_Clean"] = dt.year

        # Time
        if time_col and time_col in acc.columns:
            time_val = row.get(time_col)
            if pd.notna(time_val):
                parsed_time = pd.to_datetime(str(time_val).strip(), errors="coerce")
                if pd.notna(parsed_time):
                    acc.at[idx, "Time_parsed"] = parsed_time.time()
                    acc.at[idx, "Hour"] = parsed_time.hour

    acc["DayOfMonth"] = pd.to_datetime(acc["Date_DT"], errors="coerce").dt.day
    acc["period"] = acc["Time_parsed"].apply(classify_period)

    acc["fatality"] = np.where(
        acc["No_of_Deaths_Clean"] > 0,
        "Fatal",
        "Non-Fatal"
    )

    # Clean up helper columns
    acc = acc.drop(columns=["_date_col", "_time_col", "_death_col"], errors="ignore")

    acc = acc.reset_index(drop=True)
    acc["acc_id"] = acc.index

    return acc


# ============================================================
# COMPUTE HOTSPOTS
# ============================================================

def compute_hotspots(
    roads,
    accidents,
    projected_epsg,
    seg_len,
    junction_buffer,
    years,
    fatal_filter,
    period_filter,
    th
):
    roads = roads.to_crs(epsg=projected_epsg)
    accidents = accidents.to_crs(roads.crs)

    if years:
        accidents = accidents[accidents["Year_Clean"].isin(years)].copy()

    if fatal_filter != "All":
        accidents = accidents[accidents["fatality"] == fatal_filter].copy()

    if period_filter != "All":
        accidents = accidents[accidents["period"] == period_filter].copy()

    accidents = accidents.reset_index(drop=True)
    accidents["acc_id"] = accidents.index

    nearest = gpd.sjoin_nearest(
        accidents,
        roads,
        how="left",
        distance_col="dist"
    )

    nearest = (
        nearest.sort_values(["acc_id", "dist"])
        .drop_duplicates(subset="acc_id")
        .copy()
    )

    snapped_points = []

    for _, row in nearest.iterrows():
        idx = row.get("index_right")

        if pd.isna(idx):
            snapped_points.append(None)
            continue

        try:
            road_geom = roads.loc[idx, "geometry"]
            pt = row.geometry
            snapped_pt = road_geom.interpolate(road_geom.project(pt))
            snapped_points.append(snapped_pt)
        except Exception:
            snapped_points.append(None)

    nearest["geometry"] = snapped_points
    accidents_snapped = nearest.dropna(subset=["geometry"]).copy()
    accidents_snapped = drop_join_cols(accidents_snapped)

    line_parts = []

    for geom in roads.geometry:
        if geom is None or geom.is_empty:
            continue

        if geom.geom_type == "LineString":
            line_parts.append(geom)

        elif geom.geom_type == "MultiLineString":
            line_parts.extend(list(geom.geoms))

    if len(line_parts) == 0:
        st.error("Road network does not contain LineString or MultiLineString geometry.")
        return None, None

    segment_list = []

    for line in line_parts:
        segment_list.extend(split_segments(line, seg_len))

    segments = gpd.GeoDataFrame(
        {
            "segment_id": range(len(segment_list)),
            "geometry": segment_list
        },
        crs=roads.crs
    )

    segments["length_m"] = segments.geometry.length

    if len(accidents_snapped) > 0:
        join = gpd.sjoin(
            accidents_snapped,
            segments,
            how="inner",
            predicate="intersects"
        )

        join = drop_join_cols(join)

        seg_acc = join.groupby("segment_id").size()
        seg_death = join.groupby("segment_id")["No_of_Deaths_Clean"].sum()

        segments["acc"] = segments["segment_id"].map(seg_acc).fillna(0)
        segments["death"] = segments["segment_id"].map(seg_death).fillna(0)

    else:
        segments["acc"] = 0
        segments["death"] = 0

    endpoints = []

    for line in line_parts:
        coords = list(line.coords)

        if len(coords) < 2:
            continue

        endpoints.append(Point(coords[0]))
        endpoints.append(Point(coords[-1]))

    if len(endpoints) > 0:
        endpoints = gpd.GeoSeries(endpoints, crs=roads.crs)

        counts = endpoints.apply(
            lambda x: (round(x.x, 3), round(x.y, 3))
        ).value_counts()

        junction_pts = [
            Point(xy)
            for xy in counts[counts >= 3].index
        ]

        junctions = gpd.GeoDataFrame(
            {
                "junction_id": range(len(junction_pts)),
                "geometry": junction_pts
            },
            crs=roads.crs
        )

    else:
        junctions = gpd.GeoDataFrame(
            {"junction_id": [], "geometry": []},
            crs=roads.crs
        )

    segments["j_acc"] = 0
    segments["j_death"] = 0

    if len(junctions) > 0 and len(accidents_snapped) > 0:
        junction_buffers = junctions.copy()
        junction_buffers["geometry"] = junction_buffers.buffer(junction_buffer)

        jjoin = gpd.sjoin(
            accidents_snapped,
            junction_buffers,
            how="inner",
            predicate="within"
        )

        jjoin = drop_join_cols(jjoin)

        if len(jjoin) > 0:
            junction_buffers["jb_acc"] = junction_buffers["junction_id"].map(
                jjoin.groupby("junction_id").size()
            ).fillna(0)

            junction_buffers["jb_death"] = junction_buffers["junction_id"].map(
                jjoin.groupby("junction_id")["No_of_Deaths_Clean"].sum()
            ).fillna(0)

            overlay = gpd.sjoin(
                segments,
                junction_buffers[["jb_acc", "jb_death", "geometry"]],
                how="left",
                predicate="intersects"
            )

            overlay = drop_join_cols(overlay)

            j_summary = overlay.groupby("segment_id").agg({
                "jb_acc": "max",
                "jb_death": "max"
            }).fillna(0)

            segments["j_acc"] = segments["segment_id"].map(
                j_summary["jb_acc"]
            ).fillna(0)

            segments["j_death"] = segments["segment_id"].map(
                j_summary["jb_death"]
            ).fillna(0)

    segments["final_acc"] = segments[["acc", "j_acc"]].max(axis=1)
    segments["final_death"] = segments[["death", "j_death"]].max(axis=1)

    segments["category"] = segments.apply(
        lambda r: classify(r["final_acc"], r["final_death"], th),
        axis=1
    )

    for col in ["acc", "death", "j_acc", "j_death", "final_acc", "final_death"]:
        segments[col] = segments[col].fillna(0).astype(int)

    return segments, accidents_snapped


# ============================================================
# MAP FUNCTION
# ============================================================

def make_map(segments):
    segments_wgs = segments.to_crs(epsg=4326)
    center = segments_wgs.geometry.unary_union.centroid

    m = folium.Map(
        location=[center.y, center.x],
        zoom_start=12,
        tiles="CartoDB positron"
    )

    def coords_to_latlon(geom):
        coords = []

        if geom.geom_type == "LineString":
            for c in geom.coords:
                x = c[0]
                y = c[1]
                coords.append((y, x))

        elif geom.geom_type == "MultiLineString":
            for line in geom.geoms:
                for c in line.coords:
                    x = c[0]
                    y = c[1]
                    coords.append((y, x))

        return coords

    for _, row in segments_wgs.iterrows():
        geom = row.geometry

        if geom is None or geom.is_empty:
            continue

        coords = coords_to_latlon(geom)

        if len(coords) < 2:
            continue

        folium.PolyLine(
            coords,
            color=color_map(row["category"]),
            weight=5,
            tooltip=(
                f"Category: {row['category']} | "
                f"Acc: {row['final_acc']} | "
                f"Deaths: {row['final_death']}"
            )
        ).add_to(m)

    return m


# ============================================================
# SIDEBAR UPLOADS
# ============================================================

st.sidebar.header("1. Upload Files")

road_file = st.sidebar.file_uploader(
    "Upload road network",
    type=["geojson", "json", "zip"],
    key=f"road_upload_{st.session_state.reset_counter}"
)

accident_files = st.sidebar.file_uploader(
    "Upload one or more accident files",
    type=["csv", "geojson", "json"],
    accept_multiple_files=True,
    key=f"acc_upload_{st.session_state.reset_counter}"
)

if road_file is None or not accident_files:
    st.info("Please upload road network and at least one accident file.")
    st.stop()


roads_raw = read_uploaded_vector(road_file)

if roads_raw is None:
    st.stop()


# ============================================================
# COLUMN SELECTION FOR EACH ACCIDENT FILE
# ============================================================

col_maps = {}

st.sidebar.header("2. Accident File Column Mapping")

for i, f in enumerate(accident_files):
    file_key = f.name
    suffix = file_key.lower()

    st.sidebar.markdown(f"---")
    st.sidebar.markdown(f"### 📄 {file_key}")

    # For CSV files, we need lat/lon columns
    # For GeoJSON, geometry is already present, but we still need date/time/death columns
    if suffix.endswith(".csv"):
        temp_df = safe_read_csv(f)
        f.seek(0)
        cols = list(temp_df.columns)

        # Latitude column
        possible_lat = [
            c for c in cols
            if "lat" in c.lower() or "latitude" in c.lower()
        ]
        default_lat_idx = cols.index(possible_lat[0]) if possible_lat else 0

        lat_col = st.sidebar.selectbox(
            f"Latitude column",
            cols,
            index=default_lat_idx,
            key=f"lat_col_{i}_{st.session_state.reset_counter}"
        )

        # Longitude column
        possible_lon = [
            c for c in cols
            if (
                "lon" in c.lower()
                or "long" in c.lower()
                or "longitude" in c.lower()
            )
        ]
        default_lon_idx = cols.index(possible_lon[0]) if possible_lon else 0

        lon_col = st.sidebar.selectbox(
            f"Longitude column",
            cols,
            index=default_lon_idx,
            key=f"lon_col_{i}_{st.session_state.reset_counter}"
        )

        if lat_col == lon_col:
            st.error(f"For {file_key}, latitude and longitude columns cannot be the same.")
            st.stop()

        # Date column
        possible_date = [
            c for c in cols
            if "date" in c.lower() or "occur" in c.lower()
        ]
        date_options = ["None"] + cols
        default_date_idx = (
            date_options.index(possible_date[0])
            if possible_date and possible_date[0] in date_options
            else 0
        )

        date_col = st.sidebar.selectbox(
            f"Date column",
            date_options,
            index=default_date_idx,
            key=f"date_col_{i}_{st.session_state.reset_counter}"
        )

        # Time column
        possible_time = [
            c for c in cols
            if "time" in c.lower()
        ]
        time_options = ["None"] + cols
        default_time_idx = (
            time_options.index(possible_time[0])
            if possible_time and possible_time[0] in time_options
            else 0
        )

        time_col = st.sidebar.selectbox(
            f"Time column",
            time_options,
            index=default_time_idx,
            key=f"time_col_{i}_{st.session_state.reset_counter}"
        )

        # Death column
        possible_death = [
            c for c in cols
            if (
                "death" in c.lower()
                or "fatal" in c.lower()
                or "killed" in c.lower()
            )
        ]
        death_options = ["None"] + cols
        default_death_idx = (
            death_options.index(possible_death[0])
            if possible_death and possible_death[0] in death_options
            else 0
        )

        death_col = st.sidebar.selectbox(
            f"Deaths/Fatalities column",
            death_options,
            index=default_death_idx,
            key=f"death_col_{i}_{st.session_state.reset_counter}"
        )

        col_maps[file_key] = {
            "lat": lat_col,
            "lon": lon_col,
            "date": None if date_col == "None" else date_col,
            "time": None if time_col == "None" else time_col,
            "death": None if death_col == "None" else death_col,
        }

    elif suffix.endswith(".geojson") or suffix.endswith(".json"):
        # For GeoJSON, read to get columns
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, f.name)
            with open(file_path, "wb") as fp:
                fp.write(f.getbuffer())
            f.seek(0)
            temp_gdf = gpd.read_file(file_path)

        cols = [c for c in temp_gdf.columns if c != "geometry"]

        # Date column
        possible_date = [
            c for c in cols
            if "date" in c.lower() or "occur" in c.lower()
        ]
        date_options = ["None"] + cols
        default_date_idx = (
            date_options.index(possible_date[0])
            if possible_date and possible_date[0] in date_options
            else 0
        )

        date_col = st.sidebar.selectbox(
            f"Date column",
            date_options,
            index=default_date_idx,
            key=f"date_col_{i}_{st.session_state.reset_counter}"
        )

        # Time column
        possible_time = [
            c for c in cols
            if "time" in c.lower()
        ]
        time_options = ["None"] + cols
        default_time_idx = (
            time_options.index(possible_time[0])
            if possible_time and possible_time[0] in time_options
            else 0
        )

        time_col = st.sidebar.selectbox(
            f"Time column",
            time_options,
            index=default_time_idx,
            key=f"time_col_{i}_{st.session_state.reset_counter}"
        )

        # Death column
        possible_death = [
            c for c in cols
            if (
                "death" in c.lower()
                or "fatal" in c.lower()
                or "killed" in c.lower()
            )
        ]
        death_options = ["None"] + cols
        default_death_idx = (
            death_options.index(possible_death[0])
            if possible_death and possible_death[0] in death_options
            else 0
        )

        death_col = st.sidebar.selectbox(
            f"Deaths/Fatalities column",
            death_options,
            index=default_death_idx,
            key=f"death_col_{i}_{st.session_state.reset_counter}"
        )

        col_maps[file_key] = {
            "lat": None,  # Not needed for GeoJSON
            "lon": None,
            "date": None if date_col == "None" else date_col,
            "time": None if time_col == "None" else time_col,
            "death": None if death_col == "None" else death_col,
        }


acc_raw = read_multiple_accident_files(
    accident_files,
    col_maps=col_maps
)

if acc_raw is None:
    st.error("No valid accident data could be read.")
    st.stop()


roads_raw = prepare_roads(roads_raw)
acc_raw = prepare_accidents(acc_raw)


# ============================================================
# FILTERS
# ============================================================

st.sidebar.header("3. Filters")

available_years = sorted(
    acc_raw["Year_Clean"].dropna().astype(int).unique().tolist()
)

if available_years:
    years = st.sidebar.multiselect(
        "Select years",
        available_years,
        default=available_years,
        key=f"years_{st.session_state.reset_counter}"
    )
else:
    years = []
    st.sidebar.info("No year data available for filtering.")

fatal_filter = st.sidebar.selectbox(
    "Fatality filter",
    ["All", "Fatal", "Non-Fatal"],
    key=f"fatal_filter_{st.session_state.reset_counter}"
)

period_filter = st.sidebar.selectbox(
    "Time filter",
    ["All", "Day", "Night", "Unknown"],
    key=f"period_filter_{st.session_state.reset_counter}"
)


# ============================================================
# PARAMETERS
# ============================================================

st.sidebar.header("4. Analysis Parameters")

projected_epsg = st.sidebar.number_input(
    "Projected CRS EPSG",
    value=32643,
    step=1,
    key=f"projected_epsg_{st.session_state.reset_counter}"
)

seg_len = st.sidebar.number_input(
    "Road segment length in metres",
    value=500,
    step=50,
    key=f"seg_len_{st.session_state.reset_counter}"
)

junction_buffer = st.sidebar.number_input(
    "Junction influence buffer in metres",
    value=250,
    step=50,
    key=f"junction_buffer_{st.session_state.reset_counter}"
)


# ============================================================
# THRESHOLDS
# ============================================================

st.sidebar.header("5. Blackspot Thresholds")

th = {
    "b_acc": st.sidebar.number_input("Blackspot accident count", value=5, key=f"b_acc_{st.session_state.reset_counter}"),
    "b_d": st.sidebar.number_input("Blackspot death count", value=10, key=f"b_d_{st.session_state.reset_counter}"),

    "h_acc": st.sidebar.number_input("High risk accident count", value=4, key=f"h_acc_{st.session_state.reset_counter}"),
    "h_d": st.sidebar.number_input("High risk death count", value=8, key=f"h_d_{st.session_state.reset_counter}"),

    "m_acc": st.sidebar.number_input("Moderate accident count", value=3, key=f"m_acc_{st.session_state.reset_counter}"),
    "m_d": st.sidebar.number_input("Moderate death count", value=6, key=f"m_d_{st.session_state.reset_counter}"),

    "l_acc": st.sidebar.number_input("Low accident count", value=2, key=f"l_acc_{st.session_state.reset_counter}"),
    "l_d": st.sidebar.number_input("Low death count", value=4, key=f"l_d_{st.session_state.reset_counter}"),

    "vl_acc": st.sidebar.number_input("Very low accident count", value=1, key=f"vl_acc_{st.session_state.reset_counter}"),
    "vl_d": st.sidebar.number_input("Very low death count", value=1, key=f"vl_d_{st.session_state.reset_counter}"),
}


# ============================================================
# RUN ANALYSIS
# ============================================================

run_button = st.sidebar.button(
    "▶ Run Analysis",
    key=f"run_button_{st.session_state.reset_counter}"
)

if run_button:
    with st.spinner("Processing uploaded files and computing hotspots..."):
        segments, filtered_acc = compute_hotspots(
            roads=roads_raw,
            accidents=acc_raw,
            projected_epsg=projected_epsg,
            seg_len=seg_len,
            junction_buffer=junction_buffer,
            years=years,
            fatal_filter=fatal_filter,
            period_filter=period_filter,
            th=th
        )

    if segments is not None:
        st.session_state.segments_result = segments
        st.session_state.filtered_acc_result = filtered_acc
        st.session_state.analysis_done = True


if not st.session_state.analysis_done:
    st.warning("Upload files, select columns, then click **Run Analysis**.")
    st.stop()


segments = st.session_state.segments_result
filtered_acc = st.session_state.filtered_acc_result


# ============================================================
# DASHBOARD OUTPUT
# ============================================================

st.success("Analysis completed.")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Filtered accidents", len(filtered_acc))
c2.metric("Total road segments", len(segments))
c3.metric("Blackspots", int((segments["category"] == "Blackspot").sum()))
c4.metric("High Risk", int((segments["category"] == "High Risk").sum()))
c5.metric(
    "Uploaded accident files",
    filtered_acc["source_file"].nunique()
    if "source_file" in filtered_acc.columns
    else len(accident_files)
)


# ============================================================
# MAP
# ============================================================

st.subheader("🗺️ Blackspot Map")

m = make_map(segments)

st_folium(
    m,
    height=700,
    width=None,
    returned_objects=[]
)


# ============================================================
# LEGEND
# ============================================================

st.markdown("### Map Legend")

st.markdown(f"""
<div style="
    background-color: white;
    padding: 15px;
    border: 2px solid grey;
    border-radius: 10px;
    width: 420px;
    font-size: 14px;
">

<b>Categories</b><br><br>

<span style="color:red;">■</span> Blackspot<br>
<span style="color:orange;">■</span> High Risk<br>
<span style="color:gold;">■</span> Moderate<br>
<span style="color:green;">■</span> Low<br>
<span style="color:lightgreen;">■</span> Very Low<br>
<span style="color:blue;">■</span> Safe<br><br>

<b>Thresholds</b><br>
Blackspot: Acc ≥ {th['b_acc']} OR Death ≥ {th['b_d']}<br>
High Risk: Acc ≥ {th['h_acc']} OR Death ≥ {th['h_d']}<br>
Moderate: Acc ≥ {th['m_acc']} OR Death ≥ {th['m_d']}<br>
Low: Acc ≥ {th['l_acc']} OR Death ≥ {th['l_d']}<br>
Very Low: Acc ≥ {th['vl_acc']} OR Death ≥ {th['vl_d']}

</div>
""", unsafe_allow_html=True)


# ============================================================
# DOWNLOAD
# ============================================================

st.subheader("Download Output")

segments_4326 = segments.to_crs(epsg=4326)

st.download_button(
    label="Download Hotspot GeoJSON",
    data=segments_4326.to_json().encode("utf-8"),
    file_name="hotspots.geojson",
    mime="application/geo+json"
)


# ============================================================
# CHARTS
# ============================================================

st.subheader("📊 Trend Charts")

tab1, tab2, tab3, tab4 = st.tabs([
    "Hourly Distribution",
    "Monthly Trend",
    "Day of Month",
    "Accidents by Uploaded File"
])


# ------------------------------------------------------------
# HOURLY CHART
# ------------------------------------------------------------

with tab1:
    if "Hour" in filtered_acc.columns and filtered_acc["Hour"].notna().sum() > 0:
        hourly = (
            filtered_acc
            .dropna(subset=["Hour"])
            .groupby("Hour")
            .size()
            .reset_index(name="Accidents")
        )

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(hourly["Hour"], hourly["Accidents"])
        ax.set_title("Hourly Accident Distribution")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Number of Accidents")
        ax.grid(axis="y", linestyle="--", alpha=0.6)

        st.pyplot(fig)

    else:
        st.warning("No valid time/hour data available.")


# ------------------------------------------------------------
# MONTHLY TREND — JAN TO DEC ORDER
# ------------------------------------------------------------

with tab2:
    if "Date_DT" in filtered_acc.columns and filtered_acc["Date_DT"].notna().sum() > 0:

        temp = filtered_acc.copy()
        temp = temp[temp["Date_DT"].notna()].copy()

        temp["Year"] = temp["Date_DT"].dt.year
        temp["Month"] = temp["Date_DT"].dt.month

        monthly = (
            temp.groupby(["Year", "Month"])
            .size()
            .reset_index(name="Accidents")
        )

        all_months = pd.DataFrame({"Month": range(1, 13)})
        years_sorted = sorted(monthly["Year"].dropna().unique())

        month_labels = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
        ]

        fig, ax = plt.subplots(figsize=(14, 6))

        for y in years_sorted:
            yd = monthly[monthly["Year"] == y][["Month", "Accidents"]]

            yd = all_months.merge(
                yd,
                on="Month",
                how="left"
            ).fillna(0)

            ax.plot(
                yd["Month"],
                yd["Accidents"],
                marker="o",
                linewidth=2,
                label=str(int(y))
            )

        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(month_labels)

        ax.set_title("Monthly Accident Trend by Year")
        ax.set_xlabel("Month")
        ax.set_ylabel("Number of Accidents")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(title="Year")

        st.pyplot(fig)

    else:
        st.warning("No valid date data available.")


# ------------------------------------------------------------
# DAY OF MONTH CHART
# ------------------------------------------------------------

with tab3:
    if "DayOfMonth" in filtered_acc.columns and filtered_acc["DayOfMonth"].notna().sum() > 0:

        daily = (
            filtered_acc
            .dropna(subset=["DayOfMonth"])
            .groupby("DayOfMonth")
            .size()
            .reset_index(name="Accidents")
        )

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.bar(daily["DayOfMonth"], daily["Accidents"])
        ax.set_title("Accidents by Day of Month")
        ax.set_xlabel("Day of Month")
        ax.set_ylabel("Number of Accidents")
        ax.grid(axis="y", linestyle="--", alpha=0.6)

        st.pyplot(fig)

    else:
        st.warning("No valid day-of-month data available.")


# ------------------------------------------------------------
# ACCIDENTS BY UPLOADED FILE
# ------------------------------------------------------------

with tab4:
    if "source_file" in filtered_acc.columns:
        file_counts = (
            filtered_acc
            .groupby("source_file")
            .size()
            .reset_index(name="Accidents")
            .sort_values("Accidents", ascending=False)
        )

        st.dataframe(file_counts, use_container_width=True)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(file_counts["source_file"], file_counts["Accidents"])
        ax.set_title("Accidents by Uploaded File")
        ax.set_xlabel("Uploaded File")
        ax.set_ylabel("Number of Accidents")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", linestyle="--", alpha=0.6)

        st.pyplot(fig)

    else:
        st.warning("Uploaded file source information not available.")
