# -*- coding: utf-8 -*-
"""
Streamlit app to analyze JEOL Analysis Station EDX data (.map / .img / .pts) without the vendor software.

Run:      streamlit run jeol_edx_app.py
Install:  pip install -r requirements.txt
Usage:    Upload .map / .img / .pts files in the sidebar (web version).
          When running on your own computer, choose "Use a local folder" and enter the Analysis Station project folder;
          the app scans the folder automatically (the original data are only read, never modified).
"""
import io
import os
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xraydb
from matplotlib.patches import Rectangle
from rsciio.jeol import file_reader
from scipy.ndimage import gaussian_filter

st.set_page_config(page_title="JEOL EDX viewer", layout="wide")


# ---------------------------------------------------------------- Loading
def scan_folder(root):
    """Scan under root and return {view folder: {'img': [], 'map': [], 'pts': []}}"""
    views = {}
    for dp, _dn, fn in os.walk(root):
        d = {"img": [], "map": [], "pts": []}
        for f in sorted(fn):
            ext = os.path.splitext(f)[1].lower().lstrip(".")
            if ext in d and not f.startswith("."):
                d[ext].append(os.path.join(dp, f))
        if any(d.values()):
            views[dp] = d
    return dict(sorted(views.items()))


@st.cache_data(show_spinner=False)
def load_image(path, mtime):
    """Read .map / .img. The calibration (µm/pixel) is taken from the file header."""
    r = file_reader(path)
    if not r:
        return None
    d = r[0]
    ax = {a["name"]: a for a in d["axes"]}
    om = d["original_metadata"]
    return {
        "name": os.path.basename(path),
        "title": str(d["metadata"]["General"]["title"]).strip(),
        "data": np.asarray(d["data"]),
        "scale": float(ax["x"]["scale"]),  # µm/pixel
        "accv": om.get("Instrument", {}).get("AccV"),
        "mag": om.get("Instrument", {}).get("Mag"),
    }


@st.cache_resource(show_spinner=False)
def load_pts(path, mtime, downsample, cutoff_kv, rebin):
    r = file_reader(
        path,
        downsample=downsample,
        cutoff_at_kV=cutoff_kv,
        rebin_energy=rebin,
        SI_dtype=np.uint16,
    )
    d = r[0]
    ax = {a["name"]: a for a in d["axes"]}
    e = ax["Energy"]
    energy = e["offset"] + e["scale"] * np.arange(e["size"])
    return {
        "data": np.asarray(d["data"]),  # (y, x, E)
        "energy": energy,
        "scale": float(ax["x"]["scale"]),
    }


# ---------------------------------------------------------------- Element selection / quantification
# Periodic-table layout (18 columns). H-Be are normally not detectable by EDS, so they cannot be selected.
PT_ROWS = [
    ["H"] + [""] * 16 + ["He"],
    ["Li", "Be"] + [""] * 10 + ["B", "C", "N", "O", "F", "Ne"],
    ["Na", "Mg"] + [""] * 10 + ["Al", "Si", "P", "S", "Cl", "Ar"],
    ["K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr"],
    ["Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe"],
    ["Cs", "Ba", ""] + ["Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn"],
    ["Fr", "Ra"] + [""] * 16,
    [""] * 2 + ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"] + [""],
    [""] * 2 + ["Ac", "Th", "Pa", "U"] + [""] * 12,
]
FAMILY_LINE = {"K": "Ka1", "L": "La1", "M": "Ma"}  # Representative line of each series
FAMILY_BETA = {"K": "Kb1", "L": "Lb1"}  # Strongest β line of each series (K: Kβ1, L: Lβ1; M has none), or None
OVERLAY_COLORS = {
    "Red": (1.0, 0.0, 0.0), "Green": (0.0, 1.0, 0.0), "Blue": (0.2, 0.3, 1.0), "Yellow": (1.0, 1.0, 0.0),
    "Magenta": (1.0, 0.0, 1.0), "Cyan": (0.0, 1.0, 1.0), "Orange": (1.0, 0.5, 0.0), "White": (1.0, 1.0, 1.0),
}
OVERLAY_COLOR_NAMES = list(OVERLAY_COLORS)
ELEMENT_OPTIONS = [sy for rw in PT_ROWS for sy in rw if sy and xraydb.atomic_number(sy) >= 5]


def line_energy(sym, fam):
    """Energy (keV) of the representative line from XrayDB (Elam, Ravel & Sieber tables); None if unavailable"""
    try:
        ln = xraydb.xray_lines(sym).get(FAMILY_LINE[fam])
    except Exception:  # noqa: BLE001
        return None
    return None if ln is None else ln.energy / 1000.0


def default_family(sym):
    """K if the K-alpha energy is 12 keV or less; otherwise L; otherwise M"""
    for fam in ("K", "L", "M"):
        e = line_energy(sym, fam)
        if e is not None and 0.15 <= e <= 12.0:
            return fam
    return "K"


def fwhm_kev(e_kev, fwhm_mn_ev):
    """Detector energy resolution FWHM(E) [keV]: FWHM^2 = FWHM_Mn^2 + 2.5(E - E_MnKa), with E in eV"""
    v = fwhm_mn_ev**2 + 2.5 * (e_kev * 1000.0 - 5898.0)
    return float(np.sqrt(max(v, (0.5 * fwhm_mn_ev) ** 2))) / 1000.0


def band(a, energy, lo, hi):
    k = (energy >= lo) & (energy < hi)
    return a[..., k].sum(axis=-1, dtype=np.float64), int(k.sum())


def net_counts(a, energy, row, bg_on, bg_ratio):
    """Return net counts, background and gross counts in the window (the last axis of a is energy)"""
    w = bg_ratio * row["fwhm"]
    has_b = bool(row.get("beta"))
    ga, ba = _band_net(a, energy, row["lo"], row["hi"], bg_on, w, [(row["blo"], row["bhi"])] if has_b else [])
    gross, bg = ga, ba
    if has_b:
        gb, bb = _band_net(a, energy, row["blo"], row["bhi"], bg_on, w, [(row["lo"], row["hi"])])
        gross, bg = ga + gb, ba + bb
    return gross - bg, bg, gross


def beta_energy(sym, fam):
    """Strongest β line of each series (K: Kβ1, L: Lβ1; M has none), or None"""
    nm = FAMILY_BETA.get(fam)
    if nm is None:
        return None
    try:
        ln = xraydb.xray_lines(sym).get(nm)
    except Exception:  # noqa: BLE001
        return None
    return None if ln is None else ln.energy / 1000.0


def _bg_sides(lo, hi, w, excl):
    """Background window(s) of a peak window: (left, right); parts overlapping other peak windows (excl) are cut off. A side narrower than 25% of w is dropped (None)."""
    l0, l1, r0, r1 = lo - w, lo, hi, hi + w
    for xl, xh in excl:
        if xh <= lo:
            l0 = max(l0, xh)
        elif xl >= hi:
            r1 = min(r1, xl)
    left = (l0, l1) if (l1 - l0) >= 0.25 * w else None
    right = (r0, r1) if (r1 - r0) >= 0.25 * w else None
    return left, right


def _band_net(a, energy, lo, hi, bg_on, w, excl=()):
    """Gross counts and background of one window; excl lists other peak windows that the background must avoid"""
    gross, n = band(a, energy, lo, hi)
    if not bg_on:
        return gross, np.zeros_like(gross)
    means = []
    for side in _bg_sides(lo, hi, w, excl):
        if side is not None:
            sm, ns = band(a, energy, side[0], side[1])
            means.append(sm / max(ns, 1))
    if not means:
        return gross, np.zeros_like(gross)
    return gross, sum(means) / len(means) * n


def row_windows(r):
    """[(lo, hi, label)] of the windows of one element row (alpha, and beta if used)"""
    w = [(r["lo"], r["hi"], r["fam"] + "α")]
    if r.get("beta"):
        w.append((r["blo"], r["bhi"], r["fam"] + "β"))
    return w


@st.cache_data(show_spinner=False)
def all_xray_lines():
    """List the characteristic X-ray lines of all elements (Z = 4-92) from XrayDB"""
    rows = []
    for z in range(4, 93):
        sym = xraydb.atomic_symbol(z)
        try:
            lines = xraydb.xray_lines(sym)
        except Exception:  # noqa: BLE001
            continue
        for name, ln in lines.items():
            rows.append((sym, z, name, ln.initial_level[0], ln.energy / 1000.0, float(ln.intensity)))
    return pd.DataFrame(rows, columns=["Element", "Z", "Line", "Series", "Energy (keV)", "Rel. intensity"])


def find_lines(e_kev, tol_ev, min_int):
    df = all_xray_lines()
    d = (df["Energy (keV)"] - e_kev) * 1000.0
    out = df[(d.abs() <= tol_ev) & (df["Rel. intensity"] >= min_int)].copy()
    out["Diff (eV)"] = d[out.index]
    return out.reindex(out["Diff (eV)"].abs().sort_values().index).reset_index(drop=True)


def _sync(src, dst):
    """Copy the value of one slider to the other (used as an on_change callback)"""
    st.session_state[dst] = st.session_state[src]


# ---------------------------------------------------------------- Plotting
def nice_bar(scale_um, width_px):
    """Return a scale-bar length (µm) close to 20% of the image width"""
    target = scale_um * width_px * 0.2
    for v in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]:
        if v >= target:
            return v
    return 1000


def add_scalebar(ax, scale_um, shape):
    h, w = shape[:2]
    L = nice_bar(scale_um, w)
    px = L / scale_um
    label = f"{L * 1000:g} nm" if L < 1 else f"{L:g} µm"
    x0, y0 = w * 0.05, h * 0.93
    ax.plot([x0, x0 + px], [y0, y0], color="white", lw=3, solid_capstyle="butt")
    ax.text(x0 + px / 2, y0 - h * 0.015, label, color="white", ha="center", va="bottom", fontsize=9)


def fig_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    return buf.getvalue()


def norm_img(a, lo, hi):
    a = a.astype(float)
    vmin, vmax = np.percentile(a, [lo, hi])
    if vmax <= vmin:
        vmax = vmin + 1
    return np.clip((a - vmin) / (vmax - vmin), 0, 1)


def show_grid(items, cmap, lo, hi, sigma, ncols, scalebar):
    n = len(items)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.4 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, it in zip(axes.ravel(), items):
        a = it["data"].astype(float)
        if sigma > 0:
            a = gaussian_filter(a, sigma)
        ax.imshow(norm_img(a, lo, hi), cmap=cmap, vmin=0, vmax=1)
        ax.set_title(it["title"], fontsize=11)
        if scalebar:
            add_scalebar(ax, it["scale"], a.shape)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- UI
st.title("JEOL EDX viewer (.map / .pts analysis)")

with st.expander("Element identification (search candidates by energy)", expanded=False):
    st.caption("Enter a peak energy and a tolerance (±) to list elements with characteristic X-ray lines in that range. "
               "No data needs to be loaded.")
    i1, i2, i3 = st.columns(3)
    id_e = i1.number_input("Energy (keV)", 0.1, 40.0, 6.40, 0.01, format="%.3f", key="id_e")
    id_tol = i2.number_input("Tolerance ± (eV)", 1, 500, 50, 5, key="id_tol", help="The FWHM of an SDD is typically around 130 eV.")
    id_min = i3.slider("Minimum relative intensity", 0.0, 1.0, 0.02, 0.01, key="id_min",
                       help="Exclude weak lines (relative intensity within each series). Set 0 to show all lines.")
    hits = find_lines(id_e, id_tol, id_min)
    if hits.empty:
        st.info("No characteristic X-ray lines in this range. Widen the tolerance or lower the minimum intensity.")
    else:
        st.dataframe(
            hits[["Element", "Line", "Series", "Energy (keV)", "Diff (eV)", "Rel. intensity"]].style.format(
                {"Energy (keV)": "{:.4f}", "Diff (eV)": "{:+.1f}", "Rel. intensity": "{:.3f}"}
            ),
            hide_index=True,
        )
        st.caption("Do not rely on a single peak: also check other lines of the same element (e.g. the Kα/Kβ intensity ratio). "
                   "Also watch for detector artifacts (Si escape peaks, sum peaks) and signals from the specimen holder or grid.")

with st.sidebar:
    st.header("Data")
    mode = st.radio("Data input", ["Upload files", "Use a local folder"])
    ups = []
    if mode == "Upload files":
        ups = st.file_uploader(
            "Select .map / .img / .pts files (copied from an Analysis Station project)",
            type=["map", "img", "pts"],
            accept_multiple_files=True,
        )
        st.caption("On the web version, uploaded data are processed on the server. For unpublished or confidential data, run the app locally.")
        root = ""
        if ups:
            key = tuple((u.name, u.size) for u in ups)
            if st.session_state.get("up_key") != key:
                tmp = tempfile.mkdtemp(prefix="jeoledx_")
                for u in ups:
                    with open(os.path.join(tmp, os.path.basename(u.name)), "wb") as fh:
                        fh.write(u.getbuffer())
                st.session_state["up_key"] = key
                st.session_state["up_dir"] = tmp
            root = st.session_state["up_dir"]
    else:
        root = st.text_input(
            "Project folder (the folder containing the .ASW file)",
            value=st.session_state.get("root", ""),
            placeholder="/xxxx/xxx/",
        )
        root = os.path.expanduser(root.strip().strip('"').strip("'"))
        st.session_state["root"] = root
        st.caption("Files in the folder are only read, never modified or deleted. (Available only when the app runs on your own computer.)")

if not root or not os.path.isdir(root):
    st.info("Select data files (.map / .img / .pts) in the sidebar, or enter a folder path.")
    st.stop()

views = scan_folder(root)
if not views:
    st.warning("No .map / .img / .pts files found in this folder.")
    st.stop()

with st.sidebar:
    vkeys = list(views.keys())
    vsel = st.selectbox(
        "Field of view (folder)", vkeys, format_func=lambda p: os.path.relpath(p, root) if p != root else "."
    )
view = views[vsel]
st.caption(f"{len(view['map'])} maps / {len(view['img'])} images / {len(view['pts'])} pts")

tab_map, tab_spec = st.tabs(["Element maps (.map)", "Spectrum / ROI / window maps (.pts)"])

# ------------------------------------------------------------ Element maps
with tab_map:
    if not view["map"]:
        st.info("No .map files in this field of view.")
    else:
        maps = [load_image(p, os.path.getmtime(p)) for p in view["map"]]
        maps = [m for m in maps if m is not None]
        imgs = [load_image(p, os.path.getmtime(p)) for p in view["img"]]
        imgs = [m for m in imgs if m is not None]
        items = imgs + maps

        c1, c2, c3, c4, c5 = st.columns(5)
        cmap = c1.selectbox("Colormap", ["gray", "viridis", "inferno", "magma", "hot", "jet"], index=0)
        lo = c2.slider("Lower percentile", 0.0, 50.0, 0.0, 0.5)
        hi = c3.slider("Upper percentile", 50.0, 100.0, 99.5, 0.5)
        if "sigma_top" not in st.session_state:
            st.session_state["sigma_top"] = 1.0
        if "sigma_rgb" not in st.session_state:
            st.session_state["sigma_rgb"] = st.session_state["sigma_top"]
        sigma = c4.slider(
            "Smoothing σ (pixel)", 0.0, 5.0, step=0.5, key="sigma_top",
            on_change=_sync, args=("sigma_top", "sigma_rgb"),
            help="Linked to the smoothing slider in the RGB composite section.",
        )
        ncols = c5.slider("Columns", 1, 6, 4)
        scalebar = st.checkbox("Scale bar", value=True)

        names = [f"{m['title']} ({m['name']})" for m in items]
        chosen = st.multiselect("Maps to display", names, default=names)
        sel = [m for m, n in zip(items, names) if n in chosen]
        if sel:
            fig = show_grid(sel, cmap, lo, hi, sigma, ncols, scalebar)
            st.pyplot(fig)
            st.download_button("Save grid image (PNG)", fig_bytes(fig), "edx_maps.png", "image/png")
            plt.close(fig)

            m0 = sel[0]
            st.caption(
                f"Accelerating voltage {m0['accv']} kV / magnification {m0['mag']} / {m0['scale'] * 1000:.2f} nm/pixel / "
                f"{m0['data'].shape[1]}×{m0['data'].shape[0]} px"
            )
            buf = io.BytesIO()
            np.savez_compressed(buf, **{f"{m['title']}": m["data"] for m in sel})
            st.download_button("Save numerical data (.npz)", buf.getvalue(), "edx_maps.npz")

        st.subheader("RGB composite")
        only = [m for m in maps]
        if len(only) >= 2:
            opts = ["None"] + [m["title"] for m in only]
            r, g, b = st.columns(3)
            rs = r.selectbox("R", opts, index=1 if len(opts) > 1 else 0)
            gs = g.selectbox("G", opts, index=2 if len(opts) > 2 else 0)
            bs = b.selectbox("B", opts, index=3 if len(opts) > 3 else 0)
            t1, t2, t3 = st.columns(3)
            t1.slider(
                "Smoothing σ (pixel)", 0.0, 5.0, step=0.5, key="sigma_rgb",
                on_change=_sync, args=("sigma_rgb", "sigma_top"),
            )
            bright = t2.slider("Brightness", -0.5, 0.5, 0.0, 0.05, key="rgb_bright")
            contrast = t3.slider("Contrast", 0.2, 3.0, 1.0, 0.05, key="rgb_contrast",
                                 help="1.0 is the original. Larger values increase the difference between light and dark (pivot at mid-gray).")
            ref = only[0]["data"].shape
            rgb = np.zeros(ref + (3,))
            for k, s in enumerate([rs, gs, bs]):
                if s != "None":
                    d = next(m for m in only if m["title"] == s)["data"].astype(float)
                    if sigma > 0:
                        d = gaussian_filter(d, sigma)
                    rgb[..., k] = norm_img(d, lo, hi)
            rgb = np.clip((rgb - 0.5) * contrast + 0.5 + bright, 0.0, 1.0)
            fig2, ax2 = plt.subplots(figsize=(5, 5))
            ax2.imshow(rgb)
            ax2.axis("off")
            ax2.set_title(f"R:{rs}  G:{gs}  B:{bs}", fontsize=11)
            if scalebar:
                add_scalebar(ax2, only[0]["scale"], ref)
            st.pyplot(fig2)
            st.download_button("Save RGB image (PNG)", fig_bytes(fig2), "edx_rgb.png", "image/png")
            plt.close(fig2)

# ------------------------------------------------------------ Spectrum
with tab_spec:
    if not view["pts"]:
        st.info("No .pts files in this field of view. (With a .pts file you can extract spectra, define ROIs and make window maps.)")
    else:
        st.caption(
            "Note: .pts files are large, so the amount of data loaded is reduced by downsampling and an energy upper limit. "
            "Example: 512x512x4096 ch with ds=4 and 20 keV gives about 128x128x2000 ch."
        )
        p1, p2, p3, p4 = st.columns(4)
        pfile = p1.selectbox("pts file", view["pts"], format_func=os.path.basename)
        ds = p2.selectbox("Spatial downsampling", [1, 2, 4, 8], index=2)
        cutoff = p3.number_input("Energy upper limit (keV)", 2.0, 40.0, 20.0, 1.0)
        rebin = p4.selectbox("Energy rebinning", [1, 2, 4], index=0)

        if not st.button("Load pts (may take a while the first time)") and "pts_loaded" not in st.session_state:
            st.stop()
        st.session_state["pts_loaded"] = True

        try:
            with st.spinner("Loading..."):
                S = load_pts(pfile, os.path.getmtime(pfile), ds, float(cutoff), rebin)
        except Exception as e:  # noqa: BLE001
            st.error(f"Failed to load: {e}\n\nIncrease the downsampling or lower the energy upper limit and try again.")
            st.stop()

        data, energy = S["data"], S["energy"]
        H, W, _ = data.shape
        st.write(f"Data shape: {W}x{H} px x {len(energy)} ch ({energy[0]:.2f} to {energy[-1]:.2f} keV)")

        # Reference image
        ref_img = None
        for p in view["img"]:
            im = load_image(p, os.path.getmtime(p))
            if im is not None:
                ref_img = im["data"]
                break
        ref = ref_img if ref_img is not None else data.sum(axis=2)

        st.subheader("ROI spectrum")
        s1, s2 = st.columns(2)
        xr = s1.slider("x range (pixel)", 0, W, (0, W))
        yr = s2.slider("y range (pixel)", 0, H, (0, H))
        sub = data[yr[0]:yr[1], xr[0]:xr[1]]
        if sub.size == 0:
            st.warning("The ROI is empty.")
            st.stop()
        spec = sub.sum(axis=(0, 1)).astype(float)

        e1, e2, e3 = st.columns(3)
        elems = e1.multiselect("Show element lines (K-alpha / L-alpha, approximate)", ELEMENT_OPTIONS, default=[])
        logy = e2.checkbox("Log y-axis", value=False)
        emax = e3.slider("Display upper limit (keV)", 1.0, float(energy[-1]), min(12.0, float(energy[-1])))
        ypct0 = st.slider(
            "Y-axis upper limit (% of the largest peak)", 0.5, 100.0, 100.0, 0.5, format="%.1f%%", key="ypct_roi",
            help="Lower the value to enlarge small peaks. The zero peak (below 0.15 keV) is excluded when finding the maximum.",
        )

        cA, cB = st.columns([1, 2])
        with cA:
            fa, aa = plt.subplots(figsize=(4, 4))
            aa.imshow(ref, cmap="gray")
            f = ref.shape[1] / W
            aa.add_patch(Rectangle((xr[0] * f, yr[0] * f), (xr[1] - xr[0]) * f, (yr[1] - yr[0]) * f,
                                   fill=False, ec="red", lw=2))
            aa.axis("off")
            st.pyplot(fa)
            plt.close(fa)
        with cB:
            fs, asp = plt.subplots(figsize=(8, 4))
            asp.plot(energy, spec, lw=0.8, color="k")
            asp.set_xlim(0, emax)
            view0 = spec[(energy >= 0.15) & (energy <= emax)]
            ref0 = float(view0.max()) if view0.size and view0.max() > 0 else 1.0
            ytop0 = max(ref0 * ypct0 / 100.0 * 1.05, 2.0)
            if logy:
                asp.set_yscale("log")
                asp.set_ylim(1, ytop0)
            else:
                asp.set_ylim(0, ytop0)
            asp.set_xlabel("Energy (keV)")
            asp.set_ylabel("Counts")
            top = asp.get_ylim()[1]
            for el in elems:
                fam_ = default_family(el)
                ea = line_energy(el, fam_)
                if ea is None:
                    continue
                asp.axvline(ea, color="tab:red", lw=0.7, ls="--")
                asp.text(ea, top, f" {el} {fam_}α", rotation=90, va="top", fontsize=8, color="tab:red")
                eb_ = beta_energy(el, fam_)
                if eb_ is not None:
                    asp.axvline(eb_, color="tab:orange", lw=0.7, ls=":")
                    asp.text(eb_, top, f" {el} {fam_}β", rotation=90, va="top", fontsize=8, color="tab:orange")
            st.pyplot(fs)
            plt.close(fs)
        buf = io.StringIO()
        buf.write("energy_keV,counts\n")
        for e, c in zip(energy, spec):
            buf.write(f"{e:.4f},{c:.0f}\n")
        st.download_button("Save ROI spectrum (CSV)", buf.getvalue(), "roi_spectrum.csv", "text/csv")

        # ------------------------------------------------------------ Element-selection maps and quantification
        st.divider()
        st.header("Element-selection maps and quantification")
        st.caption(
            "Select elements from the periodic table: maps are made with a window around the characteristic X-ray energy (center ± n×FWHM), "
            "and quantification uses the ROI spectrum above. X-ray energies are taken from XrayDB (Elam, Ravel & Sieber tables). "
            "(EDS uses characteristic X-ray energies, not binding energies.)"
        )
        with st.expander("Select elements from the periodic table", expanded=True):
            for row_syms in PT_ROWS:
                cols = st.columns(18)
                for ci, sym in enumerate(row_syms):
                    if sym:
                        cols[ci].checkbox(sym, key=f"el_{sym}", disabled=xraydb.atomic_number(sym) < 5)
        selected = [sy for rw in PT_ROWS for sy in rw if sy and st.session_state.get(f"el_{sy}")]

        if not selected:
            st.info("Select elements in the periodic table.")
        else:
            base = pd.DataFrame(
                [{"Element": sy, "Series": default_family(sy), "k-factor": 1.0, "Include β": True} for sy in selected]
            )
            st.write("Per-element settings (Series = group of X-ray lines to use, k-factor = sensitivity factor for quantification)")
            edited = st.data_editor(
                base,
                key="ed_" + ",".join(selected),
                hide_index=True,
                disabled=["Element"],
                column_config={
                    "Series": st.column_config.SelectboxColumn(options=["K", "L", "M"]),
                    "k-factor": st.column_config.NumberColumn(min_value=0.0, format="%.3f"),
                    "Include β": st.column_config.CheckboxColumn(),
                },
            )
            st.caption("'Include β' adds the Kβ (or Lβ) window to the counts. Keep the k-factors consistent with this choice (α only or α+β). If the β window overlaps the α window, β is not used.")

            q1, q2, q3, q4 = st.columns(4)
            res = q1.number_input("Detector resolution FWHM@Mn Kα (eV)", 100, 250, 130, help="Instrument specification; it sets the window width.")
            nfw = q2.slider("Window width ± n×FWHM", 0.5, 2.0, 1.0, 0.1, help="±1×FWHM contains about 96% of the peak area.")
            bg_on = q3.selectbox("Background", ["Linear interpolation from side windows", "None"]) != "None"
            bg_ratio = q4.slider("BG window width (×FWHM)", 0.5, 2.0, 1.0, 0.25)
            ypct = st.slider(
                "Spectrum y-axis upper limit (% of the largest peak)", 0.5, 100.0, 100.0, 0.5, format="%.1f%%",
                help="Lower the value to enlarge small peaks. The zero peak (below 0.15 keV) is excluded when finding the maximum.",
            )

            rows = []
            msgs = []
            for _, r in edited.iterrows():
                sy, fam = r["Element"], r["Series"]
                e0 = line_energy(sy, fam)
                if e0 is None:
                    msgs.append(f"{sy}: no data for the {fam} line.")
                    continue
                f = fwhm_kev(e0, res)
                lo, hi = e0 - nfw * f, e0 + nfw * f
                w_bg = bg_ratio * f if bg_on else 0.0
                if lo - w_bg < energy[0] or hi + w_bg > energy[-1]:
                    msgs.append(f"{sy} {fam} ({e0:.2f} keV) is outside the loaded energy range. Check the upper limit and downsampling.")
                    continue
                eb, blo, bhi = None, None, None
                if bool(r["Include β"]):
                    eb = beta_energy(sy, fam)
                if eb is not None:
                    fb = fwhm_kev(eb, res)
                    blo, bhi = eb - nfw * fb, eb + nfw * fb
                    if blo < hi:
                        msgs.append(f"{sy}: the {fam}β window overlaps the {fam}α window (light element), so β is not used.")
                        eb = None
                    elif bhi + w_bg > energy[-1]:
                        msgs.append(f"{sy}: the {fam}β line ({eb:.2f} keV) is outside the loaded energy range, so β is not used.")
                        eb = None
                rows.append(
                    dict(sym=sy, fam=fam, E=e0, fwhm=f, lo=lo, hi=hi, k=float(r["k-factor"]), A=xraydb.atomic_mass(sy),
                         beta=eb is not None, bE=eb, blo=blo if eb is not None else None, bhi=bhi if eb is not None else None)
                )
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    a, b = rows[i], rows[j]
                    for alo, ahi, al in row_windows(a):
                        for blo_, bhi_, bl in row_windows(b):
                            if alo < bhi_ and blo_ < ahi:
                                msgs.append(
                                    f"The windows of {a['sym']} {al} and {b['sym']} {bl} overlap (peak overlap). "
                                    "Narrow the window or choose a different series."
                                )
            if not rows:
                for m_ in msgs:
                    st.warning(m_)

            if rows:
                # --- Check spectrum and windows
                auto_hi = round(min(float(energy[-1]), max(r_["hi"] for r_ in rows) + 2.0), 1)
                x_lo, x_hi = st.slider(
                    "Displayed energy range (keV)", 0.0, float(round(energy[-1], 1)), (0.0, float(auto_hi)), 0.1,
                    help="The initial range is set automatically from the selected elements. Narrowing the range also rescales the y-axis to the largest peak in it.",
                )
                if x_hi <= x_lo:
                    x_hi = x_lo + 0.5
                fq, aq = plt.subplots(figsize=(9, 3.6))
                aq.plot(energy, spec, lw=0.8, color="k")
                in_view = spec[(energy >= max(x_lo, 0.15)) & (energy <= x_hi)]
                ref_max = float(in_view.max()) if in_view.size and in_view.max() > 0 else 1.0
                aq.set_ylim(0, ref_max * ypct / 100.0 * 1.05)
                for r_ in rows:
                    wins = [("tab:green", r_["lo"], r_["hi"], r_["E"], f"{r_['fam']}α", [(r_["blo"], r_["bhi"])] if r_["beta"] else [])]
                    if r_["beta"]:
                        wins.append(("tab:orange", r_["blo"], r_["bhi"], r_["bE"], f"{r_['fam']}β", [(r_["lo"], r_["hi"])]))
                    for col_, lo_, hi_, e_, nm_, ex_ in wins:
                        aq.axvspan(lo_, hi_, color=col_, alpha=0.3)
                        if bg_on:
                            for side in _bg_sides(lo_, hi_, bg_ratio * r_["fwhm"], ex_):
                                if side is not None:
                                    aq.axvspan(side[0], side[1], color="tab:gray", alpha=0.25)
                        aq.text(e_, aq.get_ylim()[1], f" {r_['sym']} {nm_}", rotation=90, va="top", fontsize=8)
                aq.set_xlim(x_lo, x_hi)
                aq.set_xlabel("Energy (keV)")
                aq.set_ylabel("Counts (ROI)")
                aq.set_title("green: Kα/Lα window / orange: Kβ/Lβ window / gray: background windows (ROI spectrum)", fontsize=10)
                st.pyplot(fq)
                plt.close(fq)
                for m_ in msgs:
                    st.warning(m_)

                # --- Quantification (Cliff-Lorimer thin-film approximation)
                qrows = []
                for r_ in rows:
                    net, bg, gross = net_counts(spec, energy, r_, bg_on, bg_ratio)
                    net_c = max(float(net), 0.0)
                    err = float(np.sqrt(max(gross, 0.0) + max(bg, 0.0)))
                    qrows.append(
                        {
                            "Element": r_["sym"], "Line": r_["fam"] + "α" + ("+" + r_["fam"] + "β" if r_["beta"] else ""),
                            "Center (keV)": round(r_["E"], 3), "Window (keV)": f"{r_['lo']:.3f}–{r_['hi']:.3f}" + (f" + {r_['blo']:.3f}–{r_['bhi']:.3f}" if r_["beta"] else ""),
                            "Gross": float(gross), "BG": float(bg), "Net": float(net),
                            "Net error (%)": (100 * err / net_c) if net_c > 0 else np.nan,
                            "k-factor": r_["k"], "_w": r_["k"] * net_c, "_A": r_["A"],
                        }
                    )
                tot_w = sum(q["_w"] for q in qrows)
                for q in qrows:
                    q["wt%"] = 100 * q["_w"] / tot_w if tot_w > 0 else np.nan
                tot_n = sum((q["wt%"] / q["_A"]) for q in qrows if tot_w > 0)
                for q in qrows:
                    q["at%"] = 100 * (q["wt%"] / q["_A"]) / tot_n if tot_w > 0 and tot_n > 0 else np.nan
                qdf = pd.DataFrame(qrows).drop(columns=["_w", "_A"])
                st.subheader("Quantification (selected ROI)")
                st.dataframe(
                    qdf.style.format(
                        {"Gross": "{:.0f}", "BG": "{:.0f}", "Net": "{:.0f}", "Net error (%)": "{:.1f}",
                         "k-factor": "{:.3f}", "wt%": "{:.2f}", "at%": "{:.2f}"}
                    ),
                    hide_index=True,
                )
                st.caption(
                    "Cliff-Lorimer thin-film approximation (C_i ∝ k_i·I_i, normalized so that the selected elements total 100%). "
                    "The default k-factor is 1.0, so the result is close to an intensity ratio. Enter k-factors for your instrument and conditions. "
                    "Absorption correction, fluorescence correction and specimen thickness are not included. Errors are counting-statistics estimates only."
                )
                st.download_button("Save quantification (CSV)", qdf.to_csv(index=False), "quantification.csv", "text/csv")

                # --- Element maps (net counts)
                st.subheader("Element maps (net counts in the window)")
                m1, m2, m3 = st.columns(3)
                mcmap = m1.selectbox("Colormap  ", ["inferno", "viridis", "gray", "hot", "magma"], key="mc")
                msig = m2.slider("Smoothing σ ", 0.0, 5.0, 1.0, 0.5, key="ms")
                mcols = m3.slider("Columns ", 1, 6, 3, key="mn")
                items = []
                for r_ in rows:
                    net, _bg, _g = net_counts(data, energy, r_, bg_on, bg_ratio)
                    items.append(
                        {"data": np.clip(net, 0, None), "scale": S["scale"],
                         "title": f"{r_['sym']} {r_['fam']}α" + ("+β" if r_["beta"] else "") + f" ({r_['E']:.2f} keV)"}
                    )
                figm = show_grid(items, mcmap, 0.0, 99.5, msig, mcols, True)
                st.pyplot(figm)
                st.download_button("Save element maps (PNG)", fig_bytes(figm), "selected_element_maps.png", "image/png")
                plt.close(figm)

                # --- Color overlay of the selected elements (up to 5)
                st.subheader("Color overlay (up to 5 elements)")
                if len(items) < 2:
                    st.info("Select two or more elements in the periodic table to overlay them.")
                else:
                    titles = [it["title"] for it in items]
                    ov_sel = st.multiselect(
                        "Elements to overlay (max 5)", titles, default=titles[: min(3, len(titles))],
                        max_selections=5, key="ov_sel",
                        help="Each element is normalized separately and drawn in its own color; the colors are added where elements overlap.",
                    )
                    if len(ov_sel) < 1:
                        st.info("Choose at least one element.")
                    else:
                        cc = st.columns(len(ov_sel))
                        ov_cols = []
                        for ci_, t_ in enumerate(ov_sel):
                            ov_cols.append(cc[ci_].selectbox(
                                t_.split(" (")[0], OVERLAY_COLOR_NAMES, index=ci_ % len(OVERLAY_COLOR_NAMES), key=f"ov_col_{t_}"
                            ))
                        o1, o2, o3, o4 = st.columns(4)
                        ov_sig = o1.slider("Smoothing σ (pixel)", 0.0, 5.0, 1.0, 0.5, key="ov_sig")
                        ov_hi = o2.slider("Upper percentile", 90.0, 100.0, 99.5, 0.1, key="ov_hi",
                                          help="Counts above this percentile are shown at full brightness.")
                        ov_br = o3.slider("Brightness", -0.5, 0.5, 0.0, 0.05, key="ov_br")
                        ov_ct = o4.slider("Contrast", 0.2, 3.0, 1.0, 0.05, key="ov_ct")
                        ref_shape = items[0]["data"].shape
                        comp = np.zeros(ref_shape + (3,))
                        for t_, cn_ in zip(ov_sel, ov_cols):
                            d_ = next(it for it in items if it["title"] == t_)["data"].astype(float)
                            if ov_sig > 0:
                                d_ = gaussian_filter(d_, ov_sig)
                            comp += norm_img(d_, 0, ov_hi)[..., None] * np.array(OVERLAY_COLORS[cn_])
                        comp = np.clip(comp, 0.0, 1.0)
                        comp = np.clip((comp - 0.5) * ov_ct + 0.5 + ov_br, 0.0, 1.0)
                        fo, ao = plt.subplots(figsize=(5.5, 5.5))
                        ao.imshow(comp)
                        ao.axis("off")
                        add_scalebar(ao, S["scale"], ref_shape)
                        ao.set_title("overlay", fontsize=11)
                        for li_, (t_, cn_) in enumerate(zip(ov_sel, ov_cols)):
                            ao.text(0.01, 0.99 - 0.055 * li_, t_.split(" (")[0], transform=ao.transAxes, va="top", fontsize=10,
                                    color=OVERLAY_COLORS[cn_],
                                    bbox=dict(facecolor="black", alpha=0.55, pad=1.5, edgecolor="none"))
                        st.pyplot(fo)
                        st.download_button("Save overlay (PNG)", fig_bytes(fo), "edx_overlay.png", "image/png")
                        plt.close(fo)

        st.divider()
        st.subheader("Manual energy-window map")
        w1, w2, w3 = st.columns(3)
        win = w1.slider("Energy window (keV)", 0.0, float(energy[-1]), (6.2, 6.6), step=0.01)
        wcmap = w2.selectbox("Colormap ", ["inferno", "viridis", "gray", "hot", "magma"], key="wc")
        wsig = w3.slider("Smoothing σ", 0.0, 5.0, 1.0, 0.5, key="ws")
        k = (energy >= win[0]) & (energy <= win[1])
        wmap = data[:, :, k].sum(axis=2).astype(float)
        if wsig > 0:
            wmap = gaussian_filter(wmap, wsig)
        fw, aw = plt.subplots(figsize=(5, 5))
        aw.imshow(norm_img(wmap, 0, 99.5), cmap=wcmap)
        aw.axis("off")
        aw.set_title(f"{win[0]:.2f}–{win[1]:.2f} keV", fontsize=11)
        add_scalebar(aw, S["scale"], wmap.shape)
        st.pyplot(fw)
        st.download_button("Save window map (PNG)", fig_bytes(fw), "window_map.png", "image/png")
        plt.close(fw)
