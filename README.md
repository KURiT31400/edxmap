# JEOL EDX viewer

A Streamlit app for analyzing EDX data (`.map`, `.img`, `.pts`) acquired with JEOL Analysis Station (JED-2300 series) **without the vendor software**.

## Features
- **Element maps (.map)**: overview of all maps, contrast and smoothing controls, scale bar, RGB composite (with brightness / contrast), PNG / npz export
- **Spectra (.pts)**: ROI spectrum, element-line markers, adjustable energy range and y-axis, CSV export
- **Element-selection maps and quantification**: pick elements from a periodic table; maps are made with an energy window of center ± n×FWHM, background-subtracted, and quantified with the Cliff-Lorimer thin-film method (editable k-factors)
- **Element identification**: enter an energy and a tolerance (± eV) to list candidate elements and lines
- **Manual energy-window maps** from .pts

Files are read with [RosettaSciIO](https://hyperspy.org/rosettasciio/supported_formats/jeol.html). Characteristic X-ray energies come from [XrayDB](https://xraypy.github.io/XrayDB/) (Elam, Ravel & Sieber tables).

## Usage
### Web (Streamlit Community Cloud)
Public URL: (add after deployment)

Upload the `.map` / `.img` / `.pts` files from your Analysis Station project folder.
**Do not upload unpublished or confidential data** (e.g. contract measurements). Run the app locally for such data.

### Local
```bash
git clone <this repository URL>
cd <repository name>
python -m venv .venv && source .venv/bin/activate   # Python 3.12 recommended
pip install -r requirements.txt
python -m streamlit run jeol_edx_app.py
```
In the sidebar, choose "Use a local folder" and enter the project folder (the one containing the `.ASW` file). Files are only read, never modified.

## Notes
- `.pts` files are large, so the app reduces the amount of data with spatial downsampling and an energy upper limit.
- `sparse` (needed to read `.pts`) depends on `numba`. If installation fails on Python 3.13 or newer, use Python 3.12.
- **Quantification**: Cliff-Lorimer thin-film approximation with a default k-factor of 1.0, i.e. close to an intensity ratio. Enter k-factors for your instrument and conditions (e.g. from standards measured at your accelerating voltage). Absorption correction, fluorescence correction and specimen thickness effects are not included; uncertainties are counting statistics only.
- The line table is for reference. Peak identification needs more than one line (e.g. the Kα/Kβ ratio), and detector artifacts (Si escape peaks, sum peaks) should be considered.
- Tested with JEOL Analysis Station data acquired at 120 kV; other detectors and software versions are untested.

## License
MIT
