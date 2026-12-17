# Provenance of vendored packages and bundled solvers

These are static snapshots copied into the repository in 2021 for
reproducibility of the published analysis. They are not installed from PyPI or
conda; `python_packages_static` is added to `sys.path` by the notebooks and scripts.

| Component | Location | Version | Upstream commit |
|---|---|---|---|
| flopy | `python_packages_static/flopy` | 3.3.4 (`flopy/version.py`) | not recorded |
| gisutils | `python_packages_static/gisutils` | unknown (versioneer keywords unexpanded) | not recorded |
| mfexport | `python_packages_static/mfexport` | unknown (versioneer keywords unexpanded) | not recorded |
| modflow-setup (mfsetup) | `python_packages_static/mfsetup` | unknown (versioneer keywords unexpanded) | not recorded |
| pydrograph | `python_packages_static/pydrograph` | unknown (versioneer keywords unexpanded) | not recorded |
| pyemu | `python_packages_static/pyemu` | unknown (versioneer keywords unexpanded) | not recorded |
| SFRmaker | `python_packages_static/sfrmaker` | unknown (versioneer keywords unexpanded) | not recorded |
| MODFLOW 6 | `source/MODFLOW6` | 6.2.1 (02/18/2021), `src/Utilities/version.f90` | not recorded |
| MODPATH 7 | `source/MODPATH7` | 7.2.001, `source/MPath7.f90` | not recorded |
| PEST++ | `source/PEST++` | 5.0.11, `src/libs/common/config_os.h` | not recorded |

Because the versioneer `git_refnames` keywords were never expanded in these
copies, their `__version__` resolves to `0+unknown`.

## Local security patches to vendored code

Applied after the 2021 snapshot (see git history for the exact diff):

* `pydrograph/nwis.py`: NWIS URLs changed from `http://` to `https://` (CWE-319).
* `mfsetup/fileio.py`, `mfexport/utils.py`, `sfrmaker/sfrdata.py`,
  `sfrmaker/preprocessing.py`, `scripts/hidden/mfsetup/fileio.py`:
  `yaml.load(src, Loader=yaml.Loader)` replaced with `yaml.safe_load(src)` (CWE-502).
  YAML configuration files must therefore not use `!!python/...` tags.

## Known vulnerabilities

A manual osv.dev lookup of the pinned stack found only the disputed numpy
advisory CVE-2021-34141 / GHSA-fpfv-jqm9-f5jm (string-array comparison), which
this workflow does not exercise on untrusted input.
