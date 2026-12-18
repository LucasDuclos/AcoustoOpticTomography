# Configuration

[Docs Home](README.md) | [Previous](03-quickstart.md) | [Next](05-architecture.md)

This page documents the `Params` class and every configuration key the library reads from the JSON file, the derived grid values, and the coherence checks performed at load time. All signatures and defaults below were verified against `AOT_biomaps/Settings.py` and the modules that consume each key.

## The Params class

`Params` (in `AOT_biomaps/Settings.py`) loads a JSON configuration file, exposes four attribute dictionaries (`general`, `acoustic`, `optic`, `reconstruction`), derives the grid dimensions, and runs coherence checks. Every other class (`Medium`, `AcousticField`, `Experiment`, `Recon`) receives a `Params` instance and reads its dictionaries.

Constructor signature, copied from the source:

```python
def __init__(self, path):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `path` | str | required | Path to the configuration file. Must end with `.json`; otherwise `ValueError` is raised. |

Public methods:

| Method | Description |
|--------|-------------|
| `update_grid_dimensions()` | Recompute `Nx`/`Ny`/`Nz` and `Nx_sim`/`Ny_sim`/`Nz_sim` from the current ranges and steps. |
| `show_parameters()` | Print the whole configuration as an aligned text table. |
| `save_to_json(path)` | Write the current configuration to `path` (must end with `.json`) under a top-level `"Parameters"` key. |

Loading prints `[AOT-biomaps] Configuration loaded from <path>`. Missing required keys raise `KeyError` (not `ValueError`); see the coherence section for the exact list.

## JSON file structure

Two layouts are accepted. The four category keys can sit at the top level, or under a `"Parameters"` wrapper (the loader applies `config = config['Parameters']` when the key is present):

```json
{
  "Parameters": {
    "general": { },
    "acoustic": { },
    "optic": { },
    "reconstruction": { }
  }
}
```

Categories absent from the file default to empty dicts (`config.get('general', {})` and similar), but the keys listed as required below will then raise `KeyError` during initialization.

## General parameters

Read from `params.general`. These define the **saved / reconstruction grid**, the resolution of the fields after band-limited resampling.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `Xrange` | [float, float] | required | X extent of the grid in meters, `[x_min, x_max]`. |
| `Yrange` | [float, float] or null | required key | Y extent in meters. Must be present; use `null` for 2D (then `Ny = 1`). Required for `dim = "3D"`. |
| `Zrange` | [float, float] | required | Z extent in meters, `[z_min, z_max]`. |
| `dx` | float | required | Saved-grid step along X in meters. |
| `dy` | float | required | Saved-grid step along Y in meters. Read even in 2D (used as the `dy_sim` default). |
| `dz` | float | required | Saved-grid step along Z in meters. |
| `ft` | float or null | null | Target sampling rate of the saved fields in Hz. `null` disables temporal decimation. Converted with `int(float(ft))`. |
| `Nt` | int or null | null | Number of saved time samples. When `null`, `Medium` derives it from the geometry (see Derived values). |
| `Nx`, `Ny`, `Nz` | int | derived | Grid dimensions, computed at load. Do not set them in the file. |

## Acoustic parameters

Read from `params.acoustic`. These define the **simulation grid** (finer than or equal to the saved grid) and the probe/emission/medium description.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `typeSim` | str | required | Simulation type. Must match a `TypeSim` value (table below). |
| `dim` | str | required | Field dimension: `"2D"` or `"3D"` (`Dim` enum). 3D k-Wave generation is not implemented. |
| `dx_sim`, `dy_sim`, `dz_sim` | float | `dx`, `dy`, `dz` | Simulation-grid steps in meters. Default to the saved-grid steps when absent. |
| `f_AQ` | float or `"AUTO"` | required | Simulation sampling rate in Hz. `"AUTO"` stores `None` here; `Medium` resolves it from the CFL condition. |
| `f_US` | float | required | Ultrasound emission frequency in Hz. Converted with `int(float(f_US))`. |
| `cfl` | float | 0.3 | CFL number used when `f_AQ` is `"AUTO"`. |
| `useApod` | bool | false | Enable probe apodization (read by `StructuredWave`). |
| `apodType` | str | `"rectangular"` | Apodization window; see the `ApodType` table below. |
| `apodStrength` | float | 1.0 | Apodization amount, clipped to $[0, 1]$. |
| `kwave_options` | object | `{ }` | Solver options forwarded to k-Wave (table below). |
| `Nx_sim`, `Ny_sim`, `Nz_sim` | int | derived | Simulation-grid dimensions, computed at load. |

`TypeSim` enum (`AOT_Acoustic/AcousticEnums.py`) - values accepted by `typeSim`:

| Member | Value | Description |
|--------|-------|-------------|
| `KWAVE` | `"k-wave"` | k-Wave simulation (the only implemented generative backend). |
| `FIELD2` | `"Field2"` | Field II simulation. Raises `NotImplementedError`. |
| `HYDRO` | `"Hydrophone"` | Hydrophone acquisition; fields are loaded, not simulated. |
| `SIMPLE_SIM` | `"SimpleSim"` | Analytic Numba field. Implemented in `StructuredWave`; raises `NotImplementedError` in `FocusedWave`. |

`Dim` enum - values accepted by `dim`:

| Member | Value | Description |
|--------|-------|-------------|
| `D2` | `"2D"` | 2D field. |
| `D3` | `"3D"` | 3D field. Requires `Yrange`; generation is not implemented for k-Wave. |

`probe` sub-object:

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `num_elements` | int | required | Number of piezoelectric elements. |
| `element_width` | float | required | Element width in meters. |
| `element_kerf` | float | required by `StructuredWave` and `FocusedWave` | Kerf (gap between elements) in meters; pitch = `element_width + element_kerf`. Key-spelling caveat: `AnalyticRecon` falls back to `kerf` when `element_kerf` is absent, but `Tomography._generate_patterns_from_decimations` reads only `kerf` (default 0) and ignores `element_kerf`. Set both keys to the same value until the inconsistency is fixed (see [Contributing](13-contributing.md)). |
| `calibration_file` | str or null | null | Path to a `.npz` probe calibration (see `AcousticTools.save_probe_calibration`). When set, per-element sensitivity and cross-talk maps are applied to the k-Wave source. |

`emission` sub-object:

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `Foc` | float | required | Focal distance in meters. |
| `num_cycles` | float | required | Number of cycles of the tone-burst excitation. |
| `N_piezoFocal` | int | required | Number of elements contributing to the focus (used in the focus FWHM formula). |
| `voltage` | float | required | Emission voltage in V; selects the calibration condition. |
| `sensitivity` | float | required | Emission sensitivity applied to the k-Wave source (read by `FocusedWave` and `StructuredWave`). |

`medium` sub-object:

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `type` | str | required | Phantom type; see the `PhantomType` table below. |
| `c0` | float | required | Reference sound speed in m/s. |
| `density` | float | required | Reference density in kg/m^3. |
| `width` | float | required | Phantom width in meters (X). Must fit in `Xrange`. |
| `height` | float | required | Phantom height in meters (Z). Must fit in `Zrange`. |
| `background_medium` | str | required | `"air"` or `"water"` (case-insensitive). Fills the grid outside the phantom. |
| `size_structures` | list of float | required | Structure sizes in meters; converted to floats at load. Use `[]` for a homogeneous medium. |
| `BonA` | float | 5.2 | Nonlinearity parameter B/A (water background). |
| `isAbsorbingMedium` | bool | false | Enable absorption (`alpha_coeff`, `alpha_power`). |
| `alpha_coeff` | float | 0.5 | Absorption coefficient, used when absorbing. |
| `alpha_power` | float | 1.5 | Absorption power law exponent. |
| `interface_smoothing` | int | 0 | Gaussian smoothing width in grid points at the phantom/background interface (avoids k-Wave instability at sharp air/water contrasts). |
| `pml_size` | int or [int, int] | 0 | PML thickness in grid points (scalar or per-axis pair). |
| `pml_alpha` | float or [float, float] | 2.0 | PML absorption parameter (scalar or per-axis pair). |

`PhantomType` enum (`AOT_Medium/MediumEnums.py`) - values accepted by `medium.type`:

| Member | Value | Description |
|--------|-------|-------------|
| `Homogeneous` | `"Homogeneous"` | Uniform medium (water-like) with a background fill. |
| `PVA` | `"PVA"` | PVA heterogeneous phantom (`PVAMedium`). |
| `Bubble` | `"Bubble"` | Medium with bubbles (`BubbleMedium`). |

`BubbleMedium` and `PVAMedium` read additional keys from `medium`: `n_bubbles`, `min_bubble_radius`, `max_bubble_radius`, `noise_lvl`, `scattering_amplitude`, `grad_coef`, `n_phases`, `c`.

`kwave_options` sub-object (read by `AcousticField._get_kwave_simulation_options`):

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `use_kspace` | bool | true | k-space correction in the k-Wave solver. |
| `smooth_p0` | bool | true | Smooth the initial pressure. |
| `smooth_c0`, `smooth_rho0` | bool | absent (off) | k-Wave internal medium smoothing. |
| `dtype` | str | `"float32"` | `"float32"` or `"float64"`. Use `float64` for high-contrast media (air/water) where float32 can diverge to NaN. |

`ApodType` enum - values accepted by `apodType`:

| Member | Value | Description |
|--------|-------|-------------|
| `Rectangular` | `"rectangular"` | No apodization (uniform window). |
| `Hanning` | `"hanning"` | Hanning window. |
| `Hamming` | `"hamming"` | Hamming window. |
| `Blackman` | `"blackman"` | Blackman window. |
| `Gaussian` | `"gaussian"` | Gaussian window. |
| `Tukey` | `"tukey"` | Tukey window. |

## Optic parameters

Read from `params.optic` by `Laser`, `Absorber`, and `Phantom` (`AOT_Optic/`).

`laser` sub-object (consumed by `Laser.__init__(self, params)`):

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `shape` | str | required | Beam shape; see the `OpticFieldType` table below. The value is capitalized before matching, so `"gaussian"` and `"Gaussian"` both work. |
| `center` | `"center"` or [float, float] | required | Beam center. The string `"center"` places it at the grid center; otherwise `[x, z]` in meters. |
| `w0` | float | required | Beam waist in meters (multiplied by 1000 internally, so the formula below uses mm). |

`OpticFieldType` enum (`AOT_Optic/OpticEnums.py`):

| Member | Value | Description |
|--------|-------|-------------|
| `GAUSSIAN` | `"Gaussian"` | Gaussian beam. The only implemented shape. |
| `UNIFORM` | `"Uniform"` | Raises `NotImplementedError` in `Laser._set_intensity`. |
| `SPHERICAL` | `"Spherical"` | Raises `NotImplementedError` in `Laser._set_intensity`. |

The Gaussian beam intensity is

$$I(x, z) = \exp\!\left(-2\,\frac{(x - x_0)^2 + (z - z_0)^2}{w_0^2}\right)$$

where $I$ is the normalized intensity, $(x_0, z_0)$ is the beam center, and $w_0$ is the beam waist; all three lengths are in millimeters inside the formula.

`absorbers` is a list of objects, each consumed by `Absorber`:

```python
def __init__(self, name, type, center, radius, amplitude):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `name` | str | required | Absorber identifier, used for ROI masks and CRC metrics. |
| `type` | str | required | Absorber type label (for example `"Gaussian"`); stored, not dispatched on. |
| `center` | [float, float] | required | Absorber center `[x, z]` in meters. |
| `radius` | float | required | Absorber radius in meters. |
| `amplitude` | float | required | Absorption amplitude (subtracted from the laser intensity). |

`Phantom` (`AOT_Optic/_mainOptic.py`, constructor `def __init__(self, params):`) builds the optical map by applying every absorber to the laser intensity and clipping at zero:

$$I'(x, z) = \max\!\left(0,\; I(x, z) - \sum_{k} a_k \exp\!\left(-\frac{(x - x_k)^2 + (z - z_k)^2}{R_k^2}\right)\right)$$

where $I$ is the laser intensity, $a_k$ the amplitude of absorber $k$, $(x_k, z_k)$ its center, and $R_k$ its radius (lengths in millimeters inside the formula). `Phantom` also builds one binary ROI mask per absorber (`find_ROI`) for the CRC metric.

## Reconstruction parameters

`Params` stores the `reconstruction` dictionary as-is, but the library reads exactly one key from it:

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `castor_executable` | str | required for the CASToR path only | Root directory of a CASToR installation. Read by `AlgebraicRecon` when running the external CASToR backend (`CASTOR_DIR`, and `bin/castor-recon` under it). |

All iterative reconstruction settings (optimizer, iteration count, regularization, SMatrix format, preconditioner) are **constructor arguments of `AlgebraicRecon` and `AnalyticRecon`**, not JSON keys. See [Architecture](05-architecture.md) for the class layout.

## Derived values

Computed at load time by `Params.__init__` and `Medium.__init__`; do not set them in the JSON file.

Saved-grid dimensions, from the ranges and saved steps:

$$N_x = \operatorname{round}\!\left(\frac{x_{\max} - x_{\min}}{d_x}\right), \qquad N_z = \operatorname{round}\!\left(\frac{z_{\max} - z_{\min}}{d_z}\right), \qquad N_y = \begin{cases} \operatorname{round}\!\left(\frac{y_{\max} - y_{\min}}{d_y}\right) & \text{if Yrange is set} \\ 1 & \text{otherwise} \end{cases}$$

where $(x_{\min}, x_{\max})$ is `Xrange`, $(z_{\min}, z_{\max})$ is `Zrange`, and $d_x$, $d_y$, $d_z$ are `dx`, `dy`, `dz`. The simulation-grid dimensions $N_x^{sim}, N_y^{sim}, N_z^{sim}$ use the same formulas with $d_x^{sim}$, $d_y^{sim}$, $d_z^{sim}$ (`dx_sim`, `dy_sim`, `dz_sim`).

Simulation sampling rate. When `f_AQ` is `"AUTO"`, `Medium` calls `kgrid.makeTime(c0, cfl)` and stores $f_{AQ} = 1/\Delta t$. k-Wave chooses the time step $\Delta t$ from the CFL condition

$$\nu = \frac{c\,\Delta t}{\Delta x} \le \text{cfl}$$

evaluated at the highest sound speed $c$ and the smallest grid step $\Delta x$ of the simulation grid; $\nu$ is the Courant number and `cfl` the configured factor (default 0.3).

Time-sample count. When `Nt` is absent, `Medium` derives it from the geometry:

$$d_{\max} = L_x \sin(20^\circ) + L_z \cos(20^\circ), \qquad N_t = \left\lceil 1.05 \cdot \frac{d_{\max}\, f_{AQ}}{c_0} \right\rceil$$

where $L_x = N_x^{sim}\, d_x^{sim}$ is the simulation-grid width, $L_z = z_{\max} - z_{\min}$ is the Z extent, $f_{AQ}$ the simulation sampling rate, and $c_0$ the reference sound speed. The $20^\circ$ term is the maximum steering angle assumed for the acquisition, and $1.05$ a 5% margin.

Save targets. `Medium` exposes `dx_save = dx`, `dz_save = dz`, and `dt_save = 1/ft` (or `None` when `ft` is unset). These drive the band-limited resampling performed at field-generation time; the effective steps are recorded in `field.last_decimation`.

## Coherence checks at initialization

Performed by `Params.__init__` in `Settings.py`, in this order:

1. The file path must end with `.json`, the file must exist, and its content must be valid, non-empty JSON. Failures raise `ValueError` or `FileNotFoundError`.
2. Saved grid versus simulation grid: $d_x \ge d_x^{sim}$ and $d_z \ge d_z^{sim}$ (tolerance $10^{-12}$). One cannot save at a finer resolution than the simulation. Violations raise `ValueError`.
3. Temporal sampling: when `ft` is set and `f_AQ` is numeric (not `"AUTO"`), $f_t \le f_{AQ}$. Violations raise `ValueError`.
4. Phantom fit along X: `medium.width` must not exceed the `Xrange` extent. Violations raise `ValueError`.
5. Phantom fit along Z: `medium.height` must not exceed the `Zrange` extent. Violations raise `ValueError`.
6. Background medium: `background_medium` (lowercased) must be `"air"` or `"water"`. Violations raise `ValueError`.
7. Air margin: when `background_medium` is `"air"`, the phantom width plus a 40-simulation-pixel air margin must fit in the X range: $\text{width} + 40 \cdot d_x^{sim} \le x_{\max} - x_{\min}$. Violations raise `ValueError` reporting the excess in mm.

Additionally, these keys are read by direct indexing and raise `KeyError` when absent (not `ValueError`): `general.Xrange`, `general.Yrange` (the key must exist; `null` is allowed), `general.Zrange`, `general.dx`, `general.dy`, `general.dz`, `acoustic.f_AQ`, `acoustic.f_US`, `acoustic.medium.size_structures`, `acoustic.medium.width`, `acoustic.medium.height`, `acoustic.medium.background_medium`. Downstream classes read further keys directly (`acoustic.typeSim`, `acoustic.dim`, `acoustic.probe.num_elements`, `acoustic.emission.sensitivity`, `optic.laser.*`, `optic.absorbers`).

## Minimal example

The following file satisfies every check above. It describes a 40 mm x 40 mm water-background setup, a 64-element probe, a Gaussian laser, and one absorber.

```json
{
    "Parameters": {
        "general": {
            "Xrange": [-0.02, 0.02],
            "Yrange": null,
            "Zrange": [0.0, 0.04],
            "dx": 0.0002,
            "dy": 0.0002,
            "dz": 0.0002,
            "ft": 10000000,
            "Nt": null
        },
        "acoustic": {
            "typeSim": "k-wave",
            "dim": "2D",
            "dx_sim": 0.0001,
            "dy_sim": 0.0001,
            "dz_sim": 0.0001,
            "f_AQ": "AUTO",
            "f_US": 1000000,
            "cfl": 0.3,
            "probe": {
                "num_elements": 64,
                "element_width": 0.0002,
                "element_kerf": 0.00005,
                "calibration_file": null
            },
            "emission": {
                "Foc": 0.02,
                "num_cycles": 2,
                "N_piezoFocal": 16,
                "voltage": 50.0,
                "sensitivity": 1.0
            },
            "medium": {
                "type": "Homogeneous",
                "c0": 1500.0,
                "density": 1000.0,
                "width": 0.03,
                "height": 0.03,
                "background_medium": "water",
                "size_structures": [],
                "BonA": 5.2,
                "isAbsorbingMedium": false
            }
        },
        "optic": {
            "laser": {
                "shape": "Gaussian",
                "center": "center",
                "w0": 0.01
            },
            "absorbers": [
                {
                    "name": "Tumor_1",
                    "type": "Gaussian",
                    "center": [0.0, 0.02],
                    "radius": 0.002,
                    "amplitude": 0.5
                }
            ]
        },
        "reconstruction": {
            "castor_executable": "/opt/castor"
        }
    }
}
```

Check summary for this file: $d_x = 2\times10^{-4} \ge d_x^{sim} = 10^{-4}$ (check 2 passes); `f_AQ` is `"AUTO"` so check 3 is skipped; width $0.03 \le 0.04$ and height $0.03 \le 0.04$ (checks 4-5 pass); background is `"water"` so checks 6-7 pass trivially. With `"background_medium": "air"`, check 7 would require $0.03 + 40 \times 10^{-4} = 0.034 \le 0.04$, which also passes. `Nt: null` lets `Medium` derive the time-sample count, and `ft` must not exceed the resolved $f_{AQ}$ (here $f_{AQ} \approx c_0 / (\text{cfl} \cdot d_x^{sim}) = 5\times10^{7}$ Hz, so $f_t = 10^{7}$ Hz is valid).

Load it with:

```python
from AOT_biomaps import Params
params = Params("config.json")
params.show_parameters()
```

---

[Docs Home](README.md) | [Previous](03-quickstart.md) | [Next](05-architecture.md)
