# Medium and Simulation Grid API (AOT_Medium)

[Docs Home](README.md) | [Previous](07-api-optic.md) | [Next](09-api-experiment.md)

The `AOT_biomaps.AOT_Medium` package defines the sound-speed, density, and absorption maps of the phantom and builds the k-Wave simulation grid on which the acoustic fields are computed ([06-api-acoustic.md](06-api-acoustic.md)). It provides the abstract base class `Medium` and three concrete media: `HomogeneousMedium`, `BubbleMedium`, and `PVAMedium`. All maps are generated on the simulation grid (`dx_sim`, `dz_sim`), which is finer than or equal to the save grid (`general.dx`, `general.dz`) shared with the optical phantom ([07-api-optic.md](07-api-optic.md)).

## Module Map

| File | Contents |
|------|----------|
| `_mainMedium.py` | `Medium` abstract base class, `MEDIUM_FORMAT_VERSION = 2` |
| `HomogeneousMedium.py` | `HomogeneousMedium` (uniform phantom, air or water background) |
| `BubbleMedium.py` | `BubbleMedium` (random air bubbles inside the phantom) |
| `PVAMedium.py` | `PVAMedium` (multi-phase random PVA heterogeneity) |
| `MediumEnums.py` | `PhantomType` enumeration |

Import note: `AOT_biomaps/AOT_Medium/__init__.py` re-exports `Medium`, `HomogeneousMedium`, `PVAMedium`, and `PhantomType`, but not `BubbleMedium`. Import the latter from its module: `from AOT_biomaps.AOT_Medium.BubbleMedium import BubbleMedium`.

## PhantomType

Defined in `MediumEnums.py`. Labels the phantom kind.

| Member | Value | Description |
|--------|-------|-------------|
| `PVA` | `'PVA'` | Polyvinyl Alcohol phantom (`PVAMedium`) |
| `Homogeneous` | `'Homogeneous'` | Homogeneous phantom (`HomogeneousMedium`) |
| `Bubble` | `'Bubble'` | Phantom with air bubbles (`BubbleMedium`) |

## Medium (abstract base class)

Defined in `_mainMedium.py`. Builds the simulation kgrid, resolves the simulation sampling rate, derives the save targets, and implements medium save/load and plotting. Subclasses implement `generate_medium()`.

```python
def __init__(self, params)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `params` | `Params` | (required) | AOT-biomaps parameter object |

### Simulation grid and save targets

The constructor reads the simulation grid from `params.acoustic` (`Nx_sim`, `Nz_sim`, `dx_sim`, `dz_sim`) and builds `kgrid = kWaveGrid([Nx_sim, Nz_sim], [dx_sim, dz_sim])` when the k-Wave Python package is available. Without k-Wave, `kgrid` is `None`, a warning is printed, and `Nt_reshaped` falls back to `params.general.get("Nt", 400)`.

The save targets consumed by the acoustic field generation are derived from the current schema:

| Attribute | Value | Description |
|-----------|-------|-------------|
| `dx_save` | `params.general["dx"]` | Final spatial step in X |
| `dz_save` | `params.general["dz"]` | Final spatial step in Z |
| `dt_save` | `1 / params.general["ft"]` | Final time step; `None` when `ft` is unset (no temporal decimation) |

If `dt_save` is finer than the simulation step `kgrid.dt`, a warning is printed and `dt_save` is set to `None` (temporal decimation disabled).

### Simulation sampling rate (CFL condition)

When `params.acoustic["f_AQ"]` is `None` or `"AUTO"`, the time step is resolved from the CFL condition via `kgrid.makeTime(c0, cfl=params.acoustic["cfl"])`: $dt$ is chosen so that the Courant number

$$C = \frac{c_0 \, dt}{\min(dx_{sim}, dz_{sim})}$$

equals the requested `cfl`, with $c_0$ = `params.acoustic["medium"]["c0"]`. The sampling rate is then written back as `params.acoustic["f_AQ"] = int(1/dt)`. Otherwise `f_AQ` is used as given.

### Record length Nt

When `params.general["Nt"]` is `None` or `"None"`, the step count is derived from the geometry so that a wave steered at 20 degrees traverses the whole domain, plus a 5% margin:

$$d_{max} = L_x \sin(20^\circ) + L_z \cos(20^\circ), \qquad N_t = \left\lceil 1.05 \; \frac{d_{max} \, f_{AQ}}{c_0} \right\rceil$$

where $L_x = N_{x,sim} \cdot dx_{sim}$ is the simulation-grid width, $L_z$ the `Zrange` extent, $f_{AQ}$ the simulation sampling rate, and $c_0$ the reference sound speed. The result is written back to `params.general["Nt"]`. Then `kgrid.setTime(Nt, 1/f_AQ)` is called.

### Public methods

| Method | Description |
|--------|-------------|
| `generate_medium()` | Abstract. Build the property maps and the k-Wave medium in subclasses |
| `save_medium(folderPath, fileName="medium")` | Save the medium state to `<folderPath>/<fileName>.npy` (pickled dict) |
| `load_medium(folderPath, fileName="medium", allow_class_mismatch=False, allow_grid_mismatch=False)` | Load a medium saved by `save_medium`, with type, grid, and format-version validation |
| `plot_medium_properties(figsize=(12, 5), vmin_speed=None, vmax_speed=None, vmin_density=None, vmax_density=None)` | Plot the sound-speed and density maps side by side (requires k-Wave and a generated/loaded medium) |

`save_medium` writes a metadata block: `__format_version__` (files from a newer format are refused at load), `__class_name__` (the subclass; loading into a different subclass raises `TypeError` unless `allow_class_mismatch=True`), `__absorbing__` (restored from the file at load, never from params), `__grid__` (simulation geometry, checked against the current schema at load: `Nx`, `Nz`, `dx`, `dz`, and the physical extents implied by `Xrange`/`Zrange`; mismatches raise `ValueError` with a full diff unless `allow_grid_mismatch=True`), and `__kmedium_data__` (raw k-Wave medium tensors). `params` and the save targets are intentionally not saved: the caller's current `Params` is the source of truth at load time, and `dx_save`/`dz_save`/`dt_save` are re-derived from it. `fileName` must not contain an extension (`.npy` is added automatically).

After `generate_medium()`, subclasses set: `medium_properties` (dict with keys `sound_speed`, `density`, `alpha_coeff`, `alpha_power`, `alpha_mode`, `BonA`, `absorbing`, `sound_speed_ref`), `kmedium` (when k-Wave is available), `c_mean`, `Nx_reshaped`, `Nz_reshaped`, `dx_reshaped`, `dz_reshaped`.

## HomogeneousMedium

Defined in `HomogeneousMedium.py`. Uniform phantom on a homogeneous background. The phantom is centered in X and starts at Z = 0; the background (outside the phantom) is water or air.

```python
def __init__(self, **kwargs)   # kwargs: params=<Params>
def generate_medium(self)
```

### Parameters

All keys live under `params.acoustic["medium"]` unless noted.

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `c0` | `float` | (required) | Reference sound speed of the phantom, m/s. Also `sound_speed_ref` |
| `density` | `float` | (required) | Reference density of the phantom, kg/m^3 |
| `width`, `height` | `float` | `Xrange`/`Zrange` extents | Phantom dimensions, m |
| `background_medium` | `str` | `"water"` | `"water"` (background = `c0`, `density`, `BonA`) or `"air"` (background = 343 m/s, 1.2 kg/m^3, B/A = 0). Anything else raises `ValueError` |
| `BonA` | `float` | `5.2` (water background) | B/A parameter. The map is uniform over the whole grid and equal to the background value (0 for air) |
| `isAbsorbingMedium` | `bool` | `False` | Enable power-law absorption inside the phantom |
| `alpha_coeff` | `float` | `0.5` | Absorption coefficient inside the phantom when absorbing (k-Wave power law $\alpha(f) = \alpha_{coeff} f^{y}$) |
| `alpha_power` | `float` | `1.5` | Absorption power exponent $y$ |
| `interface_smoothing` | `int` | `0` | Interface smoothing width in grid points. Values $> 0$ apply a Gaussian filter (see below) to the sound-speed, density, absorption, and B/A maps |

Grid keys (`params.acoustic`): `dx_sim`, `dz_sim`, `Nx_sim`, `Nz_sim` (fall back to `general.dx/dz/Nx/Nz`).

### Interface smoothing

The k-Wave k-space solver is unstable at a sharp air/water discontinuity (impedance contrast about 3700), which produces NaNs. With `interface_smoothing = N > 0`, each map is filtered with a Gaussian kernel of standard deviation

$$\sigma = \frac{\max(N, 1)}{2} \quad \text{grid points} \qquad (\texttt{mode="nearest"})$$

`N = 0` keeps the hard interface.

### Derived quantities

`c_mean = c_map[Nx // 2, 0]`: the sound speed at the probe center (center column, top row), not at the grid edge, so that an air background does not yield 343 m/s. The phantom occupies rows `z_start = 0` to `Pz` and columns `(Nx - Px) // 2` to `(Nx - Px) // 2 + Px`, with `Px = round(width/dx)`, `Pz = round(height/dz)`, clamped to the grid.

## BubbleMedium

Defined in `BubbleMedium.py`. Homogeneous phantom containing randomly placed air bubbles, strictly inside the phantom region. Bubble positions and radii are drawn with `numpy.random` (seed `numpy.random.seed` for reproducibility).

```python
def __init__(self, **kwargs)   # kwargs: params=<Params>
def generate_medium(self)
```

### Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `c0`, `density` | `float` | (required) | Phantom sound speed (m/s) and density (kg/m^3) |
| `width`, `height` | `float` | `Xrange`/`Zrange` extents | Phantom dimensions, m |
| `background_medium` | `str` | `"water"` | `"water"` (`c0`, `density`) or `"air"` (343 m/s, 1.2 kg/m^3). Background B/A and absorption are 0 |
| `alpha_coeff` | `float` | `0.5` | Phantom absorption coefficient |
| `BonA` | `float` | `6.0` | Phantom B/A parameter |
| `n_bubbles` | `int` | `50` | Number of bubbles |
| `min_bubble_radius`, `max_bubble_radius` | `int` | `2`, `5` | Bubble radius range in **simulation-grid pixels** (drawn with `randint(min, max)`) |
| `isAbsorbingMedium` | `bool` | `True` | Note: the default is `True` here, unlike the other two media |
| `alpha_power` | `float` | `1.5` | Absorption power exponent |

### Bubble model

Each bubble is a disk of pixel radius $r$ centered at $(b_x, b_z)$, drawn so the disk stays strictly inside the phantom: $b_x \in [r, P_x - r]$ (or $P_x/2$ if $P_x \le 2r$), similarly for $b_z$. Bubble pixels are assigned air properties:

| Property | Bubble value | Phantom value |
|----------|--------------|----------------|
| Sound speed | 343.0 m/s | `c0` |
| Density | 1.2 kg/m^3 | `density` |
| `alpha_coeff` | 0.0 | `alpha_coeff` (default 0.5) |
| B/A | 0.0 | `BonA` (default 6.0) |

`c_mean = c_map[Nx // 2, 0]` as in `HomogeneousMedium`. There is no interface smoothing in this class; bubble interfaces are hard.

## PVAMedium

Defined in `PVAMedium.py`. Polyvinyl Alcohol phantom with multi-phase random heterogeneity. A base noise field is successively overwritten by `n_phases` logistic-masked zones with random offsets and grain.

```python
def __init__(self, **kwargs)   # kwargs: params=<Params>
def generate_medium(self)
```

### Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `c0`, `density` | `float` | (required) | Reference sound speed (m/s) and density (kg/m^3) |
| `width`, `height` | `float` | `Xrange`/`Zrange` extents | Phantom dimensions, m |
| `background_medium` | `str` | `"water"` | `"water"` (`c0`, `density`) or `"air"` (343 m/s, 1.2 kg/m^3) |
| `noise_lvl` | `float` | (required) | Standard deviation of the base heterogeneity field $\eta$ |
| `n_phases` | `int` | (required) | Number of heterogeneity phases (logistic-masked zones) |
| `size_structures` | sequence of 2 `float` | (required) | Min/max structure size in **meters**; converted to pixels by dividing by `dx` |
| `grad_coef` | `float` | (required) | Logistic mask steepness $g$ |
| `c0_delta` | `float` | (required) | Half-range of the random per-zone sound-speed offset |
| `scattering_amplitude` | `float` | (required) | Standard deviation of the per-zone random grain |
| `BonA` | `float` | `6.0` | Phantom B/A parameter |
| `isAbsorbingMedium` | `bool` | `False` | Enable absorption correlated to the heterogeneity |
| `alpha_power` | `float` | `1.5` | Absorption power exponent |

The six PVA-specific keys are read by direct indexing: a missing key raises `KeyError`.

### Heterogeneity model

The relative heterogeneity field $\eta$ starts as $\eta = \sigma_{noise} \cdot \mathcal{N}(0, 1)$ over the phantom. For each phase, a smoothed random field $n$ (Gaussian filter with random sigma in `size_structures`/dx, normalized to unit standard deviation) defines a logistic phase mask

$$m = \frac{1}{1 + e^{-g\,(n - t)}}, \qquad t \sim \mathcal{U}(1.2,\ 2.2)$$

with $g$ = `grad_coef` and threshold $t$. The field is updated as

$$\eta \leftarrow (1 - m)\,\eta + m\,(\Delta + \gamma), \qquad \Delta \sim \mathcal{U}(-c_0^{\Delta},\ c_0^{\Delta}), \quad \gamma \sim \mathcal{N}(0,\ a_{scatt}^2)$$

where $c_0^{\Delta}$ = `c0_delta` and $a_{scatt}$ = `scattering_amplitude`. The property maps inside the phantom are then

$$c = c_0\,(1 + \eta), \qquad \rho = \rho_0\,(1 + \eta)$$

with $c_0$ = `c0` and $\rho_0$ = `density`: sound speed and density share the same relative heterogeneity.

### Absorption correlated to heterogeneity

When `isAbsorbingMedium` is true, the absorption coefficient inside the phantom is a linear function of the normalized heterogeneity:

$$\alpha = 0.4 + 0.3\,\hat{\eta}, \qquad \hat{\eta} = \frac{\eta - \min\eta}{\max\eta - \min\eta + 10^{-9}}$$

so strongly scattering zones absorb more. When false, `alpha_mode = "no_absorption"` and the absorption map stays 0.

`c_mean = c_map[Nx // 2, 0]` as in the other media.

## Example

```python
from AOT_biomaps.Settings import Params
from AOT_biomaps.AOT_Medium import PVAMedium

params = Params("params.json")

medium = PVAMedium(params=params)
medium.generate_medium()
medium.plot_medium_properties()
medium.save_medium("medium_dir")

# Later, in a fresh session with the same params:
medium2 = PVAMedium(params=params)
medium2.load_medium("medium_dir")   # validates class, grid, and format version
```

The generated medium is consumed by the acoustic field classes: `AcousticField(params, medium)` reads `medium.kgrid`, `medium.c_mean`, and the reshaped grid attributes when building the k-Wave source ([06-api-acoustic.md](06-api-acoustic.md)).

---

[Docs Home](README.md) | [Previous](07-api-optic.md) | [Next](09-api-experiment.md)
