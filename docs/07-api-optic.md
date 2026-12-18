# Optical Illumination and Absorption API (AOT_Optic)

[Docs Home](README.md) | [Previous](06-api-acoustic.md) | [Next](08-api-medium.md)

The `AOT_biomaps.AOT_Optic` package builds the optical illumination and the absorption map (the lambda image) of the phantom. It provides the `Laser` class for the illumination intensity, the `Absorber` data container, and the `Phantom` class that combines both into the absorption map $\lambda(X, Z)$ used by the reconstruction. The optical grid is the save grid defined by `params.general` (`Xrange`, `Zrange`, `dx`, `dz`), shared with the acoustic fields ([06-api-acoustic.md](06-api-acoustic.md)) and the media ([08-api-medium.md](08-api-medium.md)).

## Module Map

| File | Contents |
|------|----------|
| `_mainOptic.py` | `Phantom` class (laser + absorbers, ROI masks, display) |
| `Laser.py` | `Laser` class (Gaussian beam intensity) |
| `Absorber.py` | `Absorber` data container |
| `OpticEnums.py` | `OpticFieldType` enumeration |

## OpticFieldType

Defined in `OpticEnums.py`. Selects the laser beam shape (`params.optic["laser"]["shape"]`, matched case-insensitively via `.capitalize()`).

| Member | Value | Description |
|--------|-------|-------------|
| `GAUSSIAN` | `"Gaussian"` | Gaussian beam. Implemented in `Laser` |
| `UNIFORM` | `"Uniform"` | Uniform illumination. Not implemented: `Laser` raises `NotImplementedError` |
| `SPHERICAL` | `"Spherical"` | Spherical (point-source) illumination. Not implemented: `Laser` raises `NotImplementedError` |

Only `GAUSSIAN` is usable in this version.

## Laser

Defined in `Laser.py`. Computes the illumination intensity on the XZ save grid. All internal coordinates are in millimeters: the grid arrays are built from `params.general` (meters) and multiplied by 1000.

```python
def __init__(self, params)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `params` | `Params` | (required) | AOT-biomaps parameter object. Reads `params.general` (grid) and `params.optic["laser"]` (beam) |

Parameters read from `params.optic["laser"]`:

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `shape` | `str` | (required) | Beam shape, e.g. `"gaussian"`. Anything other than `"gaussian"` raises `NotImplementedError` (uniform, spherical) or `ValueError` (unknown) |
| `center` | `str` or sequence | (required) | `"center"` for the grid center, or `(x0, z0)` in meters |
| `w0` | `float` | (required) | Beam waist in meters (converted to mm internally) |

Attributes: `x`, `z` (1-D grid arrays in mm), `shape` (`OpticFieldType`), `center`, `w0` (mm), `intensity` (2-D array, shape `(Nx, Nz)`).

### Gaussian beam

For `shape = "gaussian"`, the intensity is

$$I(X, Z) = \exp\left(-2\,\frac{(X - x_0)^2 + (Z - z_0)^2}{w_0^2}\right)$$

where $X, Z$ are the grid coordinates (mm), $(x_0, z_0)$ the beam center (mm), and $w_0$ the beam waist (mm), so $w_0$ is the $1/e^2$ intensity radius. If `center == "center"`, then $x_0 = (x_{min} + x_{max})/2$ and $z_0 = (z_{min} + z_{max})/2$; otherwise $x_0 = 1000 \cdot \text{center}[0]$ and $z_0 = 1000 \cdot \text{center}[1]$.

### Public methods

| Method | Description |
|--------|-------------|
| `show_laser(figsize=(4, 3))` | Display the intensity distribution with a colorbar (axes in mm) |

## Absorber

Defined in `Absorber.py`. Plain data container for one absorbing inclusion. It stores its arguments unchanged; the absorption computation lives in `Phantom`.

```python
def __init__(self, name, type, center, radius, amplitude)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `name` | `str` | (required) | Absorber name (label only) |
| `type` | `str` | (required) | Absorber type (free-form label; not interpreted by the current implementation) |
| `center` | sequence | (required) | Center `(x, z)` in meters |
| `radius` | `float` | (required) | Radius in meters; also sets the ROI disk radius and the Gaussian absorption width |
| `amplitude` | `float` | (required) | Absorption amplitude, subtracted from the laser intensity (dimensionless, same scale as the intensity) |

`Absorber` also defines `__repr__` returning `Absorber(name=..., type=..., center=..., radius=..., amplitude=...)`.

## Phantom

Defined in `_mainOptic.py`. Combines the laser illumination with the absorbers into the absorption map $\lambda$, and computes one binary ROI mask per absorber.

```python
def __init__(self, params)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `params` | `Params` | (required) | AOT-biomaps parameter object. Reads `params.optic["absorbers"]` (list of dicts of `Absorber` keyword arguments, or a falsy value for none) and builds `Laser(params)` |

Construction steps: build the `Absorber` list, build the `Laser`, compute the absorption map, transpose it (and `laser.intensity`) to `(Nz, Nx)` layout, then call `find_ROI()`. A missing parameter key raises `ValueError`; other failures raise `RuntimeError`.

Attributes: `absorbers` (list of `Absorber`), `laser` (`Laser`), `phantom` (absorption map, shape `(Nz, Nx)`), `maskList` (list of boolean ROI masks, shape `(Nz, Nx)`).

### Absorption model

Each absorber subtracts a Gaussian dip centered on its position. With $r_k^2 = (X - x_k)^2 + (Z - z_k)^2$ the squared distance (mm$^2$) to absorber $k$ and $r_{0,k}$ its radius (mm):

$$\lambda(X, Z) = \mathrm{clip}\left(I_{laser}(X, Z) - \sum_k A_k \exp\left(-\frac{r_k^2}{r_{0,k}^2}\right),\ 0\right)$$

where $I_{laser}$ is the laser intensity, $A_k$ the absorber `amplitude`, and the clip enforces non-negative values. Note that the absorber radius sets both the ROI disk radius and the $1/e$ width of the absorption dip.

### Public methods

| Method | Description |
|--------|-------------|
| `find_ROI()` | Compute one binary disk mask per absorber, $(X - x_k)^2 + (Z - z_k)^2 \le r_k^2$ (mm), stored in `self.maskList`. The docstring mentions a boolean return; the method actually returns `None` |
| `show_phantom(withROI=False, figsize=(4, 4))` | Display the absorption map (`hot` colormap, axes in mm). With `withROI=True`, overlay the ROI circles and indices and print the mean intensity inside the union of the ROIs |
| `__str__()` | Return a formatted summary of the laser and absorber parameters |

## Example

```python
from AOT_biomaps.Settings import Params
from AOT_biomaps.AOT_Optic import Phantom

params = Params("params.json")

phantom = Phantom(params)
phantom.show_phantom(withROI=True)

lambda_map = phantom.phantom   # (Nz, Nx) absorption map on the save grid
roi_masks = phantom.maskList   # one boolean disk mask per absorber
```

The resulting `lambda_map` is the optical weight that multiplies the acoustic pressure fields ([06-api-acoustic.md](06-api-acoustic.md)) when the system matrix is assembled.

---

[Docs Home](README.md) | [Previous](06-api-acoustic.md) | [Next](08-api-medium.md)
