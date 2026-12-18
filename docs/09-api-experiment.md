# API Reference: Experiment (`AOT_biomaps/AOT_Experiment`)

[Docs Home](README.md) | [Previous](08-api-medium.md) | [Next](10-api-reconstruction.md)

The experiment layer orchestrates the optical phantom, the acoustic medium, the simulated acoustic fields and the acousto-optic (AO) forward signal. It provides an abstract base class `Experiment`, two concrete acquisitions (`Tomography` for structured waves, `Focus` for focused waves) and the `ExperimentTools` helper functions.

## Module overview

| File | Contents |
|------|----------|
| `_mainExperiment.py` | `Experiment` abstract base class: phantom/medium orchestration, AO forward model, noise, field utilities, visualisation |
| `Tomography.py` | `Tomography(Experiment)`: structured-wave patterns, active lists, field generation/streaming, apodisation, quadrature demodulation |
| `Focus.py` | `Focus(Experiment)`: one focused field per probe element, direct focused reconstruction `recon_focus` |
| `ExperimentTools.py` | Module-level helpers: hex/binary pattern conversion, phase retrieval, AO signal I/O, probe flips |

## `Experiment` (abstract base class)

`Experiment` owns the data containers shared by every acquisition: the optical image (`OpticImage`), the acoustic `medium`, the list of acoustic fields (`AcousticFields`), and the two AO signals (with and without tumor). It implements the AO forward model and all signal/field conditioning utilities. It cannot be instantiated directly: `generate_acoustic_fields` and `check` are abstract.

```python
def __init__(self, params, acousticType=WaveType.StructuredWave, formatSave=FormatSave.HDR_IMG):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `params` | `Params` | (required) | Parameter object built from a JSON configuration file (`AOT_biomaps.Settings.Params`). Raises `TypeError` if not a `Params` instance. |
| `acousticType` | `WaveType` | `WaveType.StructuredWave` | Acquisition wave type. Members: `FocusedWave='focus'`, `StructuredWave='structured'`, `PlaneWave='plane'`. |
| `formatSave` | `FormatSave` | `FormatSave.HDR_IMG` | File format used to save acoustic fields. Members: `HDR_IMG='.hdr'`, `H5='.h5'`, `NPY='.npy'`. |

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `params` | `Params` | Configuration (grid, probe, medium, emission, optical). |
| `OpticImage` | `Phantom` | Optical phantom and laser (`AOT_Optic`). Set by `generate_phantom`. |
| `medium` | `HomogeneousMedium` / `BubbleMedium` / `PVAMedium` | Acoustic medium. Set by `generate_medium` or `load_medium`. |
| `AcousticFields` | `list` | One acoustic-field object per illumination; each `.field` is a `(Nt, Nz, Nx)` array. |
| `AOsignal_withTumor` | `np.ndarray` | AO signal computed with the phantom absorption map, shape `(Nt, N)`. |
| `AOsignal_withoutTumor` | `np.ndarray` | AO signal computed with the laser intensity, shape `(Nt, N)`. |
| `expParams` | `dict` | Acquisition metadata loaded by `load_experiment_data`. |
| `FormatSave` | `FormatSave` | Field save format. |
| `TypeAcoustic` | `WaveType` | Acquisition wave type. |

### Public methods

| Method | Description |
|--------|-------------|
| `copy()` | Deep copy of the experiment (duplicates resident field arrays; use `release_fields` for large experiments). |
| `generate_phantom()` | Initialises `OpticImage = Phantom(params=self.params)`. |
| `generate_medium()` | Builds the medium selected by `params.acoustic['medium']['type']` (`Homogeneous`, `Bubble`, `PVA`) and calls its `generate_medium()`. |
| `load_medium(folderPath, fileName="medium")` | Loads a previously saved medium from `.npy` files. |
| `save_medium(folderPath, fileName="medium")` | Saves the current medium. Raises `ValueError` if `medium` is `None`. |
| `load_experiment_data(file_path, withTumor=True, N_average=None, start_index=0, keep_raw=True)` | Loads a MATLAB acquisition file, reshapes `raw` into `(n_scans, NTrig, Nt)` and averages repetitions into the selected AO signal attribute. |
| `generate_AOsignal(withTumor=True, AOsignalDataPath=None, n_workers=16)` | Evaluates the AO forward model (see below) or imports a precomputed signal. Returns a float32 `(Nt, N_fields)` array. |
| `add_noise(y=None, noiseType='gaussian', snr_dB=20.0, noiseLvl=0.1, dataToUse=None, m=1, withTumor=True, keep_nonnegative=False, noiseScope='global', show_log=True)` | Returns a noisy copy of an AO signal (Gaussian, Poisson or experimental noise). |
| `normalize_AOsignals(withTumor=True)` | Min-max normalises the selected stored AO signal in place. |
| `cut_acoustic_fields(max_t, min_t=0, show_log=True)` | Crops every field along time to sample indices `[min_t:max_t]` (view-based slicing). |
| `reduce_dims(mode="avg")` | Downsamples every `(T, Z, X)` field by 2 on all axes with 2x2x2 pooling (`"avg"` or `"max"`); halves `ft` and doubles `dx/dy/dz` in `params.general`. |
| `reshape_acoustic_fields(dx=None, dy=None, dz=None, dt=None, Nx=None, Ny=None, Nz=None, Nt=None, factorX=None, factorY=None, factorZ=None, factorT=None, reshape_type='NxNyNz', isGPU=None, GPUdevice=None, overwrite=False, fieldDataPath=None)` | Delegates resampling to each field's `reshape_field`; optionally overwrites saved fields. |
| `uniform_size(withTumor=True)` | Zooms the AO signal temporal axis (cubic, `order=3`) to the minimal temporal length of the acoustic fields. |
| `release_fields(fieldDataPath=None, lazy_reload=False)` | Frees resident field arrays; with `lazy_reload=True`, reopens each field from `fieldDataPath` as a lazy (memmap) view. Returns the number of released fields. |
| `generate_random_absorbers(N_min=0, N_max=5, min_radius_mm=0.5, max_radius_mm=5, min_amplitude=0, max_amplitude=1, seed=None)` | Returns a list of random Gaussian absorber dictionaries (name, type, center, radius, amplitude). |
| `save_acoustic_fields(save_directory)` | Saves all loaded fields with the experiment's `FormatSave`. |
| `save_AOsignals_Castor(save_directory, withTumor=True)` | Writes AO signals in CASToR CDF/CDH format plus an `info.txt`; returns `(cdf_path, cdh_path, info_path)`. |
| `show_AOsignal(withTumor=True, save_dir=None, wave_name=None, figsize=(12, 5))` | Plots every AO trace against time in microseconds. |
| `show_animated_acoustic(wave_name=None, desired_duration_ms=5000, save_dir=None, figsize=(12, 5))` | Animated GIF of all acoustic fields (optionally saved). |
| `show_experiment_static(fileOfAcousticField=None, N_file=None, save_dir=None, withTumor=True, t=None, figsize=(8, 4), wave_name=None)` | One field frame overlaid on the optical image, next to its AO trace. |
| `show_phantom(withROI=False, figsize=(4, 4))` | Displays the optical phantom. |
| `show_laser(figsize=(4, 4))` | Displays the laser intensity. |
| `show_medium(figsize=(8, 4))` | Displays the medium properties. |
| `check()` | Abstract. Validates that the concrete experiment contains all required data. |

### Forward model: `generate_AOsignal`

The AO signal of illumination $n$ is the spatial integral of the acoustic field weighted by the optical map $\lambda$:

$$y_n(t) = \sum_{z,x} A_n(t, z, x)\,\lambda(z, x)$$

| Symbol | Definition |
|--------|------------|
| $A_n(t, z, x)$ | Acoustic field of illumination $n$ at time sample $t$ and voxel $(z, x)$, shape `(Nt, Nz, Nx)` per field |
| $\lambda(z, x)$ | Optical map on the `(Nz, Nx)` grid: the phantom absorption map if `withTumor=True`, the laser intensity if `withTumor=False` |
| $y_n(t)$ | AO temporal trace of illumination $n$; column $n$ of the output `(Nt, N_fields)` float32 array |

`withTumor` semantics:

| `withTumor` | Optical map used | Destination attribute |
|-------------|------------------|-----------------------|
| `True` | `OpticImage.phantom` (absorbers) | `AOsignal_withTumor` |
| `False` | `OpticImage.laser.intensity` (uniform illumination) | `AOsignal_withoutTumor` |

Fields are processed where they reside: CuPy arrays are projected on their owning GPU, resident NumPy arrays serially with threaded BLAS, and file-backed memmaps by a bounded pool of `n_workers` disk readers. Mixed CPU/GPU residency raises `ValueError`. If `AOsignalDataPath` is given, a precomputed signal is loaded instead (fields are cropped with `cut_acoustic_fields` if the signal is shorter).

```python
exp.generate_phantom()
exp.generate_medium()
exp.generate_acoustic_fields()          # subclass implementation
y_with = exp.generate_AOsignal(withTumor=True)
y_without = exp.generate_AOsignal(withTumor=False)
```

### Noise model: `add_noise`

| `noiseType` | Model | Formula |
|-------------|-------|---------|
| `'gaussian'` | Additive white Gaussian noise at target SNR | $\sigma_n = \sqrt{P_s \,/\, 10^{\mathrm{snr\_dB}/10}}$, with $P_s = \mathrm{mean}(s^2)$; `noiseScope='global'` uses one $P_s$ over all traces (detector-like noise), `'per_signal'` uses each trace's own power |
| `'poisson'` | Multiplicative Poisson noise | $y = s \odot \mathrm{Poisson}(m\,|s|) \,/\, (m \max|s|)$, with $m$ = `noiseLvl` |
| `'experimental'` | Noise level matched to experimental repeats | $\hat{\sigma}_n^2 = \frac{1}{2 N_{\text{pairs}} N_t} \sum_{i,k} (d_i - d_k)^2$ estimated from random repeat pairs of `dataToUse`, divided by `m` averages and scaled by the amplitude ratio $\max|y| / \mathrm{std}(\bar{d})$ |

`snr_dB` defines $\mathrm{SNR}_{dB} = 10 \log_{10}(P_s / P_n)$. With `keep_nonnegative=True`, each trace is shifted by its minimum before noise is added, so the requested SNR is preserved with respect to the shifted signal. The method returns a new array; the stored signals are not modified unless you assign the result back.

## `Tomography`

`Tomography(Experiment)` implements structured-wave tomography: each illumination is a binary activation pattern of the probe elements (an "active list") combined with a steering angle. It adds pattern management, field generation and streaming, apodisation, and four-phase quadrature demodulation.

```python
def __init__(self, **kwargs):
```

`**kwargs` is forwarded to `Experiment.__init__` (`params`, `acousticType`, `formatSave`). `check()` requires `acousticType=WaveType.StructuredWave`.

Additional attributes: `patterns` (list of pattern dicts), `theta` (angles, degrees), `decimations` (spatial-frequency bins), `ActiveList` (binary profiles), `DelayLaw` (per-element delays), `AcousticFields_demodulated` (complex fields after demodulation).

### Active-list management

| Method | Description |
|--------|-------------|
| `generate_activeList(N=None, decimations=None, angles=None)` | Generates balanced patterns: either `N >= 2` random patterns, or the full grid of `decimations` x `angles`. Raises `ValueError` otherwise. |
| `load_activeList(fieldParamPath)` | Loads patterns from a text file: either filename lines `"<hex>_<angle>"` or parameterised tuples `((space_0, space_1, move_head_0_2tail, move_tail_1_2head), [angles])`. Also fills `theta`, `ActiveList`, `DelayLaw`, `decimations`. |
| `save_activeList(filePath)` | Writes the current pattern list back to a text file. |
| `generate_activeList_from_exp()` | Rebuilds pattern metadata from `expParams` (loaded with `load_experiment_data`). |
| `check_ActiveList(activeList_path)` | Compares a file-based active list with the current patterns; returns `True`/`False`. |

For a filename pattern, the per-element delay law is computed as

$$\Delta_k = \frac{1000}{c_0}\,\sin(\theta)\, k\, w_e, \qquad k = 1, \dots, N_{elements}$$

shifted by its minimum, where $c_0$ is the medium sound speed, $\theta$ the steering angle, $w_e$ the element width and $k$ the element index.

### Selectors

All selectors filter `patterns`, `theta`, `decimations`, `ActiveList`, `DelayLaw`, `AcousticFields` and both AO signals consistently (via `_apply_selection_indices`).

| Method | Description |
|--------|-------------|
| `select_angles(angles)` | Keeps patterns whose angle is in `angles`. |
| `select_shifts(shifts)` | Keeps filename patterns whose quadrature phase (from `get_phase_deterministic`) matches `shifts` (accepts `"0"`, `"90"`, `"180"`, `"270"`, `"pi/2"`, ... or floats in radians). Returns the selected indices. |
| `select_decimations(decimations)` | Keeps patterns whose spatial-frequency bin is in `decimations`. |
| `select_patterns(pattern_names)` | Keeps patterns whose filename is in `pattern_names`. |
| `select_random(N)` | Keeps `N` randomly chosen patterns (sorted indices, without replacement). |

### Field generation and streaming

| Method | Description |
|--------|-------------|
| `generate_acoustic_fields(isGPU=None, GPUdevice=None, fieldDataPath=None, nameBlock=None, generation_type="envelope_squared", show_log=True, max_workers=None, backend=None, materialize=False, vram_fraction=0.95, accumulate_max_bytes=None, host_staging_fraction=1.0/16.0)` | Generates (or loads) the full structured-wave field collection. `generation_type` is `"envelope_squared"`, `"envelope"` or `"field"`; `backend` is `"python"` or `"cpp"`. GPU execution is capped at one k-Wave simulation per device. |
| `stream_acoustic_fields(isGPU=True, GPUdevice=0, generation_type="envelope_squared", show_log=False, backend="python", start_index=0, vram_fraction=0.95, accumulate_max_bytes=None, host_staging_fraction=1.0/16.0)` | Generator yielding `(index, field)` one at a time, without retaining the field list. Lowest host-memory route. |
| `stream_acoustic_fields_multi_gpu(isGPU=True, GPUdevices=(0,), generation_type="envelope_squared", show_log=False, backend="python", start_index=0, vram_fraction=0.95, accumulate_max_bytes=None, host_staging_fraction=1.0/16.0)` | Generator yielding `(index, field)` in pattern order while simulating in parallel on several GPUs (round-robin, one worker per device). |
| `apply_apodisation(alpha=0.3, divergence_deg=0.5)` | Multiplies each field by an angle-aligned Tukey aperture mask (see formula below). |
| `save_AOsignals_matlab(filePath)` | Saves `AOsignal_withTumor`, `theta`, `decimations`, `ActiveList`, `DelayLaw` to a `.mat` file. |
| `load_experimentalAO(pathAO, withTumor=True, h5name='AOsignal')` | Loads an experimental AO signal from `.npy`, `.h5`, `.mat` or `.hdr` into the selected attribute. |
| `check_experimentalAO(activeListPath, withTumor=True)` | Validates experimental AO columns against the active-list ordering and aligns time lengths with the fields. |

Apodisation mask, with probe width $W = N_{elements} \cdot w_e$, field angle $\theta$, divergence $\delta$ = `divergence_deg` and `alpha` $\alpha$:

$$u(z, x) = \frac{\lvert x - z \tan\theta \rvert}{W/2 + z \tan\delta}, \qquad
m(z, x) = \begin{cases} 1 & u \le 1-\alpha \\ \tfrac{1}{2}\left(1 + \cos\!\left(\pi \tfrac{u - (1-\alpha)}{\alpha}\right)\right) & 1-\alpha < u \le 1 \\ 0 & u > 1 \end{cases}$$

### Quadrature demodulation

| Method | Description |
|--------|-------------|
| `demodulate_AOsignal(withTumor=True)` | Groups AO traces by `(spatial_frequency, angle)` and quadrature phase, then combines the four phases into one complex trace per configuration. Returns a dict `(freq_mm^-1, angle_rad) -> complex64 array`. |
| `demodulate_acoustic_fields(max_workers=None)` | Same combination applied to the stored `(Nt, Nz, Nx)` fields. Returns a dict `(freq_mm^-1, angle_rad) -> complex64 field`. Host-resident fields only. |

For each configuration, let $s_0, s_{90}, s_{180}, s_{270}$ be the traces (or fields) acquired with quadrature phases $0, \pi/2, \pi, 3\pi/2$. `demodulate_AOsignal` computes

$$\mathrm{Re}\{y\} = (s_0 - s_{180})\,\frac{\pi}{2}, \qquad \mathrm{Im}\{y\} = -\,(s_{90} - s_{270})\,\frac{\pi}{2}$$

Missing phases are treated as zero; repeated phases are averaged pairwise. Plane-wave traces (spatial frequency 0) are passed through unchanged. Note that `demodulate_acoustic_fields` uses the same real-part convention but does **not** negate the imaginary part: $\mathrm{Im} = (s_{90} - s_{270})\,\pi/2$. The two methods therefore differ by a sign on the imaginary component; keep this in mind when mixing demodulated signals and fields.

### Probe flip and validation

| Method | Description |
|--------|-------------|
| `flip_probe(flipPattern=True, flipAngle=True)` | Mirrors the activation patterns (bit reversal) and/or negates the steering angles, reindexing AO columns and reversing the field x-axis consistently. Returns `self`. Requires filename-based patterns. |
| `check()` | Validates wave type, fields, both AO signals, optical images and shape consistency. Prints a confirmation message. |
| `show_pattern(figsize=(5, 4))` | Displays the transducer activation patterns. |
| `plot_angle_frequency_distribution(figsize=(12, 5))` | Plots the angle and spatial-frequency distribution of the patterns. |

```python
tom = Tomography(params=params, acousticType=WaveType.StructuredWave)
tom.generate_phantom()
tom.generate_medium()
tom.generate_activeList(N=64)
tom.generate_acoustic_fields(fieldDataPath="./fields")
tom.generate_AOsignal(withTumor=True)
tom.generate_AOsignal(withTumor=False)
tom.check()
```

## `Focus`

`Focus(Experiment)` implements a focused-wave acquisition: one focused field per probe element, focused at depth `params.acoustic['emission']['Foc']`. It provides a direct (non-iterative) reconstruction from the AO signals.

```python
def __init__(self, **kwargs):
```

`**kwargs` is forwarded to `Experiment.__init__`. `check()` requires `acousticType=WaveType.FocusedWave`.

| Method | Description |
|--------|-------------|
| `generate_acoustic_fields(fieldDataPath=None, isGPU=None, GPUdevice=None, nameBlock=None, generation_type="envelope_squarred", show_log=False)` | Generates (or loads from `fieldDataPath`) one `FocusedWave` field per probe element, centred at $x_k = (k - (N-1)/2)\,w_e$. Note the default `generation_type` string is spelled `"envelope_squarred"` in the source. |
| `recon_focus(withTumor=True, signals_AO=None, isFiltered=True)` | Reconstructs an `(X, Z)` image from the `(times, N)` AO signals: time truncation, zoom to the grid, then optional filtering (see below). Returns the reconstructed image. |
| `show_recon(withTumor=True, save_dir=None, wave_name=None, figsize=(12, 5))` | Displays the image returned by `recon_focus`. |
| `check()` | Validates wave type, fields, AO signals and optical images. |

`recon_focus` truncates the signals to $N_t$ samples (skipping the first 5) with

$$N_t = \left\lceil \frac{N_z \, dx}{c_0} \, f_t \right\rceil$$

where $N_z$ = `params.general['Nz']`, $dx$ = `params.general['dx']`, $c_0$ = `params.acoustic['medium']['c0']` and $f_t$ = `params.general['ft']`. The truncated `(N_t, N)` block is zoomed (linear) to `(Nz, Nx)`. With `isFiltered=True`, the image is filtered with the diffraction model of the focused beam:

$$\lambda_{us} = \frac{c_0}{f_{US}}, \qquad \mathrm{FWHM}_{axial} = N_{cycles}\,\lambda_{us}, \qquad \sigma_{axial} = \frac{\mathrm{FWHM}_{axial}}{2\sqrt{2\ln 2}}$$

$$\mathrm{FWHM}_{foc} = 1.028\,\lambda_{us}\,\frac{Foc}{N_{piezoFocal}\, w_e}, \qquad w_0 = \frac{\mathrm{FWHM}_{foc}}{2\sqrt{2\ln 2}}, \qquad z_R = \frac{\pi w_0^2}{\lambda_{us}}$$

$$\sigma_{lat}(z) = w_0 \sqrt{1 + \left(\frac{z - Foc}{z_R}\right)^2}$$

| Symbol | Definition |
|--------|------------|
| $\lambda_{us}$ | Ultrasound wavelength at the emission frequency $f_{US}$ |
| $N_{cycles}$ | `params.acoustic['emission']['num_cycles']` |
| $Foc$ | `params.acoustic['emission']['Foc']` (focal depth) |
| $N_{piezoFocal}$ | `params.acoustic['emission']['N_piezoFocal']` (elements used at emission) |
| $w_e$ | Probe element width |
| $w_0$ | Gaussian beam waist radius at the focus |
| $z_R$ | Rayleigh length of the focused beam |

The filter removes the per-column DC component, applies a Gaussian along $z$ with $\sigma_{axial}/dz$, then a Gaussian along $x$ with $\sigma_{lat}(z)/dx$ per row, and finally min-max normalises the image.

## `ExperimentTools` module functions

Module-level helpers in `AOT_biomaps/AOT_Experiment/ExperimentTools.py`.

| Function | Description |
|----------|-------------|
| `select_random_activeList(input_file, output_file, N, seed=None)` | Writes `N` randomly selected lines of an active-list file, preserving source order. Returns the sorted selected indices. |
| `get_selected_indices(input_file, output_file)` | Returns the source-line indices represented in a sampled active-list file (multiset comparison). |
| `calc_mat_os(xm, fx, bool_active_list, signal_type)` | Binary mask matrix $(\mathrm{cos}(2\pi f_x x_m) > 0)$ or $(\sin(2\pi f_x x_m) > 0)$ tiled to the shape of `bool_active_list`; `signal_type` is `'cos'` or `'sin'`. |
| `convert_to_hex_list(matrix)` | Converts a binary `(n_els, n_scans)` matrix to one hex string per column (4-bit nibbles, first element = LSB, assembled MSB-first). |
| `hex_to_binary_profile(hex_string, n_piezos=192)` | Converts a hex pattern to a binary profile of length `n_piezos`. An all-`f` string returns all ones. |
| `binary_to_hex_profile(bits)` | Converts a binary profile back to a hex string. |
| `get_phase_deterministic(profile)` | Infers the quadrature phase ($0$, $\pi/2$, $\pi$ or $3\pi/2$) of a binary profile from its run-length structure. Kept for compatibility. |
| `add_sincos_cpu(R, decimation, theta)` | Combines four-phase quadrature columns of `R` into complex columns: `Iout[:, k] = ((h1 - h2) - 1j*(h3 - h4)) / 2`. Returns `(Iout, theta_u, decim_u)`. |
| `load_AOsignal(AOsignalPath)` | Loads an AO signal from CASToR `.cdh`/`.cdf` or `.npy`. |
| `create_dark_transparent_hot_cmap(vmin=0.0, opacity=1.0)` | Builds a `hot` colormap with a transparent low end (used by the visualisation methods). |
| `flip_probe(active_list_lines, y)` | Reindexes the columns of `y` for a full probe flip (pattern mirror + angle sign). Returns `(y_flipped, new_indices, missing_configs)`. |
| `flip_only_angles(active_list_lines, y)` | Same, inverting only the angles. |
| `flip_only_piezos(active_list_lines, y)` | Same, inverting only the piezo patterns (192-bit mirror). |

## See also

- [Medium API](08-api-medium.md) for `Params`, media and phantom definitions used here.
- [Reconstruction API](10-api-reconstruction.md) for the classes that consume `AOsignal_*` and `AcousticFields`.
- [System matrix API](12-api-smatrix.md) for the storage formats built from the acoustic fields.

---
[Docs Home](README.md) | [Previous](08-api-medium.md) | [Next](10-api-reconstruction.md)
