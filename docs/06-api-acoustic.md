# Acoustic Field API (AOT_Acoustic)

[Docs Home](README.md) | [Previous](05-architecture.md) | [Next](07-api-optic.md)

The `AOT_biomaps.AOT_Acoustic` package generates the acoustic pressure fields that become the rows of the AOT system matrix. It provides an abstract base class `AcousticField`, three concrete wave classes (`StructuredWave`, `PlaneWave`, `FocusedWave`), one placeholder class (`IrregularWave`), and the `AcousticTools` function module. Fields are produced by k-Wave simulation, by an analytic Numba solver (`SIMPLE_SIM`), or loaded from hydrophone acquisitions, then saved as Interfile, HDF5, or NumPy arrays.

## Module Map

| File | Contents |
|------|----------|
| `_mainAcoustic.py` | `AcousticField` abstract base class, k-Wave generation pipelines (streaming and batch) |
| `StructuredWave.py` | `StructuredWave` and its nested `PatternParams` class |
| `PlaneWave.py` | `PlaneWave` (all-elements-active special case of `StructuredWave`) |
| `FocusedWave.py` | `FocusedWave` (geometric focusing on a focal line) |
| `IrregularWave.py` | `IrregularWave` placeholder (not usable, see [status](#irregularwave) below) |
| `AcousticTools.py` | Module-level helper functions (patterns, delays, envelopes, resampling, calibration, GPU memory) |
| `AcousticEnums.py` | `TypeSim`, `Dim`, `FormatSave`, `WaveType`, `ApodType` |

## Enumerations

All enums are defined in `AcousticEnums.py`. Parameter files store the enum **value** (a string), and the code compares against `.value`.

### TypeSim

Selects the field-generation backend (`params.acoustic["typeSim"]`).

| Member | Value | Description |
|--------|-------|-------------|
| `KWAVE` | `'k-wave'` | k-Wave simulation (2D only; the only fully implemented simulation path) |
| `FIELD2` | `'Field2'` | Field II simulation. Not implemented: `generate_field` raises `NotImplementedError` |
| `HYDRO` | `'Hydrophone'` | Hydrophone acquisition. Fields are loaded from measurement files, never simulated |
| `SIMPLE_SIM` | `'SimpleSim'` | Analytic Numba field computed directly on the save grid (testing and fast prototyping) |

### Dim

Field dimension (`params.acoustic["dim"]`).

| Member | Value | Description |
|--------|-------|-------------|
| `D2` | `'2D'` | 2D field in the XZ plane. Supported by k-Wave and SIMPLE_SIM |
| `D3` | `'3D'` | 3D field. Requires `params.general["Yrange"]`; k-Wave 3D generation and 3D loading for KWAVE/SIMPLE_SIM raise `NotImplementedError` (3D loading exists only for HYDRO) |

### FormatSave

Storage format for `save_field` / `load_field`.

| Member | Value | Description |
|--------|-------|-------------|
| `HDR_IMG` | `'.hdr'` | Interfile header (`.hdr`) plus raw float32 binary (`.img`) |
| `H5` | `'.h5'` | HDF5 file, dataset `"data"` (gzip-compressed on save) |
| `NPY` | `'.npy'` | NumPy binary; loaded with `mmap_mode="r"` |

### WaveType

Identifies the concrete wave class (`self.waveType`).

| Member | Value | Description |
|--------|-------|-------------|
| `FocusedWave` | `'focus'` | Geometric focusing on a focal line |
| `StructuredWave` | `'structured'` | Binary ON/OFF activation pattern with steering angle |
| `PlaneWave` | `'plane'` | All elements active, steered plane wave |

Note: the enum has no `IrregularWave` member, although `IrregularWave.py` references one. See the [IrregularWave status](#irregularwave).

### ApodType

Apodization window applied across the probe elements (`params.acoustic["apodType"]`).

| Member | Value | Description |
|--------|-------|-------------|
| `Rectangular` | `'rectangular'` | All-ones window (no apodization) |
| `Hanning` | `'hanning'` | NumPy Hanning window, blended by `apodStrength` |
| `Hamming` | `'hamming'` | NumPy Hamming window, blended by `apodStrength` |
| `Blackman` | `'blackman'` | NumPy Blackman window, blended by `apodStrength` |
| `Gaussian` | `'gaussian'` | Gaussian window; `apodStrength` sets the relative sigma |
| `Tukey` | `'tukey'` | Tukey (cosine-tapered) window; `apodStrength` sets alpha |

## AcousticField (abstract base class)

Defined in `_mainAcoustic.py`. `AcousticField` implements everything shared by the wave classes: parameter validation, burst generation, the k-Wave simulation pipelines, field save/load, probe calibration, and display. It cannot be instantiated directly; subclasses must implement `get_name_field`, `_set_up_source`, `_save2D_HDR_IMG`, and `_generate_acoustic_field_SIMPLE_SIM`.

```python
def __init__(self, params, medium)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `params` | `Params` | (required) | AOT-biomaps parameter object (`AOT_biomaps.Settings.Params`). Raises `TypeError` otherwise |
| `medium` | `Medium` | (required) | Medium and simulation-grid description (see [08-api-medium.md](08-api-medium.md)). Raises `TypeError` otherwise |

Constructor behavior:

- Initializes `field`, `burst`, `delayedSignal`, `last_decimation`, `sensitivity_map`, `cross_talk_matrix` to `None`.
- If `params.acoustic["probe"]["calibration_file"]` is set, calls `set_probe_calibration` on it.
- If `typeSim == TypeSim.KWAVE`, calls `generate_burst_signal()` immediately.
- Raises `ValueError` if `dim == Dim.D3` and `params.general["Yrange"]` is `None`.

### Public methods

| Method | Description |
|--------|-------------|
| `generate_field(...)` | Generate the field for the configured `typeSim` (dispatch, see below) |
| `save_field(filePath, formatSave=FormatSave.HDR_IMG)` | Save `self.field` as Interfile, HDF5, or NumPy |
| `load_field(folderPath, formatSave=FormatSave.HDR_IMG, nameBlock=None)` | Load a field from Interfile, HDF5, or NumPy storage |
| `set_probe_calibration(path, f_us=None, voltage=None)` | Load a probe calibration `.npz` and select the condition nearest to `(f_us, voltage)`; returns `(sensitivity_map, cross_talk_matrix)` |
| `generate_burst_signal()` | Build the excitation burst (`tone_burst(1/dt, f_US, num_cycles)`) for k-Wave |
| `show(use_dB=False, reference=1e6, Vmax=None, figsize=(4, 3))` | Display the temporal maximum-intensity projection of the (squared) envelope |
| `plot_burst_signal(figsize=(4, 3))` | Plot the excitation burst against time in microseconds |
| `animated_plot_AcousticField(desired_duration_ms=5000, save_dir=None, figsize=(4, 3))` | Animate the field frames; returns an IPython `HTML` object (or the `FuncAnimation` if IPython is absent); saves a GIF when `save_dir` is given |
| `get_name_field()` | Abstract. Stable field name used by save/load (e.g. `field_<hex>_<angle>`) |

### generate_field

```python
def generate_field(
    self,
    burst=None,
    isGPU=None,
    GPUdevice=None,
    generation_type="envelope_squared",
    show_log=False,
    backend=None,
    keep_on_gpu=False,
    free_vram=True,
    envelope_lpf_hz=None,
    vram_fraction=0.95,
    accumulate_max_bytes=None,
    host_staging_fraction=1.0 / 16.0,
    host_output_path=None,
    simulation_mode=None,
)
```

Dispatches on `params.acoustic["typeSim"]`: `SIMPLE_SIM` calls the subclass analytic solver; `KWAVE` runs the 2D k-Wave pipeline; `FIELD2` raises `NotImplementedError`; `HYDRO` raises `ValueError` (hydrophone fields are loaded, not simulated). k-Wave with `dim == D3` raises `NotImplementedError`.

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `burst` | `ndarray` or `None` | `None` | Custom emission waveform sampled at the simulation rate `1/dt`. `None` uses the generated tone burst |
| `isGPU` | `bool` or `None` | `None` | Run on GPU. `None` resolves to `config.get_process() == "gpu"` |
| `GPUdevice` | `int` or `None` | `None` | CUDA device index. `None` resolves to `config.select_best_gpu()` |
| `generation_type` | `str` | `"envelope_squared"` | Output representation: `"envelope_squared"` ($I^2+Q^2$), `"envelope"` ($\sqrt{I^2+Q^2}$), or `"field"` (raw pressure) |
| `show_log` | `bool` | `False` | Print progress logs (tqdm bar when available) |
| `backend` | `str` or `None` | `None` | k-Wave backend: `"python"` or `"cpp"` (compiled CUDA binary). `None` selects `"python"`; `"cpp"` falls back to `"python"` with a log line if the binary is unavailable |
| `keep_on_gpu` | `bool` | `False` | Keep the final resampled result as a CuPy array when it fits in available VRAM |
| `free_vram` | `bool` | `True` | Release the CuPy memory pool and FFT plan cache after generation |
| `envelope_lpf_hz` | `float` or `None` | `None` | Envelope low-pass cutoff in Hz. `None` defaults to $0.25\,f_{US}$ |
| `vram_fraction` | `float` | `0.95` | Fraction of currently allocatable VRAM offered to the output buffer/ring. Must be in $(0, 1]$ |
| `accumulate_max_bytes` | `int` or `None` | `None` | Optional caller-defined cap on the output buffer size in bytes |
| `host_staging_fraction` | `float` | `1/16` | Fraction of available host RAM offered to the pinned transfer buffers. Must be in $(0, 1]$ |
| `host_output_path` | `str` or `None` | `None` | Optional `.npy` path for streamed output. `None` assembles the result in host RAM |
| `simulation_mode` | `str` or `None` | `None` | `"stream"`, `"batch"`, or `None` (auto). Auto selects streaming when on GPU with CuPy, the k-Wave `Simulation` API, `backend="python"`, and an envelope output type |

The result is stored in `self.field` with layout `(Nt, Nz, Nx)` (time first), resampled from the simulation grid to the save grid (`general.dx/dz`, `1/general.ft`). The effective sampling is recorded in `self.last_decimation` (keys `Nt`, `Nz`, `Nx`, `dt`, `dz`, `dx`, `t0`).

### save_field and load_field

```python
def save_field(self, filePath, formatSave=FormatSave.HDR_IMG)
def load_field(self, folderPath, formatSave=FormatSave.HDR_IMG, nameBlock=None)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `filePath` | `str` | (required) | Output path (file or directory) for `save_field` |
| `folderPath` | `str` | (required) | Input folder (or file, for HYDRO/NumPy) for `load_field` |
| `formatSave` | `FormatSave` | `FormatSave.HDR_IMG` | Storage format. Must be a `FormatSave` member, else `TypeError` |
| `nameBlock` | `str` or `None` | `None` | HDF5 dataset name for loading. `None` defaults to `"data"` |

Interfile loading maps the `.img` file read-only into memory (`np.memmap`) and restores `last_decimation` from the header scaling factors. HDR_IMG saving snapshots the array to RAM and writes the `.img` atomically (temporary file plus `os.replace`), so save-after-load cycles on the same path are safe. HDR_IMG is not supported for HYDRO acquisitions.

### set_probe_calibration

```python
def set_probe_calibration(self, path, f_us=None, voltage=None)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `path` | `str` | (required) | Path to a `.npz` written by `AcousticTools.save_probe_calibration` |
| `f_us` | `float` or `None` | `None` | Emission frequency in Hz. `None` uses `params.acoustic["f_US"]` |
| `voltage` | `float` or `None` | `None` | Emission voltage in V. `None` uses `params.acoustic["emission"]["voltage"]` |

Raises `ValueError` if the calibration element count differs from `params.acoustic["probe"]["num_elements"]`. The selected maps are stored on `self.sensitivity_map` and `self.cross_talk_matrix` and applied to the k-Wave source in `_set_up_source`.

## I/Q Demodulation and Envelope Extraction

The streaming GPU k-Wave path consumes the pressure one time step at a time and runs a fused I/Q demodulation CUDA kernel (`AcousticTools.get_iq_envelope_kernel`). The batch path computes the same quantity offline with a Hilbert transform (see `calculate_envelope` below). Both produce the envelope that forms the system-matrix rows.

**Mixing at the ultrasound frequency.** At time step $n$ (simulation step $dt$), with $\phi_n = 2\pi f_{US}\, n\, dt \bmod 2\pi$:

$$x_I[n] = 2\,p[n]\cos\phi_n, \qquad x_Q[n] = -2\,p[n]\sin\phi_n$$

where $p[n]$ is the simulated pressure at the voxel and $f_{US}$ is `params.acoustic["f_US"]`.

**Cascaded one-pole low-pass.** Each quadrature passes through two cascaded first-order stages with coefficient

$$\alpha = 1 - e^{-2\pi f_c\, dt}, \qquad f_c = \frac{f_{lpf}}{\sqrt{\sqrt{2}-1}}$$

$$y_1[n] = \alpha\,x[n] + (1-\alpha)\,y_1[n-1], \qquad y_2[n] = \alpha\,y_1[n] + (1-\alpha)\,y_2[n-1]$$

where $f_{lpf}$ is `envelope_lpf_hz` (default $0.25\,f_{US}$) and $f_c$ is the pole corner, placed so the two stages approximate a second-order low-pass with cutoff $f_{lpf}$. The filter group delay is

$$\tau_g = 2\,\frac{1-\alpha}{\alpha}\,dt$$

and envelope output starts at frame $n_0 = \lceil \tau_g / dt \rceil$ (recorded as `t0 = n_0\,dt - \tau_g` in `last_decimation`).

**Envelope.** With $I = y_2^{I}$ and $Q = y_2^{Q}$ the stage-2 outputs:

$$E^2 = I^2 + Q^2 \quad (\texttt{generation\_type="envelope\_squared"}), \qquad E = \sqrt{I^2 + Q^2} \quad (\texttt{"envelope"})$$

The offline equivalent (`AcousticTools.calculate_envelope`) uses the analytic signal: for pressure $p$ and its Hilbert quadrature $\hat{H}(p)$,

$$|s| = \sqrt{p^2 + \hat{H}(p)^2}$$

## StructuredWave

Defined in `StructuredWave.py`. Generates a field from a binary ON/OFF piezo activation pattern plus a steering angle. The pattern is stored as a hex string (`activeList`) of length `num_elements // 4`; each hex digit encodes 4 elements.

```python
def __init__(self, fileName=None, angle=None, space_0=None, space_1=None,
             move_head_0_2tail=None, move_tail_1_2head=None, **kwargs)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `fileName` | `str` or `None` | `None` | Existing field name of the form `<activelistHEX>_<angle>`; the pattern and angle are parsed from it |
| `angle` | `float` or `None` | `None` | Steering angle in degrees |
| `space_0` | `int` or `None` | `None` | Number of consecutive OFF elements in the pattern unit |
| `space_1` | `int` or `None` | `None` | Number of consecutive ON elements in the pattern unit |
| `move_head_0_2tail` | `int` or `None` | `None` | Number of zeros moved from head to tail of the pattern |
| `move_tail_1_2head` | `int` or `None` | `None` | Number of ones moved from tail to head of the pattern |
| `**kwargs` | | | Must contain `params` and `medium`, forwarded to `AcousticField` |

Exactly one construction mode is valid: either `fileName`, or all of `angle`, `space_0`, `space_1`, `move_head_0_2tail`, `move_tail_1_2head`. Anything else raises `ValueError`.

### PatternParams

Nested class `StructuredWave.PatternParams` builds the binary pattern.

```python
def __init__(self, space_0, space_1, move_head_0_2tail, move_tail_1_2head, len_hex)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `space_0` | `int` | (required) | Zeros per pattern unit |
| `space_1` | `int` | (required) | Ones per pattern unit |
| `move_head_0_2tail` | `int` | (required) | Zeros rotated from head to tail |
| `move_tail_1_2head` | `int` | (required) | Ones rotated from tail to head |
| `len_hex` | `int` | (required) | Pattern length in hex digits (`num_elements // 4`) |

The unit `"0"*space_0 + "1"*space_1` is repeated and truncated to `len_hex * 4` bits, the optional rotations are applied, and the result is converted to a zero-padded hex string.

| Method | Description |
|--------|-------------|
| `generate_pattern()` | Return the pattern as a hex string |
| `generate_paths(angles, base_path)` | Return the list of `field_<hex>_<angle>.hdr` paths for the given angles |
| `to_string()` | Return `"<space_0>_<space_1>_<move_head_0_2tail>_<move_tail_1_2head>"` |
| `describe()` | Return a readable description string |

### Steering delay law

In `_set_up_source`, element $i$ (0-based, $N$ elements, pitch $p$ = `element_width + element_kerf`) receives the delay

$$\tau_i^{(0)} = \frac{x_i \cdot p \cdot \sin\theta}{c_0}, \qquad x_i = i - \frac{N-1}{2}$$

where $\theta$ is `angle` in degrees, $c_0$ is `medium.c_mean`, and $x_i$ is the centered element index. The implemented signal uses the shifted, non-negative form

$$\tau_i = \tau_i^{(0)} - \min_j \tau_j^{(0)} + 10\,dt$$

with $dt$ the simulation time step. Delays are **not** rounded to integer samples; they are applied with exact band-limited fractional delays (see `apply_fractional_delays`).

### Pattern spatial frequency

`self.f_s` is set at construction to `get_frequency(activeList, num_elements, dx_sim)`: the dominant positive-frequency bin of the rFFT of the binary profile $b \in \{0,1\}^N$,

$$k^* = \arg\max_{k \ge 1} \left|\mathrm{rFFT}(b)_k\right|, \qquad f_s = \frac{k^*}{N \cdot dx_{sim}}$$

`get_frequency` returns the integer bin $k^*$ (an all-active pattern returns 0); the physical frequency follows with the element pitch. It is computed on the simulation grid and does not change with the save resolution.

### Apodization

Controlled by `params.acoustic["useApod"]` (bool, or the strings `'true'`/`'1'`/`'yes'`), `"apodType"` (`ApodType` or string), and `"apodStrength"` $s \in [0,1]$ (clipped). When disabled, the window is all ones. With $e_i = i - (N-1)/2$:

| Window | Formula |
|--------|---------|
| Rectangular | $w_i = 1$ |
| Gaussian | $w_i = \exp\!\left(-\tfrac{1}{2}(e_i/\sigma_g)^2\right)$, $\sigma_g = \max(s, 10^{-3})\,(N-1)/2$ |
| Tukey | `tukey_window(N, alpha=max(s, 1e-3))` |
| Hanning / Hamming / Blackman | $w = 1 + s\,(w_0 - 1)$, with $w_0$ the corresponding NumPy window |

The window is normalized by its maximum and multiplied by the active-element mask before being applied to the per-element signals.

### Public methods

| Method | Description |
|--------|-------------|
| `get_name_field()` | Return `field_<activeList>_<format_angle(angle)>` |
| `plot_delay(figsize=(4, 3))` | Plot the time of the maximum of each delayed signal (wavefront visualization) |
| `generate_field(...)`, `save_field(...)`, `load_field(...)`, `show(...)` | Inherited from `AcousticField` |

`StructuredWave` also implements `_generate_acoustic_field_SIMPLE_SIM(show_log=False)`: an analytic Numba field computed directly on the save grid, with an internal fine grid refined by $F = 4\max(1, \mathrm{round}(dx/dx_{sim}))$ and a Hanning ($\sin^2$) temporal burst envelope.

## PlaneWave

Defined in `PlaneWave.py`. All-elements-active special case of `StructuredWave`: the constructor builds the pattern with `space_0=0`, `space_1=192`, no rotations. The pattern unit is 192 ones, repeated and truncated to the probe length, which yields an all-ones activation.

```python
def __init__(self, angle, **kwargs)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `angle` | `float` | (required) | Steering angle in degrees. Must lie in $[-20, 20]$, else `ValueError` |
| `**kwargs` | | | Must contain `params` and `medium` |

The steering delay law is the `StructuredWave` law above. `get_name_field()` returns `field_<activeList>_<format_angle(angle)>`.

## FocusedWave

Defined in `FocusedWave.py`. Geometric focusing on a vertical focal line at $x = x_f$ (`focal_line`), with focal depth $z_f$ = `params.acoustic["emission"]["Foc"]`.

```python
def __init__(self, focal_line, **kwargs)
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `focal_line` | `float` | (required) | X-coordinate of the focal line, in meters |
| `**kwargs` | | | Must contain `params` and `medium` |

### Focusing delay law

For element $i$ at lateral position $x_i$, the distance to the focal point $(x_f, z_f)$ and the delay are

$$d_i = \sqrt{(x_i - x_f)^2 + z_f^2}, \qquad \tau_i = \frac{d_{max} - d_i}{c_0}$$

where $d_{max}$ is the maximum distance over the active elements (the farthest element emits first). Only elements within the transmit aperture are active: $|x_i - x_f| \le z_f/4$ (total aperture $z_f/2$). The implemented delays are clipped at 0, then shifted by $-\min_{active}\tau + 10\,dt$, and applied as exact fractional delays. The emission waveform priority is: explicit `burst` argument, then `self.custom_burst`, then a generated tone burst.

### Public methods

| Method | Description |
|--------|-------------|
| `get_name_field()` | Return `field_focused_X<x_f mm>.2f_Z<z_f mm>.2f` |
| `plot_delay(figsize=(4, 3))` | Plot the time of the maximum of each delayed signal |

Limitations, stated plainly:

- `_generate_acoustic_field_SIMPLE_SIM` raises `NotImplementedError`: SIMPLE_SIM is not available for `FocusedWave`; use k-Wave.
- `_save2D_HDR_IMG` calls `self.getName_field()`, which does not exist (the defined method is `get_name_field`). Saving a `FocusedWave` field in HDR_IMG format therefore fails inside the method's error handler. Use `FormatSave.H5` or `FormatSave.NPY`, or load/save through another wave object.

## IrregularWave

Defined in `IrregularWave.py`. **This class is a placeholder and is not usable in this version.** Stated plainly:

- `WaveType` has no `IrregularWave` member, so `self.waveType = WaveType.IrregularWave` in the constructor raises `AttributeError`.
- The class does not implement the abstract methods `_generate_acoustic_field_SIMPLE_SIM` and `_set_up_source`, so Python refuses instantiation (`TypeError: Can't instantiate abstract class`).
- `get_name_field`, `_generate_2Dacoustic_field_KWAVE`, and `_save2D_HDR_IMG` all raise `NotImplementedError`.

The only concrete code is `_generate_diverse_structurations(num_elements, num_sequences, num_frequencies)`, which builds random ON/OFF patterns by summing $\cos(2\pi f i / N)$ over `num_frequencies` randomly chosen spatial frequencies ($1 \le f \le N/2$) and binarizing at 0. It returns `(structurations, chosen_frequencies)` and is not wired into any generation path.

## AcousticTools

Module-level functions in `AcousticTools.py`. All array helpers accept a namespace argument `xp` (`numpy` or `cupy`); the default is CuPy when available.

### Naming and pattern helpers

| Function | Description |
|----------|-------------|
| `format_angle(a)` | Format an angle for file names: `'0'` + two digits if positive, `'1'` + two digits if negative (e.g. `45 -> "045"`, `-45 -> "145"`) |
| `get_angle(pathFile)` | Parse the angle (int, degrees) from the last `_`-separated filename segment (`'0'` prefix positive, `'1'` negative) |
| `get_pattern(pathFile)` | Extract the pattern string between the first and last `_` of a filename |
| `detect_space_0_and_space_1(hex_string)` | Return `(space_0, space_1)`: lengths of the longest runs of 0s and 1s in the binary expansion |
| `hex_to_binary_profile(hex_string, n_piezos=192)` | Convert a hex pattern to a 0/1 array of length `n_piezos` (padded/truncated); an all-`'f'` string returns all ones |
| `get_frequency(fileName, num_elements, dx)` | Dominant positive-frequency rFFT bin (int) of the pattern; 0 for all-active. `dx` is validated but cancels from the normalized bin index |
| `next_power_of_2(n)` | Smallest power of two $\ge n$ |
| `loadmat(param_path_mat)` | Load a MATLAB `.mat` file into a dict (wraps `scipy.io.loadmat`) |

### Delays and angles

| Function | Description |
|----------|-------------|
| `apply_fractional_delays(burst_sig, dt, delays_sec)` | Exact band-limited fractional delay of a 1-D burst, one output row per delay (see formula below) |
| `calculate_angle_from_delays(delays, num_elements=192, pitch=0.2e-3, c=1540)` | Estimate the steering angle in degrees from per-element delays by linear regression (see formula below); returns a rounded `int` |
| `get_piezo_to_grid_mapping(Nx, dx, num_elements, element_width, pitch, probe_start_x, active_list)` | Map active elements to grid pixels with exact fractional coverage; returns a list of `(element_index, pixel_index, weight)` |
| `compute_field_numba(...)` | Numba parallel kernel for the SIMPLE_SIM propagation loop (internal use) |

Fractional delays are applied as an FFT phase ramp, the exact band-limited (sinc) interpolation of a shift:

$$s_\tau[n] = \mathcal{F}^{-1}\left\{ S(f)\, e^{-2\pi i f \tau} \right\}[n]$$

where $S(f)$ is the rFFT of the zero-padded burst (padding $N + \lceil \tau_{max}/dt \rceil + 1$ samples prevents wrap-around), $f$ the frequency axis, and $\tau \ge 0$ the delay. The output shape is `(M, N + ceil(max_delay/dt) + 1)` for `M` delays. Integer rounding of $\tau/dt$ is deliberately avoided: at coarse CFL the inter-element delay step is much smaller than $dt$ and rounding collapses the steering law.

The angle recovery fits a line $\tau(x) = a\,x + b$ by least squares over the centered element positions $x_i$ and inverts the steering law:

$$\theta = \arcsin(a \cdot c)$$

with $c$ the sound speed; the sign is taken from the position of the maximum delay (left half negative, right half positive, center zero).

### Envelope and resampling

| Function | Description |
|----------|-------------|
| `hilbert_transform(field, xp=None, axis=-1, show_log=False)` | Real Hilbert quadrature via one-sided FFTs (rFFT, $-i$ on positive frequencies, irFFT), padded to `next_fast_len` and trimmed |
| `hilbert_analytic(field, xp=None, show_log=False)` | Analytic signal `field + 1j * hilbert_transform(field)` |
| `calculate_envelope_squared(field, xp=None, chunk_size=None, in_place=True, time_axis=-1, show_log=False)` | Squared envelope $p^2 + \hat{H}(p)^2$ computed in spatial chunks; can overwrite a float32 input in place |
| `calculate_envelope(field, xp=None, chunk_size=None, in_place=True, show_log=False, time_axis=-1)` | Envelope $\lvert s\rvert = \sqrt{p^2 + \hat{H}(p)^2}$ (square root of the above) |
| `resample_bandlimited(field, axis, M, xp=None, chunk_size=None, out=None)` | Anti-aliased spectral resampling of one axis to length `M` (see formula below); supports host arrays, GPU arrays, and memmap destinations with tiled GPU processing |
| `resample_field(field, target_sizes, xp=None, time_axis=-1)` | Resample a 3-D field to `(Nt, Nz, Nx)` target sizes, converting layout if needed |
| `compute_target_sizes(Nx, Nz, Nt, dx, dz, dt, target_dt, target_dx, target_dz)` | Output dimensions `(Nt, Nz, Nx)` and effective spacings `(dt, dz, dx)` for a resampling target |
| `tukey_window(N, alpha=0.5)` | Tukey window; `alpha=0` rectangular, `alpha=1` Hanning |
| `sensor_data_to_grid(data, Nx, Nz, backend="python", xp=None)` | Reshape flat sensor data to the k-Wave grid layout `(Nx, Nz, Nt)` |
| `to_pipeline_layout(field, time_axis=-1, xp=None)` | Convert `(Nx, Nz, Nt)` to the storage layout `(Nt, Nz, Nx)`, C-contiguous |

`resample_bandlimited` truncates or pads the rFFT spectrum to $M_k = M/2 + 1$ bins, applies a raised-cosine anti-aliasing taper, scales by $M/N$, and inverse-transforms. With $k_c = \min(N, M)/2$ and bin index $k$, the taper is

$$w(k) = \begin{cases} 1 & k \le 0.70\,k_c \\ \tfrac{1}{2}\left[1 + \cos\!\left(\pi \dfrac{k - 0.70\,k_c}{0.30\,k_c}\right)\right] & 0.70\,k_c < k \le k_c \\ 0 & k > k_c \end{cases}$$

### Probe calibration

The calibration stores per-element emission sensitivity and an element-to-element cross-talk matrix for each `(frequency, voltage)` condition. Format version: `CALIBRATION_FORMAT_VERSION = 1`.

| Function | Description |
|----------|-------------|
| `save_probe_calibration(path, sensitivity, cross_talk, frequencies_hz, voltages_v, probe=None, meta=None)` | Write a calibration `.npz`. `sensitivity` has shape `(n_freq, n_volt, N)`, `cross_talk` `(n_freq, n_volt, N, N)` with `cross_talk[i, j]` the fraction of element $j$'s signal appearing on element $i$ (diagonal 1) |
| `load_probe_calibration(path)` | Load and validate a calibration file; returns a dict with `sensitivity`, `cross_talk`, `frequencies_hz`, `voltages_v`, `probe`, `meta` |
| `select_calibration_condition(calibration, f_us, voltage)` | Return `(sensitivity_map, cross_talk_matrix)` for the condition nearest to `(f_us, voltage)` |
| `apply_probe_calibration(element_signals, sensitivity_map=None, cross_talk_matrix=None)` | Apply sensitivity then cross-talk to per-element signals `(N, n_samples)`; with both maps `None` the input is returned unchanged |

The emitted signal of element $i$ becomes

$$\mathrm{emitted}_i = \sum_j C_{ij}\; \sigma_j\; s_j$$

where $C$ is the cross-talk matrix, $\sigma_j$ the per-element sensitivity, and $s_j$ the element signal. Dead elements are handled by setting their sensitivity to 0 (see the `dead_piezo` argument of the internal k-Wave setup).

### GPU memory and streaming helpers

| Function | Description |
|----------|-------------|
| `get_gpu_memory_info(xp=None)` | Driver free/total bytes plus CuPy pool used/cached bytes and `allocatable_bytes` (driver free + pool cached) |
| `get_gpu_output_budget_bytes(xp=None, fraction=0.95, cap_bytes=None)` | Byte budget for a large GPU output buffer: `fraction` of allocatable memory, optionally capped |
| `get_available_host_memory_bytes()` | Available host RAM in bytes (via `psutil` or `sysconf`), `None` if unknown |
| `get_transfer_chunk_frames(ring_frames, frame_bytes, host_staging_fraction=1/16, n_buffers=2, target_segments=None)` | Choose a transfer chunk size from ring capacity and host RAM |
| `allocate_pinned_staging_buffers(frame_shape, requested_frames, n_buffers=2, dtype=np.float32)` | Allocate pinned host staging arrays, halving the frame count on out-of-memory; returns `(owners, arrays, frames)` |
| `clear_gpu_memory(xp=None, clear_fft_plans=False)` | Free unused CuPy pool blocks (and optionally the FFT plan cache) |
| `print_gpu_memory_state(xp, label="GPU")` | Print driver/pool/FFT-plan memory state |
| `gpu_mem_checkpoint(label, xp=cp)` | Print a labeled CUDA memory checkpoint |
| `get_iq_envelope_kernel()` | Lazily compiled CUDA kernel for the streaming I/Q demodulation (see [I/Q demodulation](#iq-demodulation-and-envelope-extraction)) |
| `calculate_hilbert_memmap_gpu(pressure, GPUdevice, generation_type="envelope_squared", workspace_fraction=0.45, workspace_multiplier=12.0, show_log=True)` | GPU Hilbert envelope of a host-resident `(Nt, Nz, Nx)` history, processed in spatial tiles |
| `resample_host_history_gpu(source, sizes, GPUdevice, work_directory, show_log=True)` | Band-limited resampling of a host history on the GPU, with memmap intermediates |

## Example

```python
from AOT_biomaps.Settings import Params
from AOT_biomaps.AOT_Medium import HomogeneousMedium
from AOT_biomaps.AOT_Acoustic import PlaneWave, FormatSave

params = Params("params.json")

medium = HomogeneousMedium(params=params)
medium.generate_medium()

wave = PlaneWave(angle=10, params=params, medium=medium)
wave.generate_field(generation_type="envelope_squared", isGPU=True)
wave.show(use_dB=True)
wave.save_field("system_matrix", formatSave=FormatSave.HDR_IMG)
```

---

[Docs Home](README.md) | [Previous](05-architecture.md) | [Next](07-api-optic.md)
