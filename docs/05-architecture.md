# Architecture

[Docs Home](README.md) | [Previous](04-configuration.md) | [Next](06-api-acoustic.md)

This page describes the package layout of AOT_biomaps 2.9.1120, the data flow from configuration to reconstruction, the abstract base classes, and the design decisions (singleton config, enum dispatch, dual CPU/GPU backend, memory management, SMatrix formats). All signatures were verified against the source code.

## Package tree

```text
AOT_biomaps/
|-- __init__.py                  Package init: system-deps check, CuPy detection, imports, initialize()
|-- Config.py                    Singleton Config: CPU/GPU process, GPU selection, device info
|-- Settings.py                  Params: JSON loading, derived grids, coherence checks
|-- system_deps.py               k-Wave system library check (Linux libsz/aec/fftw3, Windows szip.dll)
|-- AOT_Medium/
|   |-- _mainMedium.py           Medium ABC: simulation kgrid, CFL resolution of f_AQ, save/load
|   |-- HomogeneousMedium.py     Uniform phantom with air/water background fill
|   |-- PVAMedium.py             PVA heterogeneous phantom
|   |-- BubbleMedium.py          Bubble phantom
|   `-- MediumEnums.py           PhantomType enum
|-- AOT_Acoustic/
|   |-- _mainAcoustic.py         AcousticField ABC: k-Wave generation, GPU streaming I/Q pipeline, I/O
|   |-- FocusedWave.py           Focused wave (geometric delays per element)
|   |-- StructuredWave.py        Structured coded-aperture wave + analytic Numba SIMPLE_SIM
|   |-- PlaneWave.py             Plane wave (subclass of StructuredWave)
|   |-- IrregularWave.py         Placeholder for irregular waves (not implemented)
|   |-- AcousticEnums.py         TypeSim, Dim, WaveType, FormatSave, ApodType enums
|   `-- AcousticTools.py         Numba/CUDA kernels, band-limited resampling, probe calibration
|-- AOT_Experiment/
|   |-- _mainExperiment.py       Experiment ABC: AO forward model, noise, field memory management
|   |-- Tomography.py            Tomography experiment: patterns, multi-GPU field streaming
|   |-- Focus.py                 Focus experiment: per-element fields, focus reconstruction
|   `-- ExperimentTools.py       AO signal loading, custom colormaps
|-- AOT_Optic/
|   |-- _mainOptic.py            Phantom: applies absorbers to the laser field, ROI masks
|   |-- Laser.py                 Laser beam intensity (Gaussian implemented)
|   |-- Absorber.py              Absorber data class
|   `-- OpticEnums.py            OpticFieldType enum
`-- AOT_Recon/
    |-- _mainRecon.py            Recon ABC: metrics (MSE, SSIM, CRC), result saving
    |-- AlgebraicRecon.py        Iterative reconstruction (9 optimizers) + CASToR bridge
    |-- AnalyticRecon.py         Analytic reconstruction (iFOURIER, iRADON) + grid resampling
    |-- DeepLearningRecon.py     Placeholder (no-op stubs)
    |-- ReconEnums.py            ReconType, OptimizerType, PotentialType, SMatrixType, etc.
    |-- ReconTools.py            get_array_module, mse, GPU availability helpers
    |-- AOT_biomaps_kernels.cu   CUDA kernels, compiled at runtime with cp.RawModule
    |-- AOT_Optimizers/          MLEM, PGD, FISTA, MAPEM, DEPIERRO, PPGMLEM, PGC, PDHG, LBFGS
    |-- AOT_SMatrix/             SMatrix ABC + SMatrix_DENSE, SMatrix_CSR, SMatrix_SELL
    `-- AOT_Preconditioner/      Preconditioner ABC + NoPreconditioner, DiagPreconditioner
```

## Data flow

The forward model computed by `Experiment.generate_AOsignal` is

$$y(t, i) = \sum_{z,x} A(t, z, x, i) \cdot \lambda(z, x)$$

where $A(t, z, x, i)$ is the acoustic field of emission $i$ at time $t$ and voxel $(z, x)$, and $\lambda(z, x)$ is the optical map (the phantom with absorbers when `withTumor=True`, the bare laser intensity otherwise). The SMatrix stores $A$ in matrix form so that $y = A\lambda$ becomes a matrix-vector product; reconstruction inverts it iteratively.

```mermaid
flowchart TD
    P["Params (JSON configuration)"] --> M["Medium"]
    P --> PH["Phantom (Laser + Absorbers)"]
    M --> AF["AcousticFields (FocusedWave, StructuredWave, PlaneWave)"]
    AF --> EX["Experiment (Tomography or Focus)"]
    PH --> EX
    EX --> Y["AO signal y = A lambda"]
    Y --> SM["SMatrix (DENSE, CSR, SELL)"]
    SM --> OPT["Optimizer (MLEM, PGD, PDHG, ...)"]
    OPT --> REC["Recon (AlgebraicRecon or AnalyticRecon)"]
    REC --> MET["Metrics (MSE, SSIM, CRC)"]
```

## Core abstractions

Six abstract base classes define the extension points. Concrete classes inherit from them; dispatch inside the library is enum-driven (see below).

### Medium (AOT_Medium/_mainMedium.py)

Builds the simulation kgrid from the parameter schema, resolves `f_AQ` from the CFL condition when `"AUTO"`, derives `Nt` from the geometry when absent, and exposes the save targets (`dx_save`, `dz_save`, `dt_save`). Subclasses implement `generate_medium()`.

```python
def __init__(self, params):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `params` | Params | required | Configuration object (see [Configuration](04-configuration.md)). |

| Method | Description |
|--------|-------------|
| `generate_medium()` | Abstract. Build the medium property maps on the simulation grid. |
| `save_medium(folderPath, fileName="medium")` | Save the medium state to a `.npy` file with a format-version and grid-geometry metadata block. |
| `load_medium(folderPath, fileName="medium", allow_class_mismatch=False, allow_grid_mismatch=False)` | Load a saved medium; validates class name, grid geometry, and format version against the current params. |
| `plot_medium_properties(figsize=(12, 5), ...)` | Plot sound-speed and density maps. |

Concrete subclasses: `HomogeneousMedium`, `PVAMedium`, `BubbleMedium` (all `__init__(self, **kwargs)`).

### AcousticField (AOT_Acoustic/_mainAcoustic.py)

Generates, saves, and loads acoustic fields. The k-Wave GPU path uses a streaming I/Q demodulation pipeline: pressure is consumed one time step at a time and the envelope is written directly to a VRAM output buffer, with a ring buffer and pinned host staging buffers when the output does not fit in VRAM.

```python
def __init__(self, params, medium):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `params` | Params | required | Configuration object. |
| `medium` | Medium | required | Medium and simulation-grid description. |

| Method | Description |
|--------|-------------|
| `generate_field(burst=None, isGPU=None, GPUdevice=None, generation_type="envelope_squared", show_log=False, backend=None, keep_on_gpu=False, free_vram=True, envelope_lpf_hz=None, vram_fraction=0.95, accumulate_max_bytes=None, host_staging_fraction=1.0/16.0, host_output_path=None, simulation_mode=None)` | Generate the field for the configured `typeSim`. |
| `save_field(filePath, formatSave=FormatSave.HDR_IMG)` | Save to Interfile (`.hdr`/`.img`), HDF5 (`.h5`), or NumPy (`.npy`). |
| `load_field(folderPath, formatSave=FormatSave.HDR_IMG, nameBlock=None)` | Load a field; `.npy` loads are memmap-backed (`mmap_mode="r"`). |
| `set_probe_calibration(path, f_us=None, voltage=None)` | Load a `.npz` probe calibration and select the condition nearest to `(f_us, voltage)`. |
| `generate_burst_signal()` | Build the tone-burst excitation (k-Wave only). |
| `show(use_dB=False, reference=1e6, Vmax=None, figsize=(4, 3))` | Maximum-intensity projection of the squared envelope. |
| `get_name_field()` | Abstract. Stable field name used by save/load. |

Concrete subclasses: `FocusedWave(focal_line, **kwargs)`, `StructuredWave(fileName=None, angle=None, space_0=None, space_1=None, move_head_0_2tail=None, move_tail_1_2head=None, **kwargs)`, `PlaneWave(angle, **kwargs)` (extends `StructuredWave`), `IrregularWave(**kwargs)` (placeholder, see [Contributing](13-contributing.md)).

### Experiment (AOT_Experiment/_mainExperiment.py)

Owns the medium, the acoustic-field collection, the optical phantom, and the AO signals. Computes the AO forward model $y = A\lambda$ where the fields reside (GPU, RAM, or disk) without copying full fields to VRAM.

```python
def __init__(self, params, acousticType=WaveType.StructuredWave, formatSave=FormatSave.HDR_IMG):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `params` | Params | required | Configuration object. |
| `acousticType` | WaveType | `WaveType.StructuredWave` | Wave type of the experiment. |
| `formatSave` | FormatSave | `FormatSave.HDR_IMG` | File format for field save/load. |

| Method | Description |
|--------|-------------|
| `generate_phantom()` | Build the `Phantom` (laser + absorbers) into `OpticImage`. |
| `generate_medium()` | Dispatch on `medium.type` (`PhantomType`) and build the medium. |
| `generate_acoustic_fields(...)` | Abstract. Generate or load the field collection. |
| `generate_AOsignal(withTumor=True, AOsignalDataPath=None, n_workers=16)` | Evaluate $y(t,i) = \sum_{z,x} A(t,z,x,i)\,\lambda(z,x)$; returns a float32 array of shape `(Nt, N_fields)`. |
| `add_noise(y=None, noiseType='gaussian', snr_dB=20.0, ...)` | Add Gaussian, Poisson, or experimental noise to AO signals. |
| `release_fields(fieldDataPath=None, lazy_reload=False)` | Release field arrays, optionally reopening disk-backed views. |
| `cut_acoustic_fields(max_t, min_t=0, show_log=True)` | Crop every field along time by sample indices (view-based). |
| `reduce_dims(mode="avg")` | Downsample each `(time, z, x)` field by two on all axes. |
| `check()` | Abstract. Validate that the concrete experiment contains all required data. |

Concrete subclasses: `Tomography(**kwargs)` (structured/plane-wave patterns, multi-GPU streaming) and `Focus(**kwargs)` (per-element focused fields, `recon_focus`).

### Recon (AOT_Recon/_mainRecon.py)

Base class for reconstruction algorithms. Requires a `Tomography` experiment (raises `TypeError` otherwise). Holds the results (`reconPhantom`, `reconLaser`) and the metrics (`MSE`, `SSIM`, `CRC`).

```python
def __init__(self, experiment, saveDir = None, isGPU = config.get_process() == 'gpu', isMultiCPU = True):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `experiment` | Tomography | required | Experiment providing fields, AO signals, and the optical phantom. |
| `saveDir` | str or None | None | Directory for saved results. |
| `isGPU` | bool | `config.get_process() == 'gpu'` | Run on GPU when True. |
| `isMultiCPU` | bool | True | Allow multithreaded CPU execution. |

| Method | Description |
|--------|-------------|
| `run(...)` | Abstract. Execute the reconstruction. |
| `save(withTumor=True, overwrite=False, date=None, show_logs=True)` | Save `reconPhantom`/`reconLaser` and iteration indices as `.npy`. |
| `check_existing_file(date=None, withTumor=True)` | Abstract. Check for an existing result file. |
| `calculate_MSE(withTumor=True, ground_truth=None)` | Mean squared error against the ground truth. |
| `calculate_SSIM(withTumor=True, show_log=False)` | Structural similarity index against the ground truth. |
| `calculate_CRC(use_ROI=True, per_tumor=False)` | Contrast Recovery Coefficient over the absorber ROIs. |

Concrete subclasses: `AlgebraicRecon` (iterative, 9 optimizers), `AnalyticRecon` (`__init__(self, analyticType, Lc=None, **kwargs)`; `AnalyticType.iFOURIER` / `iRADON`), `DeepLearningRecon` (placeholder: its `run()` dispatches to empty `pass` stubs).

`AlgebraicRecon` constructor (abridged; full signature in `AOT_Recon/AlgebraicRecon.py`):

```python
def __init__(
    self,
    optimizer: OptimizerType = OptimizerType.MLEM,
    potentialFunction: Optional[PotentialType] = None,
    numIterations: int = 100,
    numSubsets: int = 1,
    smatrixType: SMatrixType = SMatrixType.SELL,
    sparseThreshold: float = 0.1,
    blockRows: int = 64,
    sliceHeight: int = 64,
    sigma_sell: int = 4096,
    preconditionerType: Optional[PreconditionerType] = PreconditionerType.NONE,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    delta: Optional[float] = None,
    **kwargs
):
```

The nine optimizers (one module each in `AOT_Recon/AOT_Optimizers/`): MLEM, PGD, FISTA, MAPEM, DEPIERRO, PPGMLEM, PGC, PDHG, LBFGS. Note that `FISTA.py` exists and is used by `AlgebraicRecon`, but the package `__init__.py` re-exports only the other eight.

### SMatrix (AOT_Recon/AOT_SMatrix/_mainSMatrix.py)

Abstract base for the system matrix $A$ in $y = A\lambda$. Handles device placement (`'cpu'` or `'gpu:<index>'`), CUDA module compilation, normalization factors, and preconditioner storage. Supports use as a context manager.

```python
def __init__(self, experiment=None, isComplexSMatrix: bool = False, device: Optional[str] = None):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `experiment` | Experiment or None | None | Source of the acoustic fields; dimensions `N`, `T`, `Z`, `X` are read from it. |
| `isComplexSMatrix` | bool | False | Use complex64 (4-phase quadrature) instead of float32 values. |
| `device` | str or None | None | `'cpu'` or `'gpu:<index>'`; auto-detected when None or invalid. |

| Method | Description |
|--------|-------------|
| `allocate()` / `allocate_on_the_fly(**kwargs)` | Allocate matrix storage; the on-the-fly variant syncs with the current acoustic fields and experiment. |
| `forward_projection(theta)` | Compute $y = A\theta$. |
| `backward_projection(e)` | Compute $A^{\top} e$. |
| `compute_norm_factor()` | Compute the normalization factor. |
| `compute_hessian_diagonal()` | Diagonal of $A^{\top}A$, used by preconditioners and step sizes. |
| `save_SMatrix(filePath)` / `load_SMatrix(filePath)` | Persist the matrix (format-tagged). |
| `free()` | Release CPU and GPU storage. |
| `load_module()` | Compile/load the CUDA kernels with `cp.RawModule` (class-level cache shared by all formats). |

Concrete subclasses: `SMatrix_DENSE`, `SMatrix_CSR`, `SMatrix_SELL` (see [SMatrix formats](#smatrix-formats) and [12-api-smatrix.md](12-api-smatrix.md)).

### Preconditioner (AOT_Recon/AOT_Preconditioner/_mainPreconditioner.py)

Applies a preconditioner $M^{-1}$ to iterative updates. `get_array_module()` returns CuPy or NumPy based on the SMatrix device, so preconditioners run on the same backend as the matrix.

```python
def __init__(self, SMatrix):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `SMatrix` | SMatrix | required | The system matrix to precondition. |

| Method | Description |
|--------|-------------|
| `get_name()` | Abstract. Preconditioner name. |
| `build()` | Abstract. Build internal data. |
| `apply_inverse(x)` | Abstract. Compute $M^{-1}x$. |

Concrete subclasses: `NoPreconditioner` (identity) and `DiagPreconditioner` (diagonal $M$ built from $A^{\top}\mathbf{1}$), selected with `PreconditionerType.NONE` / `DIAGONAL`.

## Singleton Config and enum-driven dispatch

`Config` (`AOT_biomaps/Config.py`) is a singleton: `__new__` returns the single instance and the module instantiates it once as `config`. It holds the compute process (`'cpu'`/`'gpu'`), GPU count and best GPU, CPU count, available memory, and batch size. All modules import this same object, so `config.set_process('gpu')` affects the whole library. Two honest caveats verified in the source: `get_memory_usage()` is a stub that always returns `0`, so `availableMemory` is always `100` and `calculate_batch_size()` always returns the maximum (`20`); and `Config` has no `_update()` method, which breaks `aot.initialize()` (see [Installation](02-installation.md#known-issues)).

Dispatch throughout the library is driven by enums rather than string comparison at call sites:

| Enum | Module | Selects |
|------|--------|---------|
| `TypeSim` | AcousticEnums | Simulation backend (`generate_field`) |
| `Dim` | AcousticEnums | 2D/3D field handling |
| `WaveType` | AcousticEnums | Field subclass semantics (`FocusedWave`, `StructuredWave`, `PlaneWave`) |
| `FormatSave` | AcousticEnums | Field file format (`.hdr`, `.h5`, `.npy`) |
| `PhantomType` | MediumEnums | Medium subclass (`Experiment.generate_medium`) |
| `OpticFieldType` | OpticEnums | Laser beam shape |
| `ReconType` | ReconEnums | Reconstruction family |
| `OptimizerType` | ReconEnums | Optimizer module (9 members) |
| `PotentialType` / `PotentialShapeType` | ReconEnums | Regularization potential and neighborhood |
| `SMatrixType` | ReconEnums | SMatrix format (DENSE, CSR, COO, SELL) |
| `PreconditionerType` | PreconditionerEnums | Preconditioner subclass |
| `StopCriterionType` | ReconEnums | Iteration stopping criterion |
| `ProcessType` | ReconEnums | PYTHON vs CASToR backend |

The JSON values must match the enum `.value` strings; see [Configuration](04-configuration.md) for the accepted values.

## Dual CPU/GPU backend

- `ReconTools.get_array_module(SMatrix)` returns `cupy` or `numpy` from the SMatrix device string; optimizers, preconditioners, and SMatrix classes use it to write one code path that runs on both backends.
- Custom CUDA kernels live in `AOT_Recon/AOT_biomaps_kernels.cu` (shipped as package data) and are compiled at runtime with `cp.RawModule` by `SMatrix.load_module()`; the compiled module is cached at class level and shared by all matrix formats. The acoustic streaming I/Q envelope kernel is built in `AcousticTools.get_iq_envelope_kernel()`.
- Every numerical routine has a NumPy fallback. CPU-only installations (no CuPy) import and run normally, with GPU-only features disabled; see [Installation](02-installation.md#cpu-only-mode).
- k-Wave itself is imported optionally: `KWAVE_AVAILABLE`, `KWAVE_STREAMING_AVAILABLE`, and `KWAVE_BINARIES_AVAILABLE` flags in `_mainAcoustic.py` gate the Python solver, the streaming interface, and the compiled CUDA binary respectively.

## Memory management

- **Lazy loading.** `load_field` opens `.npy` fields with `np.load(..., mmap_mode="r")`; Interfile fields are mapped lazily by the loader. `Experiment` detects file-backed arrays (`_is_memmap_backed`) and never materializes them wholesale.
- **Residency-aware forward model.** `generate_AOsignal` processes each field where it resides: CuPy fields are projected on their owning GPU (one worker thread per device), resident NumPy arrays serially with threaded BLAS, and memmaps by a bounded pool of disk-reader workers with chunked conversion. Mixed CPU/GPU residency in one experiment is refused with a `ValueError`.
- **VRAM streaming.** `generate_field(..., vram_fraction=0.95, host_staging_fraction=1/16, accumulate_max_bytes=None, host_output_path=None)` bounds GPU memory: when the output does not fit in VRAM, a dynamically sized GPU ring buffer is combined with pinned host staging buffers, CUDA events protect ring reuse, and a dedicated CUDA stream plus a host writer thread transfer completed chunks asynchronously. `keep_on_gpu=True` keeps the final result in VRAM when it fits.
- **One active k-Wave simulation per GPU.** Each simulation runs inside a `cp.cuda.Device(...)` context, and `Tomography.stream_acoustic_fields_multi_gpu(isGPU=True, GPUdevices=(0,), ...)` runs one long-lived worker thread per device, never two simulations on the same GPU at once, yielding fields in pattern order.
- **Field lifecycle.** `Experiment.release_fields()` drops resident arrays (optionally reopening memmap views), and `SMatrix.free()` releases matrix storage; both CPU and GPU pools are released.

## SMatrix formats

Three formats are implemented, selected by `smatrixType` in `AlgebraicRecon`:

| Format | Class | Format tag | Description |
|--------|-------|-----------|-------------|
| DENSE | `SMatrix_DENSE` | 2003 | Full dense matrix; no sparsification. |
| CSR | `SMatrix_CSR` | 2002 | Compressed Sparse Row, built with `sparseThreshold` and `blockRows`. |
| SELL | `SMatrix_SELL` | 2001 | SELL-C-sigma: rows grouped into fixed-size chunks of `C` rows (`sliceHeight`), sorted by column within each chunk for GPU memory coalescing; `sigma_sell` sets the chunk scope. |

The format tags are recorded in `SMATRIX_FORMAT_TAG` (`ReconEnums.py`) and written into saved files for compatibility checks. `SMatrixType.COO` exists in the enum but has no implementation class in `AOT_SMatrix/`. On-the-fly generation (`allocate_on_the_fly`) builds the matrix directly from the current acoustic fields and experiment without an intermediate file. Full details: [12-api-smatrix.md](12-api-smatrix.md).

## Import sequence at package import

What happens on `import AOT_biomaps` (from `AOT_biomaps/__init__.py`), in order:

1. `ensure_system_dependencies()` runs (k-Wave system libraries); the result is stored in `AOT_biomaps.KWAVE_DEPS_OK`.
2. The Python version guard runs: `RuntimeError` below 3.8, warning above 3.12.
3. `os.environ.setdefault('KWAVE_CPU_ONLY', '1')` is set, so k-Wave defaults to CPU unless the user overrides the variable.
4. CuPy is imported before any k-Wave import; `_CUPY_AVAILABLE = cp.cuda.is_available()`. If unavailable, a three-line warning is printed and the library falls back to CPU.
5. Submodules are imported in dependency order: `AOT_Medium`, `AOT_Acoustic`, `AOT_Experiment`, `AOT_Optic`, `AOT_Recon` (including the eight re-exported optimizers and the three SMatrix formats), then `Config` and `Settings`.
6. `__version__ = '2.9.1120'` is set, `__process__ = config.get_process()` snapshots the current process, and `__config__ = config` exposes the singleton.
7. `initialize(process=None, gpu_id=None)` is defined. It is currently broken (calls the nonexistent `Config._update()`); use `config.set_process()` / `config.select_gpu()` instead (see [Installation](02-installation.md#known-issues)).

---

[Docs Home](README.md) | [Previous](04-configuration.md) | [Next](06-api-acoustic.md)
