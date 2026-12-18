# Changelog

[Docs Home](README.md)

All notable changes to AOT_biomaps are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.9.1120] - 2026-12-18

### Added

- Multi-GPU acoustic field generation for on-the-fly SMatrix construction.
- Multi-GPU acoustic field streaming: `Tomography.stream_acoustic_fields_multi_gpu()` runs one worker thread per device, never two simulations on the same GPU at once.
- Probe calibration support: save and load calibration data (`.npz`), and apply per-element sensitivity maps and cross-talk matrices to the element signals.
- Materialization option in `generate_acoustic_fields()` for improved memory management.
- Memory management and parallel processing enhancements in the `Experiment` class (residency-aware AO forward model, bounded disk-reader workers for memmap fields).
- Loading and saving methods for sparse matrices in the SMatrix classes.
- Logging option in Lipschitz constant estimation.

### Changed

- SMatrix on-the-fly generation synchronized with acoustic/experiment changes; DENSE and CSR SMatrix modules completed.
- Medium `c_mean` calculation now uses the probe-center value instead of the grid edge.
- PDHG implementation enhanced; dependencies updated.
- Package code structure and documentation refactored.
- GPU device assignment logic made consistent across SMatrix classes.
- SMatrix_SELL cache handling improved for performance.
- Device management and GPU support unified across optimizers and SMatrix classes.
- SMatrix classes: format tags added, metadata handling improved, matrix-type compatibility checks enforced.
- CUDA kernels (`AOT_biomaps_kernels.cu`) and Python reconstruction logic refactored.
- `AnalyticRecon`: grid resampling method added, parameter checks improved, sample-rate handling refined.
- Directory handling in `AlgebraicRecon` for loading reconstruction files.

### Fixed

- Parameter naming consistency in `AlgebraicRecon` SMatrix loading methods.
- Conditional check for Algebraic reconstruction in the `Recon` class.
- MSE calculations refined in the `Recon` class; `mse()` now returns a float.

### Library state at this release

- Modules: `AOT_Medium` (Homogeneous, PVA, Bubble), `AOT_Acoustic` (FocusedWave, StructuredWave, PlaneWave; IrregularWave is a placeholder), `AOT_Optic` (Laser, Absorber, Phantom), `AOT_Experiment` (Tomography, Focus), `AOT_Recon` (AlgebraicRecon, AnalyticRecon; DeepLearningRecon is a placeholder), `AOT_SMatrix` (DENSE, CSR, SELL-C-sigma), `AOT_Preconditioner` (NONE, DIAGONAL).
- Nine optimizers in `AOT_Recon/AOT_Optimizers/`: MLEM, PGD, FISTA, MAPEM, DEPIERRO, PPGMLEM, PGC, PDHG, LBFGS.
- Dual CPU/GPU backend: NumPy fallback for every numerical routine; CuPy with custom CUDA kernels compiled via `cp.RawModule` on GPU. CPU-only installations are supported.
- Multi-GPU acoustic field streaming and on-the-fly SMatrix generation.
- Known issues (broken `aot.initialize()`, ineffective `install.py` flags, missing `__main__.py`, unimplemented placeholders) are listed in [02-installation.md](02-installation.md#known-issues) and [13-contributing.md](13-contributing.md#areas-that-need-contribution).

---

[Docs Home](README.md)
