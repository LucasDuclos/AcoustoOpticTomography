# Quick Start

[Docs Home](README.md) | [Previous](02-installation.md) | [Next](04-configuration.md)

This page walks through a complete simulation-to-reconstruction pipeline. Every call below matches the current API (v2.9.1120).

## 1. Pipeline overview

```
Params (JSON) -> Tomography experiment -> Phantom (optical) -> Medium
              -> Active list (patterns) -> Acoustic fields (k-Wave)
              -> AO signal y = A*lambda -> AlgebraicRecon -> Metrics
```

## 2. Complete example

```python
import AOT_biomaps as aot
from AOT_biomaps import Params, Tomography, WaveType, FormatSave

# 1. Load the parameter file (see Configuration page)
params = Params("config.json")

# 2. Create the tomography experiment (structured waves)
exp = Tomography(
    params=params,
    acousticType=WaveType.StructuredWave,
    formatSave=FormatSave.HDR_IMG,
)

# 3. Optical phantom (laser + absorbers = the lambda image)
exp.generate_phantom()

# 4. Propagation medium (Homogeneous / Bubble / PVA, set in the JSON)
exp.generate_medium()
#    or reload a saved one: exp.load_medium("medium_folder", "medium")

# 5. Activation patterns (N random balanced patterns, angles -20..20 deg)
exp.generate_activeList(N=64)
#    or load an existing list: exp.load_activeList("patterns.txt")

# 6. Simulate the acoustic fields (k-Wave; GPU used if available)
exp.generate_acoustic_fields(fieldDataPath="fields/")

# 7. Consistency check (shapes, counts, signal dimensions)
exp.check()

# 8. Forward AO signal: y = A * lambda
y_with    = exp.generate_AOsignal(withTumor=True)    # phantom (laser + absorbers)
y_without = exp.generate_AOsignal(withTumor=False)   # laser only (reference)

# 9. Algebraic reconstruction
from AOT_biomaps import AlgebraicRecon, OptimizerType, SMatrixType

recon = AlgebraicRecon(
    experiment=exp,
    saveDir="results/",
    optimizer=OptimizerType.MLEM,
    numIterations=100,
    smatrixType=SMatrixType.SELL,
)
recon.generate_SMatrix()      # required before run()
recon.run(withTumor=True)

# 10. Metrics and save
recon.calculate_MSE()
recon.calculate_SSIM()
recon.calculate_CRC(use_ROI=True)
recon.save(withTumor=True)
```

## 3. Step notes

**Parameters.** `Params` requires a JSON file; see [Configuration](04-configuration.md) for the full schema and a minimal working example. No example JSON ships with the repository — create your own from the reference page.

**Acoustic fields.** `generate_acoustic_fields` loads existing `.hdr` fields from `fieldDataPath` when present and simulates only the missing ones. For low-memory machines, stream the fields instead:

```python
for index, field in exp.stream_acoustic_fields_multi_gpu(GPUdevices=(0, 1)):
    ...  # consume one field at a time
```

Only one k-Wave simulation runs per GPU at a time; `isGPU=None` follows the global `config.get_process()` backend.

**Forward signal.** `generate_AOsignal(withTumor=True)` weights the acoustic fields by the full phantom (laser + absorbers); `withTumor=False` uses the laser intensity alone, giving the reference measurement without absorber contrast. Experimental data can be imported instead with `exp.load_experimentalAO(path)` or `exp.load_experiment_data(file.mat)`.

**Reconstruction.** `AlgebraicRecon` validates all hyperparameters at construction (`ValueError` with details on violation). `run()` raises an error if `generate_SMatrix()` (or `load_SMatrix(path)`) was not called first. Available optimizers: `MLEM`, `MAPEM`, `DEPIERRO`, `PPGMLEM`, `PGD`, `PGC`, `FISTA`, `PDHG`, `LBFGS` — see [Optimizers](11-api-optimizers.md) for the update equations and [Theory](01-theory.md) for the model.

**Saving.** `saveDir` is set in the constructor; `recon.save(withTumor=True)` writes `reconPhantom.npy` / `reconLaser.npy` plus iteration indices into it.

## 4. Variant: focused-wave experiment

```python
from AOT_biomaps import Focus, WaveType

exp = Focus(params=params, acousticType=WaveType.FocusedWave)
exp.generate_phantom()
exp.generate_medium()
exp.generate_acoustic_fields(fieldDataPath="fields/")   # one focused field per element
image = exp.recon_focus(withTumor=True)                 # direct backprojection + filtering
```

`Focus` does not use a system matrix: `recon_focus` truncates the signal at $N_t = \lceil N_z \cdot dx / c_0 \cdot f_t \rceil$, resamples to the $(N_z, N_x)$ grid, and applies high-pass and Gaussian filtering matched to the focal spot ($FWHM = 1.028\,\lambda_{us} \cdot Foc / (N_{el} \cdot element\_width)$).

## 5. Variant: analytic reconstruction

```python
from AOT_biomaps import AnalyticRecon, AnalyticType

recon = AnalyticRecon(experiment=exp, analyticType=AnalyticType.iRADON, Lc=1e-3)
recon.run(withTumor=True)
```

`AnalyticType.iFOURIER` reconstructs by inverse FFT per angle plus rotation; `AnalyticType.iRADON` performs filtered backprojection with a ramp filter truncated at $F_c = 1/L_c$. Both require demodulated (quadrature) data.

## 6. Next steps

- Full parameter schema: [Configuration](04-configuration.md)
- Module APIs: [Acoustic](06-api-acoustic.md), [Optic](07-api-optic.md), [Medium](08-api-medium.md), [Experiment](09-api-experiment.md), [Reconstruction](10-api-reconstruction.md)
- Algorithm mathematics: [Optimizers](11-api-optimizers.md)
- Matrix storage formats: [SMatrix](12-api-smatrix.md)

---

[Docs Home](README.md) | [Previous](02-installation.md) | [Next](04-configuration.md)
