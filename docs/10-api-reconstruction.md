# API Reference: Reconstruction (`AOT_biomaps/AOT_Recon`)

[Docs Home](README.md) | [Previous](09-api-experiment.md) | [Next](11-api-optimizers.md)

The reconstruction layer turns AO signals into absorption images. It provides an abstract base class `Recon` with metrics (MSE, SSIM, CRC), an iterative algebraic solver `AlgebraicRecon` driven by interchangeable optimizers and regularization potentials, an analytic solver `AnalyticRecon` (inverse Fourier and filtered backprojection), and a `DeepLearningRecon` placeholder.

## Module overview

| File | Contents |
|------|----------|
| `_mainRecon.py` | `Recon` abstract base class: persistence and metrics |
| `AlgebraicRecon.py` | `AlgebraicRecon(Recon)`: iterative reconstruction, system-matrix management, optimizer dispatch, validation |
| `AnalyticRecon.py` | `AnalyticRecon(Recon)`: `iFOURIER` and `iRADON` analytic reconstructions |
| `DeepLearningRecon.py` | `DeepLearningRecon(Recon)`: placeholder skeleton (not functional) |
| `ReconEnums.py` | All reconstruction enumerations and the SMatrix format tags |
| `ReconTools.py` | Shared operators: projections, potentials, stopping criteria, GPU Fourier/Radon helpers |
| `AOT_SMatrix/` | System matrix storage formats (see [System matrix API](12-api-smatrix.md)) |
| `AOT_Optimizers/` | Optimizer implementations (see [Optimizers API](11-api-optimizers.md)) |
| `AOT_Preconditioner/` | Preconditioners (see [System matrix API](12-api-smatrix.md)) |

## Enumerations (`ReconEnums`)

### `ReconType`

| Member | Value | Description |
|--------|-------|-------------|
| `Analytic` | `'analytic'` | Closed-form reconstruction (`AnalyticRecon`). |
| `Algebraic` | `'algebraic'` | Iterative reconstruction (`AlgebraicRecon`). |
| `DeepLearning` | `'deep_learning'` | Learning-based reconstruction (`DeepLearningRecon`, placeholder). |

### `AnalyticType`

| Member | Value | Description |
|--------|-------|-------------|
| `iFOURIER` | `'iFOURIER'` | Inverse Fourier transform per angle, followed by rotation and summation. |
| `iRADON` | `'iRADON'` | Inverse Radon transform (filtered backprojection with a ramp filter). Requires `Lc`. |

### `OptimizerType`

| Member | Value | Description |
|--------|-------|-------------|
| `MLEM` | `'MLEM'` | Maximum Likelihood Expectation Maximization (multiplicative). Supports subsets (OSEM). Potential: `NONE` only. |
| `PGD` | `'PGD'` | Projected Gradient Descent (least squares with non-negativity). Potential: `NONE` only. |
| `FISTA` | `'FISTA'` | Accelerated proximal gradient (Nesterov momentum). Differentiable potentials. |
| `MAPEM` | `'MAPEM'` | Maximum A Posteriori EM, one-step-late form. Differentiable potentials. |
| `DEPIERRO` | `'DEPIERRO'` | De Pierro's optimization transfer (separable paraboloidal surrogate), 1995. |
| `PPGMLEM` | `'PPGMLEM'` | Penalized Preconditioned Gradient MLEM (Nuyts et al., 2002). |
| `PGC` | `'PGC'` | Penalized Gauss-Newton Conjugate Gradient (Polak-Ribiere). |
| `PDHG` | `'PDHG'` | Primal-Dual Hybrid Gradient (Chambolle-Pock, 2011). The only optimizer accepting `TOTAL_VARIATION`. |
| `LBFGS` | `'LBFGS'` | Limited-memory BFGS with the $\lambda = w^2$ variable transform. |

### `PotentialType`

| Member | Value | Description |
|--------|-------|-------------|
| `NONE` | `'NONE'` | No regularization. |
| `QUADRATIC` | `'QUADRATIC'` | Quadratic (Tikhonov-like) neighborhood penalty. |
| `HUBER` | `'HUBER'` | Piecewise quadratic/linear penalty with threshold `delta`. |
| `RELATIVE_DIFFERENCE` | `'RELATIVE_DIFFERENCE'` | Nuyts et al. 2002 relative-difference penalty (edge-preserving, non-convex). |
| `TOTAL_VARIATION` | `'TOTAL_VARIATION'` | Total variation, handled by PDHG only. |

### `PotentialShapeType`

| Member | Value | Description |
|--------|-------|-------------|
| `CROSS` | `'CROSS'` | Neighbors with Manhattan distance $\le$ `PotentialRadius` (face-connected). |
| `SQUARE` | `'SQUARE'` | Neighbors with Chebyshev distance $\le$ `PotentialRadius` (full square block). |
| `CIRCLE` | `'CIRCLE'` | Neighbors with Euclidean distance $\le$ `PotentialRadius`. |

### `ProcessType`

| Member | Value | Description |
|--------|-------|-------------|
| `PYTHON` | `'PYTHON'` | Native Python/CuPy implementation. |
| `CASToR` | `'CASToR'` | External CASToR reconstruction (algebraic only; analytic and deep-learning paths raise `NotImplementedError`). |

### `NoiseType`

| Member | Value | Description |
|--------|-------|-------------|
| `POISSON` | `'poisson'` | Poisson noise (emission data). |
| `GAUSSIAN` | `'gaussian'` | Gaussian noise (transmission data). |
| `None_` | `'none'` | No noise. |

### `SMatrixType`

| Member | Value | Format tag | Description |
|--------|-------|-----------|-------------|
| `DENSE` | `'DENSE'` | 2003 | Full 4-D tensor storage, no thresholding. |
| `CSR` | `'CSR'` | 2002 | Compressed Sparse Row, per-row relative thresholding. |
| `COO` | `'COO'` | none | Declared in the enum but **not implemented**: `generate_SMatrix`/`load_SMatrix` raise `NotImplementedError`. |
| `SELL` | `'SELL'` | 2001 | SELL-C-sigma format (Kreutzer et al., 2014), GPU-oriented. Default of `AlgebraicRecon`. |

The module-level dict `SMATRIX_FORMAT_TAG` maps `SMatrixType` to the integer tag stored in saved `.npz` files; `SMATRIX_FORMAT_TAGS` is the inverse mapping.

### `StopCriterionType`

| Member | Value | Description |
|--------|-------|-------------|
| `MAX_ITERATIONS` | `'MAX_ITERATIONS'` | Stop after `numIterations` (default). |
| `COST_FUNCTION` | `'COST_FUNCTION'` | Stop when the cost function falls below `stop_threshold`. |
| `RELATIVE_CHANGE` | `'RELATIVE_CHANGE'` | Stop when the relative solution change falls below `stop_threshold`. |
| `GRADIENT_NORM` | `'GRADIENT_NORM'` | Stop when the gradient norm falls below `stop_threshold`. |
| `MSE` | `'MSE'` | Stop when the MSE against the ground truth falls below `stop_threshold` (simulated data only). |

Any criterion other than `MAX_ITERATIONS` requires a positive `stop_threshold` (validated at `run` time).

## `Recon` (abstract base class)

`Recon` stores the reconstruction results and computes metrics against the ground truth. `run` and `check_existing_file` are abstract. The constructor requires the experiment to be a `Tomography` instance; any other type raises `TypeError`.

```python
def __init__(self, experiment, saveDir = None, isGPU = config.get_process() == 'gpu', isMultiCPU = True):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `experiment` | `Tomography` | (required) | Experiment supplying AO signals, optical ground truth and (for algebraic recon) acoustic fields. |
| `saveDir` | `str` | `None` | Root directory for result folders `results_<date>_<type>`. |
| `isGPU` | `bool` | `config.get_process() == 'gpu'` | GPU execution flag. |
| `isMultiCPU` | `bool` | `True` | Multi-CPU flag. |

Attributes: `reconPhantom` (reconstruction with tumor), `reconLaser` (without tumor), `reconType`, `MSE`, `SSIM`, `CRC`, `experiment`, `saveDir`, `isGPU`, `isMultiCPU`. For iterative reconstructions `reconPhantom`/`reconLaser` are lists of 2-D arrays, one per saved iteration.

| Method | Description |
|--------|-------------|
| `run(withTumor=True)` | Abstract. Executes the reconstruction. |
| `save(withTumor=True, overwrite=False, date=None, show_logs=True)` | Saves `reconPhantom.npy` / `reconLaser.npy` and `indices_*.npy` in the result folder. Skips if the file exists unless `overwrite=True`. |
| `check_existing_file(date=None, withTumor=True)` | Abstract. Returns `(exists, results_dir)`. |
| `calculate_MSE(withTumor=True, ground_truth=None)` | Mean squared error against the ground truth (cropped to the effective SMatrix geometry). Scalar for analytic reconstructions, list per iteration for algebraic ones. |
| `calculate_SSIM(withTumor=True, show_log=False)` | Structural similarity (skimage) against the ground truth, with `data_range` taken from the reference image. |
| `calculate_CRC(use_ROI=True, per_tumor=False)` | Contrast Recovery Coefficient (formula below). Scalar for analytic reconstructions, list per iteration for algebraic ones; with `per_tumor=True`, a dict (or list of dicts) keyed by absorber name. |

Metrics:

$$\mathrm{MSE} = \mathrm{mean}\!\left[\left(\lambda_{true} - \lambda_{recon}\right)^2\right]$$

$$\mathrm{CRC} = \frac{r_{recon} - 1}{r_{true} - 1}, \qquad r = \frac{\mathrm{mean}(\lambda_{phantom})}{\mathrm{mean}(\lambda_{laser})}$$

| Symbol | Definition |
|--------|------------|
| $r_{recon}$ | Mean ratio phantom/laser of the **reconstructed** images, computed inside the ROI (union of absorber masks) or over the whole image if `use_ROI=False` |
| $r_{true}$ | Same ratio computed on the **ground-truth** phantom and laser images |
| CRC | 1 means full contrast recovery, 0 means no contrast; `NaN` if $r_{true} = 1$ |

Ground truths and ROI masks are cropped to the effective system-matrix geometry (`crop_to_effective`) so that truncated matrices are handled correctly.

## `AlgebraicRecon`

`AlgebraicRecon(Recon)` is the unified iterative solver. It owns a system matrix (`SMatrix`, in DENSE, CSR or SELL format), dispatches to one of the nine optimizers, and validates all hyperparameters before running. Results are accumulated in `reconPhantom`/`reconLaser` (one entry per saved iteration), with `cost_historyPhantom`/`cost_historyLaser`, `indices`, `MSE`, `SSIM`, `CRC`.

```python
def __init__(
    self,
    optimizer: OptimizerType = OptimizerType.MLEM,
    potentialFunction: Optional[PotentialType] = None,
    # Common parameters
    numIterations: int = 100,
    numSubsets: int = 1,
    isSavingEachIteration: bool = True,
    isCostFunction: bool = False,
    maxSaves: int = 5000,
    denominatorThreshold: float = 1e-6,
    # Sparsing
    smatrixType: SMatrixType = SMatrixType.SELL,
    sparseThreshold: float = 0.1,
    blockRows: int = 64,
    sliceHeight: int = 64,
    sigma_sell: int = 4096,
    isComplexRecon: bool = False,
    device: Optional[str] = None,
    # Preconditioning
    preconditionerType: Optional[PreconditionerType] = PreconditionerType.NONE,
    # Regularization parameters
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    delta: Optional[float] = None,
    # Parameters for automatic step size calculation
    eta: Optional[float] = None,
    numIterations_stepCalculation: Optional[int] = 20,
    # PDHG-specific parameters
    theta: Optional[float] = None,
    tau: Optional[float] = None,
    sigma: Optional[float] = None,
    reshufflePeriod: Optional[int] = None,
    # Potential function parameters
    PotentialShape: Optional[PotentialShapeType] = PotentialShapeType.CROSS,
    PotentialRadius: Optional[int] = 2,
    **kwargs
):
```

`**kwargs` is forwarded to `Recon.__init__` and must contain `experiment` (a `Tomography`) and optionally `saveDir`, `isGPU`, `isMultiCPU`.

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `optimizer` | `OptimizerType` | `MLEM` | Iterative algorithm (see table above). |
| `potentialFunction` | `PotentialType` | `None` | Regularization potential. If `None`: defaults to `HUBER` for `PPGMLEM`/`PGC`/`DEPIERRO`, otherwise treated as `NONE`. |
| `numIterations` | `int` | `100` | Maximum number of iterations (must be > 0). |
| `numSubsets` | `int` | `1` | Number of ordered subsets (must be > 0). |
| `isSavingEachIteration` | `bool` | `True` | Store every iterate in `reconPhantom`/`reconLaser`. |
| `isCostFunction` | `bool` | `False` | Compute the cost function history. |
| `maxSaves` | `int` | `5000` | Maximum number of stored iterates. |
| `denominatorThreshold` | `float` | `1e-6` | Epsilon added to denominators (MLEM/MAPEM). |
| `smatrixType` | `SMatrixType` | `SELL` | System matrix storage format. |
| `sparseThreshold` | `float` | `0.1` | Relative per-row threshold used at sparse construction. |
| `blockRows` | `int` | `64` | Rows per construction block (CSR/SELL). |
| `sliceHeight` | `int` | `64` | Rows per SELL slice ($C$). |
| `sigma_sell` | `int` | `4096` | SELL sigma-sorting window (multiple of `sliceHeight`). |
| `isComplexRecon` | `bool` | `False` | Complex reconstruction from demodulated signals/fields. |
| `device` | `str` | `None` | `'cpu'` or `'gpu:<index>'`; `None` auto-detects. |
| `preconditionerType` | `PreconditionerType` | `NONE` | `NONE` or `DIAGONAL` (see [Preconditioners](12-api-smatrix.md#preconditioners-aot_preconditioner)). |
| `alpha` | `float` | `None` | Step size (PGD, PGC, FISTA, PPGMLEM); `'auto'` enables power-method estimation. |
| `beta` | `float` | `None` | Regularization strength. |
| `gamma` | `float` | `None` | Tikhonov/preconditioning parameter (PPGMLEM, PDHG). |
| `delta` | `float` | `None` | Huber threshold / relative-difference denominator parameter. |
| `eta` | `float` | `None` | Safety factor for automatic step-size estimation (must be in (1, 2) for convergence). |
| `numIterations_stepCalculation` | `int` | `20` | Power-method iterations for `'auto'` step sizes. |
| `theta` | `float` | `None` | PDHG extrapolation parameter. |
| `tau` | `float` | `None` | PDHG primal step size (`'auto'` allowed). |
| `sigma` | `float` | `None` | PDHG dual step size (`'auto'` allowed). |
| `reshufflePeriod` | `int` | `None` | PDHG subset reshuffling period. |
| `PotentialShape` | `PotentialShapeType` | `CROSS` | Neighborhood shape of the potential. |
| `PotentialRadius` | `int` | `2` | Neighborhood radius. TV strictly requires `CROSS` and radius 1. |

With `isComplexRecon=True`, the constructor demodulates the experiment on the spot (`demodulate_AOsignal` and `demodulate_acoustic_fields`, see [Experiment API](09-api-experiment.md#quadrature-demodulation)) and the SMatrix is built in complex64.

### Optimizer-potential compatibility and validation

Compatibility is enforced by `_validate_potential_compatibility` (the code below is the authoritative rule set; it is stricter than the enum docstrings):

| Potential | Compatible optimizers | Extra requirements |
|-----------|----------------------|--------------------|
| `NONE` | all nine optimizers | none |
| `QUADRATIC` | `MAPEM`, `DEPIERRO`, `PPGMLEM`, `PGC`, `PDHG`, `LBFGS`, `FISTA` | none |
| `HUBER` | `MAPEM`, `DEPIERRO`, `PPGMLEM`, `PGC`, `PDHG`, `LBFGS`, `FISTA` | `delta` must be set |
| `RELATIVE_DIFFERENCE` | `MAPEM`, `DEPIERRO`, `PPGMLEM`, `PGC`, `PDHG`, `LBFGS`, `FISTA` | `beta` and `delta` must be set |
| `TOTAL_VARIATION` | `PDHG` only | `beta` must be set; `PotentialShape=CROSS` and `PotentialRadius=1` strictly required |

`MLEM` and `PGD` therefore accept only `NONE`. Validation runs at the start of `run()` (Python path), not at construction. Any violation raises a single `ValueError` whose message contains the algorithm description, literature reference, governing formula, required parameters with their bounds and current values, algorithm notes, and the full stack of constraint violations.

### Optimizer update formulas

The formulas below are the ones stored in `ALGORITHM_FORMULAS` and printed in validation errors. $\lambda$ is the image vector, $A$ the system matrix, $y$ the data, $U$ the regularization potential, $[\cdot]_+$ projection onto non-negative values, $\varepsilon$ = `denominatorThreshold`.

| Optimizer | Update | Reference |
|-----------|--------|-----------|
| `MLEM` | $\lambda^{k+1} = \lambda^{k} \odot \dfrac{A^{T}\!\left(y \,/\, (A\lambda^{k} + \varepsilon)\right)}{A^{T}\mathbf{1}}$ | Shepp and Vardi, IEEE TMI, 1982 |
| `PGD` | $\lambda^{k+1} = \left[\lambda^{k} - \alpha\, M^{-1} A^{T}(A\lambda^{k} - y)\right]_+$ | Landweber, 1951 |
| `MAPEM` | $\lambda^{k+1} = \left[\lambda^{k} \odot \dfrac{A^{T}\!\left(y \,/\, (A\lambda^{k}+\varepsilon)\right)}{A^{T}\mathbf{1} + \nabla U}\right]_+$ | Green, IEEE TMI, 1990 |
| `DEPIERRO` | $\lambda^{k+1} = \left[\lambda^{k} + \lambda^{k} \odot \dfrac{\nabla_{EM} - \nabla U}{A^{T}\mathbf{1} + \lambda^{k} \odot H_U}\right]_+$ | De Pierro, IEEE TMI, 1995 |
| `PPGMLEM` | $\lambda^{k+1} = \left[\lambda^{k} + \alpha \odot \dfrac{\nabla_{EM} - \nabla U}{A^{T}\mathbf{1} + \delta H_U + \gamma}\right]_+$ | Nuyts et al., IEEE TNS, 2002 |
| `PGC` | $d_k = -\nabla f + \beta_{cg}\, d_{k-1}$, $\lambda^{k+1} = [\lambda^{k} + \alpha d_k]_+$ | Nonlinear conjugate gradient (Polak-Ribiere) |
| `PDHG` | $x \leftarrow \mathrm{prox}_{\tau U}(x - \tau A^{T} y)$, $y \leftarrow y + \sigma\,(A(2x - x_{old}) - data)$ | Chambolle and Pock, JMIV, 2011 |
| `LBFGS` | $w^{k+1} = w^{k} - step \cdot H_k \nabla f(w^{k})$, $\lambda = w^2$ | Liu and Nocedal, 1989 |
| `FISTA` | $z = x + \frac{t_k - 1}{t_{k+1}}(x - x_{old})$, $x = \mathrm{prox}_{\alpha U}(z - \alpha \nabla f(z))$ | Beck and Teboulle, SIAM J. Imaging Sci., 2009 |

### System matrix management

| Method | Description |
|--------|-------------|
| `generate_SMatrix(isShowLogs=True)` | Builds the SMatrix from `experiment.AcousticFields` according to `smatrixType`, then normalizes it. `COO` raises `NotImplementedError`. |
| `generate_SMatrix_on_the_fly(generation_type="envelope_squared", show_field_logs=False, backend="python", keep_on_gpu=False, isShowLogs=True, checkpoint_dir=None, checkpoint_every=50, vram_fraction=0.95, accumulate_max_bytes=None, host_staging_fraction=1.0/16.0)` | Streams k-Wave fields and assembles the SMatrix without writing `.hdr/.img` files. Requires a CUDA GPU; real matrices only. |
| `load_SMatrix(SMatrixPath: str, isShowLogs=True)` | Loads a saved `.npz` SMatrix (format tag and real/complex flag are verified). |
| `save_SMatrix(SMatrixPath: str)` | Saves the current SMatrix. Raises `ValueError` if none exists. |
| `apply_apodization(window_vector)` | Delegates to `SMatrix.apply_apodization`. Only the SELL format implements it; DENSE and CSR raise `NotImplementedError`. |
| `flip_probe()` | Delegates to `self.SMatrix.flip_probe()`. **Caveat:** no SMatrix class defines `flip_probe`, so this currently raises `AttributeError` at runtime. Use `Tomography.flip_probe()` before building the matrix instead. |

See [System matrix API](12-api-smatrix.md) for the formats, truncation and save/load details.

### Running the reconstruction

```python
def run(self, y = None, processType: ProcessType = ProcessType.PYTHON, withTumor: bool = True, stop_criterion=StopCriterionType.MAX_ITERATIONS, stop_threshold=None, stop_window_size=1, device: Optional[str] = None, show_criterion=True, show_logs: bool = True):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `y` | `np.ndarray` | `None` | Observed data. If `None`, taken from the experiment according to `withTumor` (demodulated dict stacked into columns if `isComplexRecon`). |
| `processType` | `ProcessType` | `PYTHON` | `PYTHON` (native) or `CASToR` (external binary, algebraic only). |
| `withTumor` | `bool` | `True` | Reconstruct the with-tumor signal into `reconPhantom`, else `reconLaser`. |
| `stop_criterion` | `StopCriterionType` | `MAX_ITERATIONS` | Stopping criterion. |
| `stop_threshold` | `float` | `None` | Threshold for the criterion (required unless `MAX_ITERATIONS`). |
| `stop_window_size` | `int` | `1` | Window size averaged before testing the criterion (avoids early stops on oscillations). |
| `device` | `str` | `None` | Override device for this run. |
| `show_criterion` | `bool` | `True` | Display the stopping criterion. |
| `show_logs` | `bool` | `True` | Display progress logs. |

`run` raises `ValueError` if the SMatrix has not been generated or loaded. The Python path validates hyperparameters, then dispatches to `_run_MLEM`, `_run_PGD`, `_run_MAPEM`, `_run_DEPIERRO`, `_run_PPGMLEM`, `_run_FISTA`, `_run_PGC`, `_run_PDHG` or `_run_LBFGS`.

```python
recon = AlgebraicRecon(
    experiment=tom,
    saveDir="./results",
    optimizer=OptimizerType.MLEM,
    numIterations=50,
    smatrixType=SMatrixType.SELL,
    sparseThreshold=0.01,
)
recon.generate_SMatrix()
recon.run(withTumor=True, stop_criterion=StopCriterionType.MAX_ITERATIONS)
recon.calculate_MSE()
recon.save()
```

### Metrics, plots and persistence

| Method | Description |
|--------|-------------|
| `plot_cost(isSaving=True, log_scale_x=False, log_scale_y=False, figSize=(4, 3), show_logs=True)` | Plots the cost-function history. |
| `plot_MSE(isSaving=True, log_scale_x=False, log_scale_y=False, figSize=(4, 3), show_logs=True)` | Plots MSE versus iteration. |
| `plot_SSIM(isSaving=True, log_scale_x=False, log_scale_y=False, figSize=(4, 3), show_logs=True)` | Plots SSIM versus iteration. |
| `show_MSE_bestRecon(isSaving=True, show_logs=True, figSize=(15, 5))` | Shows the iterate with minimal MSE next to the ground truth. |
| `show_SSIM_bestRecon(withTumor=True, isSaving=True, figSize=(15, 5), show_logs=True)` | Same for SSIM. |
| `show_lambda_animation(vmin=None, vmax=None, total_duration_ms=3000, save_path=None, max_frames=1000, figSize=(4, 4), isPropMSE=True, show_logs=True)` | Animated GIF of the iterates. |
| `plot_CRC_vs_Noise(use_ROI=True, fin=None, min_distance=0.01, figSize=(4, 3), ...)` | CRC versus noise level across saved runs. |
| `show_reconstruction_progress(start=0, fin=None, save_path=None, with_tumor=True, show_logs=True)` | Grid of iterates over the reconstruction. |
| `check_existing_file(date=None, withTumor=True, optimizer=None)` | Returns `(exists, results_dir)` for `results_<date>_<optimizer>`. |
| `load(withTumor=True, results_date=None, optimizer=None, filePath=None, show_logs=True)` | Loads saved iterates (and indices) back into the object. |
| `show(withTumor=True, savePath=None, scale='same', figsize=(8, 4))` | Shows the last iterate next to the ground truth, with the effective extent. |
| `plot_mse_comparison(recon_list, figSize=(4.5, 3.5), labels=None)` | Static method. Overlays MSE curves of several `AlgebraicRecon` objects. |

## Regularization potentials

All potentials penalize differences between neighboring voxels. The neighborhood $\mathcal{N}(i)$ of voxel $i$ is built from offsets $(\delta_z, \delta_x) \in [-r, r]^2 \setminus \{(0,0)\}$ with $r$ = `PotentialRadius`, selected by `PotentialShape`:

| Shape | Selection rule | Neighborhood |
|-------|----------------|--------------|
| `CROSS` | $\lvert\delta_z\rvert + \lvert\delta_x\rvert \le r$ | Face-connected (4-neighborhood at $r=1$) |
| `SQUARE` | $\max(\lvert\delta_z\rvert, \lvert\delta_x\rvert) \le r$ | Full square block |
| `CIRCLE` | $\sqrt{\delta_z^2 + \delta_x^2} \le r$ | Disk |

Each offset carries an inverse-distance weight $w_{ij} = 1/\lVert(\delta_z, \delta_x)\rVert_2$, normalized so that the weights of one voxel sum to 4. The total energy sums each unordered pair once (the implementation accumulates directed offsets and divides by 2).

### `NONE`

$$U(\lambda) = 0$$

### `QUADRATIC`

$$U(\lambda) = \frac{\beta}{2} \sum_{i} \sum_{j \in \mathcal{N}(i)} w_{ij}\,(\lambda_i - \lambda_j)^2$$

Gradient $\beta w_{ij}(\lambda_i - \lambda_j)$, Hessian diagonal $\beta w_{ij}$. Reference: Geman and Geman, IEEE PAMI, 1984.

### `HUBER`

With $\delta$ = `delta`:

$$U(\lambda) = \beta \sum_{i<j} w_{ij}\, p_\delta(\lambda_i - \lambda_j), \qquad
p_\delta(d) = \begin{cases} \dfrac{d^2}{2\delta} & \lvert d \rvert \le \delta \\[2mm] \lvert d \rvert - \dfrac{\delta}{2} & \lvert d \rvert > \delta \end{cases}$$

Quadratic below $\delta$ (curvature $\beta w_{ij}/\delta$), linear above (gradient $\beta w_{ij}\,\mathrm{sign}(d)$). Reference: Mumcuoglu et al., Phys. Med. Biol., 1996.

### `RELATIVE_DIFFERENCE`

With $\delta$ = `delta` playing the role of the denominator parameter and $\varepsilon = 10^{-6}$:

$$U(\lambda) = \beta \sum_{i<j} w_{ij}\, \frac{(\lambda_i - \lambda_j)^2}{\lambda_i + \lambda_j + \delta\,\lvert\lambda_i - \lambda_j\rvert + \varepsilon}$$

Values are clamped to non-negative ($\max(\lambda, 0)$) before evaluation. Edge-preserving and non-convex. Reference: Nuyts et al., IEEE TNS, 2002.

### `TOTAL_VARIATION`

TV is not evaluated by the generic potential routine (`get_potential_function` raises `ValueError` for it). It enters only through the PDHG proximal path, which uses forward differences and a dual projection onto the Euclidean unit ball (`gradient_2d`, `divergence_2d`, `proj_tv` in `ReconTools.py`), corresponding to isotropic TV:

$$U_{TV}(\lambda) = \beta \sum_{i} \sqrt{\left(\partial_x \lambda_i\right)^2 + \left(\partial_z \lambda_i\right)^2}$$

Validation strictly requires `PotentialShape=CROSS` and `PotentialRadius=1`. Note that the `PotentialType` enum docstring describes TV as anisotropic; the implemented proximal operator (`proj_tv` with the joint $\ell_2$ norm) corresponds to the isotropic form above.

## `AnalyticRecon`

`AnalyticRecon(Recon)` reconstructs in closed form from the AO signals, without a system matrix. Two methods are available through `AnalyticType`.

```python
def __init__(self, analyticType, Lc = None,**kwargs):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `analyticType` | `AnalyticType` | (required) | `iFOURIER` or `iRADON`. |
| `Lc` | `float` | `None` | Cutoff length in meters. **Required** for `iRADON` (`ValueError` otherwise); sets the ramp-filter cutoff $F_c = 1/L_c$. |
| `**kwargs` | | | Forwarded to `Recon.__init__` (`experiment`, `saveDir`, ...). |

```python
def run(self, processType = ProcessType.PYTHON, withTumor= True, y=None):
```

`processType=CASToR` raises `NotImplementedError`. The Python path (`_analyticReconPython`) maps time to depth with $Z = t \cdot c_0$, builds the reconstruction grid from the probe pitch, calls the selected method, then resamples the image onto the `(Xrange, Zrange)` grid with a linear `RegularGridInterpolator` (`_resample_to_gt_grid`) and crops it to the extent common with the ground truth.

### `iFOURIER`

Per unique steering angle: the four-phase traces are combined into complex columns (`add_sincos_cpu`), placed at spatial-frequency bins $\pm n$ around DC (DC halved), transformed by an inverse FFT along $x$, rotated by $-\theta$ about the delay-law center $M_0$ (`EvalDelayLawOS_center`), and accumulated. The result is normalized by $(N_\theta \cdot N_{shots}^{complex})$ and by $dx$.

### `iRADON`

Filtered backprojection. After a Fourier transform along $z$, each projection is filtered with a ramp filter truncated at $F_c = 1/L_c$ and apodized:

$$H(f_z) = \lvert f_z \rvert \cdot \mathbf{1}_{\lvert f_z \rvert \le F_c} \cdot \exp\!\left(-2 \left\lvert \frac{f_z}{F_c} \right\rvert^{10}\right)$$

| Symbol | Definition |
|--------|------------|
| $f_z$ | Temporal-frequency axis along depth (FFT of the $z$ axis) |
| $F_c$ | Cutoff frequency $1/L_c$ |
| $L_c$ | `Lc` constructor parameter (meters) |

The filtered projections are split into a low-frequency part ($\lvert f_z \rvert < n \cdot df_{0x}$) and a high-frequency part ($f_z \ge 0$), backprojected along the rotated coordinate $T = (x - M_{0,x})\sin\theta + (z - M_{0,z})\cos\theta + M_{0,z}$ with linear interpolation, modulated by the phase factor $h_0 = \exp(\mathrm{i}\, 2\pi\, n\, df_{0x}\, S)$, and normalized by $(N_\theta \cdot N_{shots}^{complex})$ and $dz$.

| Method | Description |
|--------|-------------|
| `run(processType=ProcessType.PYTHON, withTumor=True, y=None)` | Executes the selected analytic reconstruction. |
| `check_existing_file(date=None, withTumor=True)` | Returns `(exists, results_dir)` for `results_<date>_<analyticType>`. |
| `show(withTumor=True, savePath=None, scale='same', title=None, figsize=(8, 4))` | Shows the resampled reconstruction next to the cropped ground truth. |

## `DeepLearningRecon`

`DeepLearningRecon(Recon)` is a **placeholder skeleton**. It performs no reconstruction.

```python
def __init__(self, **kwargs):
```

The constructor sets `reconType = ReconType.DeepLearning`, `model = None` and `theta_matrix = []`. `run(processType=ProcessType.PYTHON)` only dispatches to `_deepLearningReconCASToR()` and `_deepLearningReconPython()`, both of which are empty (`pass`). `checkExistingFile(date=None, withTumor=True)` raises `NotImplementedError`.

Status, plainly:

- No model, no training loop and no inference path are implemented.
- The method is named `checkExistingFile`, which does **not** override the abstract `Recon.check_existing_file`. As written, the class still has an unimplemented abstract method, so instantiating it raises `TypeError` until that override is added.
- It inherits the `Recon` requirement that `experiment` be a `Tomography` instance.

Do not use this class in production code; treat it as a template for a future implementation.

## See also

- [Experiment API](09-api-experiment.md) for the `Tomography` experiment consumed by every `Recon`.
- [Optimizers API](11-api-optimizers.md) for the optimizer implementations dispatched by `AlgebraicRecon`.
- [System matrix API](12-api-smatrix.md) for `SMatrix` formats and preconditioners.

---
[Docs Home](README.md) | [Previous](09-api-experiment.md) | [Next](11-api-optimizers.md)
