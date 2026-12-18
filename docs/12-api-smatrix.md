# API Reference: System Matrix and Preconditioners (`AOT_SMatrix`, `AOT_Preconditioner`)

[Docs Home](README.md) | [Previous](11-api-optimizers.md) | [Next](13-contributing.md)

The system matrix $A$ discretizes the AO forward model $y = A\lambda$. This page documents its three storage formats (`SMatrix_DENSE`, `SMatrix_CSR`, `SMatrix_SELL`), the abstract `SMatrix` contract they implement, the `.npz` save/load format, and the preconditioners of `AOT_Preconditioner`.

## Forward model context

The matrix maps an image vector $\lambda$ (length $Z \cdot X$) to the stacked AO measurements $y$ (length $N \cdot T$):

$$y = A\,\lambda, \qquad A \in \mathbb{R}^{(N T) \times (Z X)} \ \text{or}\ \mathbb{C}^{(N T) \times (Z X)}$$

| Symbol | Definition |
|--------|------------|
| $N$ | Number of illuminations (acoustic fields / patterns) |
| $T$ | Number of time samples per field |
| $Z \times X$ | Number of image voxels (depth x lateral) |
| Row $r = nT + t$ | Flattened acoustic field of illumination $n$ at time sample $t$ (field-major, then time) |
| Column $c = zX + x$ | Voxel $(z, x)$ of the image grid |

| Operation | Formula | Output size |
|-----------|---------|-------------|
| `forward_projection(theta)` | $q = A\,\theta$ | $N T$ |
| `backward_projection(e)` | $c = A^{H} e$ (conjugate transpose if complex, $A^T$ if real) | $Z X$ |
| `compute_hessian_diagonal()` | $\mathrm{diag}(A^{H} A)$: column sums of $\lvert A \rvert^2$ | $Z X$ |
| `compute_norm_factor()` | `norm_factor_inv` $= 1 \,/\, (|A|^{T}\mathbf{1})$: inverse column sums of $\lvert A \rvert$ (sensitivity) | $Z X$ |
| `compute_absolute_row_col_sums()` | $(|A|\mathbf{1},\ |A|^{T}\mathbf{1})$ | $NT$ and $ZX$ |
| `normalize_matrix()` | Divides every entry by $\max|A|$; stores `normalization_factor` $= \max|A|$ and recomputes the norm factor | scalar |

The base-class `compute_norm_factor` uses an algebraic `backward_projection(ones)` (phase cancellation possible for complex matrices); all three concrete classes override it with absolute column sums and a numerical floor (`1e-6` clamp or `+1e-10`).

## `SMatrix` (abstract base class)

`SMatrix` defines the contract shared by all formats: device management, CUDA module loading, normalization, persistence and the projection operators. It also works as a context manager (`__exit__` calls `free()`).

```python
def __init__(self, experiment=None, isComplexSMatrix: bool = False, device: Optional[str] = None):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `experiment` | `Tomography` | `None` | Experiment supplying `AcousticFields` (or `AcousticFields_demodulated` if complex). If `None`, dimensions stay `None` and the matrix is not initialized from fields. |
| `isComplexSMatrix` | `bool` | `False` | `True` selects complex64 values (demodulated quadrature fields), `False` float32. |
| `device` | `str` | `None` | `'cpu'` or `'gpu:<index>'`. `None` auto-selects the best GPU when CuPy is available, else `'cpu'`. Invalid values fall back to auto-detection with a printed warning. |

Dimensions `N`, `T`, `Z`, `X` are read from the experiment: `N = len(AcousticFields)` (or `len(AcousticFields_demodulated)` if complex), `(T, Z, X) = AcousticFields[0].field.shape`.

### Abstract contract (implemented by every format)

| Method | Role |
|--------|------|
| `_allocate_gpu()` / `_allocate_cpu()` | Build and fill the matrix on the device. |
| `forward_projection(theta)` | $q = A\theta$. |
| `backward_projection(e)` | $c = A^{H}e$. |
| `apply_apodization(window_vector)` | Multiply matrix entries by a per-column window. Only SELL implements it. |
| `_save_sparse_matrix(filePath)` / `_load_sparse_matrix_cpu(filePath)` / `_load_sparse_matrix_gpu(filePath)` | Persistence. |
| `get_matrix_size()` | Dict with `total_bytes`, `total_gb`, device (and shape/dtype for DENSE). |
| `compute_hessian_diagonal()` | $\mathrm{diag}(A^H A)$. |
| `normalize_matrix()` | Scale by $\max|A|$. |
| `compute_absolute_row_col_sums()` | $(|A|\mathbf{1}, |A|^T\mathbf{1})$. |
| `_free_specific()` | Release format-specific GPU arrays. |

### Common operations

| Method | Description |
|--------|-------------|
| `allocate()` | Builds the matrix. Tries GPU first: `load_module()` compiles `AOT_biomaps_kernels.cu` with `cp.RawModule` (`--std=c++11`, `-use_fast_math`, cached class-level); any failure falls back to CPU with a warning. |
| `allocate_on_the_fly(**kwargs)` | Builds the matrix by streaming k-Wave fields (`experiment.stream_acoustic_fields` / `stream_acoustic_fields_multi_gpu`) without writing field files. Common kwargs: `generation_type="envelope_squared"`, `show_log=False`, `backend="python"`, `keep_on_gpu=False`, `checkpoint_dir=None`, `checkpoint_every=50`, `vram_fraction=0.95`, `accumulate_max_bytes=None`, `host_staging_fraction=1/16`. Requires a CUDA GPU and CuPy; complex matrices raise `NotImplementedError`. Checkpoints are written every `checkpoint_every` fields and reloaded on restart. |
| `save_SMatrix(filePath)` / `load_SMatrix(filePath)` | Save/load `.npz` (see [Save and load](#save-and-load)). Load dispatches to the CPU or GPU path according to `device`. |
| `compute_norm_factor()` | Sets `norm_factor_inv` (host) and `norm_factor_inv_gpu`. |
| `free()` | Releases common GPU arrays, then calls `_free_specific()`. |
| `physical_truncate(time_range=None, time_decimate=1, space_range=None, space_decimate=None, recompute_norm=True, show_logs=True)` | Physically slices the stored matrix in time and space. Records the crop window for ground-truth cropping. Refused while virtually truncated. (`verbose` is a deprecated alias of `show_logs` in DENSE/CSR.) |
| `virtual_truncate(time_range=None, time_decimate=1, space_range=None, field_indices=None, show_logs=True)` | Leaves the data untouched and stores active index masks. Projections apply $A_{eff} = \phi_f \phi_t A \phi_s^{T}$ by scatter/gather on the vectors: `field_indices` selects fields ($\phi_f$), `time_range`/`time_decimate` select time samples ($\phi_t$), `space_range={"X": (xs, xe), "Z": (zs, ze)}` selects columns ($\phi_s$). Public dims `N, T, Z, X` are swapped to the effective values. |
| `untruncate(show_logs=True)` | Cancels a virtual truncation and restores the full dims. |
| `crop_to_effective(image)` | Crops a full-size `(Z_full, X_full)` image (ground truth, mask) to the effective geometry, handling both virtual and physical truncation. |
| `effective_extent(Xrange, Zrange)` | Returns the `imshow` extent `[x0, x1, z1, z0]` of the effective geometry. |
| `to_gpu(gpu_index=0)` / `to_cpu()` | Moves the matrix between host and device (per format). |

## `SMatrix_DENSE`

Full storage of the matrix as a 4-D tensor. No thresholding is applied at construction; sparsity can only be introduced afterwards by `rethreshold` (which zeroes entries in place without reducing the allocated size).

```python
def __init__(self, **kwargs):
```

`**kwargs` goes to `SMatrix.__init__` (`experiment`, `isComplexSMatrix`, `device`). Format tag: **2003**.

| Aspect | Detail |
|--------|--------|
| Host array | `dense_matrix`, shape `(T, N, Z, X)`, float32 or complex64 |
| GPU array | `dense_matrix_gpu`, same shape |
| 2-D view used in projections | `dense.transpose(1, 0, 2, 3).reshape(N*T, Z*X)` (row $= nT + t$) |
| CPU projections | `dense_2d @ theta` and `dense_2d.conj().T @ e` |
| GPU projections | Custom CUDA kernels `forward_projection_kernel__DENSE__REAL/COMPLEX`, `backward_projection_kernel__DENSE__REAL/COMPLEX` |
| `compute_density()` | $100 \cdot \mathrm{nnz} / (N T Z X)$; 100% unless `rethreshold` zeroed entries |
| `apply_apodization` | Raises `NotImplementedError` |

```python
def rethreshold(self, relative_threshold=None, target_density=None, target_size_gb=None,
                sample_rows=4096, max_sample_entries=30_000_000,
                recompute_norm=True, save_path=None, show_logs=True):
```

Zeroes in place every entry with $\lvert v \rvert \le \text{relative\_threshold} \cdot \max_{\text{row}} \lvert v \rvert$ (per-row relative threshold, row $= (n, t)$), processing one field at a time on GPU or CPU. Exactly one of `relative_threshold` / `target_density` must be given; `target_density` is a percentage of non-zero entries and the threshold is calibrated by sampling `sample_rows` rows. `target_size_gb` is rejected (`ValueError`): the storage size of a DENSE matrix is fixed.

```python
def get_dense_field(self, n, t=None, denormalize=True):
```

Returns the `(Z, X)` acoustic field of pattern `n` at time sample `t`, or the time-integrated energy map $\sqrt{\sum_t |A_n(t)|^2}$ if `t is None`. Multiplied by `normalization_factor` when `denormalize=True`. Refused while virtually truncated.

## `SMatrix_CSR`

Compressed Sparse Row storage built by per-row relative thresholding. Rows are processed in blocks of `block_rows` to bound memory.

```python
def __init__(self, block_rows: int = 128, relative_threshold: float = 0.01, **kwargs):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `block_rows` | `int` | `128` | Rows per construction block (GPU PCIe streaming and CPU vectorized blocks). |
| `relative_threshold` | `float` | `0.01` | Per-row relative threshold (see formula below). |
| `**kwargs` | | | Forwarded to `SMatrix.__init__`. |

Format tag: **2002**.

| Aspect | Detail |
|--------|--------|
| Host arrays | `row_ptr` (int64, length $NT+1$), `h_col_ind` (uint32), `h_values` (float32/complex64); `total_nnz = row_ptr[-1]` |
| GPU arrays | `row_ptr_gpu`, `col_ind_gpu`, `values_gpu` |
| CPU cache | `scipy_csr` (SciPy CSR matrix) built at CPU allocation; used by CPU projections |
| Construction mask | $\mathrm{mask} = \lvert v \rvert > \text{relative\_threshold} \cdot \max_{\text{row}} \lvert v \rvert$, computed per row block; GPU path uses `count_nnz_rows_kernel__*` + `fill_kernel__CSR__*` (1-pass PCIe strategy) |
| CPU projections | `scipy_csr.dot(theta)` and `scipy_csr.conj().T.dot(e)` |
| GPU projections | `forward_projection_kernel__CSR__*`, `backward_projection_kernel__CSR__*` |
| `compute_density()` | $100 \cdot \text{total\_nnz} / (N T Z X)$ (true nonzeros) |
| `compute_norm_factor()` | Column sums of $\lvert values \rvert$ (`np.bincount` on CPU, `accumulate_columns_atomic__*` on GPU), clamped to $\ge 10^{-6}$, then inverted |
| `apply_apodization` | Raises `NotImplementedError` |

`rethreshold` has the same signature as DENSE (`relative_threshold`, `target_density`, `target_size_gb`, `sample_rows=4096`, `max_sample_entries=30_000_000`, `recompute_norm=True`, `save_path=None`, `show_logs=True`) and rebuilds the CSR arrays with a new per-row threshold; exactly one target must be provided. `get_dense_field(n, t=None, denormalize=True)` extracts a `(Z, X)` field image from the sparse rows.

## `SMatrix_SELL`

SELL-C-$\sigma$ storage (Kreutzer et al., "A Unified Sparse Matrix Data Format...", ACM TOMS 41(2), 2014, DOI 10.1145/2592376). This is the default format of `AlgebraicRecon` and the only one implementing `apply_apodization`.

```python
def __init__(self, block_rows: int = 256, relative_threshold: float = 0.01,
             slice_height: int = 32, sigma: int = 4096, **kwargs):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `block_rows` | `int` | `256` | Rows per construction block. |
| `relative_threshold` | `float` | `0.01` | Per-row relative threshold (same rule as CSR). |
| `slice_height` | `int` | `32` | Rows per slice $C$ (32 matches an NVIDIA warp). |
| `sigma` | `int` | `4096` | Sorting window for padding minimization; must be a multiple of `slice_height`. |
| `**kwargs` | | | Forwarded to `SMatrix.__init__`. |

Format tag: **2001**.

### Storage layout

Construction proceeds in four steps:

1. **Count** the nonzeros of every row with the per-row rule $\lvert v \rvert > \text{relative\_threshold} \cdot \max_{\text{row}} \lvert v \rvert$.
2. **Sigma-sort**: within each block of `sigma` consecutive rows, rows are permuted by descending nonzero count. `row_perm` / `inv_row_perm` record the permutation.
3. **Slice**: permuted rows are grouped into slices of $C$ = `slice_height` rows. For slice $s$, `slice_len[s]` $=$ maximum nnz among its $C$ rows, and `slice_ptr[s+1] = slice_ptr[s] + slice_len[s] \cdot C`.
4. **Fill**: entry $j$ of row $r$ (row index inside the slice) of slice $s$ is stored at flat index

$$\text{index} = \text{slice\_ptr}[s] + r + j \cdot C$$

This column-major layout inside a slice makes the $C$ rows of a warp read consecutive addresses (coalesced GPU access). Rows shorter than `slice_len[s]` are zero-padded (value 0, column index 0).

| Array | dtype | Role |
|-------|-------|------|
| `sell_values` | float32 / complex64 | Stored values (padding included) |
| `sell_colinds` | uint32 | Column index of each stored value |
| `slice_ptr` | int64 | Slice offsets, length `num_slices + 1` |
| `slice_len` | int32 | Padded row length per slice |
| `row_perm` / `inv_row_perm` | int32 | Sigma-sorting permutation and its inverse |
| `sell_rowinds` | int32 | Row index of each stored entry (built on CPU) |

`total_storage = slice_ptr[-1]` counts padded entries. GPU mirrors exist for every array (`*_gpu`). Projections run in permuted order: the forward result is un-permuted with `inv_row_perm`, the backward input is permuted with `row_perm`. The CPU path uses a cached SciPy CSR (`_ensure_cpu_csr_cache`).

`compute_density()` returns $100 \cdot \text{total\_nnz} / (NTZX)$. Honest caveat: in the current implementation `total_nnz` accumulates `slice_len[s] * C` per slice (and equals `total_storage` after on-the-fly construction), so the reported density is the **padded storage density**, not the true nonzero density.

### Apodization

```python
def apply_apodization(self, window_vector: Union[np.ndarray, 'cp.ndarray']):
```

Multiplies every stored value by `window_vector[colind]`. GPU: `apply_apodization_kernel__SELL__REAL/COMPLEX`. CPU: explicit loop over `total_storage`. Invalidates the CPU CSR cache. DENSE and CSR raise `NotImplementedError` for this operation.

### Streaming rethreshold

```python
def rethreshold(self, relative_threshold=None, target_density=None, target_size_gb=None,
                sample_slices=256, max_sample_entries=30_000_000,
                recompute_norm=True, save_path=None, show_logs=True):
```

Re-sparsifies an already-built SELL matrix **slice by slice**; no dense block is ever materialized (only one `slice_len[s] x C` block is decompressed at a time). Exactly one of `relative_threshold` (same per-row semantics as construction), `target_density` (percent) or `target_size_gb` (values + colinds, padding included) must be provided; the threshold is calibrated by sampling `sample_slices` random slices. The algorithm runs two streaming passes (count survivors, then scatter into new arrays), preserves `row_perm`/`inv_row_perm`, performs a pre-flight VRAM check (old + new matrix must fit alongside each other), and optionally writes the result to a new `.npz` via `save_path`.

### On-the-fly construction

`allocate_on_the_fly(...)` accepts the common keywords plus `gpu_devices=None`: a sequence of GPUs spreads the k-Wave simulations over `experiment.stream_acoustic_fields_multi_gpu` (one worker per device) while thresholding and assembly happen on `self.gpu_index`. Real matrices only; requires CUDA and CuPy.

`get_dense_field(n, t=None, denormalize=True)` reconstructs a `(Z, X)` field image by backprojecting a unit row vector (conjugated if complex), or the time-integrated energy map if `t is None`.

## Format comparison

| Criterion | `SMatrix_DENSE` | `SMatrix_CSR` | `SMatrix_SELL` |
|-----------|-----------------|---------------|----------------|
| Format tag | 2003 | 2002 | 2001 |
| Memory | $4$ (or $8$) bytes $\times\, T N Z X$, fixed | $\approx \text{nnz} \times (4 + 4/8)$ bytes $+\ 8 \times (NT+1)$ | padded storage $\times (4 + 4/8)$ bytes + slice arrays; padding reduced by sigma-sorting |
| GPU memory coalescing | Contiguous dense reads (bandwidth-bound) | Irregular (indirect access through `col_ind`) | Coalesced within slices of $C$ rows |
| CPU support | NumPy | SciPy CSR | Cached SciPy CSR |
| `apply_apodization` | Not implemented | Not implemented | Implemented |
| `rethreshold` | In-place zeroing, size unchanged | Rebuilds arrays | Streaming slice-by-slice rebuild |
| Typical use | Small matrices, exact reference computations | General sparse work, CPU-friendly pipelines | Default of `AlgebraicRecon`; large GPU runs |

## Save and load

`save_SMatrix(filePath)` writes an **uncompressed `.npz`** (via `np.savez`) containing the arrays, a `metadata` vector and `normalization_factor`. Saving while virtually truncated raises `RuntimeError` (call `untruncate()` first).

| Format | `.npz` keys | `metadata` layout |
|--------|-------------|-------------------|
| DENSE | `dense_matrix`, `norm_factor_inv`, `metadata`, `normalization_factor` | `[N, T, Z, X, isComplex, spatial_meta(7), tag]` (13+ fields) |
| CSR | `values`, `colinds`, `row_ptr`, `norm_factor_inv`, `metadata`, `normalization_factor` | `[N, T, Z, X, total_nnz, isComplex, spatial_meta(7), tag]` |
| SELL | `values`, `colinds`, `slice_ptr`, `slice_len`, `row_perm`, `inv_row_perm`, `norm_factor_inv`, `metadata`, `normalization_factor` | `[N, T, Z, X, slice_height, total_storage, total_nnz, isComplex, spatial_meta(7), tag]` (16+ fields) |

`spatial_meta` persists the physical spatial crop so that `crop_to_effective` survives save/load cycles: mode 0 = no crop, mode 1 = box `[1, zs, ze, xs, xe, Zf, Xf]`, mode 2 = decimation `[2, decZ, decX, 0, 0, Zf, Xf]`.

At load time, `_check_format_tag` verifies:

1. The last metadata field equals the class format tag (SELL 2001, CSR 2002, DENSE 2003). A file saved in another format raises `ValueError` naming the detected format.
2. The metadata length is sufficient for the format (13+ DENSE/CSR, 16+ SELL); legacy files are rejected with a request to regenerate the matrix.
3. The stored real/complex flag matches `isComplexSMatrix` (`ValueError` on mismatch).
4. `normalization_factor` is present (otherwise the matrix scale is unknown and the file is rejected).

```python
smatrix = SMatrix_SELL(experiment=tom, device='gpu:0',
                       block_rows=256, relative_threshold=0.01,
                       slice_height=32, sigma=4096)
smatrix.allocate()
smatrix.normalize_matrix()
smatrix.save_SMatrix("smatrix_sell.npz")

reloaded = SMatrix_SELL(experiment=tom, device='cpu')
reloaded.load_SMatrix("smatrix_sell.npz")   # tag and real/complex flag verified
q = reloaded.forward_projection(theta)
```

## Preconditioners (`AOT_Preconditioner`)

Preconditioners supply $M^{-1}$ to the optimizers (for example the $M^{-1}$ in the PGD update). They are selected in `AlgebraicRecon` through `preconditionerType`.

### `PreconditionerType`

| Member | Value | Description |
|--------|-------|-------------|
| `NONE` | `'NONE'` | No preconditioning (identity). |
| `DIAGONAL` | `'DIAGONAL'` | Diagonal preconditioner built from $\mathrm{diag}(A^H A)$. |

### `Preconditioner` (abstract base class)

```python
def __init__(self, SMatrix):
```

Holds a reference to the system matrix. `get_array_module()` returns CuPy when `SMatrix.device` contains `'gpu'`, else NumPy; `get_device_context()` returns the matching CUDA device context (or a null context on CPU). Abstract methods: `get_name()`, `build()`, `apply_inverse(x)` (computes $M^{-1}x$).

### `NoPreconditioner`

```python
def __init__(self, **kwargs):
```

Identity preconditioner ($M = I$). `build()` does nothing; `apply_inverse(x)` returns `x` unchanged. `get_name()` returns `"No Preconditioner"`.

### `DiagPreconditioner`

```python
def __init__(self, damping_factor=1e-3, **kwargs):
```

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `damping_factor` | `float` | `1e-3` | Relative Tikhonov damping added to the diagonal. |
| `**kwargs` | | | Forwarded to `Preconditioner.__init__` (`SMatrix`). |

`build()` computes

$$M = \mathrm{diag}\!\left(A^{H} A\right) + \left(\max_i \left[A^{H}A\right]_{ii}\right) \cdot \text{damping\_factor} \cdot I$$

by calling `SMatrix.compute_hessian_diagonal()`, casting to float32 and adding `max(diagonal) * damping_factor`. `apply_inverse(x)` returns the element-wise division

$$M^{-1}x = x \oslash \mathrm{diagonal}$$

The damping term keeps every divisor strictly positive. `get_name()` returns `"Diagonal Preconditioner"`. Note: the `PreconditionerType` enum docstring mentions $A^T\mathbf{1}$, but the code uses `compute_hessian_diagonal()` $= \mathrm{diag}(A^H A)$; the code is authoritative.

## See also

- [Reconstruction API](10-api-reconstruction.md) for `AlgebraicRecon`, which owns and drives the SMatrix.
- [Optimizers API](11-api-optimizers.md) for the algorithms that call `forward_projection` / `backward_projection` and the preconditioners.
- [Experiment API](09-api-experiment.md) for the acoustic fields from which the matrix is built.

---
[Docs Home](README.md) | [Previous](11-api-optimizers.md) | [Next](13-contributing.md)
