# Reconstruction Optimizers

[Docs Home](README.md) | [Previous](10-api-reconstruction.md) | [Next](12-api-smatrix.md)

This page gives the exact update equations of the nine iterative reconstruction algorithms implemented in `AOT_biomaps/AOT_Optimizers/`. All algorithms share the same calling convention and return `(saved_images, saved_indices, cost_history)`.

## 1. Notation

| Symbol | Meaning |
|--------|---------|
| $\mathbf{A}$ | System matrix, size $(N{\cdot}T) \times (Z{\cdot}X)$, normalized by $\max|\mathbf{A}|$ |
| $\mathbf{y}$ | Measured AO signal, vectorized |
| $\boldsymbol{\lambda}$ | Image estimate, vector of $Z{\cdot}X$, constrained $\geq 0$ |
| $\mathbf{q} = \mathbf{A}\boldsymbol{\lambda}$ | Forward projection |
| $\mathbf{A}^{\top}$ ($\mathbf{A}^{H}$ if complex) | Backward projection operator |
| $\mathbf{s} = \mathbf{A}^{\top}\mathbf{1}$ | Sensitivity vector (clamped to $10^{-10}$) |
| $U(\boldsymbol{\lambda})$ | Regularization potential, $\nabla U$ its gradient, $h_U$ its (surrogate) Hessian diagonal |
| $\beta$ | Regularization weight |
| $\mathbf{P}$ | Preconditioner (see [Section 6](#6-preconditioners)) |
| $\varepsilon$ | Numerical floor (typically $10^{-10}$) |
| $\odot$, $\oslash$ | Element-wise multiplication / division |

Common function signature:

```python
def OPTIMIZER(SMatrix, y, numIterations=100, ..., stop_criterion=StopCriterionType.MAX_ITERATIONS,
              stop_threshold=100.0, stop_window_size=5, device=None,
              isSavingEachIteration=True, isCostFunction=False, withTumor=True,
              max_saves=5000, show_logs=True, show_criterion=True)
    -> Tuple[images, indices, cost_history]
```

Each update exists twice: a fused CuPy `ElementwiseKernel` ("zero-allocation") on GPU and an identical vectorized NumPy fallback on CPU.

## 2. Poisson-likelihood algorithms (emission model)

Data fidelity: $D(\boldsymbol{\lambda}) = \sum_i (q_i - y_i \log q_i)$ with $\mathbf{q} = \mathbf{A}\boldsymbol{\lambda}$.

### 2.1 MLEM — Maximum Likelihood Expectation Maximization

Shepp & Vardi (1982). Multiplicative update, no regularization.

$$\mathbf{r} = \mathbf{y} \oslash \max(\mathbf{q}, \varepsilon), \qquad \mathbf{b} = \mathbf{A}^{\top}\mathbf{r}$$

$$\boldsymbol{\lambda}^{k+1} = \max\!\left(0,\; \boldsymbol{\lambda}^{k} \odot \mathbf{b} \oslash \mathbf{s}\right)$$

Cost: $\sum (q - y \log q)$. With `numSubsets > 1` (set at `AlgebraicRecon` level), MLEM becomes OSEM (ordered subsets).

| Parameter | Default | Role |
|-----------|---------|------|
| `numIterations` | 100 | Number of iterations |
| `denominator_threshold` | 1e-10 | Floor $\varepsilon$ on denominators |

### 2.2 MAPEM — MAP-EM / One-Step-Late

Green (1990). MLEM with the regularization gradient inserted in the denominator (one-step-late scheme).

$$\boldsymbol{\lambda}^{k+1} = \max\!\left(0,\; \boldsymbol{\lambda}^{k} \odot \mathbf{b} \oslash \max(\mathbf{s} + \nabla U(\boldsymbol{\lambda}^{k}),\, \varepsilon)\right)$$

Cost: $\sum (q - y \log q) + U(\boldsymbol{\lambda})$. Note: the explicit gradient in the denominator makes MAPEM unstable for large $\beta$; prefer DEPIERRO in that regime.

| Parameter | Default | Role |
|-----------|---------|------|
| `beta` | 1.0 | Regularization weight $\beta$ |
| `delta` | 1.0 | Huber threshold $\delta$ |
| `potential_type` | QUADRATIC | $U$ potential |

### 2.3 DEPIERRO — Optimization Transfer

De Pierro (1995). Separable paraboloidal surrogate; monotone convergence, robust to strong penalties. Uses the residual ratio $\mathbf{r} = (\mathbf{y} - \mathbf{q}) \oslash \max(\mathbf{q}, \varepsilon)$ instead of the MLEM ratio.

$$\boldsymbol{\lambda}^{k+1} = \max\!\left(0,\; \boldsymbol{\lambda}^{k} + \boldsymbol{\lambda}^{k} \odot (\mathbf{b} - \nabla U) \oslash (\mathbf{s} + \boldsymbol{\lambda}^{k} \odot h_U)\right)$$

with $h_U$ the surrogate Hessian diagonal (`use_surrogate_hessian=True`).

| Parameter | Default | Role |
|-----------|---------|------|
| `beta` | 1.0 | Regularization weight |
| `delta` | 1.5 | Huber threshold |

### 2.4 PPGMLEM — Penalized Preconditioned Gradient MLEM

Nuyts (2002). Additive preconditioned gradient of Newton type on the EM objective.

$$\text{num} = \mathbf{b} - \mathbf{s} - \nabla U, \qquad \text{den} = \mathbf{s} + \boldsymbol{\lambda}^{k} \cdot \delta \cdot h_U$$

$$\boldsymbol{\lambda}^{k+1} = \max\!\left(0,\; \boldsymbol{\lambda}^{k} + \boldsymbol{\lambda}^{k} \odot \text{num} \oslash \text{den}\right)$$

Here $\nabla EM = \mathbf{b} - \mathbf{s}$ and $\delta$ is a Tikhonov-style damping parameter.

## 3. Least-squares algorithms (Gaussian model)

Data fidelity: $D(\boldsymbol{\lambda}) = \tfrac{1}{2}\lVert \mathbf{A}\boldsymbol{\lambda} - \mathbf{y} \rVert_2^2$. The data $\mathbf{y}$ is normalized by $y_{max}$ internally and the result is rescaled by $y_{max}/\text{normalization\_factor}$ on output.

### 3.1 PGD — Projected Gradient Descent

Landweber (1951). Projected gradient on the least-squares objective under positivity.

$$\mathbf{g} = \mathbf{P}^{-1}\,\mathrm{Re}\!\left(\mathbf{A}^{H}(\mathbf{A}\boldsymbol{\lambda} - \mathbf{y})\right), \qquad \boldsymbol{\lambda}^{k+1} = \max\!\left(0,\; \boldsymbol{\lambda}^{k} - \alpha\, \mathbf{g}\right)$$

Step size: $\alpha = 1/L$ (`alpha="auto"`), with $L = \rho(\mathbf{P}^{-1}\mathbf{A}^{H}\mathbf{A})$ estimated by power iteration (see [Section 5](#5-automatic-step-sizes)).

### 3.2 PGC — Penalized Gauss-Newton Conjugate Gradient

Nonlinear conjugate gradient with Polak-Ribière update on the penalized least-squares objective.

$$\mathbf{r} = -\left(\mathbf{A}^{\top}(\mathbf{A}\boldsymbol{\lambda} - \mathbf{y}) + \nabla U\right), \qquad \mathbf{d} = \mathbf{r} + \frac{\lVert \mathbf{r} \rVert^{2}}{\lVert \mathbf{r}_{prev} \rVert^{2}}\, \mathbf{d}_{prev}$$

$$\boldsymbol{\lambda}^{k+1} = \max\!\left(0,\; \boldsymbol{\lambda}^{k} + \alpha\, \mathbf{d}\right), \qquad \alpha = \eta / L \;\; (\eta = 1.9 \text{ default},\; \eta \in (1, 2))$$

Cost: $\tfrac{1}{2}\lVert \mathbf{A}\boldsymbol{\lambda} - \mathbf{y} \rVert^2 + U(\boldsymbol{\lambda})$.

### 3.3 FISTA — Fast Iterative Shrinkage-Thresholding

Beck & Teboulle (2009). Accelerated proximal gradient with Nesterov momentum on $F(\boldsymbol{\lambda}) = \tfrac{1}{2}\lVert \mathbf{A}\boldsymbol{\lambda} - \mathbf{y} \rVert^2 + \beta\, U(\boldsymbol{\lambda})$.

$$t_{k+1} = \frac{1 + \sqrt{1 + 4 t_k^{2}}}{2}, \qquad m_k = \frac{t_k - 1}{t_{k+1}}$$

$$\mathbf{g} = \mathbf{P}^{-1}\mathrm{Re}\!\left(\mathbf{A}^{H}(\mathbf{A}\bar{\boldsymbol{\lambda}} - \mathbf{y})\right) + \nabla U(\bar{\boldsymbol{\lambda}})$$

$$\boldsymbol{\lambda}^{k+1} = \max\!\left(0,\; \bar{\boldsymbol{\lambda}} - \alpha\, \mathbf{g}\right), \qquad \bar{\boldsymbol{\lambda}} = \boldsymbol{\lambda}^{k+1} + m_k\,(\boldsymbol{\lambda}^{k+1} - \boldsymbol{\lambda}^{k})$$

Step size: $\alpha = 1/(L_{data} + L_{prior})$, with Gershgorin bounds on the prior ($L_{prior} = 8\beta$ for QUADRATIC/HUBER). Only one forward projection per iteration (linearity trick on $\mathbf{A}\bar{\boldsymbol{\lambda}}$).

**Dimensionless calibration of $\beta$**: after `num_warmup=10` unregularized iterations on $\boldsymbol{\lambda}_w$, the code measures $G_f = \lVert \mathbf{P}^{-1}\mathbf{A}^{H}(\mathbf{A}\boldsymbol{\lambda}_w - \mathbf{y}) \rVert$ and $G_U = \lVert \nabla U_{\beta=1}(\boldsymbol{\lambda}_w) \rVert$, then sets $\beta_{int} = \beta_{phys} \cdot G_f / G_U$, making the regularization weight reproducible across datasets.

### 3.4 PDHG — Primal-Dual Hybrid Gradient

Chambolle & Pock (2011). Solves the saddle-point problem for **isotropic total variation**:

$$\min_{\boldsymbol{\lambda} \geq 0}\; \tfrac{1}{2}\lVert \tilde{\mathbf{A}}\boldsymbol{\lambda} - \mathbf{y} \rVert_2^{2} + \beta \lVert \nabla \boldsymbol{\lambda} \rVert_{2,1}, \qquad \tilde{\mathbf{A}} = c\,\mathbf{A}, \;\; c = 1/\mathrm{median}(|\mathbf{A}|^{\top}\mathbf{1})$$

With dual variables $\mathbf{q}$ (data, size $N{\cdot}T$) and $\mathbf{p} = (p_x, p_z)$ (TV, size $2{\cdot}Z{\cdot}X$):

$$\mathbf{q} \leftarrow \frac{\mathbf{q} + \boldsymbol{\sigma}_q \odot (\tilde{\mathbf{A}}\bar{\boldsymbol{\lambda}} - \mathbf{y})}{1 + \boldsymbol{\sigma}_q} \qquad \text{(dual data ascent)}$$

$$\mathbf{p} \leftarrow \mathrm{proj}_{\lVert \cdot \rVert_2 \leq \beta}\!\left(\mathbf{p} + \boldsymbol{\sigma}_p \odot \nabla \bar{\boldsymbol{\lambda}}\right) \qquad \text{(dual TV ascent + projection)}$$

$$\boldsymbol{\lambda}^{k+1} = \max\!\left(0,\; \boldsymbol{\lambda}^{k} - \boldsymbol{\tau} \odot (\tilde{\mathbf{A}}^{H}\mathbf{q} + \mathrm{div}\,\mathbf{p})\right), \qquad \bar{\boldsymbol{\lambda}} = \boldsymbol{\lambda}^{k+1} + \theta\,(\boldsymbol{\lambda}^{k+1} - \boldsymbol{\lambda}^{k})$$

Step sizes (`tau="auto"`, `sigma="auto"`, safety $\rho = 0.99$):

- **Scalar** (`PreconditionerType.NONE`): $\tau = \sigma_q = \sigma_p = \rho/\sqrt{L}$ with $L = c^2 L_{data} + n_{subsets}\cdot 8$ (since $\lVert \nabla \rVert^2 \leq 8$ in 2-D).
- **Diagonal** (`PreconditionerType.DIAGONAL`, Pock-Chambolle 2011): vectorial steps $\tau_j = \rho / (w_q \cdot \mathrm{colsum}_j(\tilde{\mathbf{A}}) + (w_p/p_i)\,\mathrm{gradcolsum}_j)$, $\sigma_{q,i} = \rho\, w_q / \mathrm{rowsum}_i(\tilde{\mathbf{A}})$, $\sigma_p = \rho\, w_p / 2$.

With `num_subsets > 1`, PDHG becomes **SPDHG** (stochastic subset masking with random reshuffling every `reshufflePeriod` iterations). TV is the only potential compatible with PDHG (`PotentialShape=CROSS`, `PotentialRadius=1` imposed).

| Parameter | Default | Role |
|-----------|---------|------|
| `beta` | 0.5 | TV weight $\beta$ |
| `theta` | 1.0 | Over-relaxation $\theta \in [0, 1]$ |
| `tau`, `sigma` | "auto" | Primal / dual step sizes |

### 3.5 LBFGS — Projected Limited-Memory BFGS

Quasi-Newton directly in image space under the constraint $\boldsymbol{\lambda} \geq 0$:

1. **Active set**: pixels with $\lambda_i \leq 10^{-12}$ and positive gradient are frozen ($g_{eff} = 0$).
2. **Double-loop recursion** on stored pairs $(\mathbf{s}_k, \mathbf{y}_k)$ with initial scaling $\mathbf{H}_0 = \gamma_k \mathbf{P}^{-1}$, $\gamma_k = \langle \mathbf{s}, \mathbf{y} \rangle / \langle \mathbf{y}, \mathbf{y} \rangle$.
3. **Two-metric projection** (Bertsekas) of the direction onto the tangent cone; reset of memory if the direction is not a descent direction ($\cos < 10^{-5}$).
4. **Armijo line search** with exact polynomial data cost: a single forward projection $\mathbf{q}_1 = \mathbf{A}\Delta\boldsymbol{\lambda}$ gives $\Delta J = c_1\,\text{step} + c_2\,\text{step}^2$ with $c_1 = \langle \mathbf{res}, \mathbf{q}_1 \rangle$, $c_2 = \tfrac{1}{2}\lVert \mathbf{q}_1 \rVert^2$; backtracking $\text{step} \mathrel{*}= 0.5$ (max 25).
5. **Cautious update** (Li & Fukushima 2001): the pair $(\mathbf{s}_k, \mathbf{y}_k)$ is stored only if $\langle \mathbf{s}, \mathbf{y} \rangle > 10^{-20}$ and $\cos(\mathbf{s}, \mathbf{y}) > 10^{-6}$.

Memory size = `numIterations_stepCalculation` (default 15). Same dimensionless $\beta$ calibration as FISTA.

## 4. Summary table

| Algorithm | Noise model | Update type | Regularization | Reference |
|-----------|-------------|-------------|----------------|-----------|
| MLEM | Poisson | Multiplicative | None | Shepp & Vardi 1982 |
| MAPEM | Poisson | Multiplicative (OSL) | Quad / Huber / RelDiff | Green 1990 |
| DEPIERRO | Poisson | Additive surrogate | Quad / Huber / RelDiff | De Pierro 1995 |
| PPGMLEM | Poisson | Preconditioned gradient | Quad / Huber / RelDiff | Nuyts 2002 |
| PGD | Gaussian | Projected gradient | None | Landweber 1951 |
| PGC | Gaussian | Nonlinear CG (Polak-Ribière) | Quad / Huber / RelDiff | — |
| FISTA | Gaussian | Accelerated proximal | Quad / Huber / RelDiff | Beck & Teboulle 2009 |
| PDHG | Gaussian | Primal-dual | **TV isotropic only** | Chambolle & Pock 2011 |
| LBFGS | Gaussian | Quasi-Newton projected | Differentiable potentials | Li & Fukushima 2001 |

**Potential-optimizer compatibility** (enforced by `AlgebraicRecon`, `ValueError` otherwise): TV $\rightarrow$ PDHG only; QUADRATIC / HUBER / RELATIVE_DIFFERENCE $\rightarrow$ MAPEM, DEPIERRO, PPGMLEM, PGC, PDHG, LBFGS, FISTA; NONE $\rightarrow$ all.

## 5. Automatic step sizes

The Lipschitz constant of the (preconditioned) normal operator is estimated by **power iteration** on $\mathbf{P}^{-1}\mathbf{A}^{H}\mathbf{A}$:

$$\mathbf{v} \leftarrow \frac{\mathbf{w}}{\lVert \mathbf{w} \rVert}, \qquad \mathbf{w} = \mathbf{P}^{-1}\mathbf{A}^{H}(\mathbf{A}\mathbf{v}), \qquad L = \lVert \mathbf{w} \rVert$$

repeated `numIterations_stepCalculation` times (default 20) from a random normalized start. Used by PGD ($\alpha = 1/L$), PGC ($\alpha = \eta/L$), FISTA and PDHG (`"auto"` step sizes).

## 6. Preconditioners

| Type | Definition | Action |
|------|------------|--------|
| `NONE` | Identity | $\mathbf{P}^{-1}\mathbf{x} = \mathbf{x}$ |
| `DIAGONAL` | $\mathbf{M} = \mathrm{diag}(\mathbf{A}^{H}\mathbf{A}) + \kappa \max(\mathrm{diag})$, $\kappa$ = `damping_factor` (default 1e-3, Tikhonov damping) | $\mathbf{P}^{-1}\mathbf{x} = \mathbf{x} \oslash \mathrm{diag}(\mathbf{M})$ |

The diagonal preconditioner approximates the inverse Fisher information (diagonal of the normal operator).

## 7. Stopping criteria

`StopCriterionType`: `MAX_ITERATIONS`, `COST_FUNCTION`, `RELATIVE_CHANGE` ($\lVert \boldsymbol{\lambda} - \boldsymbol{\lambda}_{prev} \rVert / (\lVert \boldsymbol{\lambda} \rVert + 10^{-10})$), `GRADIENT_NORM`, `MSE`. The criterion value is averaged over a sliding window (`stop_window_size`) and iteration stops when the average drops below `stop_threshold`.

---

[Docs Home](README.md) | [Previous](10-api-reconstruction.md) | [Next](12-api-smatrix.md)
