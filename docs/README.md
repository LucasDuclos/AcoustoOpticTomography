# AOT_biomaps Documentation

[Project README](../README.md) | [Animated cover (GitHub Pages)](index.html)

Documentation for **AOT_biomaps v2.9.1120**, a Python library for acousto-optic tomography: acoustic simulation, optical modeling, and iterative image reconstruction on CPU and GPU.

All pages are plain Markdown with LaTeX math (`$...$`, `$$...$$`), rendered natively on GitHub. Every page carries a navigation line at the top and bottom.

## Reading order

| # | Page | Content |
|---|------|---------|
| 01 | [Theory](01-theory.md) | Acousto-optic effect, forward model $y = A\lambda$, wave physics, inverse problem, regularization potentials |
| 02 | [Installation](02-installation.md) | Dependencies, CUDA/CuPy matrix, k-Wave system libraries, verification |
| 03 | [Quick Start](03-quickstart.md) | Complete simulation-to-reconstruction pipeline with verified API calls |
| 04 | [Configuration](04-configuration.md) | JSON parameter file: full schema, coherence checks, minimal example |
| 05 | [Architecture](05-architecture.md) | Package design, data flow, dual CPU/GPU backend, memory management |
| 06 | [API — Acoustic](06-api-acoustic.md) | `AcousticField`, `StructuredWave`, `PlaneWave`, `FocusedWave`, `AcousticTools` |
| 07 | [API — Optic](07-api-optic.md) | `Laser`, `Absorber`, `Phantom` |
| 08 | [API — Medium](08-api-medium.md) | `Medium`, `HomogeneousMedium`, `BubbleMedium`, `PVAMedium` |
| 09 | [API — Experiment](09-api-experiment.md) | `Experiment`, `Tomography`, `Focus`, `ExperimentTools` |
| 10 | [API — Reconstruction](10-api-reconstruction.md) | `Recon`, `AlgebraicRecon`, `AnalyticRecon`, enums, metrics |
| 11 | [API — Optimizers](11-api-optimizers.md) | Update equations of MLEM, MAPEM, DEPIERRO, PPGMLEM, PGD, PGC, FISTA, PDHG, LBFGS |
| 12 | [API — SMatrix](12-api-smatrix.md) | System matrix formats DENSE / CSR / SELL-C-$\sigma$, preconditioners |
| 13 | [Contributing](13-contributing.md) | Workflow, code style, open work items |
| — | [Changelog](CHANGELOG.md) | Release history |

## Where to start

- **New user**: [Installation](02-installation.md) then [Quick Start](03-quickstart.md).
- **Methodology / physics**: [Theory](01-theory.md) then [Optimizers](11-api-optimizers.md).
- **Developers**: [Architecture](05-architecture.md), then the API pages 06-12.
- **Parameter file**: [Configuration](04-configuration.md) — no example JSON ships with the repository, the page provides a minimal working one.

## Conventions used in this documentation

- Signatures are copied from the source code (v2.9.1120); parameter tables use `Name | Type | Default | Description`.
- Physics and algorithm formulas are given in LaTeX with every symbol defined.
- Unimplemented or placeholder features are labeled as such, never documented as working.
- Known defects found while writing are listed in [Installation](02-installation.md) (Known issues) and [Contributing](13-contributing.md) (open work items).
