# AcoustoOpticTomography (AOT_biomaps)

[![Python 3.8+](https://img.shields.io/badge/python-3.8--3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Version](https://img.shields.io/badge/version-2.9.1120-orange.svg)]()

**AOT_biomaps** is a Python library for **acousto-optic tomography (AOT)** in biomedical imaging. It covers the full chain: propagation media, acoustic field simulation (k-Wave), optical phantom modeling, acousto-optic forward signal generation, and image reconstruction with nine iterative algorithms plus analytic methods — on CPU (NumPy) and GPU (CuPy).

## Documentation

The complete documentation lives in [`docs/`](docs/README.md): thirteen pages of theory, guides and API reference, written in Markdown with LaTeX formulas. An animated cover page is served by GitHub Pages at [`docs/index.html`](docs/index.html).

| Guide | API reference |
|-------|---------------|
| [Theory](docs/01-theory.md) — forward model, wave physics, inverse problem | [Acoustic](docs/06-api-acoustic.md) |
| [Installation](docs/02-installation.md) | [Optic](docs/07-api-optic.md) |
| [Quick Start](docs/03-quickstart.md) | [Medium](docs/08-api-medium.md) |
| [Configuration](docs/04-configuration.md) | [Experiment](docs/09-api-experiment.md) |
| [Architecture](docs/05-architecture.md) | [Reconstruction](docs/10-api-reconstruction.md) |
| [Contributing](docs/13-contributing.md) | [Optimizers](docs/11-api-optimizers.md) — update equations |
| [Changelog](docs/CHANGELOG.md) | [SMatrix](docs/12-api-smatrix.md) — DENSE / CSR / SELL-C-$\sigma$ |

## Key features

- **Acoustic simulation**: plane, focused and structured waves; k-Wave pseudospectral solver with power-law attenuation; GPU streaming with I/Q demodulation; multi-GPU support.
- **Optical modeling**: Gaussian laser beams, absorber phantoms, ROI masks.
- **Media**: homogeneous, bubble and PVA (multi-phase random heterogeneity) propagation media.
- **Reconstruction**: MLEM, MAPEM, DEPIERRO, PPGMLEM, PGD, PGC, FISTA, PDHG, LBFGS, with MRF regularization potentials (quadratic, Huber, relative difference, total variation) and automatic step-size estimation.
- **Analytic reconstruction**: inverse Fourier and filtered backprojection (iRADON) on quadrature-demodulated data.
- **System matrices**: DENSE, CSR and SELL-C-$\sigma$ sparse formats with relative thresholding and on-the-fly generation.
- **Dual backend**: every numerical routine exists in NumPy and CuPy with automatic fallback.

## Installation

```bash
git clone https://github.com/LucasDuclos/AcoustoOpticTomography.git
cd AcoustoOpticTomography
pip install -e .
```

GPU support requires the CuPy wheel matching your CUDA version (`pip install cupy-cuda12x` for CUDA 12.x). Without CuPy the library runs on CPU only. Acoustic simulation additionally requires the k-Wave system libraries (see [Installation](docs/02-installation.md)).

## Quick start

```python
import AOT_biomaps as aot
from AOT_biomaps import Params, Tomography, WaveType, FormatSave

params = Params("config.json")                      # see docs/04-configuration.md
exp = Tomography(params=params,
                 acousticType=WaveType.StructuredWave,
                 formatSave=FormatSave.HDR_IMG)

exp.generate_phantom()                              # optical phantom (lambda map)
exp.generate_medium()                               # propagation medium
exp.generate_activeList(N=64)                       # structured illumination patterns
exp.generate_acoustic_fields(fieldDataPath="fields/")  # k-Wave simulation
exp.check()

y = exp.generate_AOsignal(withTumor=True)           # forward model y = A * lambda

from AOT_biomaps import AlgebraicRecon, OptimizerType, SMatrixType
recon = AlgebraicRecon(experiment=exp, saveDir="results/",
                       optimizer=OptimizerType.MLEM,
                       numIterations=100,
                       smatrixType=SMatrixType.SELL)
recon.generate_SMatrix()
recon.run(withTumor=True)
recon.calculate_MSE(); recon.calculate_SSIM(); recon.calculate_CRC()
recon.save(withTumor=True)
```

Full walkthrough and variants (focused waves, analytic reconstruction): [Quick Start](docs/03-quickstart.md).

## Requirements

- Python 3.8 – 3.12
- Core: NumPy, SciPy, Matplotlib, Numba, scikit-image, h5py, tqdm, psutil, threadpoolctl
- Optional: CuPy (GPU), k-wave-python (acoustic simulation), IPython (notebooks)

## License

Distributed under the MIT License.

## Author

Lucas Duclos — Université Paris-Saclay
[lucas.duclos@universite-paris-saclay.fr](mailto:lucas.duclos@universite-paris-saclay.fr)
