# Installation

[Docs Home](README.md) | [Previous](01-theory.md) | [Next](03-quickstart.md)

This page describes how to install AOT_biomaps 2.9.1120 from source, its required and optional dependencies, the k-Wave system libraries, and how to verify the installation. The "Known issues" section lists defects verified directly against the source code.

## Prerequisites

- Python 3.8 to 3.12. The version guard in `AOT_biomaps/__init__.py` raises `RuntimeError` below Python 3.8 (CuPy compatibility) and prints a warning above Python 3.12. `setup.py` declares `python_requires='>=3.8'`.
- Operating system: the system dependency check in `AOT_biomaps/system_deps.py` handles Linux and Windows explicitly. On any other platform (for example macOS) the check is skipped and returns success without verifying anything.
- Git, to clone the repository.

## Install from source

```bash
git clone https://github.com/LucasDuclos/AcoustoOpticTomography.git
cd AcoustoOpticTomography
pip install -e .
```

The editable install (`-e`) is recommended for development. A regular `pip install .` also works. Install optional extras by appending them in brackets, for example `pip install -e .[acoustic,gpu-cuda12]`.

## Required dependencies

These are installed automatically by `pip install` (from `REQUIRED_DEPENDENCIES` in `setup.py`).

| Package | Constraint | Role in the library |
|---------|-----------|---------------------|
| numpy | >=1.22.2, <2.3.0 | Array computing on CPU |
| scipy | >=1.15.0 | Signal processing, interpolation, I/O (.mat files) |
| tqdm | >=4.60.0 | Progress bars during field generation and reconstruction |
| matplotlib | >=3.10.0 | Plotting and animations |
| numba | >=0.61.2 | JIT compilation of analytic field kernels (`AcousticTools`, SIMPLE_SIM) |
| scikit-image | >=0.24.0 | SSIM metric in `Recon` |
| psutil | >=5.9.0 | Host memory sizing for streaming buffers |
| h5py | >=3.0.0 | HDF5 acoustic field storage |
| threadpoolctl | >=3.0.0 | BLAS thread limiting during AO forward projection |

CuPy is deliberately not in this list, so CPU-only installations are possible.

## Optional extras

From `OPTIONAL_DEPENDENCIES` in `setup.py`.

| Extra name | Package installed | Pip command |
|-----------|-------------------|-------------|
| `acoustic` | k-wave-python >=0.6.2 | `pip install -e .[acoustic]` |
| `gpu-cuda11` | cupy-cuda11x >=11.0.0 | `pip install -e .[gpu-cuda11]` |
| `gpu-cuda12` | cupy-cuda12x >=12.0.0 | `pip install -e .[gpu-cuda12]` |
| `gpu-cuda13` | cupy-cuda13x >=13.0.0 | `pip install -e .[gpu-cuda13]` |
| `notebook` | IPython >=8.0.0 | `pip install -e .[notebook]` |

The CUDA extras can also be installed directly, independently of the package:

```bash
pip install cupy-cuda11x   # CUDA 11.x
pip install cupy-cuda12x   # CUDA 12.x
pip install cupy-cuda13x   # CUDA 13.x
```

Choose the wheel that matches the CUDA version installed on the machine (see https://docs.cupy.dev/en/stable/install.html). The `acoustic` extra additionally requires the system libraries described in the next sections.

## CPU-only mode

Do not install CuPy. At import time, `AOT_biomaps/__init__.py` attempts `import cupy` and checks `cp.cuda.is_available()`. If CuPy is missing or no GPU is reachable, the package prints:

```text
[AOT-biomaps] Warning: CuPy is not installed or no GPU is available. Falling back to CPU.
[AOT-biomaps] Fix: install the wheel matching your CUDA version, e.g. pip install cupy-cuda12x   (see https://docs.cupy.dev/en/stable/install.html)
[AOT-biomaps] GPU reconstruction (SMatrix in VRAM, CuPy kernels) is NOT available in CPU mode.
```

All numerical routines then run on NumPy. The singleton `config` object starts with `process = 'cpu'`. CPU mode supports the full reconstruction pipeline on precomputed data; only VRAM-resident SMatrix operations and CUDA kernels are unavailable.

## k-Wave system dependencies

The check runs once at package import (`ensure_system_dependencies()` in `AOT_biomaps/system_deps.py`). The result is stored in the module-level flag `AOT_biomaps.KWAVE_DEPS_OK` (`True` or `False`).

**Linux.** Four shared libraries must be present in `/usr/lib/x86_64-linux-gnu`, `/usr/lib`, or `~/.local/lib`:

| Library file | Debian/Ubuntu package |
|--------------|-----------------------|
| `libsz.so.2` | `libsz2` |
| `libaec.so.0` | `libaec0` |
| `libfftw3f.so.3` | `libfftw3-3` |
| `libfftw3.so.3` | `libfftw3-3` |

```bash
sudo apt install libsz2 libaec0 libfftw3-3
```

If `~/.local/lib` exists, it is prepended to `LD_LIBRARY_PATH` before the check.

**Windows.** `szip.dll` must be either in `~/.local/bin` (the directory is prepended to `PATH` when found) or already reachable through `PATH`. The warning message recommends downloading szip 2.1.1 from the HDF Group and placing `szip.dll` in `~\.local\bin`.

**Consequence of a failed check.** A warning is printed, `KWAVE_DEPS_OK` is `False`, and acoustic simulation with k-Wave is disabled. Reconstruction on a precomputed SMatrix is not affected. Note that this flag only reports the system library check; the k-Wave Python package itself is imported separately and guarded by its own `KWAVE_AVAILABLE` flag in `AOT_Acoustic/_mainAcoustic.py`.

## Verification

```bash
python -c "import AOT_biomaps as aot; print(aot.__version__); print(aot.config)"
```

Expected output: the version string `2.9.1120`, followed by the `Config` summary block (process, CPU count, GPU count, best GPU details when available, available memory, batch size). Import-time warnings about CuPy or k-Wave system libraries are normal on CPU-only or k-Wave-less machines; see the sections above.

## GPU selection

The package-level function has this exact signature (`AOT_biomaps/__init__.py`):

```python
def initialize(process=None, gpu_id=None):
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `process` | str or None | None | `'gpu'` to force GPU, `'cpu'` to force CPU. Any other value raises `ValueError`. |
| `gpu_id` | int or None | None | Specific GPU device ID. With `process='gpu'` and `gpu_id=None`, no explicit selection is made. |

Intended usage:

```python
import AOT_biomaps as aot
aot.initialize('gpu')          # force GPU process
aot.initialize('gpu', gpu_id=0)  # force GPU process, select device 0
aot.initialize('cpu')          # force CPU process
```

However, see the first known issue below: in version 2.9.1120 this function raises `AttributeError` before returning. The following `Config` methods work and are the supported way to select the compute backend:

```python
import AOT_biomaps as aot
aot.config.set_process('gpu')   # or 'cpu'; validates the value
aot.config.select_gpu(0)        # select GPU by ID; validates range, sets CuPy device
aot.config.select_gpu()         # auto-select the GPU with the most free memory
aot.config.list_gpus()          # list of per-GPU info dicts (name, memory, compute capability)
aot.config.get_process()        # current process: 'cpu' or 'gpu'
```

| Method | Description |
|--------|-------------|
| `config.set_process(process)` | Set `'cpu'` or `'gpu'`; raises `ValueError` otherwise. |
| `config.get_process()` | Return the current process string. |
| `config.select_gpu(device_id=None)` | Select a GPU by ID (validates `0 <= device_id < numGPUs`) or auto-select the best one; sets the CuPy device and `process='gpu'`. Raises `RuntimeError` if no GPU is available. |
| `config.select_best_gpu()` | Return the index of the GPU with the most free memory. |
| `config.list_gpus()` | Return a list of info dicts for all GPUs; empty list if none. |
| `config.get_gpu_info(device_id=None)` | Return one info dict (name, free/total memory, compute capability, multiprocessor count). |

## Known issues

Verified against the source code of version 2.9.1120:

1. **`aot.initialize()` is broken.** The last statement of the function is `__config__._update()`, but `Config` (in `AOT_biomaps/Config.py`) defines no `_update` method. Every call to `aot.initialize(...)` therefore raises `AttributeError: 'Config' object has no attribute '_update'` after applying the process change. Use `config.set_process()` and `config.select_gpu()` directly, as shown above.
2. **`install.py` flags have no effect.** `--cpu`/`--gpu` set the environment variable `AOT_BIOMAPS_CPU_ONLY`, and `--with-acoustic`/`--all` set `AOT_BIOMAPS_WITH_ACOUSTIC`, but `setup.py` never reads either variable (it contains no `os.environ` access). The script also invokes the deprecated `python setup.py install` / `develop` commands. Use `pip install -e .` with extras instead.
3. **The `aot-biomaps` console script is broken.** `setup.py` declares the entry point `aot-biomaps = AOT_biomaps.__main__:main`, but the file `AOT_biomaps/__main__.py` does not exist in the package. Running `aot-biomaps` fails with a module-not-found error. For the same reason, the commands printed at the end of `install.py` (`python -m AOT_biomaps test`, `python -m AOT_biomaps info --dependencies`) do not work.
4. **Python above 3.12** imports successfully but prints a warning; CuPy may not support that interpreter version. Use Python 3.8-3.12.

---

[Docs Home](README.md) | [Previous](01-theory.md) | [Next](03-quickstart.md)
