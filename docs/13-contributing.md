# Contributing

[Docs Home](README.md) | [Previous](12-api-smatrix.md) | [Next](README.md)

This page explains how to contribute to AOT_biomaps: the git workflow, the code style rules, how to report bugs, and the areas that need contribution. Every item in the last-but-one section was verified against the source code of version 2.9.1120.

## Workflow

1. Fork the repository at https://github.com/LucasDuclos/AcoustoOpticTomography.
2. Clone your fork and create a branch from the default branch:

   ```bash
   git checkout -b feature/short-description
   ```

3. Make your changes and commit them with clear, imperative commit messages.
4. Push the branch to your fork:

   ```bash
   git push origin feature/short-description
   ```

5. Open a pull request against the main repository. Describe what the change does, how it was tested, and which GitHub issue it addresses.

Keep changes focused: one feature or fix per branch and per pull request.

## Code style

- Follow PEP 8.
- Add type hints to public functions and methods. Newer modules use `from __future__ import annotations`; match the module you are editing.
- Write docstrings for public classes and methods. Recent modules use NumPy-style docstrings with a `Parameters` section.
- No emojis anywhere: not in code, comments, docstrings, commit messages, or documentation.
- Match the existing dual CPU/GPU pattern for any new numerical routine: a CuPy implementation (custom kernel in `AOT_Recon/AOT_biomaps_kernels.cu` or CuPy array operations) plus a NumPy fallback, selected through `ReconTools.get_array_module()` or an equivalent device check. Guard every CuPy import with `try/except ImportError` so CPU-only installations keep importing.
- Guard optional dependencies (k-Wave, CuPy, IPython) the same way the existing modules do, with availability flags rather than hard imports.
- Run a CPU-only import check before submitting: `python -c "import AOT_biomaps"` must work without CuPy and without k-Wave installed.

## Reporting bugs and requesting features

Use the GitHub issue tracker: https://github.com/LucasDuclos/AcoustoOpticTomography/issues.

For bug reports, include:

- The library version (`python -c "import AOT_biomaps as aot; print(aot.__version__)"`).
- The output of `python -c "import AOT_biomaps as aot; print(aot.config)"` (process, CPU/GPU count).
- Python version and operating system.
- A minimal reproducible example and the full traceback.
- Whether the issue occurs in CPU mode, GPU mode, or both.

For feature requests, describe the use case and the expected API before writing code.

## Areas that need contribution

Each item below was confirmed by reading the source of version 2.9.1120.

1. **`IrregularWave` is unimplemented, and its enum member is missing.** In `AOT_Acoustic/IrregularWave.py`, `get_name_field()`, `_generate_2Dacoustic_field_KWAVE()`, and `_save2D_HDR_IMG()` raise `NotImplementedError`. Additionally, `WaveType` in `AOT_Acoustic/AcousticEnums.py` has only `FocusedWave`, `StructuredWave`, and `PlaneWave` members, so `IrregularWave.__init__` raises `AttributeError` when it executes `self.waveType = WaveType.IrregularWave`. Both the enum member and the class body need to be implemented.
2. **`DeepLearningRecon` is a placeholder.** In `AOT_Recon/DeepLearningRecon.py`, `_deepLearningReconCASToR()` and `_deepLearningReconPython()` are `pass` stubs, `self.model` is always `None`, and `checkExistingFile()` raises `NotImplementedError`. The class currently performs no reconstruction.
3. **SIMPLE_SIM is not implemented for focused waves.** `FocusedWave._generate_acoustic_field_SIMPLE_SIM()` raises `NotImplementedError`. `StructuredWave` contains a working analytic Numba implementation that can serve as a reference. Related gaps in the same dispatch path: `TypeSim.FIELD2` raises `NotImplementedError` in `generate_field()` and `generate_burst_signal()`, and 3D k-Wave generation raises `NotImplementedError`.
4. **`AOT_biomaps/__main__.py` is missing.** `setup.py` declares the console script `aot-biomaps = AOT_biomaps.__main__:main`, but the module does not exist, so the script and `python -m AOT_biomaps` both fail. A `__main__.py` with a `main()` function (and the `test`/`info` subcommands that `install.py` advertises) would fix this.
5. **`Config._update()` is missing.** `initialize()` in `AOT_biomaps/__init__.py` ends with `__config__._update()`, but `Config` in `AOT_biomaps/Config.py` defines no such method, so every call to `aot.initialize()` raises `AttributeError`. Implement `Config._update()` or remove the call.
6. **Two laser shapes are unimplemented.** `OpticFieldType.UNIFORM` and `OpticFieldType.SPHERICAL` raise `NotImplementedError` in `Laser._set_intensity()` (`AOT_Optic/Laser.py`); only `GAUSSIAN` produces an intensity map.
7. **`SMatrixType.COO` has no implementation.** The enum member exists in `AOT_Recon/ReconEnums.py`, but `AOT_Recon/AOT_SMatrix/` contains only `SMatrix_DENSE.py`, `SMatrix_CSR.py`, and `SMatrix_SELL.py`.
8. **FISTA is not re-exported at package level.** `AOT_Recon/AOT_Optimizers/FISTA.py` exists and `AlgebraicRecon` imports it, but `AOT_biomaps/__init__.py` re-exports only the other eight optimizers. Adding the missing import would make all nine consistent.
9. **`Config.get_memory_usage()` is a stub.** It always returns `0`, so `availableMemory` is constant at `100` and `calculate_batch_size()` always returns the maximum batch size. A real implementation (psutil is already a required dependency) would make the memory-aware batch sizing meaningful.
10. **Inconsistent kerf key spelling.** `StructuredWave` (`StructuredWave.py:279`) and `FocusedWave` (`FocusedWave.py:116`) read `params.acoustic['probe']['element_kerf']` by direct access, and `AnalyticRecon` (`AnalyticRecon.py:110`) prefers `element_kerf` with a `kerf` fallback, but `Tomography._generate_patterns_from_decimations` (`Tomography.py:683`) reads only `params.acoustic['probe'].get('kerf', 0)`, silently ignoring `element_kerf`. Unify on a single key name.

## Documentation contributions

- The `docs/` pages are plain GitHub-flavored markdown. Write math in LaTeX: inline `$...$`, display `$$...$$`. Use mermaid blocks for diagrams.
- Keep the navigation format on every page: line 1 is `# <Title>`, line 3 is the navigation line `[Docs Home](README.md) | [Previous](<prev>) | [Next](<next>)`, and the same line is repeated after a `---` rule at the very end.
- No emojis in documentation, including tables and code blocks.
- Verify every signature, default, and enum value against the source code before writing. Document what the code actually does; state plainly when a feature is broken, missing, or a placeholder.
- Cross-link related pages with relative links (for example `[Configuration](04-configuration.md)`).
- Keep code examples short and correct against the real API.

---

[Docs Home](README.md) | [Previous](12-api-smatrix.md) | [Next](README.md)
