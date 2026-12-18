"""Utility functions for AOT-biomaps acoustic-field generation.

The module groups reusable helpers for:
- MAT files and acquisition naming;
- probe-pattern decoding and steering-angle calculations;
- SIMPLE_SIM piezo-to-grid mapping;
- GPU/CPU array layout conversion;
- Hilbert-envelope calculation and anti-aliased resampling;
- dynamic GPU-memory budgeting and asynchronous pinned-memory staging.

Array layout conventions
------------------------
The k-Wave simulation grid uses ``(Nx, Nz, Nt)`` with time on the last axis.
The reconstruction pipeline stores fields as ``(Nt, Nz, Nx)`` with time on
the first axis.

GPU memory policy
-----------------
Large arrays are not proactively freed inside processing loops. CuPy's memory
pool is allowed to reuse temporary allocations, and FFT plans remain cached.
The explicit :func:`clear_gpu_memory` helper is available for callers that
really need to return unused cached memory to the CUDA driver.
"""

from __future__ import annotations

import gc
import json
import math
import os
import numpy as np
from scipy.io import loadmat as scipy_loadmat
from scipy.stats import linregress
from scipy.fft import next_fast_len
from scipy import fft as scipy_fft
from numba import njit, prange

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the runtime
    cp = None
    CUPY_AVAILABLE = False

_IQ_ENVELOPE_KERNEL = None

def _resample_axis(arr, n_new, axis, xp):
    """Resample one axis using integer decimation or linear interpolation.

    Integer decimation returns a view whenever possible.
    Linear interpolation uses two indexed arrays and performs the
    arithmetic in-place to limit temporary allocations.
    """
    n_old = int(arr.shape[axis])

    if n_new is None or int(n_new) == n_old:
        return arr

    n_new = int(n_new)

    if n_new <= 0:
        raise ValueError(f"Invalid output size on axis {axis}: {n_new}")

    if axis < 0:
        axis += arr.ndim

    if axis < 0 or axis >= arr.ndim:
        raise ValueError(f"Invalid axis: {axis}")

    # Return a strided view for exact integer decimation.
    if n_old % n_new == 0 and n_old // n_new > 1:
        slices = [slice(None)] * arr.ndim
        slices[axis] = slice(None, None, n_old // n_new)
        return arr[tuple(slices)]

    # Build interpolation coordinates.
    positions = xp.linspace(
        0.0,
        n_old - 1.0,
        n_new,
        dtype=xp.float64,
    )

    index0 = xp.floor(positions).astype(xp.int64)
    index1 = xp.minimum(index0 + 1, n_old - 1)

    weights = (positions - index0).astype(xp.float32)
    weights = weights.reshape(
        (n_new,) + (1,) * (arr.ndim - 1))

    # Move the resampled axis to the leading dimension.
    moved = xp.moveaxis(arr, axis, 0)

    # Advanced indexing creates independent arrays.
    lower = moved[index0]
    upper = moved[index1]

    # In-place interpolation:
    # upper <- lower + weights * (upper - lower)
    xp.subtract(upper, lower, out=upper)
    xp.multiply(upper, weights, out=upper)
    xp.add(upper, lower, out=upper)

    return xp.moveaxis(upper, 0, axis)


def _get_xp(xp=None):
    """Return the requested array namespace, defaulting to CuPy when present."""
    if xp is not None:
        return xp
    return cp if CUPY_AVAILABLE else np


def _get_dynamic_chunk_size(field_shape, ortho_axis, xp, multiplier=10.0):
    """Estimate a safe chunk size from currently available device memory.

    ``multiplier`` approximates FFT input, spectrum, output, and workspace
    overhead relative to one float32 input chunk. It is deliberately a
    workspace estimate, not a hard byte limit.
    """
    n_ortho = int(field_shape[ortho_axis])
    if n_ortho <= 0:
        raise ValueError("The chunked axis must have a positive length.")
    if getattr(xp, "__name__", "numpy") != "cupy":
        return n_ortho

    free_bytes, _ = xp.cuda.runtime.memGetInfo()
    pool = xp.get_default_memory_pool()
    allocatable_bytes = int(free_bytes) + int(pool.free_bytes())
    elements_per_slice = int(np.prod(field_shape)) // n_ortho
    bytes_per_slice = elements_per_slice * np.dtype(np.float32).itemsize
    safe_bytes = int(allocatable_bytes * 0.8)

    if bytes_per_slice <= 0:
        return n_ortho
    return max(1, min(n_ortho, int(safe_bytes / (bytes_per_slice * multiplier))))


def clear_gpu_memory(xp=None, clear_fft_plans=False):
    xp = _get_xp(xp)
    if getattr(xp, "__name__", "numpy") != "cupy":
        return
    if clear_fft_plans:
        try:
            import cupy.fft._cache as _fft_cache        # CuPy >= 13/14
            _fft_cache.get_plan_cache().clear()
        except ImportError:
            try:
                xp.fft.config.get_plan_cache().clear()   
            except Exception:
                pass
    xp.get_default_memory_pool().free_all_blocks()

def print_gpu_memory_state(xp, label="GPU"):

    xp.cuda.get_current_stream().synchronize()

    free_bytes, total_bytes = xp.cuda.runtime.memGetInfo()
    pool = xp.get_default_memory_pool()
    cache = xp.fft.config.get_plan_cache()

    gib = 1024**3

    print(f"\n[{label}]")
    print(f"  Driver free   : {free_bytes/gib:.2f} GiB")
    print(f"  Pool used     : {pool.used_bytes()/gib:.2f} GiB")
    print(f"  Pool cached   : {pool.free_bytes()/gib:.2f} GiB")
    print(f"  FFT plan bytes: {cache.get_curr_memsize()/gib:.2f} GiB")
    print(f"  FFT plan count: {cache.get_curr_size()}")

def gpu_mem_checkpoint(label, xp=cp):

    xp.cuda.get_current_stream().synchronize()

    pool = xp.get_default_memory_pool()
    free, total = xp.cuda.runtime.memGetInfo()

    gib = 1024**3

    print(
        f"\n[{label}]\n"
        f"  CUDA free : {free / gib:.2f} GiB\n"
        f"  CUDA total: {total / gib:.2f} GiB\n"
        f"  Pool used : {pool.used_bytes() / gib:.2f} GiB\n"
        f"  Pool free : {pool.free_bytes() / gib:.2f} GiB\n"
        f"  Pool total: {pool.total_bytes() / gib:.2f} GiB"
    )

def get_gpu_memory_info(xp=None):
    """Return physical and CuPy-pool memory information for the active device.

    ``allocatable_bytes`` includes both CUDA-driver free memory and unused
    blocks already owned by CuPy's default memory pool.
    """
    xp = _get_xp(xp)
    if getattr(xp, "__name__", "numpy") != "cupy":
        return {
            "free_bytes": None,
            "total_bytes": None,
            "pool_free_bytes": 0,
            "pool_used_bytes": 0,
            "allocatable_bytes": None,
        }

    free_bytes, total_bytes = xp.cuda.runtime.memGetInfo()
    pool = xp.get_default_memory_pool()
    pool_free = int(pool.free_bytes())
    pool_used = int(pool.used_bytes())
    return {
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
        "pool_free_bytes": pool_free,
        "pool_used_bytes": pool_used,
        "allocatable_bytes": int(free_bytes) + pool_free,
    }


def get_gpu_output_budget_bytes(xp=None, fraction=0.95, cap_bytes=None):
    """Compute a dynamic byte budget for a large GPU output buffer.

    The budget is based on memory available *at call time*. ``fraction`` leaves
    proportional headroom for allocator fragmentation and transient workspaces;
    no fixed GiB reserve is imposed. ``cap_bytes`` is an optional caller-defined
    ceiling and defaults to ``None``.
    """
    if not (0.0 < float(fraction) <= 1.0):
        raise ValueError("fraction must be in the interval (0, 1].")
    info = get_gpu_memory_info(xp)
    if info["allocatable_bytes"] is None:
        return 0
    budget = int(info["allocatable_bytes"] * float(fraction))
    if cap_bytes is not None:
        if int(cap_bytes) < 0:
            raise ValueError("cap_bytes must be non-negative or None.")
        budget = min(budget, int(cap_bytes))
    return budget


def get_available_host_memory_bytes():
    """Return currently available system RAM in bytes when it can be queried."""
    try:
        import psutil  # Optional dependency; used only for host-memory sizing.
        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    except Exception:
        pass

    if hasattr(os, "sysconf"):
        try:
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (ValueError, OSError, AttributeError):
            pass
    return None


def get_transfer_chunk_frames(
    ring_frames,
    frame_bytes,
    host_staging_fraction=1.0 / 16.0,
    n_buffers=2,
    target_segments=None,
):
    """Choose a transfer chunk from ring capacity and available host RAM.

    ``n_buffers`` pinned buffers share the host staging budget. When
    ``target_segments`` is provided, the chunk is also limited to preserve
    approximately that many independently reusable segments in the GPU ring.
    """
    ring_frames = int(ring_frames)
    frame_bytes = int(frame_bytes)
    n_buffers = int(n_buffers)

    if ring_frames <= 0 or frame_bytes <= 0 or n_buffers <= 0:
        raise ValueError("ring_frames, frame_bytes and n_buffers must be positive.")
    if not (0.0 < float(host_staging_fraction) <= 1.0):
        raise ValueError("host_staging_fraction must be in (0, 1].")
    if target_segments is not None and int(target_segments) <= 0:
        raise ValueError("target_segments must be positive or None.")

    available_host = get_available_host_memory_bytes()
    if available_host is None:
        host_budget = ring_frames * frame_bytes // 4
    else:
        host_budget = int(available_host * float(host_staging_fraction))

    max_frames_per_stage = max(
        1,
        host_budget // (n_buffers * frame_bytes),
    )

    if target_segments is None:
        ring_limit = max(1, ring_frames // 2)
    else:
        ring_limit = max(1, ring_frames // int(target_segments))

    return max(1, min(max_frames_per_stage, ring_limit))


def allocate_pinned_staging_buffers(frame_shape, requested_frames, n_buffers=2, dtype=np.float32):
    """Allocate pinned host staging arrays, shrinking the frame count on OOM.

    Returns
    -------
    pinned_allocations : list
        CuPy pinned-memory owner objects. Keep them alive while arrays are used.
    host_arrays : list[numpy.ndarray]
        NumPy views backed by the pinned allocations.
    allocated_frames : int
        Actual number of frames in each staging buffer.
    """
    if not CUPY_AVAILABLE:
        raise RuntimeError("Pinned staging buffers require CuPy.")
    requested_frames = int(requested_frames)
    n_buffers = int(n_buffers)
    if requested_frames <= 0 or n_buffers <= 0:
        raise ValueError("requested_frames and n_buffers must be positive.")

    frame_shape = tuple(int(v) for v in frame_shape)
    if not frame_shape or any(v <= 0 for v in frame_shape):
        raise ValueError("frame_shape must contain positive dimensions.")
    frame_elements = int(np.prod(frame_shape))
    dtype = np.dtype(dtype)
    frames = requested_frames

    while frames >= 1:
        owners = []
        arrays = []
        try:
            nbytes = frames * frame_elements * dtype.itemsize
            for _ in range(n_buffers):
                owner = cp.cuda.alloc_pinned_memory(nbytes)
                array = np.frombuffer(owner, dtype=dtype, count=frames * frame_elements)
                arrays.append(array.reshape((frames,) + frame_shape))
                owners.append(owner)
            return owners, arrays, frames
        except Exception:
            del arrays, owners
            gc.collect()
            if frames == 1:
                raise
            frames = max(1, frames // 2)

    raise MemoryError("Unable to allocate pinned host staging buffers.")


def get_iq_envelope_kernel():
    """Return the lazily compiled CUDA kernel for streaming I/Q demodulation.

    Each thread processes one spatial voxel. Filter states persist between
    time steps, and the envelope or squared envelope is written directly into
    the caller's output/ring buffer.
    """
    global _IQ_ENVELOPE_KERNEL
    if not CUPY_AVAILABLE:
        raise RuntimeError("The I/Q CUDA kernel requires CuPy.")
    if _IQ_ENVELOPE_KERNEL is None:
        _IQ_ENVELOPE_KERNEL = cp.RawKernel(
            r"""
extern "C" __global__ void iq_envelope_step(
    const void* __restrict__ p,
    const int p_is_double,
    const int Nx, const int NzPad, const int PmlX, const int PmlZ,
    double* __restrict__ i_state1, double* __restrict__ i_state2,
    double* __restrict__ q_state1, double* __restrict__ q_state2,
    float* __restrict__ output,
    const long long output_slot,
    const int K, const double c_phase, const double s_phase,
    const double alpha, const int write_output, const int output_sqrt)
{
    const int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= K) return;

    const int x = k % Nx;
    const int z = k / Nx;
    const int p_index = (x + PmlX) * NzPad + (z + PmlZ);
    double pv;
    if (p_is_double) {
        pv = ((const double*)p)[p_index];
    } else {
        pv = (double)((const float*)p)[p_index];
    }

    const double beta = 1.0 - alpha;
    const double xI =  2.0 * pv * c_phase;
    const double xQ = -2.0 * pv * s_phase;

    const double i1 = alpha * xI + beta * i_state1[k];
    const double i2 = alpha * i1 + beta * i_state2[k];
    const double q1 = alpha * xQ + beta * q_state1[k];
    const double q2 = alpha * q1 + beta * q_state2[k];

    i_state1[k] = i1;
    i_state2[k] = i2;
    q_state1[k] = q1;
    q_state2[k] = q2;

    if (write_output) {
        const float e2 = (float)(i2 * i2 + q2 * q2);
        const float value = output_sqrt ? sqrtf(e2) : e2;
        const unsigned long long offset =
            (unsigned long long)output_slot * (unsigned long long)K + (unsigned long long)k;
        output[offset] = value;
    }
}
""",
            "iq_envelope_step",
        )
    return _IQ_ENVELOPE_KERNEL

# ---------------------------------------------------------------------------
# MAT / IO helpers
# ---------------------------------------------------------------------------

def loadmat(param_path_mat):
    """
    Load a .mat file (MATLAB format).

    Args:
        param_path_mat: Path to the .mat file.

    Returns:
        Dictionary containing the variables from the file.
    """
    try:
        return scipy_loadmat(param_path_mat)
    except Exception:
        raise ValueError(f"[AOT-biomaps] Could not load {param_path_mat}. Consider using scipy.io.loadmat or h5py for HDF5 files.")

# ---------------------------------------------------------------------------
# Pattern & file-name utilities
# ---------------------------------------------------------------------------

def get_pattern(pathFile):
    """
    Extract the pattern from a file path.

    Args:
        pathFile (str): Path to the file containing the pattern.

    Returns:
        str: The pattern string.
    """
    try:
        # Pattern between first _ and last _
        pattern = os.path.basename(pathFile).split('_')[1:-1]
        pattern_str = ''.join(pattern)
        return pattern_str
    except Exception as e:
        print(f"[AOT-biomaps] Error reading pattern from file: {e}")
        return None

def detect_space_0_and_space_1(hex_string):
    """
    Detect the longest sequences of 0s and 1s in a hex string.

    Args:
        hex_string: Hexadecimal string.

    Returns:
        tuple: (space_0, space_1) where space_0 is the length of the longest 0 sequence,
               and space_1 is the length of the longest 1 sequence.
    """
    binary_string = bin(int(hex_string, 16))[2:].zfill(len(hex_string) * 4)

    # Find longest sequence of consecutive 0s
    zeros_groups = [len(s) for s in binary_string.split('1')]
    space_0 = max(zeros_groups) if zeros_groups else 0

    # Find longest sequence of consecutive 1s
    ones_groups = [len(s) for s in binary_string.split('0')]
    space_1 = max(ones_groups) if ones_groups else 0

    return space_0, space_1

def get_angle(pathFile):
    """
    Extract the angle from a file path.

    Args:
        pathFile (str): Path to the file containing the angle.

    Returns:
        int: The angle in degrees.
    """
    try:
        # Angle between last _ and .
        angle_str = os.path.basename(pathFile).split('_')[-1].replace('.', '')
        if angle_str.startswith('0'):
            angle_str = angle_str[1:]
        elif angle_str.startswith('1'):
            angle_str = '-' + angle_str[1:]
        else:
            raise ValueError(f"[AOT-biomaps] Invalid angle format in file name: {pathFile}")
        return int(angle_str)
    except Exception as e:
        print(f"[AOT-biomaps] Error reading angle from file: {e}")
        return None

def get_frequency(fileName, num_elements, dx):
    """Return the dominant spatial-frequency bin of an activation pattern.

    The helper accepts the filename conventions used throughout AOT-biomaps:
    ``<hex>_<angle>``, ``field_<hex>_<angle>.hdr``, ``<hex>`` and paths to any of those forms. The angle and file extension do not affect the result.

    Parameters
    ----------
    fileName : str or os.PathLike
        Pattern identifier or acoustic-field filename.
    num_elements : int
        Number of transducer elements represented by the pattern.
    dx : float
        Element pitch in metres. It is validated for API compatibility; the returned integer is a normalized FFT-bin index, so ``dx`` cancels from the normalization.

    Returns
    -------
    int
        Dominant positive-frequency FFT bin. An all-active pattern returns 0.

    Notes
    -----
    This is equivalent to computing ``f_peak / (1 / (N * dx))`` from the
    original implementation, but returns the integer FFT bin directly and
    avoids fragile fixed-position filename slicing.
    """
    import os

    n_elements = int(num_elements)
    dx = float(dx)
    if n_elements < 4:
        raise ValueError("num_elements must be at least 4.")
    if not np.isfinite(dx) or dx <= 0.0:
        raise ValueError("dx must be a finite positive value in metres.")

    name = os.path.basename(os.fspath(fileName)).strip()
    stem, _ = os.path.splitext(name)
    if stem.startswith("field_"):
        stem = stem[len("field_"):]

    # Pattern IDs are stored as '<hex>_<encoded angle>'; a bare hex string is also accepted by experimental-import and pattern-generation routines.
    pattern_hex = stem.split("_")[0].strip().replace(" ", "")
    if not pattern_hex:
        raise ValueError(f"Cannot extract a hexadecimal pattern from {fileName!r}.")
    try:
        int(pattern_hex, 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hexadecimal activation pattern {pattern_hex!r} in {fileName!r}.") from exc

    profile = hex_to_binary_profile(pattern_hex, n_elements)
    if pattern_hex and all(character.lower() == "f" for character in pattern_hex):
        return 0

    # rFFT includes the Nyquist bin for even-length patterns. That bin is a valid alternating-element activation (period of two elements).
    spectrum = np.fft.rfft(profile)
    positive_spectrum = np.abs(spectrum[1:])
    if positive_spectrum.size == 0 or not np.any(positive_spectrum):
        return 0
    return int(np.argmax(positive_spectrum) + 1)

def format_angle(a):
    """
    Format an angle as a string for file naming.

    Args:
        a: Angle in degrees.

    Returns:
        str: Formatted angle string (e.g., "045" or "145" for -45).
    """
    return f"{'1' if a < 0 else '0'}{abs(int(a)):02d}"

def next_power_of_2(n):
    """Return the smallest power of two greater than or equal to ``n``."""
    n = int(n)
    if n <= 0:
        raise ValueError("n must be a positive integer.")
    return 1 << (n - 1).bit_length()

def hex_to_binary_profile(hex_string, n_piezos=192):
    """
    Convert a hex string to a binary profile array.

    Args:
        hex_string: Hexadecimal string representing the pattern.
        n_piezos: Number of piezos in the probe (default: 192).

    Returns:
        numpy.ndarray: Binary profile as an array of 0s and 1s.
    """
    hex_string = hex_string.strip().replace(" ", "").replace("\n", "")
    if set(hex_string.lower()) == {'f'}:
        return np.ones(n_piezos, dtype=int)

    try:
        n_char = len(hex_string)
        n_bits = n_char * 4
        binary_str = bin(int(hex_string, 16))[2:].zfill(n_bits)
        if len(binary_str) < n_piezos:
            # Pad or truncate to match the actual probe size
            binary_str = binary_str.ljust(n_piezos, '0')
        elif len(binary_str) > n_piezos:
            binary_str = binary_str[:n_piezos]
        return np.array([int(b) for b in binary_str])
    except ValueError:
        return np.zeros(n_piezos, dtype=int)

def calculate_angle_from_delays(delays, num_elements=192, pitch=0.2e-3, c=1540):
    """
    Calculate the angle of incidence theta (in degrees) from an array of delays.
    Uses linear regression to estimate the slope of the delays.

    Args:
        delays: Array of per-element delays (in seconds).
        num_elements: Number of elements in the probe (default: 192).
        pitch: Element spacing in meters (default: 0.2 mm).
        c: Speed of sound (m/s).

    Returns:
        theta: Angle in degrees (positive to the right, negative to the left).
    """
    x = np.linspace(-(num_elements - 1) / 2 * pitch, (num_elements - 1) / 2 * pitch, num_elements)

    # Linear regression to estimate the slope (sin(theta) / c)
    slope, _, _, _, _ = linregress(x, delays)

    # Calculate the angle (in degrees)
    theta = np.rad2deg(np.arcsin(slope * c))

    # Determine the sign based on the position of the maximum delay
    max_index = int(np.argmax(delays))
    if max_index < num_elements // 2:  # Left
        theta = -abs(theta)
    elif max_index > num_elements // 2:  # Right
        theta = abs(theta)
    else:  # Center (theta ~ 0)
        theta = 0.0

    return int(np.round(theta, 0))

# ---------------------------------------------------------------------------
# SIMPLE_SIM helpers
# ---------------------------------------------------------------------------

def get_piezo_to_grid_mapping(Nx, dx, num_elements, element_width, pitch, probe_start_x, active_list):
    """Map piezo elements to grid pixels with exact fractional coverage."""
    mappings = []

    for i in range(num_elements):
        if active_list[i] == 0:
            continue

        el_start_x = probe_start_x + i * pitch
        el_end_x = el_start_x + element_width

        start_idx = int(np.floor(el_start_x / dx))
        end_idx = int(np.floor(el_end_x / dx))

        # Single pixel coverage
        if start_idx == end_idx:
            if 0 <= start_idx < Nx:
                mappings.append((i, start_idx, element_width / dx))

        # Multi-pixel coverage
        else:
            if 0 <= start_idx < Nx:
                fraction_start = ((start_idx + 1) * dx - el_start_x) / dx
                mappings.append((i, start_idx, fraction_start))

            for j in range(start_idx + 1, end_idx):
                if 0 <= j < Nx:
                    mappings.append((i, j, 1.0))

            if 0 <= end_idx < Nx and (el_end_x - end_idx * dx) > 1e-9:
                fraction_end = (el_end_x - end_idx * dx) / dx
                mappings.append((i, end_idx, fraction_end))

    return mappings


def apply_fractional_delays(burst_sig, dt, delays_sec):
    """Apply sub-sample (fractional) delays to a 1-D burst, one output row per delay.

    Each delay is applied as a phase ramp in the frequency domain,
    ``exp(-2j*pi*f*tau)``, which is the exact band-limited (sinc) interpolation
    of an integer-sample shift. Unlike rounding ``tau/dt`` to an integer, this
    keeps steering/focus delays accurate at any simulation time step (any CFL):
    at coarse CFL the delay step between adjacent elements is much smaller
    than dt, and integer rounding collapses the whole delay law onto a few
    samples (possibly a single one, cancelling the steering angle).

    The burst is zero-padded by more than the maximum delay so the circular
    shift does not wrap around into the signal.

    Parameters
    ----------
    burst_sig : (N,) array_like
        Emission waveform sampled at 1/dt (simulation sampling rate).
    dt : float
        Sampling period of ``burst_sig``, in seconds.
    delays_sec : (M,) array_like
        Non-negative delay per element, in seconds.

    Returns
    -------
    (M, N + ceil(max_delay/dt) + 1) ndarray of float64
        Delayed waveforms sampled at 1/dt, in the same order as ``delays_sec``.
    """
    burst_sig = np.asarray(burst_sig, dtype=np.float64).ravel()
    delays_sec = np.asarray(delays_sec, dtype=np.float64).ravel()
    if burst_sig.size == 0:
        raise ValueError("burst_sig must not be empty.")
    if delays_sec.size == 0:
        return np.zeros((0, burst_sig.size + 1), dtype=np.float64)
    if np.any(delays_sec < 0):
        raise ValueError("delays_sec must be non-negative.")
    dt = float(dt)
    max_delay_samples = int(np.ceil(np.max(delays_sec) / dt))
    n_pad = burst_sig.size + max_delay_samples + 1
    spectrum = np.fft.rfft(burst_sig, n=n_pad)
    freqs = np.fft.rfftfreq(n_pad, d=dt)
    phase = np.exp((-2j * np.pi) * (delays_sec[:, None] * freqs[None, :]))
    return np.fft.irfft(spectrum[None, :] * phase, n=n_pad, axis=1)


@njit(parallel=True, fastmath=True)
def compute_field_numba(field, t, active_indices, apod_window, weight_base,
                        x_start_probe_fine, x_pivot_px_fine, dx_fine, c0, angle_rad,
                        n_t_burst, enveloppe_t, el_width_px_fine, cos_a, sin_a,
                        factor, Nt, Nz, Nx, Nx_fine, Nz_fine):
    """
    Kernel Numba (C) for the SIMPLE_SIM propagation loop.
    """
    for idx in prange(len(active_indices)):
        i = active_indices[idx]
        val_i = weight_base * apod_window[i]

        x_i_px_fine = x_start_probe_fine + (i * el_width_px_fine)
        dist_to_pivot = (x_i_px_fine - x_pivot_px_fine) * dx_fine
        delay_i = (abs(dist_to_pivot) * np.sin(abs(angle_rad))) / c0

        for t_idx in range(Nt):
            t_eff = t[t_idx] - delay_i
            if t_eff <= 0 or t_eff >= t[-1]:
                continue

            dist_travelled = c0 * t_eff
            z_px_fine = int((dist_travelled * cos_a) / dx_fine)
            x_px_fine_base = int((x_i_px_fine * dx_fine + dist_travelled * sin_a) / dx_fine)

            for b_shift in range(n_t_burst):
                st = t_idx + b_shift
                if st >= Nt:
                    continue

                val_final = enveloppe_t[b_shift] * val_i

                for offset_x in range(el_width_px_fine):
                    curr_x = x_px_fine_base + offset_x

                    if 0 <= z_px_fine < Nz_fine and 0 <= curr_x < Nx_fine:
                        zf = z_px_fine // factor
                        xf = curr_x // factor

                        field[st, zf, xf] += val_final

# ---------------------------------------------------------------------------
# k-Wave generation pipeline (fused GPU pipeline)
# ---------------------------------------------------------------------------
# Convention: k-Wave grid layout is (Nx, Nz, Nt) with time on the LAST axis,
# so that Hilbert/envelope and time resampling operate along the
# memory-contiguous last axis (fastest for rfft on both CPU and GPU).
# The final storage layout (Nt, Nz, Nx) is produced by to_pipeline_layout.
# ---------------------------------------------------------------------------

def sensor_data_to_grid(data, Nx, Nz, backend="python", xp=None):
    xp = _get_xp(xp)
    
    Ns = Nx * Nz
    if data.ndim == 2 and data.shape[1] == Ns and data.shape[0] != Ns:
        data = data.T
        
    data_array = xp.asarray(data, dtype=xp.float32)
    del data
    
    if backend in ["cpp", "cuda"]:
        out = data_array.reshape((Nz, Nx, -1)).transpose(1, 0, 2)
    else:
        out = data_array.reshape((Nx, Nz, -1))
        
    out = xp.ascontiguousarray(out)
    del data_array
    return out

def to_pipeline_layout(field, time_axis=-1, xp=None):
    """
    Convert a grid-layout field (Nx, Nz, Nt) to the pipeline/storage layout
    (Nt, Nz, Nx), C-contiguous.

    Args:
        field: array (Nx, Nz, Nt), time last.
        time_axis: int, optional, axis index of the time dimension in the input array. Default is -1 (last axis).
        xp: array namespace (cupy or numpy). Defaults to cupy if available.

    Returns:
        array (Nt, Nz, Nx), C-contiguous.
    """
    xp = _get_xp(xp)
    if field.ndim != 3:
        raise ValueError("field must be a 3-D array.")
    time_axis = int(time_axis) % 3
    if time_axis == 2:   # (Nx, Nz, Nt) -> (Nt, Nz, Nx)
        return xp.ascontiguousarray(field.transpose(2, 1, 0))
    if time_axis == 0:   # (Nt, Nx, Nz) -> (Nt, Nz, Nx)
        return xp.ascontiguousarray(field.transpose(0, 2, 1))
    raise ValueError("time_axis must be 0 or 2.")

def resample_host_history_gpu(source, sizes, GPUdevice, work_directory, show_log=True):
    """Apply time, z and x band-limited resampling to a host history.

    Intermediate results are memmaps. The final result is returned as a
    NumPy ndarray to preserve the existing batch API.
    """
    current = source
    sizes = tuple(int(v) for v in sizes)

    for axis, target_length in enumerate(sizes):
        if int(current.shape[axis]) == target_length:
            continue

        new_shape = list(current.shape)
        new_shape[axis] = target_length
        new_shape = tuple(new_shape)

        # Keep intermediate arrays on disk. The final axis operation writes directly to the returned host ndarray.
        if axis == 2:
            destination = np.empty(new_shape, dtype=np.float32)
        else:
            intermediate_path = os.path.join(work_directory, f"aot_resampled_axis_{axis}.npy")
            destination = np.lib.format.open_memmap(intermediate_path, mode="w+", dtype=np.float32, shape=new_shape)

        resample_bandlimited(current, axis=axis, M=target_length, xp=cp, out=destination) # Use the existing resampler. With xp=cp and a NumPy  memmap destination, it transfers only one orthogonal tile at a time.

        current = destination

    # If no axis needed resampling, or the last changed axis was 0/1, copy out of a temporary memmap before its temporary directory is removed.
    if isinstance(current, np.memmap):
        return np.array(current, dtype=np.float32, copy=True)
    return current

def calculate_hilbert_memmap_gpu(
    pressure,
    GPUdevice,
    generation_type="envelope_squared",
    workspace_fraction=0.45,
    workspace_multiplier=12.0,
    show_log=True,
):
    """
    Calculate the analytic envelope of a host-resident pressure history.

    The history is stored as (Nt, Nz, Nx). Spatial tiles are transferred
    to the GPU using the layout (Nz_tile, Nx_tile, Nt), ensuring that
    the temporal FFT axis is contiguous.

    GPU memory budgeting includes both free driver memory and reusable
    CuPy memory-pool blocks.
    """

    if generation_type not in ("envelope", "envelope_squared"):
        raise ValueError("Invalid generation_type.")

    if not CUPY_AVAILABLE:
        raise RuntimeError("CuPy is required.")

    if not (0.0 < workspace_fraction <= 1.0):
        raise ValueError("workspace_fraction must be in (0, 1].")

    Nt, Nz, Nx = map(int, pressure.shape)

    if Nt < 2:
        raise ValueError("At least two temporal samples are required.")

    if show_log:
        print("[AOT-biomaps] Preparing GPU Hilbert processing.")

    with cp.cuda.Device(int(GPUdevice)):
        cp.cuda.get_current_stream().synchronize()
        gc.collect()

        # ---------------------------------------------------------
        # 1. Actual GPU memory budget
        # ---------------------------------------------------------
        free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
        pool = cp.get_default_memory_pool()
        pool_free = int(pool.free_bytes())
        pool_used = int(pool.used_bytes())
        allocatable_bytes = int(free_bytes) + pool_free
        usable_bytes = int(allocatable_bytes * workspace_fraction) 
        bytes_per_spatial_voxel = max(1, int(Nt * np.dtype(np.float32).itemsize * workspace_multiplier)) # Input + complex spectrum + inverse transform and additional FFT workspace.
        spatial_voxel_budget = max(1, usable_bytes // bytes_per_spatial_voxel)

        # ---------------------------------------------------------
        # 2. Select spatial tile dimensions
        # ---------------------------------------------------------
        aspect_ratio = Nx / Nz # Preserve approximately the aspect ratio of the full grid.
        x_chunk = min(Nx, max(1, int(math.sqrt(spatial_voxel_budget * aspect_ratio))))
        z_chunk = min(Nz, max(1, spatial_voxel_budget // x_chunk))
        estimated_voxels = x_chunk * z_chunk
        n_tiles = (math.ceil(Nz / z_chunk) * math.ceil(Nx / x_chunk))

        if show_log:
            gib = 1024**3
            print(f"[AOT-biomaps] GPU memory:\n  Driver free : {free_bytes / gib:.2f} GiB\n  Pool used   : {pool_used / gib:.2f} GiB\n  Pool cached : {pool_free / gib:.2f} GiB\n  Allocatable : {allocatable_bytes / gib:.2f} GiB\n  Workspace   : {usable_bytes / gib:.2f} GiB")
            print(f"[AOT-biomaps] Hilbert tile: {z_chunk} x {x_chunk} spatial voxels, Nt={Nt}, {n_tiles} tiles.")

        # ---------------------------------------------------------
        # 3. Process spatial tiles
        # ---------------------------------------------------------
        for z0 in range(0, Nz, z_chunk):
            z1 = min(z0 + z_chunk, Nz)
            current_z = z1 - z0
            for x0 in range(0, Nx, x_chunk):
                x1 = min(x0 + x_chunk, Nx)
                current_x = x1 - x0
                # Host layout: (Nt, Nz_tile, Nx_tile)
                # GPU layout:  (Nz_tile, Nx_tile, Nt)
                host_tile = np.ascontiguousarray(pressure[:, z0:z1, x0:x1].transpose(1, 2, 0), dtype=np.float32)
                block = cp.asarray(host_tile)
                del host_tile
                calculate_envelope_squared(block, xp=cp, chunk_size=current_z, in_place=True, time_axis=-1, show_log=False) # The complete temporal signal is contiguous.
                if generation_type == "envelope":
                    cp.sqrt(block, out=block)
                host_result = cp.asnumpy(block) # Return the processed tile to host layout.
                pressure[:, z0:z1, x0:x1] = (host_result.transpose(2, 0, 1))
                del host_result
                del block
            if show_log:
                print(f"[AOT-biomaps] GPU Hilbert: z={z1}/{Nz}")

        if hasattr(pressure, "flush"):
            pressure.flush()
    return pressure

def hilbert_transform(field, xp=None, axis=-1, show_log=False):
    """Compute the real Hilbert quadrature using one-sided FFTs.

    Parameters
    ----------
    field : array_like
        Real-valued input with time on the specified axis.
    xp : module, optional
        NumPy or CuPy namespace.
    axis : int, optional
        The axis along which to compute the Hilbert transform. Default is -1 (last axis).
    show_log : bool, optional
        Print FFT dimensions and temporary memory use.

    Returns
    -------
    ndarray
        Real-valued Hilbert transform, with the same shape as ``field``.

    Notes
    -----
    This implementation avoids constructing a full complex analytic spectrum.
    It modifies the one-sided FFT in place, then uses ``irfft`` to obtain the
    real quadrature component. This reduces peak memory compared with building
    a full complex spectrum and calling ``ifft``.
    """
    xp = _get_xp(xp)
    if field.ndim < 1:
        raise ValueError("field must have at least one dimension.")
    axis = int(axis) % field.ndim
    n_time = int(field.shape[axis])
    if n_time < 2:
        raise ValueError("Hilbert transform requires at least two time samples.")

    n_fft = next_fast_len(n_time, real=False)
    if show_log:
        print(f"[AOT-biomaps] Hilbert quadrature: shape={field.shape}, Nt={n_time}, Nfft={n_fft}")

    fft_module = scipy_fft if getattr(xp, "__name__", "numpy") == "numpy" else xp.fft
    spectrum = fft_module.rfft(field, n=n_fft, axis=axis)

    def freq(start, stop=None):
        # Index the transformed (frequency) axis of the spectrum.
        selection = [slice(None)] * spectrum.ndim
        selection[axis] = slice(start, stop)
        return tuple(selection)
    
    spectrum[freq(0, 1)] = 0
    if n_fft % 2 == 0:
        if spectrum.shape[axis] > 1:
            spectrum[freq(1, -1)] *= -1j
        spectrum[freq(-1)] = 0
    else:
        spectrum[freq(1)] *= -1j

    quadrature = fft_module.irfft(spectrum, n=n_fft, axis=axis)
    del spectrum
    trim = [slice(None)] * quadrature.ndim
    trim[axis] = slice(0, n_time)
    return quadrature[tuple(trim)]

def hilbert_analytic(field, xp=None, show_log=False):
    """Return the analytic signal ``field + 1j * hilbert_transform(field)``.

    The input is not modified. The output precision follows the input precision:
    float32 inputs produce complex64, while float64 inputs produce complex128.
    """
    xp = _get_xp(xp)
    quadrature = hilbert_transform(field, xp=xp, show_log=show_log)
    complex_dtype = xp.complex64 if field.dtype.itemsize <= 4 else xp.complex128
    analytic = xp.empty(field.shape, dtype=complex_dtype)
    analytic.real = field
    analytic.imag = quadrature
    del quadrature
    return analytic

def calculate_envelope_squared(field, xp=None, chunk_size=None, in_place=True, time_axis=-1, show_log=False):
    """Compute the squared analytic envelope in spatial chunks.
    The time axis must be last. When ``in_place`` is true and the input is float32, the output overwrites the input. Chunk size is estimated from the currently available VRAM after the output storage has been selected.
    CuPy's memory pool and FFT plan cache are retained between chunks so that temporary allocations can be reused rather than repeatedly reallocated.

    Parameters
    ----------
    field : ndarray
        Real-valued array shaped ``(Nx, Nz, Nt)``.
    xp : module, optional
        NumPy or CuPy namespace.
    chunk_size : int, optional
        Number of x-slices per chunk. If omitted, estimated from available VRAM.
    in_place : bool, optional
        Overwrite a float32 input when true.
    time_axis : int, optional
        Axis along which to compute the envelope. Default is -1 (last axis).
    show_log : bool, optional
        Print chunk and memory diagnostics.

    Returns
    -------
    ndarray
        Float32 squared envelope with the same shape as ``field``.
    """
    xp = _get_xp(xp)
    if field.ndim != 3:
        raise ValueError("field must be a 3-D array.")
    time_axis = int(time_axis) % 3
    chunk_axis = 0 if time_axis != 0 else 1  # x axis in both layouts
    n_chunk = int(field.shape[chunk_axis])
    if n_chunk <= 0:
        raise ValueError("The spatial chunking axis must be non-empty.")

    use_in_place = bool(in_place and field.dtype == xp.float32)
    output = field if use_in_place else xp.empty(field.shape, dtype=xp.float32)

    if chunk_size is None:
        chunk_size = _get_dynamic_chunk_size(field.shape, ortho_axis=chunk_axis, xp=xp, multiplier=8.0)
        if getattr(xp, "__name__", "numpy") == "numpy":
            slice_bytes = max(1, field.nbytes // n_chunk) # Bound host-side chunks so Hilbert temporaries stay reasonable.
            chunk_size = min(chunk_size, max(1, int(4 * 2**30 // slice_bytes)))
    chunk_size = max(1, min(int(chunk_size), n_chunk))

    if show_log:
        n_chunks = (n_chunk + chunk_size - 1) // chunk_size
        mode = "in-place" if use_in_place else "out-of-place"
        print(f"[AOT-biomaps] Squared envelope: shape={field.shape}, time_axis={time_axis}, {field.nbytes / 1e9:.3f} GB, {mode}, {n_chunks} chunk(s) of {chunk_size} slices on axis {chunk_axis}")

    selection = [slice(None)] * 3
    for start in range(0, n_chunk, chunk_size):
        selection[chunk_axis] = slice(start, min(start + chunk_size, n_chunk))
        source_chunk = field[tuple(selection)]
        target_chunk = output[tuple(selection)]
        quadrature = hilbert_transform(source_chunk, xp=xp, axis=time_axis) # Compute the quadrature before overwriting the input in in-place mode.
        xp.multiply(source_chunk, source_chunk, out=target_chunk)
        xp.square(quadrature, out=quadrature)
        xp.add(target_chunk, quadrature, out=target_chunk)
        del quadrature
    return output

def calculate_envelope(field, xp=None, chunk_size=None, in_place=True,
                        show_log=False, time_axis=-1):
    """Compute the analytic-signal envelope in place when possible.

    ``time_axis`` is forwarded to :func:`calculate_envelope_squared`.
    It is appended to the signature to preserve existing positional calls.
    """
    xp = _get_xp(xp)
    envelope_squared = calculate_envelope_squared(field, xp=xp, chunk_size=chunk_size, in_place=in_place, time_axis=time_axis, show_log=show_log)
    xp.sqrt(envelope_squared, out=envelope_squared)
    return envelope_squared

def resample_bandlimited(field, axis, M, xp=None, chunk_size=None, out=None):
    """Anti-aliased spectral resampling along one axis using rFFT.

    The spectral truncation, raised-cosine taper and ``M/N`` scaling are the same as in the original implementation. ``out`` is an optional destination array. In particular, with ``xp=cp`` a NumPy array or memmap can be used as
    both the source and destination: each orthogonal tile is transferred to the GPU, transformed there, and copied back without allocating the complete output in VRAM.

    Parameters
    ----------
    field : ndarray
        Real-valued input array.
    axis : int
        Axis along which to resample.
    M : int
        Target length along ``axis``.
    xp : module, optional
        NumPy or CuPy namespace. With CuPy, ``field`` and/or ``out`` may be host-resident NumPy arrays or memmaps; processing is still performed on the GPU tile by tile.
    chunk_size : int, optional
        Number of slices along the orthogonal chunking axis per iteration.
    out : ndarray, optional
        Preallocated destination with the target shape and float32 dtype. It may be a NumPy memmap when ``xp=cp``.

    Returns
    -------
    ndarray
        Resampled array, either allocated in ``xp`` or written to ``out``.
    """
    xp = _get_xp(xp)
    if getattr(xp, "__name__", "numpy") not in ("numpy", "cupy"):
        raise TypeError("xp must be numpy or cupy.")
    if field.ndim < 1:
        raise ValueError("field must have at least one dimension.")

    axis = int(axis) % field.ndim
    N = int(field.shape[axis])
    M = int(M)
    if M <= 0:
        raise ValueError("M must be positive.")

    shape_out = list(field.shape)
    shape_out[axis] = M
    shape_out = tuple(shape_out)

    use_cupy = getattr(xp, "__name__", "numpy") == "cupy"
    field_is_cupy = bool(CUPY_AVAILABLE and isinstance(field, cp.ndarray))

    if not use_cupy and field_is_cupy:
        raise TypeError("A CuPy input requires xp=cp.")

    if out is None:
        if M == N:
            return field
        out = xp.empty(shape_out, dtype=xp.float32)
        out_is_cupy = use_cupy
    else:
        if tuple(out.shape) != shape_out:
            raise ValueError(f"out has shape {out.shape}; expected {shape_out}.")
        if np.dtype(out.dtype) != np.dtype(np.float32):
            raise TypeError("out must have dtype float32.")
        out_is_cupy = bool(CUPY_AVAILABLE and isinstance(out, cp.ndarray))
        if out_is_cupy and not use_cupy:
            raise TypeError("A CuPy output requires xp=cp.")

    if field.ndim == 1:
        ortho_axis = None # Select an orthogonal axis so each FFT sees its complete transform line.
        n_ortho = 1
    else:
        ortho_axis = 1 if axis == 0 else 0
        n_ortho = int(field.shape[ortho_axis])

    if chunk_size is None:
        if use_cupy:
            if ortho_axis is None:
                chunk_size = 1
            else:
                # Peak per-chunk footprint is ~6x the input block (input,
                # complex spectrum, padded spectrum, real result); 8x leaves
                # headroom for the cuFFT workspace while keeping the cuFFT
                # batch large enough to saturate the GPU.
                chunk_size = _get_dynamic_chunk_size(field.shape, ortho_axis, xp=xp, multiplier=8.0)
        else:
            chunk_size = n_ortho
            if ortho_axis is not None and isinstance(field, np.ndarray):
                bytes_per_slice = max(1, int(field.nbytes) // n_ortho)
                chunk_size = min(chunk_size, max(1, int(4 * 2**30 // bytes_per_slice)))
    chunk_size = max(1, min(int(chunk_size), n_ortho))

    Mk = M // 2 + 1
    cut = min(N // 2 + 1, Mk)
    kc = min(N, M) / 2.0

    # On CPU, pocketfft runs multithreaded via workers=-1; on GPU, cuFFT
    # executes the whole chunk as one batched plan.
    if use_cupy:
        def _rfft(a, axis):
            return xp.fft.rfft(a, axis=axis)

        def _irfft(a, n, axis):
            return xp.fft.irfft(a, n=n, axis=axis)
    else:
        def _rfft(a, axis):
            return scipy_fft.rfft(a, axis=axis, workers=-1)

        def _irfft(a, n, axis):
            return scipy_fft.irfft(a, n=n, axis=axis, workers=-1)

    kb = xp.arange(cut, dtype=xp.float32) # The window is small (one value per retained frequency) and reused for every tile.
    window_1d = xp.ones((cut,), dtype=xp.float32) if kc <= 0 else xp.where(kb <= 0.70 * kc, 1.0, xp.where(kb <= kc, 0.5 * (1.0 + xp.cos( xp.pi * (kb - 0.70 * kc) / (0.30 * kc))), 0.0)).astype(xp.float32, copy=False)
    window_shape = [1] * field.ndim
    window_shape[axis] = cut
    window = window_1d.reshape(window_shape)
    scale = xp.float32(M / N)

    def write_identity_copy():
        """Copy source to a supplied destination without a full-size temporary."""
        if ortho_axis is None:
            slices = (slice(None),)
            if use_cupy:
                source_block = field if field_is_cupy else cp.asarray(field)
                if out_is_cupy:
                    cp.copyto(out, source_block)
                else:
                    np.copyto(out, cp.asnumpy(source_block))
            else:
                np.copyto(out, field)
            return

        for start in range(0, n_ortho, chunk_size):
            stop = min(start + chunk_size, n_ortho)
            slices = [slice(None)] * field.ndim
            slices[ortho_axis] = slice(start, stop)
            slices = tuple(slices)
            source_block = field[slices]
            if use_cupy:
                if not field_is_cupy:
                    source_block = cp.asarray(np.ascontiguousarray(source_block, dtype=np.float32))
                if out_is_cupy:
                    out[slices] = source_block
                else:
                    out[slices] = cp.asnumpy(source_block)
            else:
                out[slices] = source_block

    if M == N:
        write_identity_copy()
        if hasattr(out, "flush"):
            out.flush()
        return out

    # Allocated once and reused across chunks: only the first `cut` bins are
    # rewritten each iteration, the tail stays zero (irfft never modifies its
    # input), so no per-chunk allocation of the padded spectrum.
    padded_spectrum = None

    for start in range(0, n_ortho, chunk_size):
        stop = min(start + chunk_size, n_ortho)
        n_block = stop - start

        if ortho_axis is None:
            slices = (slice(None),)
        else:
            slices_list = [slice(None)] * field.ndim
            slices_list[ortho_axis] = slice(start, stop)
            slices = tuple(slices_list)
        source_block = field[slices]
        if use_cupy:
            if not field_is_cupy:
                source_block = cp.asarray(np.ascontiguousarray(source_block, dtype=np.float32))
        else:
            source_block = np.asarray(source_block)

        spectrum = _rfft(source_block, axis)

        if padded_spectrum is None:
            padded_shape = list(spectrum.shape)
            if ortho_axis is not None:
                padded_shape[ortho_axis] = chunk_size  # full chunk; the last, partial chunk uses a sub-slice
            padded_shape[axis] = Mk
            padded_spectrum = xp.zeros(tuple(padded_shape), dtype=spectrum.dtype)

        cut_slice = [slice(None)] * spectrum.ndim
        cut_slice[axis] = slice(0, cut)
        cut_slice = tuple(cut_slice)
        # In-place windowing avoids one temporary per chunk.
        cut_view = spectrum[cut_slice]
        xp.multiply(cut_view, window, out=cut_view)

        # Chunk-local destination inside the reusable buffer (the last chunk
        # may be smaller than chunk_size).
        dest_slice = list(cut_slice)
        if ortho_axis is not None:
            dest_slice[ortho_axis] = slice(0, n_block)
        padded_spectrum[tuple(dest_slice)] = cut_view
        del spectrum, cut_view

        # Block view with the full Mk bins on `axis` (bins >= cut stay zero).
        if ortho_axis is not None:
            block_slice = [slice(None)] * padded_spectrum.ndim
            block_slice[ortho_axis] = slice(0, n_block)
            block = padded_spectrum[tuple(block_slice)]
        else:
            block = padded_spectrum
        result_block = _irfft(block, M, axis)

        result_block *= scale

        if out_is_cupy:
            out[slices] = result_block
        elif use_cupy:
            out[slices] = cp.asnumpy(result_block)
        else:
            out[slices] = result_block

        del result_block

    del padded_spectrum, window, window_1d
    if hasattr(out, "flush"):
        out.flush()
    return out

def resample_field(field, target_sizes, xp=None, time_axis=-1):
    """Resample a 3-D field to target sizes while preserving its axis layout.

    ``target_sizes`` is expressed in pipeline order ``(Nt, Nz, Nx)``.
    For a native ``(Nx, Nz, Nt)`` input (``time_axis=-1``), the output is
    converted to pipeline layout ``(Nt, Nz, Nx)``. For ``(Nt, Nx, Nz)`` input
    (``time_axis=0``), the output keeps that input ordering after resampling.
    """
    xp = _get_xp(xp)
    if field.ndim != 3:
        raise ValueError("field must be a 3-D array.")
    if len(target_sizes) != 3:
        raise ValueError("target_sizes must be (Nt_target, Nz_target, Nx_target).")

    nt_target, nz_target, nx_target = (int(v) for v in target_sizes)
    time_axis = int(time_axis) % field.ndim

    if time_axis == field.ndim - 1:  # (Nx, Nz, Nt) -> (Nt, Nz, Nx)
        field = resample_bandlimited(field, 2, nt_target, xp=xp)
        field = resample_bandlimited(field, 1, nz_target, xp=xp)
        field = resample_bandlimited(field, 0, nx_target, xp=xp)
        return to_pipeline_layout(field, time_axis=2, xp=xp)

    if time_axis == 0:  # (Nt, Nx, Nz), retain (Nt, Nx, Nz) ordering
        field = resample_bandlimited(field, 0, nt_target, xp=xp)
        field = resample_bandlimited(field, 1, nx_target, xp=xp)
        field = resample_bandlimited(field, 2, nz_target, xp=xp)
        return field

    raise ValueError("time_axis must be 0 or the last axis.")

def compute_target_sizes(Nx, Nz, Nt, dx, dz, dt, target_dt, target_dx, target_dz):
    """Compute output dimensions and their effective sample spacings.

    Returns dimensions in pipeline order ``(Nt, Nz, Nx)`` and spacings in the
    matching order ``(dt, dz, dx)``.
    """
    if min(int(Nx), int(Nz), int(Nt)) <= 0:
        raise ValueError("Input grid dimensions must be positive.")
    if min(float(dx), float(dz), float(dt), float(target_dt), float(target_dx), float(target_dz)) <= 0:
        raise ValueError("All spatial and temporal sample spacings must be positive.")

    nt_target = max(2, int(np.floor(Nt * dt / target_dt + 1e-9)))
    nz_target = max(2, int(np.floor(Nz * dz / target_dz + 1e-9)))
    nx_target = max(2, int(np.floor(Nx * dx / target_dx + 1e-9)))
    dt_effective = (Nt * dt) / nt_target
    dz_effective = (Nz * dz) / nz_target
    dx_effective = (Nx * dx) / nx_target
    return (nt_target, nz_target, nx_target), (dt_effective, dz_effective, dx_effective)

def tukey_window(N, alpha=0.5):
    """
    Generate a Tukey window.
    Parameters:
        N (int): Number of points in the window.
        alpha (float): Shape parameter of the Tukey window. 0 <= alpha <= 1.
    Returns:
        numpy.ndarray: The Tukey window.
    """
    if N <= 1:
        return np.ones(N)
    if alpha <= 0:
        return np.ones(N)
    if alpha >= 1:
        return np.hanning(N)
    e = alpha * (N - 1) / 2.0
    n = np.arange(N)
    w = np.ones(N)
    left = n < e
    right = n > (N - 1 - e)
    if e > 0:
        w[left] = 0.5 * (1 + np.cos(np.pi * (e - n[left]) / e))
        w[right] = 0.5 * (1 + np.cos(np.pi * (n[right] - (N - 1 - e)) / e))
    return w


# ---------------------------------------------------------------------------
# Probe calibration (per-element emission sensitivity and cross-talk)
# ---------------------------------------------------------------------------

CALIBRATION_FORMAT_VERSION = 1


def save_probe_calibration(path, sensitivity, cross_talk, frequencies_hz, voltages_v, probe=None, meta=None):
    """Save a probe calibration to an .npz file.

    The calibration stores the per-element emission sensitivity and the
    element-to-element cross-talk matrix measured on the physical probe
    (e.g. with single-element firings on the Aixplorer), for each
    (frequency, voltage) acquisition condition.

    Args:
        path: Output .npz file path.
        sensitivity: Per-element relative emission sensitivity, shape
            (n_freq, n_volt, num_elements), on a linear scale. The metric and
            normalization must be recorded in meta. A common scale across
            frequencies preserves the measured frequency response.
        cross_talk: Cross-talk matrix, shape
            (n_freq, n_volt, num_elements, num_elements); cross_talk[i, j] is
            the fraction of the signal emitted by element j attributed to
            output element i. Diagonal should be 1. RX-derived estimates must
            document their RX normalization and reciprocity assumptions in meta.
        frequencies_hz: Emission frequencies of each condition, shape (n_freq,).
        voltages_v: Emission voltages of each condition, shape (n_volt,).
        probe: Optional dict with probe geometry keys 'num_elements',
            'element_width', 'element_kerf', 'pitch' (meters).
        meta: Optional dict of acquisition metadata (water temperature,
            sound speed, session name...). Stored as a JSON string.

    Returns:
        str: The path written.
    """
    sensitivity = np.asarray(sensitivity, dtype=np.float64)
    cross_talk = np.asarray(cross_talk, dtype=np.float64)
    frequencies_hz = np.atleast_1d(np.asarray(frequencies_hz, dtype=np.float64))
    voltages_v = np.atleast_1d(np.asarray(voltages_v, dtype=np.float64))

    if sensitivity.ndim != 3:
        raise ValueError(f"sensitivity must have shape (n_freq, n_volt, num_elements), got {sensitivity.shape}.")
    n_freq, n_volt, num_elements = sensitivity.shape
    if cross_talk.shape != (n_freq, n_volt, num_elements, num_elements):
        raise ValueError(f"cross_talk must have shape {sensitivity.shape + (num_elements,)}, got {cross_talk.shape}.")
    if frequencies_hz.shape != (n_freq,):
        raise ValueError(f"frequencies_hz must have shape ({n_freq},), got {frequencies_hz.shape}.")
    if voltages_v.shape != (n_volt,):
        raise ValueError(f"voltages_v must have shape ({n_volt},), got {voltages_v.shape}.")
    if not np.all(np.isfinite(sensitivity)) or np.any(sensitivity < 0):
        raise ValueError("sensitivity must contain finite, non-negative values.")
    if not np.all(np.isfinite(cross_talk)):
        raise ValueError("cross_talk must contain only finite values.")

    probe = probe or {}
    payload = {
        "version": CALIBRATION_FORMAT_VERSION,
        "num_elements": num_elements,
        "frequencies_hz": frequencies_hz,
        "voltages_v": voltages_v,
        "sensitivity": sensitivity,
        "cross_talk": cross_talk,
        "probe_num_elements": int(probe.get("num_elements", num_elements)),
        "probe_element_width": float(probe.get("element_width", np.nan)),
        "probe_element_kerf": float(probe.get("element_kerf", np.nan)),
        "probe_pitch": float(probe.get("pitch", np.nan)),
        "meta_json": json.dumps(meta or {}),
    }
    np.savez(path, **payload)
    return path


def load_probe_calibration(path):
    """Load a probe calibration .npz file.

    Args:
        path: Path to a file written by :func:`save_probe_calibration`.

    Returns:
        dict: Calibration with keys 'version', 'num_elements',
        'frequencies_hz', 'voltages_v', 'sensitivity' (n_freq, n_volt, N),
        'cross_talk' (n_freq, n_volt, N, N), 'probe' (geometry dict) and
        'meta' (metadata dict).
    """
    with np.load(path, allow_pickle=False) as data:
        required = ("version", "num_elements", "frequencies_hz", "voltages_v", "sensitivity", "cross_talk")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"[AOT-biomaps] Calibration file {path!r} is missing keys: {missing}.")
        calibration = {key: data[key] for key in required}
        calibration["probe"] = {
            "num_elements": int(data["probe_num_elements"]) if "probe_num_elements" in data else int(data["num_elements"]),
            "element_width": float(data["probe_element_width"]) if "probe_element_width" in data else None,
            "element_kerf": float(data["probe_element_kerf"]) if "probe_element_kerf" in data else None,
            "pitch": float(data["probe_pitch"]) if "probe_pitch" in data else None,
        }
        calibration["meta"] = json.loads(str(data["meta_json"])) if "meta_json" in data else {}
    return calibration


def select_calibration_condition(calibration, f_us, voltage):
    """Select the calibration condition nearest to a (frequency, voltage) pair.

    Args:
        calibration: Dict returned by :func:`load_probe_calibration`.
        f_us: Emission frequency in Hz.
        voltage: Emission voltage in V.

    Returns:
        tuple: (sensitivity_map, cross_talk_matrix) with shapes (num_elements,)
        and (num_elements, num_elements), float64.
    """
    frequencies_hz = np.asarray(calibration["frequencies_hz"], dtype=np.float64)
    voltages_v = np.asarray(calibration["voltages_v"], dtype=np.float64)
    i_freq = int(np.argmin(np.abs(frequencies_hz - float(f_us))))
    i_volt = int(np.argmin(np.abs(voltages_v - float(voltage))))
    sensitivity_map = np.asarray(calibration["sensitivity"][i_freq, i_volt], dtype=np.float64)
    cross_talk_matrix = np.asarray(calibration["cross_talk"][i_freq, i_volt], dtype=np.float64)
    return sensitivity_map, cross_talk_matrix


def apply_probe_calibration(element_signals, sensitivity_map=None, cross_talk_matrix=None):
    """Apply per-element sensitivity and cross-talk to element emission signals.

    The emitted signal of element i becomes
    ``sum_j cross_talk_matrix[i, j] * sensitivity_map[j] * element_signals[j]``.
    With both maps None the input is returned unchanged (no copy).

    Args:
        element_signals: Per-element signals, shape (num_elements, n_samples).
        sensitivity_map: Optional per-element emission sensitivity, shape
            (num_elements,).
        cross_talk_matrix: Optional cross-talk matrix, shape
            (num_elements, num_elements).

    Returns:
        Calibrated element signals, shape (num_elements, n_samples).

    Raises:
        ValueError: If input shapes or calibration values are invalid.
    """
    if sensitivity_map is None and cross_talk_matrix is None:
        return element_signals
    element_signals = np.asarray(element_signals, dtype=np.float64)
    if element_signals.ndim != 2:
        raise ValueError("element_signals must be a 2-D array.")
    num_elements = element_signals.shape[0]
    if sensitivity_map is not None:
        sensitivity_map = np.asarray(sensitivity_map, dtype=np.float64)
        if sensitivity_map.shape != (num_elements,):
            raise ValueError(
                f"sensitivity_map must have shape ({num_elements},), "
                f"got {sensitivity_map.shape}."
            )
        if not np.all(np.isfinite(sensitivity_map)) or np.any(sensitivity_map < 0):
            raise ValueError("sensitivity_map must be finite and non-negative.")
        element_signals = element_signals * sensitivity_map[:, None]
    if cross_talk_matrix is not None:
        cross_talk_matrix = np.asarray(cross_talk_matrix, dtype=np.float64)
        if cross_talk_matrix.shape != (num_elements, num_elements):
            raise ValueError(
                f"cross_talk_matrix must have shape "
                f"({num_elements}, {num_elements}), got {cross_talk_matrix.shape}."
            )
        if not np.all(np.isfinite(cross_talk_matrix)):
            raise ValueError("cross_talk_matrix must contain only finite values.")
        element_signals = cross_talk_matrix @ element_signals
    return element_signals


def finalize_calibrated_emission(element_signals, sensitivity_map=None, dead_piezo=None):
    """Apply the final dead mask and identify elements that really emit.

    Cross-talk can create a nonzero signal on an element that was OFF in the
    initial pattern. Conversely, matrix multiplication can reintroduce signal
    on a dead element after its sensitivity was zeroed. This helper applies
    the final dead mask and computes the mask used for grid mapping.

    Args:
        element_signals: Calibrated signals, shape (num_elements, n_samples).
        sensitivity_map: Optional per-element emission sensitivity. Zero entries
            identify elements that must remain silent.
        dead_piezo: Optional indices of elements forced to zero emission.

    Returns:
        Tuple (signals, emission_mask). signals has shape
        (num_elements, n_samples), and emission_mask is a boolean array with
        shape (num_elements,).

    Raises:
        ValueError: If input shapes, sensitivity values or dead indices are invalid.
    """
    signals = np.asarray(element_signals, dtype=np.float64)
    if signals.ndim != 2:
        raise ValueError("element_signals must be a 2-D array.")
    num_elements = signals.shape[0]
    dead_mask = np.zeros(num_elements, dtype=bool)
    if sensitivity_map is not None:
        sensitivity = np.asarray(sensitivity_map, dtype=np.float64).ravel()
        if sensitivity.shape != (num_elements,):
            raise ValueError(
                f"sensitivity_map must have shape ({num_elements},), "
                f"got {sensitivity.shape}."
            )
        if not np.all(np.isfinite(sensitivity)) or np.any(sensitivity < 0):
            raise ValueError("sensitivity_map must be finite and non-negative.")
        dead_mask |= sensitivity == 0.0
    if dead_piezo is not None:
        dead_idx = np.asarray(dead_piezo, dtype=int).ravel()
        if dead_idx.size and (dead_idx.min() < 0 or dead_idx.max() >= num_elements):
            raise ValueError(
                f"dead_piezo indices must be in [0, {num_elements - 1}], "
                f"got {dead_idx}."
            )
        dead_mask[dead_idx] = True
    if dead_mask.any():
        signals = signals.copy()
        signals[dead_mask, :] = 0.0
    emission_mask = np.any(signals != 0.0, axis=1)
    return signals, emission_mask
