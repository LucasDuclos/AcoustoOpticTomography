from __future__ import annotations

"""
SMatrix.py

Abstract Base Class for sparse and dense matrix representations.
Handles common initialization, CUDA module compilation, preconditioners,
and normalization factors for all matrix types.
"""
import os
import warnings
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Union

from AOT_biomaps.AOT_Recon.ReconEnums import SMatrixType
from AOT_biomaps.AOT_Recon.ReconTools import check_gpu_available
from AOT_biomaps.Config import config

# Check for CuPy availability
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False


class SMatrix(ABC):
    """
    Abstract base class for system matrices (CSR, SELL, DENSE).
    Provides unified memory management, CUDA loading, and preconditioner computation.
    """
    # Class-level cache for compiled CUDA module shared across all matrix types
    _compiled_module = None

    def __init__(self, experiment=None, isComplexSMatrix: bool = False, device: Optional[str] = None):
        """
        Initialize base matrix parameters.

        Args:
            experiment: The experiment object containing acoustic field data.
            isComplexSMatrix (bool): If True, use complex64 for values. If False, use float32.
            device (Optional[str]): The device to use for computation ('cpu' or 'gpu:0').
        """
        FORMAT_TAG = None # must be set by every concrete child class
        # Determine device
        if device is None:
            self.device = f'gpu:{config.select_best_gpu()}' if CUPY_AVAILABLE else 'cpu'
        else:
            if type(device) is not str:
                print(f"[AOT-biomaps] Error occurred while setting device. Must be 'cpu' or 'gpu:<index>'. Falling back to auto-detection.")
                self.device = f'gpu:{config.select_best_gpu()}' if CUPY_AVAILABLE else 'cpu'
            elif device not in ['cpu'] and not device.startswith('gpu:'):
                print(f"[AOT-biomaps] Error occurred while setting device. Must be 'cpu' or 'gpu:<index>'. Falling back to auto-detection.")
                self.device = f'gpu:{config.select_best_gpu()}' if CUPY_AVAILABLE else 'cpu'
            else:
                self.device = device
        if self.device.startswith('gpu'):
            self.gpu_index = int(self.device.split(':')[-1])

        self.experiment = experiment
        self.isComplexSMatrix = isComplexSMatrix
        if self.isComplexSMatrix:
            print("[AOT-biomaps] Using complex 4-phase quadrature SMatrix representation (complex64).")
        else:
            print("[AOT-biomaps] Using real SMatrix representation (float32).")

        if experiment is None:
            print("[AOT-biomaps] No experiment provided. SMatrix will not be initialized with AcousticFields.")
            self.N = None
            self.T = None
            self.Z = None
            self.X = None
        else:  
            # Standard dimensions from AcousticFields
            if self.isComplexSMatrix:
                self.N = len(experiment.AcousticFields_demodulated) if experiment.AcousticFields_demodulated is not None else None
            else:  
                self.N = len(experiment.AcousticFields) if experiment.AcousticFields is not None else None

            self.T = experiment.AcousticFields[0].field.shape[0] if experiment.AcousticFields is not None else None
            self.Z = experiment.AcousticFields[0].field.shape[1] if experiment.AcousticFields is not None else None
            self.X = experiment.AcousticFields[0].field.shape[2] if experiment.AcousticFields is not None else None
        
        # Common attributes
        self.norm_factor_inv = None
        self.norm_factor_inv_gpu = None
        
        self.preconditioner = None
        self.preconditioner_inv = None
        self.preconditioner_gpu = None
        self.preconditioner_inv_gpu = None
        self.normalization_factor = 1.0
        
        self.sparse_mod = None

        # Path to CUDA source file
        cuda_parent_dir = os.path.dirname(os.path.dirname(__file__))
        self.cuda_source_path = os.path.join(cuda_parent_dir, "AOT_biomaps_kernels.cu")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.free()
    
    def _release_pool(self):
        if CUPY_AVAILABLE and check_gpu_available(self) and getattr(self, 'gpu_index', None) is not None:
            with cp.cuda.Device(self.gpu_index):
                cp.get_default_memory_pool().free_all_blocks()
                cp.cuda.Stream.null.synchronize()

    def _get_dtype(self):
        """Returns the appropriate dtype based on isComplexSMatrix."""
        return np.complex64 if self.isComplexSMatrix else np.float32

    def _get_cp_dtype(self):
        """Returns the appropriate CuPy dtype based on isComplexSMatrix."""
        return cp.complex64 if self.isComplexSMatrix else cp.float32

    def load_module(self):
        """Compile and load CUDA kernels from source using CuPy."""
        if not check_gpu_available(self):
            return

        if SMatrix._compiled_module is None:
            if not os.path.exists(self.cuda_source_path):
                warnings.warn(
                    f"CUDA source file not found at: {self.cuda_source_path}. "
                    "Falling back to CPU implementation."
                )
                self.device = 'cpu'
                return
            try:
                with open(self.cuda_source_path, 'r') as f:
                    cuda_source = f.read()

                SMatrix._compiled_module = cp.RawModule(
                    code=cuda_source,
                    options=('--std=c++11', '-use_fast_math')
                )
            except Exception as e:
                warnings.warn(f"Failed to compile CUDA module: {e}. Falling back to CPU.")
                self.device = 'cpu'
                return
        self.sparse_mod = SMatrix._compiled_module

    def compute_norm_factor(self):
        """
        Compute the normalization factor: norm_factor_inv = 1 / (A^T * 1).
        By default, it uses standard backward_projection (algebraic sum).
        Can be overridden by child classes (like CSR) if absolute sum is needed.
        """
        TN = int(self.T * self.N)
        use_gpu = check_gpu_available(self)

        ones = cp.ones(TN, dtype=self._get_cp_dtype()) if use_gpu else np.ones(TN, dtype=self._get_dtype())
        
        c_device = self.backward_projection(ones) 
        c_host = cp.asnumpy(c_device) if use_gpu else c_device.copy()
        
        c_host = np.maximum(c_host, 1e-6)
        self.norm_factor_inv = (1.0 / c_host).astype(self._get_dtype())

        if CUPY_AVAILABLE:
            self.norm_factor_inv_gpu = cp.asarray(self.norm_factor_inv)

    def free(self):
        """Free all common GPU memory, then call specific free method."""
        try:
            for attr in ['norm_factor_inv_gpu', 'preconditioner_gpu', 'preconditioner_inv_gpu']:
                gpu_mem = getattr(self, attr, None)
                if gpu_mem is not None:
                    try:
                        if hasattr(gpu_mem, 'free'):
                            gpu_mem.free()
                        else:
                            del gpu_mem
                    except:
                        pass
                setattr(self, attr, None)
            
            # Delegate specific array cleanup to child class
            self._free_specific()
            
        except Exception as e:
            warnings.warn(f"Error freeing GPU memory: {e}")

    def allocate(self):
        """
        Build the matrix.
        Attempts to use GPU if available, otherwise falls back gracefully to CPU.
        """
        if check_gpu_available(self):
            try:
                self.load_module()
                if self.sparse_mod is not None:
                    self._allocate_gpu()
                    return
            except Exception as e:
                warnings.warn(f"[AOT-biomaps] GPU allocation failed: {e}. Falling back to CPU.")

        # Fallback to CPU
        self.device = 'cpu'
        self._allocate_cpu()

    def allocate_on_the_fly(self, **kwargs):
        """
        Build the matrix on the fly from the experiment's streamed acoustic fields
        (requires a CUDA GPU). Implemented by every concrete child class
        (DENSE, CSR, SELL) with the same keyword interface:
        generation_type, show_log, backend, keep_on_gpu, checkpoint_dir,
        checkpoint_every, vram_fraction, accumulate_max_bytes, host_staging_fraction.
        """
        raise NotImplementedError(f"[AOT-biomaps] allocate_on_the_fly is not implemented for {type(self).__name__}.")

    def save_SMatrix(self, filePath):
        """Save the matrix to disk (CPU memory)."""
        self._save_sparse_matrix(filePath)

    def load_SMatrix(self, filePath):
        """Load the matrix from disk (CPU memory)."""
        if self.device.startswith('gpu'):
            self._load_sparse_matrix_gpu(filePath)
        else:
            self._load_sparse_matrix_cpu(filePath)

    # --- Abstract Methods (Strict Contract) ---

    @abstractmethod
    def _save_sparse_matrix(self, filePath):
        """Save the matrix to disk (CPU memory)."""
        pass

    @abstractmethod
    def _load_sparse_matrix_cpu(self, filePath):
        """Load the matrix from disk (CPU memory)."""
        pass

    @abstractmethod
    def _load_sparse_matrix_gpu(self, filePath):
        """Load the matrix from disk directly into GPU memory."""
        pass

    @abstractmethod
    def _allocate_gpu(self):
        """Allocate and fill the matrix on GPU."""
        pass

    @abstractmethod
    def _allocate_cpu(self):
        """Allocate and fill the matrix on CPU."""
        pass

    @abstractmethod
    def forward_projection(self, theta: Union[np.ndarray, "cp.ndarray"]) -> Union[np.ndarray, "cp.ndarray"]:
        """Perform forward projection: q = A * theta"""
        pass

    @abstractmethod
    def backward_projection(self, e: Union[np.ndarray, "cp.ndarray"]) -> Union[np.ndarray, "cp.ndarray"]:
        """Perform backward projection: c = A^T * e"""
        pass

    @abstractmethod
    def apply_apodization(self, window_vector: Union[np.ndarray, 'cp.ndarray']):
        """Apply apodization window to the matrix."""
        pass

    @abstractmethod
    def _free_specific(self):
        """Free specific GPU memory allocated by the child class."""
        pass
    
    @abstractmethod
    def get_matrix_size(self) -> dict:
        """Returns the total size of the matrix in GB."""
        pass

    @abstractmethod
    def compute_hessian_diagonal(self):
        """
        Compute diag(A^H A).
        """
        pass

    @abstractmethod
    def normalize_matrix(self):
        """
        Normalize the matrix by its maximum absolute value.
        """
        pass
    
    @abstractmethod
    def compute_absolute_row_col_sums(self):
        """
        Compute the absolute row and column sums of the matrix.
        Returns:
            row_sums: 1D array of size (N*T,) containing the sum of absolute values for each row.
            col_sums: 1D array of size (Z*X,) containing the sum of absolute values for each column.
        """
        pass