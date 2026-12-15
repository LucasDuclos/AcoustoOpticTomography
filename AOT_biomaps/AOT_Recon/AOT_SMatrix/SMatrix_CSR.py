from __future__ import annotations

import os
import gc
import warnings
import numpy as np
from tqdm import trange
from typing import Optional, Union
import contextlib

from AOT_biomaps.AOT_Recon.AOT_SMatrix._mainSMatrix import SMatrix
from AOT_biomaps.AOT_Recon.ReconEnums import SMatrixType, SMATRIX_FORMAT_TAG, SMATRIX_FORMAT_TAGS
from AOT_biomaps.AOT_Recon.ReconTools import check_gpu_available

# Check for CuPy availability
try:
    import cupy as cp
    import cupyx
    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False

class SMatrix_CSR(SMatrix):
    """
    Construction of a CSR matrix from a `experiment` object.
    Supports both REAL and COMPLEX fields via `isComplexSMatrix`.
    """
    _FORMAT_TAG = SMATRIX_FORMAT_TAG[SMatrixType.CSR]

    def __init__(self, block_rows: int = 128, relative_threshold: float = 0.01, **kwargs):
        """
        Initialize CSR sparse matrix.
        Args:
            block_rows (int): Number of rows to process per block when building on GPU.
            relative_threshold (float): Relative threshold for sparsity.
            **kwargs: Arguments passed to base SMatrix class.
        """
        super().__init__(**kwargs)
        self.matrix_type = SMatrixType.CSR
  
        self.block_rows = block_rows
        self.relative_threshold = relative_threshold

        self.row_ptr = None
        self.h_col_ind = None
        self.h_values = None
        self.total_nnz = 0

        self.row_ptr_gpu = None
        self.col_ind_gpu = None
        self.values_gpu = None

    def _allocate_gpu(self):
        """Allocate and fill the CSR matrix on GPU using 1-Pass PCIe strategy."""
        with cp.cuda.Device(self.gpu_index):
            num_rows = self.N * self.T
            num_cols = self.Z * self.X
            br = self.block_rows
            dtype = self._get_dtype()
            cp_dtype = self._get_cp_dtype()

            # Initialize global row pointer
            self.row_ptr = np.zeros(num_rows + 1, dtype=np.int64)

            # Temporary lists to hold local blocks of sparse data
            col_ind_list = []
            values_list = []

            dense_block_host = np.empty((br, num_cols), dtype=dtype)
            count_nnz_kernel_name = "count_nnz_rows_kernel__COMPLEX" if self.isComplexSMatrix else "count_nnz_rows_kernel__REAL"
            fill_csr_kernel_name = "fill_kernel__CSR__COMPLEX" if self.isComplexSMatrix else "fill_kernel__CSR__REAL"
            count_nnz_kernel = self.sparse_mod.get_function(count_nnz_kernel_name)
            fill_csr_kernel = self.sparse_mod.get_function(fill_csr_kernel_name)
            block_size = 256

            sorted_keys = sorted(list(self.experiment.AcousticFields_demodulated.keys())) if self.isComplexSMatrix else None

            for b in trange(0, num_rows, br, desc=f'[AOT-biomaps] Filling CSR ({"Complex" if self.isComplexSMatrix else "Real"}) --- device: {self.device.upper()}'):
                current_rows = min(br, num_rows - b)

                for r in range(current_rows):
                    global_row = b + r
                    if self.isComplexSMatrix:
                        n_idx = global_row // self.T
                        key = sorted_keys[n_idx]
                        dense_block_host[r] = self.experiment.AcousticFields_demodulated[key][global_row % self.T].flatten()
                    else:
                        n_idx = global_row // self.T
                        t_idx = global_row % self.T
                        dense_block_host[r] = self.experiment.AcousticFields[n_idx].field[t_idx].flatten()

                # 1. Send dense data to GPU ONCE
                dense_block_gpu = cp.asarray(dense_block_host[:current_rows], dtype=cp_dtype)
                row_nnz_gpu = cp.zeros(current_rows, dtype=np.int32)

                grid = ((current_rows + block_size - 1) // block_size, 1, 1)

                # 2. Count NNZ
                count_nnz_kernel(
                    grid=grid, block=(block_size, 1, 1),
                    args=[dense_block_gpu, row_nnz_gpu, np.int32(current_rows), np.int32(num_cols),
                          np.float32(self.relative_threshold)]
                )
                cp.cuda.Stream.null.synchronize()

                # 3. Compute local offsets
                row_nnz_host = cp.asnumpy(row_nnz_gpu)
                local_row_ptr = np.zeros(current_rows + 1, dtype=np.int64)
                local_row_ptr[1:] = np.cumsum(row_nnz_host)
                local_nnz = int(local_row_ptr[-1])

                # Accumulate into global row_ptr
                self.row_ptr[b + 1 : b + current_rows + 1] = self.row_ptr[b] + local_row_ptr[1:]

                if local_nnz > 0:
                    # 4. Fill local CSR exactly where the data lives
                    local_row_ptr_gpu = cp.asarray(local_row_ptr)
                    local_col_ind_gpu = cp.empty(local_nnz, dtype=np.uint32)
                    local_values_gpu = cp.empty(local_nnz, dtype=cp_dtype)

                    fill_csr_kernel(
                        grid=grid, block=(block_size, 1, 1),
                        args=[dense_block_gpu, local_row_ptr_gpu, local_col_ind_gpu, local_values_gpu,
                              np.int32(current_rows), np.int32(num_cols),
                              np.float32(self.relative_threshold), np.int64(local_nnz)]
                    )
                    cp.cuda.Stream.null.synchronize()

                    # 5. Bring compressed data back to CPU
                    col_ind_list.append(cp.asnumpy(local_col_ind_gpu))
                    values_list.append(cp.asnumpy(local_values_gpu))

            self.total_nnz = int(self.row_ptr[-1])

            # 6. Concatenate locally constructed CSR blocks
            if self.total_nnz > 0:
                self.h_col_ind = np.concatenate(col_ind_list)
                self.h_values = np.concatenate(values_list)
            else:
                self.h_col_ind = np.array([], dtype=np.uint32)
                self.h_values = np.array([], dtype=dtype)

            # 7. Final unified GPU transfer for operations
            self.row_ptr_gpu = cp.asarray(self.row_ptr)
            self.col_ind_gpu = cp.asarray(self.h_col_ind)
            self.values_gpu = cp.asarray(self.h_values, dtype=cp_dtype)

            del self.h_col_ind
            del self.h_values
            self.h_col_ind = None
            self.h_values = None

    def _allocate_cpu(self):
        """Allocate and fill the CSR matrix on CPU with vectorized block processing."""
        num_rows = self.N * self.T
        num_cols = self.Z * self.X
        dtype = self._get_dtype()
        br = self.block_rows

        self.row_ptr = np.zeros(num_rows + 1, dtype=np.int64)
    
        col_ind_list = []
        values_list = []

        sorted_keys = sorted(list(self.experiment.AcousticFields_demodulated.keys())) if self.isComplexSMatrix else None

        for b in trange(0, num_rows, br, desc=f'[AOT-biomaps] Building CSR ({"Complex" if self.isComplexSMatrix else "Real"}) --- device: CPU'):
            current_rows = min(br, num_rows - b)
            dense_block_host = np.empty((current_rows, num_cols), dtype=dtype)

            for r in range(current_rows):
                global_row = b + r
                n_idx = global_row // self.T
                t_idx = global_row % self.T
                if self.isComplexSMatrix:
                    key = sorted_keys[n_idx]
                    dense_block_host[r] = self.experiment.AcousticFields_demodulated[key][t_idx].flatten()
                else:
                    dense_block_host[r] = self.experiment.AcousticFields[n_idx].field[t_idx].flatten()

            abs_block = np.abs(dense_block_host)
            row_max = np.max(abs_block, axis=1, keepdims=True)
            thr = row_max * self.relative_threshold
            mask = abs_block > thr

            row_nnz = np.count_nonzero(mask, axis=1)
            local_row_ptr = np.zeros(current_rows + 1, dtype=np.int64)
            local_row_ptr[1:] = np.cumsum(row_nnz)
            local_nnz = int(local_row_ptr[-1])

            self.row_ptr[b + 1 : b + current_rows + 1] = self.row_ptr[b] + local_row_ptr[1:]

            if local_nnz > 0:
                rows_idx, cols_idx = np.nonzero(mask)
                col_ind_list.append(cols_idx.astype(np.uint32))
                values_list.append(dense_block_host[rows_idx, cols_idx])

        self.total_nnz = int(self.row_ptr[-1])

        if self.total_nnz > 0:
            self.h_col_ind = np.concatenate(col_ind_list)
            self.h_values = np.concatenate(values_list)
        else:
            self.h_col_ind = np.array([], dtype=np.uint32)
            self.h_values = np.array([], dtype=dtype)
        
        from scipy.sparse import csr_matrix
        self.scipy_csr = csr_matrix((self.h_values, self.h_col_ind, self.row_ptr), shape=(num_rows, num_cols))

    def compute_norm_factor(self):
        """Compute normalization factor from CSR matrix by summing absolute values."""
        virt = self._is_virtual_truncated()
        ZX = (self._full_Z * self._full_X) if virt else self.Z * self.X

        if CUPY_AVAILABLE and check_gpu_available(self) and self.values_gpu is not None:
            with cp.cuda.Device(self.gpu_index):
                col_sum_gpu = cp.zeros(ZX, dtype=cp.float32)
                acc_kernel_name = "accumulate_columns_atomic__COMPLEX" if self.isComplexSMatrix else "accumulate_columns_atomic__REAL"
                acc_kernel = self.sparse_mod.get_function(acc_kernel_name)
                threads = 256
                blocks = (self.total_nnz + threads - 1) // threads

                acc_kernel(
                    grid=(blocks, 1), block=(threads, 1, 1),
                    args=[self.values_gpu, self.col_ind_gpu, np.int64(self.total_nnz), col_sum_gpu]
                )
                cp.cuda.Stream.null.synchronize()
                norm = cp.asnumpy(col_sum_gpu)
        else:
            if self.h_values is None:
                raise RuntimeError("[AOT-biomaps] CSR matrix not allocated on CPU.")
            norm = np.bincount(self.h_col_ind.astype(np.int64),
                               weights=np.abs(self.h_values).astype(np.float64),
                               minlength=ZX).astype(np.float32)

        norm = np.maximum(norm.astype(np.float64), 1e-6)
        self.norm_factor_inv = (1.0 / norm).astype(np.float32)

        if CUPY_AVAILABLE and check_gpu_available(self):
            with cp.cuda.Device(self.gpu_index):
                self.norm_factor_inv_gpu = cp.asarray(self.norm_factor_inv)

    def _save_sparse_matrix(self, filePath):
        """Saves the complete CSR matrix to an uncompressed .npz file."""
        if self._is_virtual_truncated():
            raise RuntimeError("[AOT-biomaps] Call untruncate() before save_sparse_matrix().")

        if CUPY_AVAILABLE and check_gpu_available(self) and self.values_gpu is not None:
            values = cp.asnumpy(self.values_gpu)
            col_ind = cp.asnumpy(self.col_ind_gpu)
            row_ptr = cp.asnumpy(self.row_ptr_gpu)
            with cp.cuda.Device(self.gpu_index):
                self._release_pool()
        else:
            if self.h_values is None:
                raise RuntimeError("[AOT-biomaps] CSR matrix not allocated, cannot save.")
            values = self.h_values
            col_ind = self.h_col_ind
            row_ptr = self.row_ptr

        metadata = np.array([self.N, self.T, self.Z, self.X, self.total_nnz, int(self.isComplexSMatrix)])

        # Persist the physical spatial crop info (survives save/load cycles)
        pb = getattr(self, "_phys_box", None)
        if pb is not None and 'z' in pb:
            (zs, ze), (xs, xe) = pb['z'], pb['x']
            spatial_meta = np.array([1, zs, ze, xs, xe, pb['Zf'], pb['Xf']])
        elif pb is not None and 'dec' in pb:
            decZ = pb['dec'].get("Z", 1)
            decX = pb['dec'].get("X", 1)
            spatial_meta = np.array([2, float(decZ), float(decX), 0, 0, pb['Zf'], pb['Xf']])
        else:
            spatial_meta = np.zeros(7)

        metadata = np.concatenate([metadata, spatial_meta, np.array([self._FORMAT_TAG])])

        np.savez(filePath, values=values, colinds=col_ind, row_ptr=row_ptr,
                 norm_factor_inv=self.norm_factor_inv if self.norm_factor_inv is not None else np.array([]), metadata=metadata,normalization_factor=np.float64(getattr(self, 'normalization_factor', 1.0)))
        print(f"[AOT-biomaps] CSR SMatrix successfully saved ({self.total_nnz} nnz) to: {filePath}")

    def _check_format_tag(self, meta):
        """Ensure the npz was saved as a REAL/COMPLEX CSR matrix (format tag + complex flag)."""
        # 1. Identify the file's format first (useful message before any length check)
        tag = int(meta[-1]) if len(meta) >= 1 else -1
        if tag != self._FORMAT_TAG and tag in SMATRIX_FORMAT_TAGS:
            raise ValueError(f"[AOT-biomaps] Wrong matrix format: file is {SMATRIX_FORMAT_TAGS[tag]} (tag {tag}), but this object is CSR (tag {self._FORMAT_TAG}). Load it with the matching smatrixType or regenerate the SMatrix.")

        # 2. Unknown / legacy file
        if len(meta) < 14:
            raise ValueError(f"[AOT-biomaps] Incompatible npz: metadata too short ({len(meta)} fields, expected >= 14). Not a CSR file from this AOT-biomaps version — regenerate the SMatrix.")

        # 3. REAL vs COMPLEX mismatch (isComplexSMatrix is meta[5] for CSR)
        file_is_complex = bool(int(meta[5]))
        if file_is_complex != self.isComplexSMatrix:
            kind_file = "COMPLEX" if file_is_complex else "REAL"
            kind_self = "COMPLEX" if self.isComplexSMatrix else "REAL"
            raise ValueError(f"[AOT-biomaps] SMatrix type mismatch: file was saved as {kind_file} but this object is configured as {kind_self}. Recreate AlgebraicRecon with the matching isComplexRecon setting or regenerate the SMatrix.") 
          
    def _load_sparse_matrix_cpu(self, filePath):
        """Loads the CSR matrix from the .npz file into CPU RAM."""
        print(f"[AOT-biomaps] Loading CSR SMatrix from {filePath} into CPU RAM...")
        data = np.load(filePath)
        if 'normalization_factor' in data:
            self.normalization_factor = float(data['normalization_factor'])
        else:
            raise ValueError("[AOT-biomaps] npz has no 'normalization_factor': the matrix scale is unknown (saved by an older version?). Regenerate and re-save the SMatrix with this version.")

        meta = data['metadata']
        self._check_format_tag(meta)
        self.N, self.T, self.Z, self.X, self.total_nnz = map(int, meta[:5])
        self.isComplexSMatrix = bool(meta[5])

        # Restore the physical spatial crop info if present (older files: len(meta)==6)
        self._phys_box = None
        if int(meta[6]) == 1:
            self._phys_box = {'z': (int(meta[7]), int(meta[8])), 'x': (int(meta[9]), int(meta[10])), 'Zf': int(meta[11]), 'Xf': int(meta[12])}
        elif int(meta[6]) == 2:
            self._phys_box = {'dec': {"Z": int(meta[7]), "X": int(meta[8])}, 'Zf': int(meta[11]), 'Xf': int(meta[12])}

        self.row_ptr = data['row_ptr']
        self.h_col_ind = data['colinds']
        self.h_values = data['values']

        if self.isComplexSMatrix and self.h_values.dtype != np.complex64:
            self.h_values = self.h_values.astype(np.complex64)
        elif not self.isComplexSMatrix and self.h_values.dtype != np.float32:
            self.h_values = self.h_values.astype(np.float32)

        from scipy.sparse import csr_matrix
        self.scipy_csr = csr_matrix(
            (self.h_values, self.h_col_ind, self.row_ptr),
            shape=(int(self.N * self.T), int(self.Z * self.X))
        )

        if data['norm_factor_inv'].size > 0:
            self.norm_factor_inv = data['norm_factor_inv']

        data.close()
        self.device = 'cpu'
        print(f"[AOT-biomaps] CSR SMatrix loaded into CPU RAM (nnz={self.total_nnz}).")

    def _load_sparse_matrix_gpu(self, filePath):
        """Loads the arrays from the .npz file directly into GPU VRAM."""
        print(f"[AOT-biomaps] Direct-to-GPU loading of CSR SMatrix from {filePath}...")
        self.load_module()
        data = np.load(filePath)
        if 'normalization_factor' in data:
            self.normalization_factor = float(data['normalization_factor'])
        else:
            raise ValueError(
                "[AOT-biomaps] npz has no 'normalization_factor': the matrix scale is unknown (saved by an older version?). Regenerate and re-save the SMatrix with this version.")
        
        meta = data['metadata']
        self._check_format_tag(meta)
        self.N, self.T, self.Z, self.X, self.total_nnz = map(int, meta[:5])
        self.isComplexSMatrix = bool(meta[5])

        # Restore the physical spatial crop info if present (older files: len(meta)==6)
        self._phys_box = None
        if int(meta[6]) == 1:
            self._phys_box = {'z': (int(meta[7]), int(meta[8])), 'x': (int(meta[9]), int(meta[10])), 'Zf': int(meta[11]), 'Xf': int(meta[12])}
        elif int(meta[6]) == 2:
            self._phys_box = {'dec': {"Z": int(meta[7]), "X": int(meta[8])}, 'Zf': int(meta[11]), 'Xf': int(meta[12])}

        cp_dtype = self._get_cp_dtype()

        with cp.cuda.Device(self.gpu_index):
            # Force the exact dtypes expected by the CUDA kernels
            self.values_gpu = cp.asarray(data['values']).astype(cp_dtype)
            self.col_ind_gpu = cp.asarray(data['colinds']).astype(cp.uint32)
            self.row_ptr_gpu = cp.asarray(data['row_ptr']).astype(cp.int64)

            # Vital CPU pointers for the class logic
            self.row_ptr = data['row_ptr']
            self.h_col_ind = None
            self.h_values = None

            if data['norm_factor_inv'].size > 0:
                self.norm_factor_inv_gpu = cp.asarray(data['norm_factor_inv'])
                self.norm_factor_inv = data['norm_factor_inv']

            self._release_pool()
        data.close()
        print(f"[AOT-biomaps] CSR SMatrix loaded into VRAM (nnz={self.total_nnz}).")

    def forward_projection(self, theta):
        """Forward projection: q = A * theta (supports virtual truncation)."""
        dtype = self._get_dtype()
        cp_dtype = self._get_cp_dtype()
        virt = self._is_virtual_truncated()

        if CUPY_AVAILABLE and check_gpu_available(self):
            with cp.cuda.Device(self.gpu_index):
                full_NT = self._full_N * self._full_T if virt else self.N * self.T
                full_ZX = self._full_Z * self._full_X if virt else self.Z * self.X

                theta_gpu = cp.asarray(theta, dtype=cp_dtype) if not isinstance(theta, cp.ndarray) else theta
                if theta_gpu.dtype != cp_dtype:
                    theta_gpu = theta_gpu.astype(cp_dtype)

                # scatter: theta_eff -> theta_full (phi_s^T)
                if virt and self._vs_active_cols_gpu is not None:
                    theta_full = cp.zeros(full_ZX, dtype=cp_dtype)
                    theta_full[self._vs_active_cols_gpu] = theta_gpu
                    theta_gpu = theta_full

                q_gpu = cp.zeros(full_NT, dtype=cp_dtype)

                proj_kernel_name = "forward_projection_kernel__CSR__COMPLEX" if self.isComplexSMatrix else "forward_projection_kernel__CSR__REAL"
                proj_kernel = self.sparse_mod.get_function(proj_kernel_name)
                threads = 256
                blocks = (full_NT + threads - 1) // threads

                proj_kernel(
                    grid=(blocks, 1), block=(threads, 1, 1),
                    args=[q_gpu.data.ptr, self.values_gpu, self.row_ptr_gpu, self.col_ind_gpu,
                        theta_gpu.data.ptr, np.int32(full_NT)]
                )
                cp.cuda.Stream.null.synchronize()

                # gather: q_full -> q_eff (phi_t)
                if virt:
                    return q_gpu[self._vt_active_rows_gpu]
                return q_gpu
        else:
            theta_cpu = np.asarray(theta, dtype=dtype) if not isinstance(theta, np.ndarray) else theta
            if virt:
                full_ZX = self._full_Z * self._full_X
                if self._vs_active_cols is not None:
                    theta_tmp = np.zeros(full_ZX, dtype=dtype)
                    theta_tmp[self._vs_active_cols] = theta_cpu
                    theta_cpu = theta_tmp
                q = self.scipy_csr.dot(theta_cpu)
                return q[self._vt_active_rows]
            return self.scipy_csr.dot(theta_cpu)

    def backward_projection(self, e):
        """Backward projection: c = A^T * e (supports virtual truncation)."""
        dtype = self._get_dtype()
        cp_dtype = self._get_cp_dtype()
        virt = self._is_virtual_truncated()

        if CUPY_AVAILABLE and check_gpu_available(self):
            with cp.cuda.Device(self.gpu_index):
                full_NT = self._full_N * self._full_T if virt else self.N * self.T
                full_ZX = self._full_Z * self._full_X if virt else self.Z * self.X

                e_gpu = cp.asarray(e, dtype=cp_dtype) if not isinstance(e, cp.ndarray) else e
                if e_gpu.dtype != cp_dtype:
                    e_gpu = e_gpu.astype(cp_dtype)

                # scatter: e_eff -> e_full (phi_t^T)
                if virt:
                    e_tmp = cp.zeros(full_NT, dtype=cp_dtype)
                    e_tmp[self._vt_active_rows_gpu] = e_gpu
                    e_gpu = e_tmp

                c_gpu = cp.zeros(full_ZX, dtype=cp_dtype)

                backproj_kernel_name = "backward_projection_kernel__CSR__COMPLEX" if self.isComplexSMatrix else "backward_projection_kernel__CSR__REAL"
                backproj_kernel = self.sparse_mod.get_function(backproj_kernel_name)
                threads = 256
                blocks = (full_NT + threads - 1) // threads

                backproj_kernel(
                    grid=(blocks, 1), block=(threads, 1, 1),
                    args=[c_gpu.data.ptr, self.values_gpu, self.row_ptr_gpu, self.col_ind_gpu,
                        e_gpu.data.ptr, np.int32(full_NT)]
                )
                cp.cuda.Stream.null.synchronize()

                # gather: c_full -> c_eff (phi_s)
                if virt and self._vs_active_cols_gpu is not None:
                    return c_gpu[self._vs_active_cols_gpu]
                return c_gpu
        else:
            e_cpu = np.asarray(e, dtype=dtype) if not isinstance(e, np.ndarray) else e
            if virt:
                full_NT = self._full_N * self._full_T
                full_ZX = self._full_Z * self._full_X
                e_tmp = np.zeros(full_NT, dtype=dtype)
                e_tmp[self._vt_active_rows] = e_cpu
                e_cpu = e_tmp
                c = self.scipy_csr.conj().T.dot(e_cpu)
                if self._vs_active_cols is not None:
                    return c[self._vs_active_cols]
                return c
            return self.scipy_csr.conj().T.dot(e_cpu) 
        
    def apply_apodization(self, window_vector: Union[np.ndarray, 'cp.ndarray']):
        """Apply apodization window to the matrix values."""
        raise NotImplementedError("[AOT-biomaps] Apodization not implemented for CSR matrix.")

    def compute_density(self) -> float:
        """Returns the actual density of the CSR matrix in percentage."""
        if self.row_ptr is None and self.row_ptr_gpu is None:
            raise RuntimeError("[AOT-biomaps] Sparse matrix not allocated yet.")
        num_rows = int(self.N * self.T)
        num_cols = int(self.Z * self.X)
        density_ratio = self.total_nnz / (num_rows * num_cols)
        return density_ratio * 100.0

    def get_matrix_size(self) -> dict:
        """Returns the total size of the CSR matrix in GB."""
        if self.row_ptr is None and self.row_ptr_gpu is None:
            return {"error": "[AOT-biomaps] Sparse matrix not allocated yet."}

        total_bytes = 0

        if self.row_ptr is not None: total_bytes += self.row_ptr.nbytes
        if self.h_col_ind is not None: total_bytes += self.h_col_ind.nbytes
        if self.h_values is not None: total_bytes += self.h_values.nbytes
        if self.norm_factor_inv is not None: total_bytes += self.norm_factor_inv.nbytes

        if self.row_ptr_gpu is not None: total_bytes += self.row_ptr_gpu.nbytes
        if self.col_ind_gpu is not None: total_bytes += self.col_ind_gpu.nbytes
        if self.values_gpu is not None: total_bytes += self.values_gpu.nbytes
        if self.norm_factor_inv_gpu is not None: total_bytes += self.norm_factor_inv_gpu.nbytes

        return {
            "total_bytes": total_bytes,
            "total_gb": total_bytes / (1024**3),
            "device": self.device
        }

    def _free_specific(self):
        """Free all GPU memory allocated by CSR."""
        if CUPY_AVAILABLE and check_gpu_available(self):
            with cp.cuda.Device(self.gpu_index):
                attrs = ['col_ind_gpu', 'values_gpu', 'row_ptr_gpu', 'norm_factor_inv_gpu']
                for attr in attrs:
                    gpu_mem = getattr(self, attr, None)
                    if gpu_mem is not None:
                        try:
                            setattr(self, attr, None)
                            if hasattr(gpu_mem, 'free'):
                                gpu_mem.free()
                            del gpu_mem
                        except Exception as e:
                            warnings.warn(f"[AOT-biomaps] Error freeing {attr}: {e}")

                cp.get_default_memory_pool().free_all_blocks()
                cp.cuda.Stream.null.synchronize()
        
    def compute_hessian_diagonal(self):
        """
        diag(A_eff^H A_eff) at effective size (supports virtual truncation).
        """
        virt = self._is_virtual_truncated()
        full_ZX = self._full_Z * self._full_X if virt else self.Z * self.X

        if CUPY_AVAILABLE and check_gpu_available(self) and self.values_gpu is not None:
            with cp.cuda.Device(self.gpu_index):
                diag = cp.zeros(full_ZX, dtype=cp.float32)
                cupyx.scatter_add(diag, self.col_ind_gpu.astype(cp.int32), cp.abs(self.values_gpu) ** 2)
                if virt and self._vs_active_cols_gpu is not None:
                    diag = diag[self._vs_active_cols_gpu]
                return diag
        else:
            diag = np.zeros(full_ZX, dtype=np.float32)
            np.add.at(diag, self.h_col_ind.astype(np.int64), np.abs(self.h_values) ** 2)
            if virt and self._vs_active_cols is not None:
                diag = diag[self._vs_active_cols]
            return diag
        
    def normalize_matrix(self):
        """
        Normalizes the CSR matrix by its maximum absolute value.
        Restores the system conditioning for Primal-Dual solvers.
        """
        max_val = 0.0

        if CUPY_AVAILABLE and check_gpu_available(self) and self.values_gpu is not None:
            with cp.cuda.Device(self.gpu_index):
                max_val = float(cp.max(cp.abs(self.values_gpu)))
                if max_val > 0:
                    self.values_gpu /= max_val
                    # Check for the existence of the CPU cache (which is sometimes deleted in _allocate_gpu)
                    if getattr(self, 'h_values', None) is not None:
                        self.h_values /= max_val
                        if getattr(self, 'scipy_csr', None) is not None:
                            self.scipy_csr.data = self.h_values
        elif getattr(self, 'h_values', None) is not None:
            max_val = float(np.max(np.abs(self.h_values)))
            if max_val > 0:
                self.h_values /= max_val
                if getattr(self, 'scipy_csr', None) is not None:
                    self.scipy_csr.data = self.h_values
        else:
            warnings.warn("[AOT-biomaps] CSR Matrix not allocated, normalization impossible.")
            return
        self.normalization_factor = max_val
        
        print(f"[AOT-biomaps] CSR Matrix normalized (Original absolute max: {max_val:.2e})")
        
        # Critical update of the normalization factors (preconditioners)
        self.compute_norm_factor()

    def compute_absolute_row_col_sums(self):
        """
        Computes row and column sums of absolute values (|A| * 1 and |A|^T * 1) 
        without phase cancellation for complex matrices in CSR format.
        Supports virtual truncation (A_eff = phi_t . A . phi_s^T).
        """
        virt = self._is_virtual_truncated()
        if virt:
            full_NT = self._full_N * self._full_T
            full_ZX = self._full_Z * self._full_X
        else:
            full_NT = self.N * self.T
            full_ZX = self.Z * self.X

        is_gpu = (CUPY_AVAILABLE and check_gpu_available(self)
                  and self.values_gpu is not None)

        if is_gpu:
            with cp.cuda.Device(self.gpu_index):
                abs_vals = cp.abs(self.values_gpu).astype(cp.float32)
                colinds = self.col_ind_gpu.astype(cp.int64)
                row_ptr = self.row_ptr_gpu

                # Column sums (|A|^T * 1)
                col_sums = cp.bincount(colinds, weights=abs_vals, minlength=full_ZX).astype(cp.float32)

                # Row sums (|A| * 1): expand row_ptr -> per-entry row index
                row_counts = (row_ptr[1:] - row_ptr[:-1]).astype(cp.int64)
                nnz = int(row_ptr[-1])
                row_idx = cp.searchsorted(row_ptr, cp.arange(nnz, dtype=row_ptr.dtype), side='right') - 1
                row_sums = cp.bincount(row_idx, weights=abs_vals, minlength=full_NT).astype(cp.float32)

                # gather: full -> effective (phi_t on rows, phi_s on cols)
                if virt:
                    row_sums = row_sums[self._vt_active_rows_gpu]
                    if self._vs_active_cols_gpu is not None:
                        col_sums = col_sums[self._vs_active_cols_gpu]

                return row_sums, col_sums
        else:
            if self.h_values is None:
                raise RuntimeError("[AOT-biomaps] CSR matrix not allocated on CPU.")

            abs_vals = np.abs(self.h_values).astype(np.float64)
            colinds = self.h_col_ind.astype(np.int64)
            row_counts = (self.row_ptr[1:] - self.row_ptr[:-1]).astype(np.int64)

            col_sums = np.bincount(colinds, weights=abs_vals, minlength=full_ZX).astype(np.float32)
            row_idx = np.repeat(np.arange(full_NT, dtype=np.int64), row_counts)
            row_sums = np.bincount(row_idx, weights=abs_vals, minlength=full_NT).astype(np.float32)

            if virt:
                row_sums = row_sums[self._vt_active_rows]
                if self._vs_active_cols is not None:
                    col_sums = col_sums[self._vs_active_cols]

            return row_sums, col_sums
        
    def physical_truncate(self, time_range=None, time_decimate=1, space_range=None, space_decimate=None, recompute_norm=True, show_logs=True, verbose=None):
        """
        Physically truncates the CSR matrix in time (T) and space (X, Z).
        Fully vectorized, runs on GPU (CuPy) or CPU (NumPy).
        """
        if verbose is not None:
            show_logs = verbose  # deprecated alias, kept for backward compatibility
        if self.row_ptr is None and self.row_ptr_gpu is None:
            raise ValueError("[AOT-biomaps] CSR matrix not loaded.")
        if self._is_virtual_truncated():
            raise RuntimeError("[AOT-biomaps] Call untruncate() before physical_truncate().")

        # Invalidate the saved full dims: the matrix physically changed
        for a in ("_full_N", "_full_T", "_full_Z", "_full_X"):
            if hasattr(self, a):
                delattr(self, a)

        # Remember the physical crop window (needed to crop ground truths)
        self._phys_box = None
        if space_range is not None:
            zs, ze = space_range.get("Z", (0, self.Z))
            xs, xe = space_range.get("X", (0, self.X))
            self._phys_box = {'z': (zs, ze), 'x': (xs, xe), 'Zf': self.Z, 'Xf': self.X}
        elif space_decimate:
            self._phys_box = {'dec': dict(space_decimate), 'Zf': self.Z, 'Xf': self.X}

        on_gpu = (self.values_gpu is not None) and CUPY_AVAILABLE and check_gpu_available(self)
        xp = cp if on_gpu else np

        device_ctx = cp.cuda.Device(self.gpu_index) if on_gpu else contextlib.nullcontext()
        with device_ctx:
            if on_gpu:
                values, colinds = self.values_gpu, self.col_ind_gpu
                row_ptr = self.row_ptr_gpu
            else:
                values, colinds = self.h_values, self.h_col_ind
                row_ptr = self.row_ptr

            old_N, old_T, old_Z, old_X = self.N, self.T, self.Z, self.X
            old_NT = old_N * old_T
            old_ZX = old_Z * old_X

            # 1. Time mask (row = n*T + t)
            time_indices = xp.arange(old_T)
            time_mask = xp.ones(old_T, dtype=bool)
            if time_decimate > 1:
                time_mask &= (time_indices % time_decimate == 0)
            if time_range is not None:
                time_mask &= (time_indices >= time_range[0]) & (time_indices < time_range[1])
            new_T = int(time_mask.sum())
            if new_T == 0:
                raise ValueError("[AOT-biomaps] No time samples remaining.")

            # 2. Column remapping table
            old_to_new_col = xp.full(old_ZX, -1, dtype=xp.int32)
            new_Z, new_X = old_Z, old_X

            if space_decimate:
                dec_X = space_decimate.get("X", 1)
                dec_Z = space_decimate.get("Z", 1)
                new_X, new_Z = old_X // dec_X, old_Z // dec_Z
                Z_grid, X_grid = xp.meshgrid(xp.arange(new_Z), xp.arange(new_X), indexing='ij')
                old_cols = (Z_grid * dec_Z) * old_X + (X_grid * dec_X)
                new_cols = Z_grid * new_X + X_grid
                old_to_new_col[old_cols.ravel()] = new_cols.ravel()
            elif space_range:
                x_start, x_end = space_range.get("X", (0, old_X))
                z_start, z_end = space_range.get("Z", (0, old_Z))
                new_X, new_Z = x_end - x_start, z_end - z_start
                Z_grid, X_grid = xp.meshgrid(xp.arange(z_start, z_end), xp.arange(x_start, x_end), indexing='ij')
                old_cols = Z_grid * old_X + X_grid
                new_cols = (Z_grid - z_start) * new_X + (X_grid - x_start)
                old_to_new_col[old_cols.ravel()] = new_cols.ravel()
            else:
                old_to_new_col = xp.arange(old_ZX, dtype=xp.int32)

            # 3. Row remapping table
            time_mask_tiled = xp.tile(time_mask, old_N)
            new_NT = int(time_mask_tiled.sum())
            old_to_new_row = xp.full(old_NT, -1, dtype=xp.int32)
            old_to_new_row[time_mask_tiled] = xp.arange(new_NT, dtype=xp.int32)

            # 4. Vectorized COO reconstruction + filtering
            row_counts = row_ptr[1:] - row_ptr[:-1]
            nnz = int(row_ptr[-1])
            row_idx = xp.searchsorted(row_ptr, xp.arange(nnz, dtype=row_ptr.dtype), side='right') - 1

            keep = (old_to_new_row[row_idx] >= 0) & (old_to_new_col[colinds] >= 0)

            new_values = values[keep]
            new_row_idx = old_to_new_row[row_idx[keep]]
            new_colinds = old_to_new_col[colinds[keep]].astype(cp.uint32 if on_gpu else np.uint32)

            # 5. Rebuild row_ptr from the filtered row indices (vectorized)
            new_row_ptr = xp.zeros(new_NT + 1, dtype=xp.int64)
            counts = xp.bincount(new_row_idx, minlength=new_NT).astype(xp.int64)
            new_row_ptr[1:] = xp.cumsum(counts)

            new_total_nnz = int(new_row_ptr[-1])

            # 6. Swap the public dims and install the new arrays
            self.T, self.Z, self.X = new_T, new_Z, new_X
            self.total_nnz = new_total_nnz

            if on_gpu:
                self.values_gpu = cp.ascontiguousarray(new_values)
                self.col_ind_gpu = cp.ascontiguousarray(new_colinds)
                self.row_ptr_gpu = cp.ascontiguousarray(new_row_ptr)
                self.row_ptr = cp.asnumpy(new_row_ptr)
                self.h_values = None
                self.h_col_ind = None
                self.scipy_csr = None
                del values, colinds, row_ptr
                self._release_pool()
            else:
                self.h_values = np.ascontiguousarray(new_values)
                self.h_col_ind = np.ascontiguousarray(new_colinds)
                self.row_ptr = np.ascontiguousarray(new_row_ptr)
                self.values_gpu = None
                self.col_ind_gpu = None
                self.row_ptr_gpu = None
                from scipy.sparse import csr_matrix
                self.scipy_csr = csr_matrix(
                    (self.h_values, self.h_col_ind, self.row_ptr),
                    shape=(int(self.N * self.T), int(self.Z * self.X))
                )
                self.device = 'cpu'

            self.norm_factor_inv = None
            self.norm_factor_inv_gpu = None

        if recompute_norm:
            self.compute_norm_factor()
        if show_logs:
            print(f"[AOT-biomaps] CSR physical truncation: T {old_T}->{self.T}, "
                f"Z {old_Z}->{self.Z}, X {old_X}->{self.X}, nnz {new_total_nnz}")

    def virtual_truncate(self, time_range=None, time_decimate=1, space_range=None, field_indices=None, show_logs=True, verbose=None):
        """
        Virtual truncation: A stays untouched in memory, only active indices are stored.
        A_eff = phi_f . phi_t . A . phi_s^T is applied on the vectors inside the projections.

        phi_f: field selection (N_full -> N_eff) via `field_indices` (list of indices).
        """
        if verbose is not None:
            show_logs = verbose  # deprecated alias, kept for backward compatibility
        if self.row_ptr_gpu is None and self.row_ptr is None:
            raise ValueError("[AOT-biomaps] CSR matrix not loaded.")

        # Save the full dims once (idempotent over repeated calls)
        if not hasattr(self, "_full_T"):
            self._full_N, self._full_T = self.N, self.T
            self._full_Z, self._full_X = self.Z, self.X

        # --- Field selection (phi_f) ---
        if field_indices is None:
            field_indices = np.arange(self._full_N)
        field_indices = np.asarray(field_indices, dtype=np.int64)
        if field_indices.size == 0:
            raise ValueError("[AOT-biomaps] No field remaining.")
        if field_indices.max() >= self._full_N or field_indices.min() < 0:
            raise ValueError(f"[AOT-biomaps] field_indices out of range [0, {self._full_N}).")
        # Reject duplicate indices (keep order as given)
        if np.unique(field_indices).size != field_indices.size:
            raise ValueError("[AOT-biomaps] field_indices contains duplicates.")
        self._vf_field_indices = field_indices

        # --- Time mask ---
        time_mask = np.ones(self._full_T, dtype=bool)
        if time_decimate > 1:
            time_mask &= (np.arange(self._full_T) % time_decimate == 0)
        if time_range is not None:
            time_mask &= (np.arange(self._full_T) >= time_range[0]) & (np.arange(self._full_T) < time_range[1])
        if not time_mask.any():
            raise ValueError("[AOT-biomaps] No time samples remaining.")

        self._vt_time_mask = time_mask
        t_idx = np.flatnonzero(time_mask)  # active time indices

        # Active physical rows (row = n*T_full + t)
        # Ordering: field first, then time (consistent with row layout = n*T + t)
        # rows[f*T_eff + k] = field_indices[f] * T_full + t_idx[k]
        self._vt_active_rows = (field_indices[:, None] * self._full_T + t_idx[None, :]).ravel().astype(np.int32)

        # --- Space mask ---
        if space_range is not None:
            xs, xe = space_range.get("X", (0, self._full_X))
            zs, ze = space_range.get("Z", (0, self._full_Z))
            Zg, Xg = np.meshgrid(np.arange(zs, ze), np.arange(xs, xe), indexing='ij')
            self._vs_active_cols = (Zg * self._full_X + Xg).ravel().astype(np.int32)
            self._vs_box = (zs, ze, xs, xe)
        else:
            self._vs_active_cols = None
            self._vs_box = None

        # --- GPU index arrays ---
        if CUPY_AVAILABLE and check_gpu_available(self):
            with cp.cuda.Device(self.gpu_index):
                self._vt_active_rows_gpu = cp.asarray(self._vt_active_rows)
                self._vs_active_cols_gpu = (cp.asarray(self._vs_active_cols)
                                            if self._vs_active_cols is not None else None)

        # --- Swap the public dims to effective values (optimizers read these) ---
        self.N = int(field_indices.size)
        self.T = int(time_mask.sum())
        if self._vs_active_cols is not None:
            self.Z, self.X = ze - zs, xe - xs
        else:
            self.Z, self.X = self._full_Z, self._full_X

        if show_logs:
            print(f"[AOT-biomaps] Virtual truncation active: N {self._full_N} -> {self.N}, "
                f"T {self._full_T} -> {self.T}, "
                f"Z {self.Z}, X {self.X} (matrix data untouched)")

    def untruncate(self, show_logs=True, verbose=None):
        """Cancel the virtual truncation. A is already in memory, nothing to reload."""
        if verbose is not None:
            show_logs = verbose  # deprecated alias, kept for backward compatibility
        self._vt_time_mask = None
        self._vt_active_rows = None
        self._vt_active_rows_gpu = None
        self._vs_active_cols = None
        self._vs_active_cols_gpu = None
        self._vf_field_indices = None
        if hasattr(self, "_full_T"):
            self.N, self.T = self._full_N, self._full_T
            self.Z, self.X = self._full_Z, self._full_X
            for a in ("_full_N", "_full_T", "_full_Z", "_full_X"): 
                delattr(self, a) 
        if show_logs:
            print("[AOT-biomaps] Virtual truncation removed. Full matrix active.")

    def _is_virtual_truncated(self):
        return getattr(self, "_vt_time_mask", None) is not None

    def crop_to_effective(self, image: np.ndarray) -> np.ndarray:
        """Crop a full-size (Z_full, X_full) image to the effective geometry.
        Handles both virtual and physical spatial truncation."""
        Zf, Xf = image.shape

        # Virtual spatial truncation
        if self._is_virtual_truncated() and self._vs_box is not None:
            zs, ze, xs, xe = self._vs_box
            return image[zs:ze, xs:xe].copy()

        # Physical spatial truncation
        pb = getattr(self, "_phys_box", None)
        if pb is not None:
            if 'z' in pb:  # space_range crop
                (zs, ze), (xs, xe) = pb['z'], pb['x']
                return image[zs:ze, xs:xe].copy()
            # space_decimate
            d = pb['dec']
            return image[::d.get("Z", 1), ::d.get("X", 1)].copy()

        # Sanity check: full case, shapes must already match
        if (Zf, Xf) != (self.Z, self.X):
            raise ValueError(
                f"[AOT-biomaps] Image shape {(Zf, Xf)} matches neither the full "
                f"geometry nor the effective one {(self.Z, self.X)}.")
        return image

    def effective_extent(self, Xrange, Zrange):
        """
        Return the imshow extent [x0, x1, z1, z0] (same units as Xrange/Zrange)
        for the effective (virtually or physically spatially truncated) geometry.
        """
        x0f, x1f = Xrange[0], Xrange[1]
        z0f, z1f = Zrange[0], Zrange[1]

        # Virtual spatial truncation
        if self._is_virtual_truncated() and getattr(self, '_vs_box', None) is not None:
            zs, ze, xs, xe = self._vs_box
            Zf, Xf = self._full_Z, self._full_X
            dx = (x1f - x0f) / Xf
            dz = (z1f - z0f) / Zf
            return [x0f + xs * dx, x0f + xe * dx,
                    z0f + ze * dz, z0f + zs * dz]

        # Physical spatial truncation
        pb = getattr(self, '_phys_box', None)
        if pb is not None:
            if 'z' in pb:  # space_range crop
                (zs, ze), (xs, xe) = pb['z'], pb['x']
                Zf, Xf = pb['Zf'], pb['Xf']
                dx = (x1f - x0f) / Xf
                dz = (z1f - z0f) / Zf
                return [x0f + xs * dx, x0f + xe * dx,
                        z0f + ze * dz, z0f + zs * dz]
            # space_decimate: same physical extent (subsampled grid)
            return [x0f, x1f, z1f, z0f]

        # No spatial truncation: full extent
        return [x0f, x1f, z1f, z0f]

    def _transfer_gpu(self, arr, target_dtype):
        """Transfert CPU->GPU sans copie superflue si le dtype est déjà correct."""
        g = cp.asarray(arr)
        if g.dtype != target_dtype:
            g = g.astype(target_dtype)
        return g

    def to_gpu(self, gpu_index=0):
        """
        Transfer the CSR matrix from CPU RAM to GPU VRAM (reversible with to_cpu).
        Refuses if the matrix currently lives on another GPU: call to_cpu() first (explicit two-step, avoids silent multi-GPU residency bugs).
        """
        if self.values_gpu is not None:
            if self.gpu_index == gpu_index:
                return  # already on the requested GPU
            raise RuntimeError(f"[AOT-biomaps] Matrix currently lives on gpu:{self.gpu_index}. Call to_cpu() first, then to_gpu({gpu_index}) to move it explicitly.")
        if self.h_values is None:
            raise RuntimeError("[AOT-biomaps] CSR matrix not allocated on CPU, cannot transfer to GPU.")
        self.gpu_index = gpu_index
        self.device = f'gpu:{self.gpu_index}'
        self.load_module()  # compile/load AOT_biomaps_kernels if not already loaded
        cp_dtype = self._get_cp_dtype()
        with cp.cuda.Device(self.gpu_index):
            # Force the exact dtypes expected by the CUDA kernels.
            # _transfer_gpu avoids the extra .astype() copy when the dtype
            # already matches, and _release_pool() between big transfers
            # returns the pool blocks of freed temporaries to the driver.
            self.values_gpu = self._transfer_gpu(self.h_values, cp_dtype)
            self._release_pool()
            self.col_ind_gpu = self._transfer_gpu(self.h_col_ind, cp.uint32)
            self._release_pool()
            self.row_ptr_gpu = self._transfer_gpu(self.row_ptr, cp.int64)
            if self.norm_factor_inv is not None:
                self.norm_factor_inv_gpu = cp.asarray(self.norm_factor_inv)
            # Release the CPU copies (single residence on GPU)
            self.h_values, self.h_col_ind = None, None
            self.scipy_csr = None
            self._release_pool()


    def to_cpu(self):
        """Transfer the CSR matrix from GPU VRAM to CPU RAM (reversible with to_gpu)."""
        if self.values_gpu is None:
            return  # already on CPU
        with cp.cuda.Device(self.gpu_index):
            self.h_values = cp.asnumpy(self.values_gpu)
            self.h_col_ind = cp.asnumpy(self.col_ind_gpu)
            # row_ptr is already on CPU after _allocate_gpu; retrieve it otherwise
            if self.row_ptr is None:
                self.row_ptr = cp.asnumpy(self.row_ptr_gpu)
            if self.norm_factor_inv_gpu is not None:
                self.norm_factor_inv = cp.asnumpy(self.norm_factor_inv_gpu)
        from scipy.sparse import csr_matrix
        self.scipy_csr = csr_matrix((self.h_values, self.h_col_ind, self.row_ptr),
                                    shape=(int(self.N * self.T), int(self.Z * self.X)))
        self._free_specific()
        self.device = 'cpu'

    def allocate_on_the_fly(
        self,
        generation_type: str = "envelope_squared",
        show_log: bool = False,
        backend: str = "python",
        keep_on_gpu: bool = False,
        checkpoint_dir: Optional[str] = None,
        checkpoint_every: int = 50,
        vram_fraction: float = 0.95,
        accumulate_max_bytes: Optional[int] = None,
        host_staging_fraction: float = 1.0 / 16.0,
    ):
        """
        Simulates the k-Wave fields on the fly, extracts the non-zero coefficients on GPU,
        saves a lightweight checkpoint every `checkpoint_every` fields,
        then assembles and normalizes the CSR matrix.

        Fields are produced by `experiment.stream_acoustic_fields`; the streaming
        memory parameters (`vram_fraction`, `accumulate_max_bytes`,
        `host_staging_fraction`) are forwarded to it unchanged.
        """
        if self.isComplexSMatrix:
            raise NotImplementedError("[AOT-biomaps] On-the-fly SMatrix is currently only supported for REAL matrices.")
        if not (CUPY_AVAILABLE and check_gpu_available(self)):
            raise RuntimeError("[AOT-biomaps] On-the-fly SMatrix generation requires a CUDA GPU and CuPy.")

        self.load_module()
        thr_rel = np.float32(self.relative_threshold)
        threads = 256

        count_kernel = self.sparse_mod.get_function("count_nnz_rows_kernel__REAL")
        csr_fill_kernel = self.sparse_mod.get_function("fill_kernel__CSR__REAL")

        N_patterns = len(self.experiment.patterns)
        self.N = N_patterns

        field_vals_list = [None] * N_patterns
        field_cols_list = [None] * N_patterns
        field_row_ptr_list = [None] * N_patterns
        start_index = 0

        # --- 1. Reload any existing checkpoint batches ---
        ckpt_folder = os.path.join(checkpoint_dir, "_ckpt_csr") if checkpoint_dir else None
        if ckpt_folder and os.path.isdir(ckpt_folder):
            ckpt_files = sorted([f for f in os.listdir(ckpt_folder) if f.startswith("batch_") and f.endswith(".npz")])
            for fname in ckpt_files:
                b_path = os.path.join(ckpt_folder, fname)
                try:
                    with np.load(b_path) as data:
                        b_start, b_end = map(int, data["range"])
                        if b_start != start_index:
                            break
                        if field_row_ptr_list[start_index] is None and start_index < N_patterns:
                            self.T, self.Z, self.X = map(int, data["shape_TZX"])

                        b_row_nnz = data["row_nnz"]
                        b_vals = data["vals"]
                        b_cols = data["cols"]

                        offset = 0
                        for n_idx in range(b_start, b_end):
                            r_nnz = b_row_nnz[(n_idx - b_start) * self.T : (n_idx - b_start + 1) * self.T]
                            r_ptr = np.zeros(self.T + 1, dtype=np.int64)
                            np.cumsum(r_nnz, dtype=np.int64, out=r_ptr[1:])
                            count_f = int(r_ptr[-1])

                            field_row_ptr_list[n_idx] = r_ptr
                            field_vals_list[n_idx] = b_vals[offset : offset + count_f]
                            field_cols_list[n_idx] = b_cols[offset : offset + count_f]
                            offset += count_f
                        start_index = b_end
                except Exception as e:
                    print(f"[AOT-biomaps] Warning: Ignoring corrupted checkpoint {fname} ({e})", flush=True)
                    break

            if start_index > 0:
                print(f"[AOT-biomaps] Checkpoint restored: {start_index}/{N_patterns} fields loaded from disk.", flush=True)

        if ckpt_folder:
            os.makedirs(ckpt_folder, exist_ok=True)

        # --- 2. On-the-fly simulation and thresholding of the remaining fields ---
        if start_index < N_patterns:
            stream_gen = self.experiment.stream_acoustic_fields(
                isGPU=True,
                GPUdevice=self.gpu_index,
                generation_type=generation_type,
                show_log=show_log,
                backend=backend,
                start_index=start_index,
                vram_fraction=vram_fraction,
                accumulate_max_bytes=accumulate_max_bytes,
                host_staging_fraction=host_staging_fraction,
            )

            row_nnz = None
            batch_start = start_index
            with cp.cuda.Device(self.gpu_index):
                for n_idx, field_3d in stream_gen:
                    if row_nnz is None:
                        self.T, self.Z, self.X = map(int, field_3d.shape)
                        row_nnz = np.zeros(self.N * self.T, dtype=np.int32)

                    T_cur = self.T
                    num_cols = self.Z * self.X
                    grid = ((T_cur + threads - 1) // threads, 1, 1)

                    dense_gpu = cp.ascontiguousarray(cp.asarray(field_3d, dtype=cp.float32).reshape(T_cur, num_cols))
                    row_nnz_f_gpu = cp.zeros(T_cur, dtype=cp.int32)

                    count_kernel(
                        grid=grid,
                        block=(threads, 1, 1),
                        args=[dense_gpu, row_nnz_f_gpu, np.int32(T_cur), np.int32(num_cols), thr_rel],
                    )

                    local_row_ptr_gpu = cp.zeros(T_cur + 1, dtype=cp.int64)
                    cp.cumsum(row_nnz_f_gpu, dtype=cp.int64, out=local_row_ptr_gpu[1:])
                    nnz_f = int(local_row_ptr_gpu[-1].get())

                    row_nnz_f_cpu = cp.asnumpy(row_nnz_f_gpu)
                    row_nnz[n_idx * T_cur : (n_idx + 1) * T_cur] = row_nnz_f_cpu
                    field_row_ptr_list[n_idx] = cp.asnumpy(local_row_ptr_gpu)

                    if nnz_f > 0:
                        cols_f_gpu = cp.empty(nnz_f, dtype=cp.uint32)
                        vals_f_gpu = cp.empty(nnz_f, dtype=cp.float32)

                        csr_fill_kernel(
                            grid=grid,
                            block=(threads, 1, 1),
                            args=[
                                dense_gpu,
                                local_row_ptr_gpu,
                                cols_f_gpu,
                                vals_f_gpu,
                                np.int32(T_cur),
                                np.int32(num_cols),
                                thr_rel,
                                np.int64(nnz_f),
                            ],
                        )
                        cp.cuda.Stream.null.synchronize()

                        field_vals_list[n_idx] = cp.asnumpy(vals_f_gpu)
                        field_cols_list[n_idx] = cp.asnumpy(cols_f_gpu)
                        del cols_f_gpu, vals_f_gpu
                    else:
                        field_vals_list[n_idx] = np.empty(0, dtype=np.float32)
                        field_cols_list[n_idx] = np.empty(0, dtype=np.uint32)

                    del dense_gpu, row_nnz_f_gpu, local_row_ptr_gpu

                    # Save a checkpoint batch every `checkpoint_every` fields
                    if ckpt_folder and ((n_idx + 1 - batch_start) >= checkpoint_every or (n_idx + 1) == N_patterns):
                        b_end = n_idx + 1
                        tmp_ckpt = os.path.join(ckpt_folder, f"batch_{batch_start:04d}_{b_end:04d}.tmp.npz")
                        fin_ckpt = os.path.join(ckpt_folder, f"batch_{batch_start:04d}_{b_end:04d}.npz")
                        np.savez(
                            tmp_ckpt,
                            range=np.array([batch_start, b_end], dtype=np.int32),
                            shape_TZX=np.array([self.T, self.Z, self.X], dtype=np.int32),
                            row_nnz=row_nnz[batch_start * T_cur : b_end * T_cur],
                            vals=np.concatenate(field_vals_list[batch_start:b_end]),
                            cols=np.concatenate(field_cols_list[batch_start:b_end]),
                        )
                        os.replace(tmp_ckpt, fin_ckpt)
                        batch_start = b_end

                self._release_pool()

        # --- 3. CSR assembly and normalization ---
        num_rows = int(self.N * self.T)
        num_cols = int(self.Z * self.X)

        self.row_ptr = np.zeros(num_rows + 1, dtype=np.int64)
        for n_idx in trange(self.N, desc="[AOT-biomaps] Assembling CSR SMatrix"):
            r_ptr = field_row_ptr_list[n_idx]
            counts = np.diff(r_ptr)
            self.row_ptr[n_idx * self.T + 1 : (n_idx + 1) * self.T + 1] = \
                self.row_ptr[n_idx * self.T] + np.cumsum(counts, dtype=np.int64)

        self.total_nnz = int(self.row_ptr[-1])

        if self.total_nnz > 0:
            self.h_values = np.concatenate(field_vals_list).astype(self._get_dtype(), copy=False)
            self.h_col_ind = np.concatenate(field_cols_list).astype(np.uint32, copy=False)
        else:
            self.h_values = np.empty(0, dtype=self._get_dtype())
            self.h_col_ind = np.empty(0, dtype=np.uint32)

        # Release the per-field buffers
        field_vals_list = None
        field_cols_list = None
        field_row_ptr_list = None

        from scipy.sparse import csr_matrix
        self.scipy_csr = csr_matrix((self.h_values, self.h_col_ind, self.row_ptr),
                                    shape=(num_rows, num_cols))

        # Normalize by the global max and recompute the column norm factors
        self.normalize_matrix()

        if keep_on_gpu:
            self.to_gpu(self.gpu_index)

        gc.collect()

    def rethreshold(self, relative_threshold=None, target_density=None, target_size_gb=None,
                    sample_rows=4096, max_sample_entries=30_000_000,
                    recompute_norm=True, save_path=None, show_logs=True):
        """
        Re-sparsify an already-built CSR matrix in place.

        Exactly ONE of the following targets must be provided:
            relative_threshold : float
                New per-row relative threshold (same semantics as at build time).
                Entries with |v| <= threshold * row_max(|v|) are dropped.
            target_density : float
                Desired final density in PERCENT (e.g. 2.0 for 2%).
            target_size_gb : float
                Desired final size in GB (values + colinds).
                The per-row threshold is calibrated automatically by sampling.

        Processing stays on whatever device currently holds the matrix (GPU or CPU).
        Peak memory = old + new arrays on that device; a pre-flight check on GPU
        refuses to start if the pair cannot fit in free VRAM.
        """
        targets = [relative_threshold, target_density, target_size_gb]
        n_given = sum(t is not None for t in targets)
        if n_given != 1:
            raise ValueError("[AOT-biomaps] rethreshold: provide exactly one of "
                             "relative_threshold, target_density, target_size_gb.")

        on_gpu = (self.values_gpu is not None) and CUPY_AVAILABLE and check_gpu_available(self)
        if self.h_values is None and self.values_gpu is None:
            raise RuntimeError("[AOT-biomaps] rethreshold: no CSR matrix loaded.")

        xp = cp if on_gpu else np
        values = self.values_gpu if on_gpu else self.h_values
        colinds = self.col_ind_gpu if on_gpu else self.h_col_ind
        row_ptr = self.row_ptr_gpu if on_gpu else self.row_ptr

        virt = self._is_virtual_truncated()
        num_rows = int(self._full_N * self._full_T) if virt else int(self.N * self.T)
        num_cols = int(self._full_Z * self._full_X) if virt else int(self.Z * self.X)
        total_elements = num_rows * num_cols
        nnz = int(row_ptr[-1])

        if on_gpu:
            with cp.cuda.Device(self.gpu_index):
                # Pre-flight: the new matrix must fit ALONGSIDE the old one in VRAM.
                free_bytes, _total_bytes = cp.cuda.runtime.memGetInfo()
                old_gb = (values.nbytes + colinds.nbytes) / 1e9
                est_new_gb = target_size_gb if target_size_gb is not None else old_gb  # worst case
                if (est_new_gb + old_gb) > (free_bytes / 1e9):
                    raise RuntimeError(
                        f"[AOT-biomaps] rethreshold: peak VRAM would be ~{old_gb + est_new_gb:.1f} GB "
                        f"(old {old_gb:.1f} + new {est_new_gb:.1f}) but only {free_bytes/1e9:.1f} GB free. "
                        f"Move the matrix to CPU (to_cpu()) first, then re-threshold on a RAM-rich machine.")

        row_counts = row_ptr[1:] - row_ptr[:-1]
        abs_vals = xp.abs(values).astype(xp.float32)

        # Per-row max: entries of a row are contiguous in CSR, so a segmented
        # reduceat over the non-empty rows gives the exact row maxima.
        nonempty = row_counts > 0
        row_max = xp.zeros(num_rows, dtype=xp.float32)
        if int(xp.sum(nonempty)) > 0:
            starts_ne = row_ptr[:-1][nonempty].astype(xp.int64)
            try:
                row_max[nonempty] = xp.maximum.reduceat(abs_vals, starts_ne)
            except (AttributeError, TypeError, NotImplementedError):
                # Fallback (backend without reduceat): compute on host.
                row_max_np = np.zeros(num_rows, dtype=np.float32)
                ne_np = cp.asnumpy(nonempty) if on_gpu else np.asarray(nonempty)
                row_max_np[ne_np] = np.maximum.reduceat(
                    cp.asnumpy(abs_vals) if on_gpu else np.asarray(abs_vals),
                    np.asarray(cp.asnumpy(starts_ne) if on_gpu else starts_ne))
                row_max = cp.asarray(row_max_np) if on_gpu else row_max_np

        # Entry -> row index (CSR rows are contiguous)
        row_idx = xp.searchsorted(row_ptr, xp.arange(nnz, dtype=row_ptr.dtype), side='right') - 1

        # ------------------------------------------------------------------
        # Calibration (density / size targets only): sample random rows,
        # collect ratios |v|/row_max, invert the survival curve.
        # ------------------------------------------------------------------
        def _calibrate():
            rng = np.random.default_rng(0)
            ne_rows = np.flatnonzero(cp.asnumpy(row_counts) if on_gpu else np.asarray(row_counts))
            if ne_rows.size == 0:
                raise RuntimeError("[AOT-biomaps] rethreshold: all rows are empty.")
            n_sample = int(min(sample_rows, ne_rows.size))
            sampled = rng.choice(ne_rows, size=n_sample, replace=False)

            ratios = []
            sampled_nnz = 0
            for r in trange(n_sample, desc="[AOT-biomaps] rethreshold: sampling",
                            disable=not show_logs):
                s, e = int(row_ptr[r]), int(row_ptr[r + 1])
                v = abs_vals[s:e]
                if v.size == 0:
                    continue
                rm = float(cp.asnumpy(row_max[r])) if on_gpu else float(row_max[r])
                ratios.append((cp.asnumpy(v) if on_gpu else np.asarray(v)) / max(rm, 1e-30))
                sampled_nnz += int(v.size)

            ratios = np.concatenate(ratios) if ratios else np.zeros(0)
            if ratios.size > max_sample_entries:
                ratios = ratios[:: int(np.ceil(ratios.size / max_sample_entries))]
            ratios.sort()
            if ratios.size == 0:
                raise RuntimeError("[AOT-biomaps] rethreshold: sampled rows contain no entries.")

            est_nnz_total = (sampled_nnz / max(1, n_sample)) * num_rows
            if target_density is not None:
                nnz_target = (target_density / 100.0) * total_elements
            else:  # target_size_gb: 4B values + 4B colinds per entry
                nnz_target = (target_size_gb * 1e9) / 8.0

            keep_frac = np.clip(nnz_target / max(est_nnz_total, 1.0), 0.0, 1.0)
            idx = int(np.floor((1.0 - keep_frac) * ratios.size))
            idx = min(max(idx, 0), ratios.size - 1)
            thr_calibrated = float(min(ratios[idx], 0.999999))

            if show_logs:
                print(f"[AOT-biomaps] rethreshold: calibrated threshold = {thr_calibrated:.4g} "
                      f"(keep ~{keep_frac*100:.1f}% of ~{est_nnz_total/1e9:.2f}G nnz)")
            return thr_calibrated

        if relative_threshold is None:
            relative_threshold = _calibrate()
        _calibrate = None  # release the closure

        # ------------------------------------------------------------------
        # Apply the per-row threshold and rebuild the CSR arrays
        # ------------------------------------------------------------------
        with (cp.cuda.Device(self.gpu_index) if on_gpu else contextlib.nullcontext()):
            mask = abs_vals > (np.float32(relative_threshold) * row_max[row_idx])
            new_counts = xp.bincount(row_idx[mask], minlength=num_rows).astype(xp.int64)
            new_row_ptr = xp.zeros(num_rows + 1, dtype=xp.int64)
            xp.cumsum(new_counts, out=new_row_ptr[1:])
            new_total_nnz = int(new_row_ptr[-1])
            if new_total_nnz == 0:
                raise ValueError("[AOT-biomaps] rethreshold: threshold too aggressive, nothing survives.")

            new_values = values[mask]
            new_colinds = colinds[mask].astype(xp.uint32)
            if on_gpu:
                cp.cuda.Stream.null.synchronize()

        # Install in place
        if on_gpu:
            with cp.cuda.Device(self.gpu_index):
                self.values_gpu = cp.ascontiguousarray(new_values)
                self.col_ind_gpu = cp.ascontiguousarray(new_colinds)
                self.row_ptr_gpu = cp.ascontiguousarray(new_row_ptr)
                self.row_ptr = cp.asnumpy(new_row_ptr)
                self.h_values = None
                self.h_col_ind = None
                self.scipy_csr = None
                self.norm_factor_inv_gpu = None
                self.norm_factor_inv = None
                self._release_pool()
        else:
            from scipy.sparse import csr_matrix
            self.h_values = np.ascontiguousarray(new_values)
            self.h_col_ind = np.ascontiguousarray(new_colinds)
            self.row_ptr = np.ascontiguousarray(new_row_ptr)
            self.values_gpu = None
            self.col_ind_gpu = None
            self.row_ptr_gpu = None
            self.scipy_csr = csr_matrix((self.h_values, self.h_col_ind, self.row_ptr),
                                        shape=(num_rows, num_cols))
            self.norm_factor_inv = None
            self.norm_factor_inv_gpu = None
            self.device = 'cpu'

        self.total_nnz = new_total_nnz

        if recompute_norm:
            self.compute_norm_factor()

        if show_logs:
            print(f"[AOT-biomaps] rethreshold: done. nnz {nnz} -> {new_total_nnz} "
                  f"(~{new_total_nnz*8/1e9:.2f} GB), density {100.0*new_total_nnz/total_elements:.2f}%")

        if save_path is not None:
            self._save_sparse_matrix(save_path)

        if on_gpu:
            with cp.cuda.Device(self.gpu_index):
                gc.collect()
                self._release_pool()
                cp.cuda.Stream.null.synchronize()

        return self.get_matrix_size()

    def get_dense_field(self, n, t=None, denormalize=True):
        """
        Extract the dense acoustic field image (Z, X) of pattern `n` from the SMatrix.

        Args:
            n : field/pattern index in [0, N).
            t : time sample in [0, T). If None, returns the time-integrated
                energy map sqrt(sum_t |field|^2) (better visual of the pattern).

        Returns:
            np.ndarray of shape (Z, X): the sparse-approximated acoustic field.
        """
        if self._is_virtual_truncated():
            raise RuntimeError("[AOT-biomaps] Call untruncate() before get_dense_field().")
        if not (0 <= n < self.N):
            raise ValueError(f"n must be in [0, {self.N}).")

        on_gpu = (self.values_gpu is not None) and CUPY_AVAILABLE and check_gpu_available(self)
        xp = cp if on_gpu else np
        num_rows = self.N * self.T

        if t is not None:
            if not (0 <= t < self.T):
                raise ValueError(f"t must be in [0, {self.T}).")
            e = xp.zeros(num_rows, dtype=xp.float32)
            e[n * self.T + t] = 1.0
            img = self.backward_projection(e)
            if self.isComplexSMatrix:
                img = img.conj()
        else:
            # Energy over time: accumulate |A^H e_t|^2 for each t of this field
            acc = None
            for tt in range(self.T):
                e = xp.zeros(num_rows, dtype=xp.float32)
                e[n * self.T + tt] = 1.0
                f = self.backward_projection(e)
                if self.isComplexSMatrix:
                    f = f.conj()

                term = xp.abs(f) ** 2
                if acc is None:
                    acc = xp.zeros_like(term, dtype=xp.float32)
                acc += term
            img = xp.sqrt(acc)

        if denormalize:
            img = img * getattr(self, "normalization_factor", 1.0)

        img_np = cp.asnumpy(img) if on_gpu else np.asarray(img)
        return img_np.reshape(self.Z, self.X)   # col index = z*X + x -> reshape (Z, X)