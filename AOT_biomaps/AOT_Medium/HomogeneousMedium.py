import numpy as np
from scipy.ndimage import gaussian_filter
from AOT_biomaps.AOT_Medium._mainMedium import Medium

# Optional kwave imports
try:
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    KWAVE_AVAILABLE = True
except ImportError:
    KWAVE_AVAILABLE = False


class HomogeneousMedium(Medium):
    """
    Class representing a homogeneous medium for acoustic wave propagation.
    - The SIMULATION grid is defined by the acoustic parameters
      (dx_sim/dz_sim, Nx_sim/Nz_sim), which is finer than (or equal to)
      the saved grid (general.dx/dz).
    - The phantom is centered in X and starts at Z=0.
    - Background (outside the phantom) is filled with water or air.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def generate_medium(self):
        """
        Generate a homogeneous medium on the SIMULATION grid.
        """
        # 1. Simulation grid (fine resolution)
        dx = float(self.params.acoustic.get('dx_sim', self.params.general['dx']))
        dz = float(self.params.acoustic.get('dz_sim', self.params.general['dz']))
        Nx = int(self.params.acoustic.get('Nx_sim', self.params.general['Nx']))
        Nz = int(self.params.acoustic.get('Nz_sim', self.params.general['Nz']))

        # 2. Phantom dimensions (sub-domain)
        width = self.params.acoustic['medium'].get('width', self.params.general['Xrange'][1] - self.params.general['Xrange'][0])
        height = self.params.acoustic['medium'].get('height', self.params.general['Zrange'][1] - self.params.general['Zrange'][0])

        Px = int(np.round(width / dx))
        Pz = int(np.round(height / dz))

        # Security: ensure phantom doesn't exceed the simulation grid
        Px = min(Px, Nx)
        Pz = min(Pz, Nz)

        # 3. Positioning the phantom (centered in X, top in Z)
        x_start = (Nx - Px) // 2
        x_end = x_start + Px
        z_start = 0
        z_end = Pz

        bg_medium = self.params.acoustic['medium'].get('background_medium', 'water').lower()

        if bg_medium == 'air':
            bg_c = 343.0
            bg_rho = 1.2
            bg_BonA = 0.0
        elif bg_medium == 'water':
            bg_c = self.params.acoustic['medium']['c0']
            bg_rho = self.params.acoustic['medium']['density']
            bg_BonA = self.params.acoustic['medium'].get('BonA', 5.2)
        else:
            raise ValueError(f"[AOT-biomaps] Unsupported background medium: {bg_medium}. Supported options are 'air' and 'water'.")

        c_map = np.full((Nx, Nz), bg_c, dtype=np.float32)
        rho_map = np.full((Nx, Nz), bg_rho, dtype=np.float32)
        alpha_coeff_map = np.zeros((Nx, Nz), dtype=np.float32)
        BonA_map = np.zeros((Nx, Nz), dtype=np.float32)

        # 4. Fill the phantom background
        c_map[x_start:x_end, z_start:z_end] = self.params.acoustic['medium']['c0']
        rho_map[x_start:x_end, z_start:z_end] = self.params.acoustic['medium']['density']
        BonA_map = np.full((Nx, Nz), bg_BonA, dtype=np.float32)

        is_absorbing = self.params.acoustic['medium'].get('isAbsorbingMedium', False)

        if is_absorbing:
            alpha_coeff_map[x_start:x_end, z_start:z_end] = self.params.acoustic['medium'].get('alpha_coeff', 0.5)
            alpha_power = self.params.acoustic['medium'].get('alpha_power', 1.5)
            alpha_mode = None
        else:
            alpha_power = 1.5
            alpha_mode = 'no_absorption'

        # k-Wave's k-space solver is unstable at a sharp air/water discontinuity
        # (impedance contrast ~3700), which yields NaNs. Smooth the interface over
        # interface_smoothing grid points when requested (0 = hard interface).
        smooth_px = int(self.params.acoustic['medium'].get('interface_smoothing', 0))
        if smooth_px > 0:
            sigma = max(smooth_px, 1) / 2.0
            c_map = gaussian_filter(c_map, sigma=sigma, mode='nearest')
            rho_map = gaussian_filter(rho_map, sigma=sigma, mode='nearest')
            alpha_coeff_map = gaussian_filter(alpha_coeff_map, sigma=sigma, mode='nearest')
            BonA_map = gaussian_filter(BonA_map, sigma=sigma, mode='nearest')

        # 5. Store medium properties
        self.medium_properties = {
            'sound_speed': c_map,
            'density': rho_map,
            'alpha_coeff': alpha_coeff_map,
            'alpha_power': alpha_power,
            'alpha_mode': alpha_mode,
            'BonA': BonA_map,
            'absorbing': is_absorbing,
            'sound_speed_ref': self.params.acoustic['medium']['c0']
        }

        # 6. Initialize kWave objects (on the SIMULATION grid)
        if KWAVE_AVAILABLE:
            self.kmedium = kWaveMedium(
                sound_speed=c_map,
                density=rho_map,
                sound_speed_ref=self.params.acoustic['medium']['c0'],
                alpha_coeff=alpha_coeff_map,
                alpha_power=alpha_power,
                alpha_mode=alpha_mode,
                BonA=BonA_map,
                absorbing=is_absorbing,
                stokes=False
            )

            self.kgrid = kWaveGrid([Nx, Nz], [dx, dz])
            dt = 1 / self.params.acoustic['f_AQ']
            nt_assigned = getattr(self, 'Nt_reshaped', self.params.general.get('Nt'))
            self.kgrid.setTime(nt_assigned, dt)
        else:
            self.kmedium = None
            self.kgrid = None
            print("[AOT-biomaps] Warning: kWave is not available. Medium properties stored in medium_properties dictionary.")

        # 7. Save variables for later use (SIMULATION grid attributes)
        # c_mean is taken at the probe center (phantom top row), NOT at the grid
        # edge: with an air background the edge column is air and would give 343.
        self.c_mean = float(c_map[Nx // 2, 0])
        self.Nx_reshaped = Nx
        self.Nz_reshaped = Nz
        self.dx_reshaped = dx
        self.dz_reshaped = dz