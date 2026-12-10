"""2D diffusion–advection transport, solved by the shared FiPy finite-volume engine.

This process delegates its numerics to :mod:`viva_fipy` (the genuine FiPy
finite-volume engine) rather than vendoring a hand-rolled explicit
finite-difference stencil. For each molecular field it assembles the standard

    ∂c/∂t = D ∇²c − u·∇c

as ``TransientTerm() == DiffusionTerm(D) − PowerLawConvectionTerm(u)`` on a FiPy
``Grid2D`` (or a periodic grid where a periodic boundary is requested), applying
the per-species / per-side boundary conditions, and solves it with the engine's
direct LU solver via :func:`viva_fipy.solve_sweep`. Because the FiPy solve is
implicit it is unconditionally stable, so the former CFL sub-stepping is gone;
``max_dt`` still bounds the sub-step size for temporal accuracy.

Array convention (unchanged, and now consistent with the port shape):
  - each field has numpy shape (ny, nx) == (rows, cols)
  - x corresponds to columns (axis=1); FiPy facesLeft / facesRight
  - y corresponds to rows    (axis=0); FiPy facesBottom / facesTop
"""
import numpy as np
from process_bigraph import Process

from viva_fipy import fipy_classes, grid2d, lu_solver, solve_sweep


class DiffusionAdvection(Process):
    """
    Finite-volume diffusion–advection in 2D (ny, nx grid), delegated to viva-fipy.

    Multiple molecular fields are supported; each field gets its own diffusion
    coefficient, constant advection velocity (vx, vy), and boundary-condition
    spec. Boundary conditions are applied per species and per side (left / right
    / bottom / top) as one of: ``neumann`` / ``outflow`` (zero-flux, the FiPy
    natural BC), ``dirichlet`` (constrained face value), or ``periodic`` (a
    periodic mesh for that axis).

    The input/output port contract is a ``map`` of species-name → (ny, nx) field,
    and ``update`` returns the per-field delta (new − old), exactly as before.
    """

    config_schema = {
        # n_bins is (nx, ny): x_bins (columns) then y_bins (rows). The field
        # arrays carried on the ports are numpy-shaped (ny, nx) to match
        # (rows, cols); see field_shape below.
        'n_bins': 'tuple[integer{1},integer{1}]',
        'bounds': 'tuple[float{1.0},float{1.0}]',  # (xmax, ymax)

        'default_diffusion_rate': {'_type': 'float', '_default': 1e-1},
        'diffusion_coeffs': 'map[float]',
        'advection_coeffs': 'map[tuple[float,float]]',  # (vx, vy)

        # --- boundary conditions ---
        # You can set global defaults and override per species.
        #
        # Format:
        # boundary_conditions = {
        #   "default": {
        #      "x": {"type": "periodic"},                  # shorthand for left/right periodic
        #      "y": {"type": "neumann"},                   # shorthand for bottom/top neumann
        #      # OR explicitly:
        #      "left":   {"type": "dirichlet", "value": 1.0},
        #      "right":  {"type": "neumann"},
        #      "bottom": {"type": "dirichlet", "value": 0.0},
        #      "top":    {"type": "outflow"},
        #   },
        #   "glucose": {"left": {"type":"dirichlet","value":2.0}, "right":{"type":"neumann"}, ...},
        # }
        #
        'boundary_conditions': {'_type': 'map', '_default': {}},

        'max_dt': {'_type': 'float', '_default': 1e-1},
        'cfl_adv': {'_type': 'float', '_default': 0.5},
        'clip_negative': {'_type': 'boolean', '_default': True},
    }

    # -------------------------
    # Initialization
    # -------------------------
    def initialize(self, config):
        # grid geometry (config n_bins is (nx, ny))
        nx, ny = self.config['n_bins']
        xmax, ymax = self.config['bounds']
        self.nx = int(nx)  # columns (x)
        self.ny = int(ny)  # rows    (y)
        xmax = float(xmax)
        ymax = float(ymax)

        if self.nx <= 0 or self.ny <= 0:
            raise ValueError(f"n_bins must be positive, got (nx, ny)=({self.nx}, {self.ny})")
        if xmax <= 0.0 or ymax <= 0.0:
            raise ValueError(f"bounds must be positive, got (xmax, ymax)=({xmax}, {ymax})")

        # cell sizes (FiPy handles dx != dy, so non-square cells are allowed)
        self.dx = xmax / self.nx
        self.dy = ymax / self.ny

        # diffusion/advection coefficients
        self.D_default = float(self.config['default_diffusion_rate'])
        self.D_species = dict(self.config.get('diffusion_coeffs', {}))
        self.v_species = dict(self.config.get('advection_coeffs', {}))

        # stepping
        self.max_dt = float(self.config['max_dt'])
        self.cfl_adv = float(self.config['cfl_adv'])
        self.clip_negative = bool(self.config['clip_negative'])

        # numpy field shape is (ny, nx) == (rows, cols). The ports advertise this
        # same shape (fixes the transposed-port bug on non-square grids).
        self.field_shape = (self.ny, self.nx)

        # --- boundary condition specs ---
        bc_all = dict(self.config.get('boundary_conditions', {}) or {})
        self.bc_default = self._normalize_bc_spec(bc_all.get('default', {}))
        self.bc_species = {k: self._normalize_bc_spec(v) for k, v in bc_all.items() if k != 'default'}

        # sanity: periodic must be paired per axis
        self._validate_periodic_pairing(self.bc_default)
        for sp, spec in self.bc_species.items():
            self._validate_periodic_pairing(spec)

        # lazily-built per-species FiPy solves (mesh + variable + equation)
        self._solver = lu_solver()
        self._fipy = {}

    def _port_shape(self):
        # (ny, nx) == (rows, cols), matching the numpy field arrays. Computed
        # from config (not self.field_shape) so the ports are valid even before
        # initialize() runs. n_bins is (nx, ny).
        nx, ny = self.config['n_bins']
        return (int(ny), int(nx))

    def inputs(self):
        return {
            'fields': {
                '_type': 'map',
                '_value': {
                    '_type': 'positive_array',
                    '_shape': self._port_shape(),  # (ny, nx), matching the data
                    '_data': 'float',
                },
            }
        }

    def outputs(self):
        return {
            'fields': {
                '_type': 'map',
                '_value': {
                    '_type': 'positive_array',
                    '_shape': self._port_shape(),  # (ny, nx), matching the data
                    '_data': 'float',
                },
            }
        }

    # -------------------------
    # Main update
    # -------------------------
    def update(self, state, interval):
        fields_in = state['fields']
        updated = {}

        n_steps = max(1, int(np.ceil(float(interval) / self.max_dt))) if self.max_dt > 0 else 1
        dt = float(interval) / n_steps

        for species, field in fields_in.items():
            arr = np.asarray(field, dtype=float)
            if arr.shape != self.field_shape:
                raise ValueError(
                    f"Field '{species}' has shape {arr.shape}, expected {self.field_shape}")

            solve = self._fipy_for_species(species)
            cur = solve(arr, dt, n_steps)

            if self.clip_negative:
                cur = np.maximum(cur, 0.0)

            updated[species] = cur - arr  # delta

        return {'fields': updated}

    # -------------------------
    # Per-species FiPy solve (lazily built, cached)
    # -------------------------
    def _fipy_for_species(self, species):
        if species in self._fipy:
            return self._fipy[species]

        F = fipy_classes()
        D = float(self.D_species.get(species, self.D_default))
        vx, vy = self.v_species.get(species, (0.0, 0.0))
        vx = float(vx)
        vy = float(vy)
        bc = self._bc_for_species(species)

        px = bc['left']['type'].lower() == 'periodic'
        py = bc['bottom']['type'].lower() == 'periodic'
        mesh = self._build_mesh(px, py)

        c = F["CellVariable"](name=species, mesh=mesh, value=0.0, hasOld=True)

        # Dirichlet constraints on non-periodic sides; neumann/outflow are the
        # FiPy natural (zero-flux) BC and need no constraint.
        side_faces = {
            'left': mesh.facesLeft, 'right': mesh.facesRight,
            'bottom': mesh.facesBottom, 'top': mesh.facesTop,
        }
        for side, faces in side_faces.items():
            t = bc[side]['type'].lower()
            if t == 'dirichlet':
                c.constrain(float(bc[side].get('value', 0.0)), faces)

        u = F["FaceVariable"](mesh=mesh, rank=1, value=((vx,), (vy,)))
        eq = (F["TransientTerm"]()
              == F["DiffusionTerm"](coeff=D)
              - F["PowerLawConvectionTerm"](coeff=u))

        ny, nx = self.ny, self.nx

        def solve(arr, dt, n_steps):
            c.setValue(arr.ravel())  # (ny, nx) C-order == FiPy cell order (x fastest)
            for _ in range(n_steps):
                solve_sweep(eq, c, dt, solver=self._solver)
            return np.asarray(c.value, dtype=float).reshape((ny, nx))

        self._fipy[species] = solve
        return solve

    def _build_mesh(self, periodic_x, periodic_y):
        if periodic_x and periodic_y:
            from fipy import PeriodicGrid2D
            return PeriodicGrid2D(dx=self.dx, dy=self.dy, nx=self.nx, ny=self.ny)
        if periodic_x:
            from fipy import PeriodicGrid2DLeftRight
            return PeriodicGrid2DLeftRight(dx=self.dx, dy=self.dy, nx=self.nx, ny=self.ny)
        if periodic_y:
            from fipy import PeriodicGrid2DTopBottom
            return PeriodicGrid2DTopBottom(dx=self.dx, dy=self.dy, nx=self.nx, ny=self.ny)
        return grid2d(self.nx, self.ny, self.dx, self.dy)

    # -------------------------
    # Boundary conditions (specs)
    # -------------------------
    def _bc_for_species(self, species):
        spec = self.bc_species.get(species, {})
        # merge: species overrides default per key
        bc = dict(self.bc_default)
        bc.update(spec)
        return bc

    def _normalize_bc_spec(self, spec):
        """
        Normalize shorthand:
          - allow "x": {...} meaning left/right
          - allow "y": {...} meaning bottom/top
        Ensure keys exist for left/right/bottom/top.
        """
        spec = dict(spec or {})

        if 'x' in spec:
            spec.setdefault('left', spec['x'])
            spec.setdefault('right', spec['x'])
        if 'y' in spec:
            spec.setdefault('bottom', spec['y'])
            spec.setdefault('top', spec['y'])

        # default if missing: neumann (zero-gradient)
        for side in ('left', 'right', 'bottom', 'top'):
            spec.setdefault(side, {'type': 'neumann'})

        # ensure dict + type exists
        out = {}
        for side in ('left', 'right', 'bottom', 'top'):
            bc = spec[side]
            if isinstance(bc, str):
                bc = {'type': bc}
            bc = dict(bc)
            bc.setdefault('type', 'neumann')
            out[side] = bc
        return out

    def _validate_periodic_pairing(self, bc):
        # If either side is periodic, require both sides periodic for that axis.
        lx = bc['left'].get('type', '').lower()
        rx = bc['right'].get('type', '').lower()
        by = bc['bottom'].get('type', '').lower()
        ty = bc['top'].get('type', '').lower()

        if (lx == 'periodic') ^ (rx == 'periodic'):
            raise ValueError("Periodic BC in x must be set on BOTH left and right.")
        if (by == 'periodic') ^ (ty == 'periodic'):
            raise ValueError("Periodic BC in y must be set on BOTH bottom and top.")


# --- Process contract ---
DiffusionAdvection.description = (
    "Diffusion-advection transport: evolves each molecular field on the lattice by "
    "finite-volume diffusion plus advection (via the shared viva-fipy FiPy engine) "
    "at the configured coefficients and boundary conditions."
)
# Structured contract (summary + governing equation); see dfba.py for the convention.
DiffusionAdvection.contract = {
    "summary": "Advection–diffusion transport of the fields",
    "math": [r"\partial_t\phi = D\,\nabla^2\phi \;-\; \mathbf{u}\cdot\nabla\phi"],
    "symbols": {"φ": "field", "D": "diffusion coefficient", "u": "advection velocity"},
}
