"""
pillar_cell.py
==============

General model of a nematic liquid-crystal cell with an array of micropillars,
compatible with dtmm (IJSComplexMatter/dtmm) and dtmm2 (andrej5elin/dtmm2).

    top medium        (e.g. water, air, cover glass)      top_material
    ------------------ top surface anchoring ------------  top_anchoring
    LC  |pillar|  LC  |pillar|  LC                         lc
        |      |      |      |    pillar walls/tops        pillar_anchoring
    ------------------ wafer surface anchoring ----------  bottom_anchoring
    wafer / substrate                                      substrate_material

Everything is substitutable:
* materials (lcmaterials.py): presets ("silicon", "water", "bk7", "5CB", ...),
  files (.json, refractiveindex.info-style .csv/.txt), numbers, dicts, or
  objects with n()/no()/ne() methods;
* anchoring of each surface: "homeotropic", "planar" (uniform, with azimuth)
  or "degenerate" (degenerate planar), each with optional pretilt;
* geometry: hexagonal, square or custom pillar positions, pillar diameter,
  height, pitch, LC thickness (an LC over-layer above the pillars is allowed).

Model levels
------------
1. In-plane (top-projection) director: 2D Landau-de Gennes Q-tensor relaxation
   (F = s^4 - 2 s0^2 s^2 + 1/2 xi^2 |grad Q|^2 - H.Q) with strong anchoring on
   the pillar walls (radial for homeotropic walls, tangential for planar walls),
   an optional aligning field H from uniformly-planar surfaces, started from an
   analytic multi-defect Ansatz w = e^{i phi0} prod ((z - z_j)/eps_j)^(k_j + i mu_j)
   (Copar & Kos, Soft Matter 20, 6894 (2024)).  Needed only when at least one
   horizontal surface is planar; with homeotropic top and bottom the director
   is vertical.
2. Elastic dipoles: each pillar (+1) may carry a -1 defect; its angular
   position theta (from 12 o'clock, clockwise), the pillar "signature" and the
   occupancy (0, 1, 2) are the state.  A modified XY model
   U = J sum (theta_i - theta_j)^2 - A sum cos(m theta_i) - h sum cos(theta_i - theta_flow)
   with flow protocols (droplet sliding, impact, erase by N-I-N quench).
3. 3D director: one-constant interpolation of the tilt between the anchoring
   tilts of the bottom (or pillar top) and the top surface, azimuth from the
   2D field, plus a linear twist if both surfaces are uniformly planar.
4. Optics:
   * to_optical_data(): dtmm/dtmm2 optical data, a list of blocks
     (thickness [pixels], epsv (NZ, NY, NX, 3), epsa (NZ, NY, NX, 3)), with
     complex epsv for absorbing media (Si, metals), ready for
     dtmm.transfer_field / dtmm2 solvers;
   * to_dtmm_director(): director (length = S^2, dtmm convention) + masks for
     dtmm.data.director2data;
   * column_block() / column_response(): one pixel column as 1D data for
     dtmm2.tmm, and an exact built-in Berreman 4x4 reflection/transmission;
   * pom_image(): fast Jones-calculus polarising-microscope image
     (reflection on the wafer or transmission).

Units: lengths in um, wavelengths and dtmm pixel sizes in nm, angles in
degrees in constructor arguments, radians internally.

Example (Kara et al., Nat. Phys. 21, 1404 (2025))::

    cell = PillarCell(lc="5CB", pillar_material="silicon", substrate_material="silicon",
                      top_material="water", pillar_anchoring="homeotropic",
                      bottom_anchoring="homeotropic", top_anchoring="degenerate")
    cell.set_uniform(6); cell.relax_q()
    out = cell.to_optical_data(wavelength=550, nz=30)
    # dtmm:  field_out = dtmm.transfer_field(field_in, out.optical_data, nin=out.nin, nout=out.nout, ...)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

from lcmaterials import IsotropicMaterial, LCMaterial, get_lc, get_material, uniaxial_eigenvalues

__all__ = ["PillarCell", "Anchoring", "OpticalExport", "IsotropicMaterial", "LCMaterial",
           "get_lc", "get_material", "berreman_rt", "epsa_to_tensor", "wrap",
           "clock_to_angle", "angle_to_clock"]

TWO_PI = 2 * np.pi


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def wrap(a):
    """Wrap angles into (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(a), TWO_PI)


def clock_to_angle(hour):
    """Clock hour -> angle from 12 o'clock, clockwise (rad)."""
    return np.deg2rad(np.asarray(hour, dtype=float) * 30.0)


def angle_to_clock(theta):
    """Angle from 12 o'clock, clockwise -> clock hour in (0, 12]."""
    h = np.mod(np.rad2deg(np.asarray(theta)) / 30.0, 12.0)
    return np.where(np.isclose(h, 0.0) | np.isclose(h, 12.0), 12.0, h)


def _unit(theta):
    """Unit vector (x, y) of a clock-convention angle."""
    return np.stack([np.sin(theta), np.cos(theta)], axis=-1)


def epsa_to_tensor(epsv, epsa):
    """Full dielectric tensors (..., 3, 3) from dtmm (epsv, epsa) for uniaxial /
    isotropic data (yaw = 0): eps = e1 I + (e3 - e1) n n^T, n from (theta, phi)."""
    th, ph = epsa[..., 1], epsa[..., 2]
    n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    e1 = epsv[..., 0][..., None, None]
    e3 = epsv[..., 2][..., None, None]
    return e1 * np.eye(3) + (e3 - e1) * n[..., :, None] * n[..., None, :]


def _berreman_delta(eps, kx=0.0):
    e = eps
    e33 = e[..., 2, 2]
    D = np.zeros(e.shape[:-2] + (4, 4), dtype=complex)
    D[..., 0, 0] = -kx * e[..., 2, 0] / e33
    D[..., 0, 1] = 1 - kx**2 / e33
    D[..., 0, 2] = -kx * e[..., 2, 1] / e33
    D[..., 1, 0] = e[..., 0, 0] - e[..., 0, 2] * e[..., 2, 0] / e33
    D[..., 1, 1] = -kx * e[..., 0, 2] / e33
    D[..., 1, 2] = e[..., 0, 1] - e[..., 0, 2] * e[..., 2, 1] / e33
    D[..., 2, 3] = 1.0
    D[..., 3, 0] = e[..., 1, 0] - e[..., 1, 2] * e[..., 2, 0] / e33
    D[..., 3, 1] = -kx * e[..., 1, 2] / e33
    D[..., 3, 2] = e[..., 1, 1] - e[..., 1, 2] * e[..., 2, 1] / e33 - kx**2
    return D


def _iso_modes(n, kx=0.0):
    n = complex(n)
    kz = np.sqrt(n**2 - kx**2 + 0j)
    if kz.imag < 0 or (kz.imag == 0 and kz.real < 0):
        kz = -kz
    F = np.array([[kz / n, 0, kz / n, 0], [n, 0, -n, 0], [0, 1, 0, 1], [0, kz, 0, -kz]], complex)
    return F, kz


def berreman_rt(eps_layers, d_layers_nm, wavelength_nm, n_in, n_out, kx=0.0):
    """Exact Berreman 4x4 Jones transmission t, reflection r (p/s = x/y at normal
    incidence) and transmitted-flux factor for a stack of layers."""
    k0 = 2 * np.pi / wavelength_nm
    D = _berreman_delta(np.asarray(eps_layers, complex), kx)
    q, V = np.linalg.eig(D)
    P = V @ (np.exp(1j * k0 * np.asarray(d_layers_nm)[:, None] * q)[..., None] * np.linalg.inv(V))
    M = np.eye(4, dtype=complex)
    for Pi in P:
        M = Pi @ M
    Fin, kzi = _iso_modes(n_in, kx)
    Fout, kzo = _iso_modes(n_out, kx)
    G = np.linalg.solve(Fout, M @ Fin)
    r = -np.linalg.solve(G[2:, 2:], G[2:, :2])
    t = G[:2, :2] + G[:2, 2:] @ r
    return t, r, np.real(kzo) / np.real(kzi)


# ---------------------------------------------------------------------------
# anchoring
# ---------------------------------------------------------------------------
@dataclass
class Anchoring:
    """Surface anchoring.

    kind : "homeotropic" | "planar" (uniform, easy axis at `azimuth`) |
           "degenerate" (degenerate planar, any in-plane direction)
    azimuth : easy-axis azimuth in degrees from x (planar only)
    pretilt : degrees; for planar kinds the tilt out of the surface, for
              homeotropic the tilt away from the normal
    strength : dimensionless in-plane aligning strength of a uniformly planar
               surface in the 2D model (0 = none)
    """

    kind: str = "homeotropic"
    azimuth: float = 0.0
    pretilt: float = 0.0
    strength: float = 0.02

    KINDS = ("homeotropic", "planar", "degenerate")

    def __post_init__(self):
        self.kind = self.kind.lower()
        aliases = {"vertical": "homeotropic", "uniform": "planar", "rubbed": "planar",
                   "planar_degenerate": "degenerate", "degenerate_planar": "degenerate"}
        self.kind = aliases.get(self.kind, self.kind)
        if self.kind not in self.KINDS:
            raise ValueError(f"anchoring kind must be one of {self.KINDS}")

    @classmethod
    def parse(cls, x) -> "Anchoring":
        if isinstance(x, Anchoring):
            return x
        if isinstance(x, str):
            return cls(kind=x)
        if isinstance(x, dict):
            return cls(**x)
        raise TypeError(f"cannot interpret {x!r} as anchoring")

    @property
    def is_planar(self) -> bool:
        return self.kind in ("planar", "degenerate")

    @property
    def tilt(self) -> float:
        """Tilt of the director out of the surface plane (rad)."""
        if self.kind == "homeotropic":
            return np.pi / 2 - np.deg2rad(self.pretilt)
        return np.deg2rad(self.pretilt)


@dataclass
class OpticalExport:
    """Result of PillarCell.to_optical_data()."""

    optical_data: list          # [(thickness_px, epsv, epsa), ...] for dtmm / dtmm2
    pixelsize: float            # nm
    nin: float                  # isotropic medium on the illuminated side
    nout: float                 # isotropic medium on the far side
    shape: tuple                # (NY, NX)
    wavelength: float           # nm
    layers: list                # human-readable description of the blocks
    frame: str                  # coordinate frame of the arrays
    pixel_aspect: float = 1.0   # pixel height / width of the 2D grid

    def to_image_frame(self, image):
        """Bring an (NY, NX, ...) image computed from the optical data back to
        the sample (top-view) frame."""
        return np.flipud(image) if self.frame.startswith("rotated") else image


# ---------------------------------------------------------------------------
# the cell
# ---------------------------------------------------------------------------
@dataclass
class PillarCell:
    """Nematic LC cell with a micropillar array on a wafer (see module docstring).

    Geometry (um): pillar_diameter, pillar_height, pitch, lattice
    ("hexagonal" | "square"), n_cols, n_rows, positions (optional custom (N, 2)
    pillar centres), cell_thickness (LC thickness, default = pillar height).

    Materials: lc, pillar_material, substrate_material, top_material
    (anything accepted by lcmaterials.get_lc / get_material).

    Anchoring: pillar_anchoring (walls and tops), bottom_anchoring (wafer),
    top_anchoring (top interface) - Anchoring objects, strings or dicts.

    2D model: s0, xi (um, default pitch/20), grid_step (um, default xi/1.5),
    margin (um, free border, ignored if periodic), periodic (periodic box,
    needed for FFT-based dtmm propagation without edge artefacts),
    defect_distance (um, initial pillar-centre-to-defect distance).
    """

    # geometry
    pillar_diameter: float = 40.0
    pillar_height: float = 30.0
    pitch: float = 70.0
    lattice: str = "hexagonal"
    n_cols: int = 6
    n_rows: int = 6
    positions: Optional[Any] = None
    cell_thickness: Optional[float] = None
    # materials
    lc: Any = "5CB"
    pillar_material: Any = "silicon"
    substrate_material: Any = "silicon"
    top_material: Any = "water"
    # anchoring
    pillar_anchoring: Any = "homeotropic"
    bottom_anchoring: Any = "homeotropic"
    top_anchoring: Any = "degenerate"
    # 2D model
    s0: float = 0.75
    xi: Optional[float] = None
    grid_step: Optional[float] = None
    margin: Optional[float] = None
    periodic: bool = False
    defect_distance: Optional[float] = None

    def __post_init__(self):
        if self.lattice not in ("hexagonal", "square", "custom"):
            raise ValueError("lattice must be 'hexagonal', 'square' or 'custom'")
        if self.positions is not None:
            self.lattice = "custom"
            self.positions = np.asarray(self.positions, float).reshape(-1, 2)
            if self.periodic:
                raise ValueError("periodic=True needs a hexagonal or square lattice")
        if self.periodic and self.lattice == "hexagonal" and self.n_cols % 2:
            raise ValueError("a periodic hexagonal lattice needs an even n_cols")
        self.lc = get_lc(self.lc)
        self.pillar_material = get_material(self.pillar_material)
        self.substrate_material = get_material(self.substrate_material)
        self.top_material = get_material(self.top_material)
        self.pillar_anchoring = Anchoring.parse(self.pillar_anchoring)
        self.bottom_anchoring = Anchoring.parse(self.bottom_anchoring)
        self.top_anchoring = Anchoring.parse(self.top_anchoring)
        if self.cell_thickness is None:
            self.cell_thickness = self.pillar_height
        if self.xi is None:
            self.xi = self.pitch / 20.0
        if self.grid_step is None:
            self.grid_step = self.xi / 1.5
        if self.margin is None:
            self.margin = 0.0 if self.periodic else 0.5 * self.pitch
        if self.defect_distance is None:
            self.defect_distance = self.radius + 0.3 * self.spacing
        n = self.n_pillars
        self.theta = np.zeros(n)
        self.signature = np.ones(n, dtype=int)
        self.occupancy = np.ones(n, dtype=int) if self.has_inplane else np.zeros(n, dtype=int)
        self.Q = None
        self._layout()

    # -------------------------------------------------------------- presets
    @classmethod
    def kara2025(cls, **kw) -> "PillarCell":
        """Kara et al., Nat. Phys. 21, 1404 (2025): 5CB in DMOAP-treated Si
        micropillars (40/30/70 um, hexagonal) on Si, water on top."""
        base = dict(lc="5CB", pillar_material="silicon", substrate_material="silicon",
                    top_material="water", pillar_anchoring="homeotropic",
                    bottom_anchoring="homeotropic", top_anchoring="degenerate",
                    pillar_diameter=40.0, pillar_height=30.0, pitch=70.0, lattice="hexagonal")
        base.update(kw)
        return cls(**base)

    # -------------------------------------------------------------- geometry
    @property
    def radius(self) -> float:
        return 0.5 * self.pillar_diameter

    @property
    def spacing(self) -> float:
        return self.pitch - self.pillar_diameter

    @property
    def n_pillars(self) -> int:
        return len(self.positions) if self.lattice == "custom" else self.n_cols * self.n_rows

    @property
    def m_fold(self) -> int:
        return 4 if self.lattice == "square" else 6

    @property
    def has_inplane(self) -> bool:
        """True if an in-plane (2D) director field exists (a planar surface)."""
        return self.top_anchoring.is_planar or self.bottom_anchoring.is_planar

    @property
    def box(self):
        a = self.pitch
        if self.lattice == "hexagonal":
            return self.n_cols * a * np.sqrt(3) / 2, self.n_rows * a
        if self.lattice == "square":
            return self.n_cols * a, self.n_rows * a
        p = self.positions
        return np.ptp(p[:, 0]) + a, np.ptp(p[:, 1]) + a

    def _lattice_points(self):
        a = self.pitch
        if self.lattice == "custom":
            p = self.positions - self.positions.min(0)
            return p
        c, r = np.meshgrid(np.arange(self.n_cols), np.arange(self.n_rows), indexing="ij")
        c, r = c.ravel(), r.ravel()
        if self.lattice == "hexagonal":
            return np.stack([c * a * np.sqrt(3) / 2, r * a + (c % 2) * a / 2], -1)
        return np.stack([c * a, r * a], -1).astype(float)

    def _layout(self):
        p = self._lattice_points()
        h = self.grid_step
        if self.periodic:
            Lx, Ly = self.box
            nx, ny = max(int(round(Lx / h)), 8), max(int(round(Ly / h)), 8)
            hx, hy = Lx / nx, Ly / ny
            off = np.array([0.5 * Lx / self.n_cols, 0.25 * self.pitch])
            self._pos = p + off
            self._x = (np.arange(nx) + 0.5) * hx
            self._y = (np.arange(ny) + 0.5) * hy
            self._L = np.array([Lx, Ly])
        else:
            self._pos = p + self.margin + self.radius
            Lx = self._pos[:, 0].max() + self.radius + self.margin
            Ly = self._pos[:, 1].max() + self.radius + self.margin
            self._x = np.arange(0, Lx + 1e-9, h)
            self._y = np.arange(0, Ly + 1e-9, h)
            hx = hy = h
            self._L = None
        self._hx, self._hy = hx, hy
        self._grid_cache = None

    def _build_grid(self):
        """Pillar mask, nearest pillar and wall angle on the grid (lazy; k-d tree)."""
        from scipy.spatial import cKDTree
        X, Y = np.meshgrid(self._x, self._y)
        pts = np.stack([X.ravel(), Y.ravel()], -1)
        if self.periodic:
            tree = cKDTree(np.mod(self._pos, self._L), boxsize=self._L)
            dist, idx = tree.query(np.mod(pts, self._L))
        else:
            dist, idx = cKDTree(self._pos).query(pts)
        nearest = idx.reshape(X.shape)
        mask = (dist <= self.radius).reshape(X.shape)
        dz = self._mi((X + 1j * Y) - (self._pos[nearest, 0] + 1j * self._pos[nearest, 1]))
        self._grid_cache = (mask, nearest, np.angle(dz))

    @property
    def _mask(self):
        if self._grid_cache is None:
            self._build_grid()
        return self._grid_cache[0]

    @property
    def _nearest(self):
        if self._grid_cache is None:
            self._build_grid()
        return self._grid_cache[1]

    @property
    def _wall_angle(self):
        if self._grid_cache is None:
            self._build_grid()
        return self._grid_cache[2]

    def pillar_positions(self) -> np.ndarray:
        """Pillar centres (N, 2) in grid coordinates (um)."""
        return self._pos.copy()

    def grid(self):
        """x (NX,), y (NY,), pillar mask (NY, NX), index of nearest pillar (NY, NX)."""
        return self._x, self._y, self._mask, self._nearest

    @property
    def shape(self):
        return (len(self._y), len(self._x))

    def _mi(self, dz):
        """Minimum-image complex displacement (periodic box)."""
        if not self.periodic:
            return dz
        Lx, Ly = self._L
        return (dz.real - Lx * np.round(dz.real / Lx)) + 1j * (dz.imag - Ly * np.round(dz.imag / Ly))

    def neighbor_pairs(self, periodic: Optional[bool] = None) -> np.ndarray:
        """Nearest-neighbour pairs (M, 2) (distance = pitch)."""
        periodic = self.periodic if periodic is None else periodic
        p = self._pos
        d = p[:, None, :] - p[None, :, :]
        if periodic and self.lattice != "custom":
            L = np.array(self.box)
            d -= L * np.round(d / L)
        dist = np.hypot(d[..., 0], d[..., 1])
        i, j = np.nonzero(np.triu(np.abs(dist - self.pitch) < 1e-3 * self.pitch, 1))
        return np.stack([i, j], -1)

    # ---------------------------------------------------------------- state
    def set_uniform(self, dipole_clock: float = 6.0, signature: int = 1):
        """All dipoles (defect -> pillar) pointing towards `dipole_clock`."""
        self.theta = np.full(self.n_pillars, float(wrap(clock_to_angle(dipole_clock) + np.pi)))
        self.signature = np.full(self.n_pillars, signature, dtype=int)
        self.occupancy = np.ones(self.n_pillars, dtype=int)
        return self

    def set_random(self, rng=None):
        self.theta = np.random.default_rng(rng).uniform(-np.pi, np.pi, self.n_pillars)
        return self

    def set_no_defects(self):
        """No companion defects (e.g. homeotropic top and bottom)."""
        self.occupancy = np.zeros(self.n_pillars, dtype=int)
        return self

    def dipole_angle(self):
        return wrap(self.theta + np.pi)

    def dipole_clock(self):
        return angle_to_clock(self.dipole_angle())

    def orientation_index(self):
        step = TWO_PI / self.m_fold
        return np.mod(np.round(self.dipole_angle() / step), self.m_fold).astype(int)

    def defect_positions(self):
        """(K, 2) positions of the -1 defects and the index of their pillar."""
        pos, owner = [], []
        for i in range(self.n_pillars):
            for k in range(int(self.occupancy[i])):
                th = self.theta[i] + k * np.pi
                pos.append(self._pos[i] + self.defect_distance * _unit(th))
                owner.append(i)
        pos = np.array(pos).reshape(-1, 2)
        if self.periodic and len(pos):
            pos = np.mod(pos, self._L)
        return pos, np.array(owner, dtype=int)

    # ------------------------------------------------- anchoring in 2D model
    @property
    def _wall_offset(self) -> float:
        """In-plane director offset on pillar walls: 0 radial, pi/2 tangential."""
        return 0.0 if self.pillar_anchoring.kind == "homeotropic" else np.pi / 2

    def aligning_field(self):
        """(Hu, Hv) from uniformly planar top/bottom surfaces."""
        H = np.zeros(2)
        for a in (self.top_anchoring, self.bottom_anchoring):
            if a.kind == "planar":
                al = np.deg2rad(a.azimuth)
                H += a.strength * self.s0 * np.array([np.cos(2 * al), np.sin(2 * al)])
        return H

    # ------------------------------------------------------------- Ansatz
    image_range: float = field(default=1.6, init=False, repr=False)
    taper: tuple = field(default=(2.0, 3.5), init=False, repr=False)

    def _sources(self, images=True):
        zp = self._pos @ np.array([1, 1j])
        zd, own = self.defect_positions()
        zd = zd @ np.array([1, 1j])
        z, k, owner = [zp, zd], [np.ones(len(zp)), -np.ones(len(zd))], [np.arange(len(zp)), own]
        if images and len(zd):
            R = self.radius
            dz = self._mi(zd[None, :] - zp[:, None])
            j, d = np.nonzero(np.abs(dz) < self.image_range * self.pitch)
            z += [zp[j] + R**2 / np.conj(dz[j, d]), zp[j]]
            k += [-np.ones(len(j)), np.ones(len(j))]
            owner += [own[d], own[d]]
        return np.concatenate(z), np.concatenate(k), np.concatenate(owner), zp

    def _phase(self, Z, phi0, images=True, mu=None):
        zs, ks, owner, zp = self._sources(images)
        r1, r2 = self.taper[0] * self.pitch, self.taper[1] * self.pitch
        if self.periodic:
            r2 = min(r2, 0.45 * self._L.min())
            r1 = min(r1, 0.6 * r2)
        phi = np.full(Z.shape, phi0, dtype=float)
        for i in range(len(zp)):
            sel = owner == i
            f = (ks[sel] * np.angle(self._mi(Z[..., None] - zs[sel]))).sum(-1)
            if abs(ks[sel].sum()) > 0.5:
                phi += f
            else:
                r = np.abs(self._mi(Z - zp[i]))
                g = 0.5 - 0.5 * np.cos(np.pi * np.clip((r2 - r) / (r2 - r1), 0, 1))
                phi += np.where(r < r1, f, g * wrap(f))
        if mu is not None:
            for j, z in enumerate(zp):
                r = np.maximum(np.abs(self._mi(Z - z)), 1e-9)
                phi += mu[j] * np.log(r / self.radius)
        return phi

    def spiral_charges(self, phi0, images=True, n_circle=48, regularization=0.05):
        """Spiral charges mu of the pillars: signed wall anchoring imposed on
        average around each pillar, sum(mu) = 0, weak regularisation."""
        zp = self._pos @ np.array([1, 1j])
        R, n = self.radius, len(zp)
        a = np.exp(1j * np.linspace(0, TWO_PI, n_circle, endpoint=False))
        Z = zp[:, None] + R * a[None, :]
        ph = self._phase(Z, phi0, images) - np.angle(Z - zp[:, None])
        psi = self._wall_offset + np.where(self.signature > 0, 0.0, np.pi)
        rhs = wrap(psi - np.angle(np.mean(np.exp(1j * ph), axis=1)))
        A = np.log(np.abs(self._mi(Z[:, :, None] - zp[None, None, :])) / R).mean(1)
        np.fill_diagonal(A, 0.0)
        M = np.vstack([A, 10.0 * np.ones((1, n)), np.sqrt(regularization) * np.eye(n)])
        mu, *_ = np.linalg.lstsq(M, np.concatenate([rhs, [0.0], np.zeros(n)]), rcond=None)
        return mu

    def default_phi0(self):
        H = self.aligning_field()
        if np.hypot(*H) > 0 and not np.any(self.occupancy):
            return 0.5 * np.arctan2(H[1], H[0])
        sel = self.occupancy > 0
        if np.any(sel):
            d = _unit(self.dipole_angle()[sel]).mean(0)
            if np.hypot(*d) > 1e-6:
                return np.arctan2(d[1], d[0])
        return 0.0

    def ansatz_director(self, phi0=None, images=True):
        """In-plane director angle (from +x) of the Ansatz, and mu."""
        phi0 = self.default_phi0() if phi0 is None else phi0
        Z = self._x[None, :] + 1j * self._y[:, None]
        mu = self.spiral_charges(phi0, images)
        return self._phase(Z, phi0, images, mu), mu

    # ------------------------------------------------- 2D LdG relaxation
    def relax_q(self, phi_init=None, pin_defects: Optional[float] = 1.5,
                maxiter: int = 4000, verbose: bool = False):
        """Relax the 2D Q tensor (u, v), s^2 = u^2 + v^2.

        pin_defects: radius (in xi) around each prescribed -1 defect held at
        the Ansatz values (keeps the dipole state); None = free relaxation.
        """
        if not self.has_inplane:
            raise RuntimeError("no planar surface: the director is vertical, nothing to relax")
        mask = self._mask
        if phi_init is None:
            phi_init, _ = self.ansatz_director()
        U = self.s0 * np.cos(2 * phi_init)
        V = self.s0 * np.sin(2 * phi_init)
        fixed = mask.copy()
        if pin_defects and np.any(self.occupancy):
            X, Y = np.meshgrid(self._x, self._y)
            Z = X + 1j * Y
            rp = pin_defects * self.xi
            for xd, yd in self.defect_positions()[0]:
                r = np.abs(self._mi(Z - (xd + 1j * yd)))
                core = r <= rp
                U[core] *= r[core] / rp
                V[core] *= r[core] / rp
                fixed |= core
        wa = self._wall_angle + self._wall_offset
        U[mask] = self.s0 * np.cos(2 * wa[mask])
        V[mask] = self.s0 * np.sin(2 * wa[mask])
        free = ~fixed
        lc = ~mask
        cx, cy = (self.xi / self._hx) ** 2, (self.xi / self._hy) ** 2
        s0sq = self.s0**2
        Hu, Hv = self.aligning_field()
        per = self.periodic

        def grad_term(F):
            if per:
                dx = np.roll(F, -1, 1) - F
                dy = np.roll(F, -1, 0) - F
                g = cx * (np.roll(dx, 1, 1) - dx) + cy * (np.roll(dy, 1, 0) - dy)
            else:
                dx, dy = np.diff(F, axis=1), np.diff(F, axis=0)
                g = np.zeros_like(F)
                g[:, :-1] -= cx * dx
                g[:, 1:] += cx * dx
                g[:-1, :] -= cy * dy
                g[1:, :] += cy * dy
            return g, 0.5 * (cx * np.sum(dx * dx) + cy * np.sum(dy * dy))

        n_free = free.sum()

        def fun(z):
            U[free], V[free] = z[:n_free], z[n_free:]
            s2 = U * U + V * V
            E = np.sum((s2 * s2 - 2 * s0sq * s2 - Hu * U - Hv * V)[lc])
            gu, eu = grad_term(U)
            gv, ev = grad_term(V)
            GU = 4 * (s2 - s0sq) * U - Hu + gu
            GV = 4 * (s2 - s0sq) * V - Hv + gv
            return E + eu + ev, np.concatenate([GU[free], GV[free]])

        res = minimize(fun, np.concatenate([U[free], V[free]]), jac=True, method="L-BFGS-B",
                       options={"maxiter": maxiter, "maxcor": 20, "gtol": 1e-7})
        if verbose:
            print(res.message, res.nit, res.fun)
        fun(res.x)
        self.Q = (U.copy(), V.copy())
        self.free_energy = res.fun * self._hx * self._hy
        return self.Q

    def director_angle(self):
        """In-plane director angle (mod pi) and scalar order s from Q."""
        if self.Q is None:
            raise RuntimeError("call relax_q() first")
        U, V = self.Q
        return 0.5 * np.arctan2(V, U), np.hypot(U, V)

    # ------------------------------------------------- defects & dipoles
    def find_defects(self):
        """(K, 3) array x, y, charge of the topological defects of Q."""
        U, V = self.Q
        chi = np.arctan2(V, U)
        if self.periodic:
            c00, c01 = chi, np.roll(chi, -1, 1)
            c11, c10 = np.roll(c01, -1, 0), np.roll(chi, -1, 0)
            m = ndimage.binary_dilation(self._mask, iterations=1, border_value=0)
            bad = m | np.roll(m, -1, 1) | np.roll(m, -1, 0) | np.roll(np.roll(m, -1, 0), -1, 1)
            xc = self._x + 0.5 * self._hx
            yc = self._y + 0.5 * self._hy
        else:
            c00, c01, c11, c10 = chi[:-1, :-1], chi[:-1, 1:], chi[1:, 1:], chi[1:, :-1]
            m = ndimage.binary_dilation(self._mask, iterations=1)
            bad = m[:-1, :-1] | m[1:, 1:] | m[1:, :-1] | m[:-1, 1:]
            xc = 0.5 * (self._x[1:] + self._x[:-1])
            yc = 0.5 * (self._y[1:] + self._y[:-1])
        w = np.round((wrap(c01 - c00) + wrap(c11 - c01) + wrap(c10 - c11) + wrap(c00 - c10))
                     / TWO_PI).astype(int)
        w[bad] = 0
        lab, n = ndimage.label(w != 0, structure=np.ones((3, 3)))
        out = []
        for k in range(1, n + 1):
            iy, ix = np.nonzero(lab == k)
            q = w[iy, ix].sum() / 2
            if q != 0:
                out.append((xc[ix].mean(), yc[iy].mean(), q))
        return np.array(out).reshape(-1, 3)

    def measure_dipoles(self, max_distance=None, update=True):
        """Assign defects to pillars: (theta, occupancy) from the relaxed field."""
        if max_distance is None:
            max_distance = 0.5 * self.pitch + 0.25 * self.spacing
        zp = self._pos @ np.array([1, 1j])
        defs = self.find_defects()
        net = np.zeros(self.n_pillars)
        qn = np.zeros(self.n_pillars)
        cen = np.zeros(self.n_pillars, complex)
        for xd, yd, q in defs:
            dz = self._mi((xd + 1j * yd) - zp)
            i = np.argmin(np.abs(dz))
            if abs(dz[i]) <= max_distance:
                net[i] += q
                if q < 0:
                    qn[i] += -q
                    cen[i] += -q * dz[i]
        occ = np.clip(np.rint(-net), 0, None).astype(int)
        theta = np.full(self.n_pillars, np.nan)
        has = (qn > 0) & (occ > 0)
        rel = cen[has] / qn[has]
        theta[has] = np.arctan2(rel.real, rel.imag)
        if update:
            self.theta[has] = theta[has]
            self.occupancy = np.minimum(occ, 2)
        return theta, occ

    # ------------------------------------------------- XY dipole model
    def xy_energy_and_torque(self, theta, A=0.5, J=1.0, h=0.0, theta_flow=None, pairs=None):
        if pairs is None:
            pairs = self.neighbor_pairs()
        i, j = pairs.T
        d = theta[i] - theta[j]
        m = self.m_fold
        E = J * np.sum(d * d) - A * np.sum(np.cos(m * theta))
        g = 2 * J * (np.bincount(i, d, len(theta)) - np.bincount(j, d, len(theta)))
        g += m * A * np.sin(m * theta)
        if theta_flow is not None and np.any(h):
            E -= np.sum(h * np.cos(theta - theta_flow))
            g += h * np.sin(theta - theta_flow)
        return E, -g

    def xy_relax(self, A=0.5, J=1.0, h=0.0, flow=None, dt=0.02, max_steps=20000, tol=1e-6,
                 noise=0.0, periodic=None, rng=None):
        """Overdamped XY dynamics.  flow: clock hour, per-pillar angles or
        callable(positions); dipoles prefer to point along the flow."""
        rng = np.random.default_rng(rng)
        if periodic is None:
            periodic = self.lattice != "custom"
        pairs = self.neighbor_pairs(periodic)
        th_flow = None
        if flow is not None and np.any(h):
            if callable(flow):
                fa = flow(self._pos)
            elif np.ndim(flow) == 0:
                fa = np.full(self.n_pillars, clock_to_angle(flow))
            else:
                fa = np.asarray(flow)
            th_flow = fa + np.pi
        theta = self.theta.astype(float).copy()
        for _ in range(max_steps):
            _, torque = self.xy_energy_and_torque(theta, A, J, h, th_flow, pairs)
            theta += dt * torque
            if noise:
                theta += np.sqrt(2 * noise * dt) * rng.standard_normal(theta.shape)
            elif np.max(np.abs(torque)) < tol:
                break
        self.theta = theta
        return self

    def _kick(self, jitter, rng):
        if jitter:
            self.theta = self.theta + np.random.default_rng(rng).normal(0, jitter, self.n_pillars)

    def erase(self, A=0.5, rng=None, **kw):
        """Heat to isotropic and cool (N-I-N): random dipoles + quench."""
        self.set_random(rng)
        self.signature[:] = 1
        self.occupancy[:] = 1
        return self.xy_relax(A=A, **kw)

    def slide_droplet(self, towards_clock, h=None, A=0.5, jitter=0.05, front=True,
                      droplet_radius=None, front_step=None, steps_per_front=200, **kw):
        """A droplet (radius droplet_radius, default lattice size) slides towards
        `towards_clock`; sideways rotation needs h > ~m A, reversal h > m^2 A
        (default h = 1.5 m^2 A).  Then the flow stops and the lattice relaxes."""
        if h is None:
            h = 1.5 * self.m_fold**2 * A
        kw.setdefault("periodic", False)
        self._kick(jitter, kw.get("rng"))
        if front:
            p = self._pos
            c0 = p.mean(0)
            L = np.ptp(p, axis=0).max() + self.pitch
            R = L if droplet_radius is None else droplet_radius
            step = 0.5 * self.pitch if front_step is None else front_step
            u = _unit(clock_to_angle(towards_clock))
            kw_f = {**kw, "max_steps": steps_per_front}
            for t in np.arange(0.0, 2 * R + L + step, step):
                under = np.hypot(*(p - (c0 - u * (R + L / 2) + u * t)).T) < R
                if under.any():
                    self.xy_relax(A=A, h=h * under, flow=towards_clock, **kw_f)
        else:
            self.xy_relax(A=A, h=h, flow=towards_clock, **kw)
        return self.xy_relax(A=A, h=0.0, **kw)

    def radial_flow(self, center=None, outward=True, h=None, A=0.5, jitter=0.05, **kw):
        """Droplet impact (outward) or suction (inward) around `center` (um)."""
        if h is None:
            h = 1.5 * self.m_fold**2 * A
        kw.setdefault("periodic", False)
        self._kick(jitter, kw.get("rng"))
        c = self._pos.mean(0) if center is None else np.asarray(center)

        def f(p):
            d = p - c
            return np.arctan2(d[:, 0], d[:, 1]) + (0 if outward else np.pi)

        self.xy_relax(A=A, h=h, flow=f, **kw)
        return self.xy_relax(A=A, h=0.0, **kw)

    def orientation_histogram(self):
        idx = self.orientation_index()[self.occupancy > 0]
        counts = np.bincount(idx, minlength=self.m_fold)
        hours = angle_to_clock(np.arange(self.m_fold) * TWO_PI / self.m_fold)
        return hours, counts / max(counts.sum(), 1)

    def occupancy_fractions(self):
        c = np.bincount(self.occupancy, minlength=3)[:3]
        return dict(vacancy=c[0] / c.sum(), single=c[1] / c.sum(), double=c[2] / c.sum())

    def cluster_sizes(self, periodic=None):
        idx = self.orientation_index()
        parent = np.arange(self.n_pillars)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        if periodic is None:
            periodic = self.lattice != "custom"
        for i, j in self.neighbor_pairs(periodic):
            if idx[i] == idx[j]:
                parent[find(i)] = find(j)
        roots = np.array([find(i) for i in range(self.n_pillars)])
        c = np.bincount(roots)
        return np.sort(c[c > 0])[::-1]

    # ------------------------------------------------- 3D director
    def _azimuth_2d(self):
        """In-plane azimuth (rad) and order S (0..1) on the grid."""
        if not self.has_inplane:
            return np.zeros(self.shape), np.ones(self.shape)
        if self.Q is None:
            self.relax_q()
        phi, s = self.director_angle()
        return phi, np.clip(s / self.s0, 0.0, 1.0)

    def _twist(self):
        t, b = self.top_anchoring, self.bottom_anchoring
        if t.kind == "planar" and b.kind == "planar":
            tw = np.deg2rad(t.azimuth - b.azimuth)
            return (tw + np.pi / 2) % np.pi - np.pi / 2
        return 0.0

    def sample(self, pixelsize: Optional[float] = None, region=None):
        """In-plane fields on an output grid.

        pixelsize : nm (default: the relaxation grid step).  The Q tensor is
            interpolated bilinearly, the pillar mask is recomputed exactly.
        region : (x0, x1, y0, y1) in um, crop (default: whole domain).
        Returns x (NX,), y (NY,), pillar mask, in-plane azimuth, order S.
        """
        if pixelsize is None and region is None:
            phi, S = self._azimuth_2d()
            return self._x, self._y, self._mask, phi, S
        h = self._hx if pixelsize is None else pixelsize * 1e-3
        if region is None:
            if self.periodic:
                region = (0.0, self._L[0], 0.0, self._L[1])
            else:
                region = (self._x[0], self._x[-1], self._y[0], self._y[-1])
        x0, x1, y0, y1 = region
        x = x0 + (np.arange(max(int(round((x1 - x0) / h)), 1)) + 0.5) * h
        y = y0 + (np.arange(max(int(round((y1 - y0) / h)), 1)) + 0.5) * h
        X, Y = np.meshgrid(x, y)
        from scipy.spatial import cKDTree
        pts = np.stack([X.ravel(), Y.ravel()], -1)
        if self.periodic:
            dist, _ = cKDTree(np.mod(self._pos, self._L), boxsize=self._L).query(np.mod(pts, self._L))
        else:
            dist, _ = cKDTree(self._pos).query(pts)
        mask = (dist <= self.radius).reshape(X.shape)
        if not self.has_inplane:
            return x, y, mask, np.zeros(X.shape), np.ones(X.shape)
        if self.Q is None:
            self.relax_q()
        ci = (Y - self._y[0]) / self._hy
        cj = (X - self._x[0]) / self._hx
        mode = "grid-wrap" if self.periodic else "nearest"
        U = ndimage.map_coordinates(self.Q[0], [ci, cj], order=1, mode=mode)
        V = ndimage.map_coordinates(self.Q[1], [ci, cj], order=1, mode=mode)
        return x, y, mask, 0.5 * np.arctan2(V, U), np.clip(np.hypot(U, V) / self.s0, 0, 1)

    def director_3d(self, nz: int = 20, pixelsize: Optional[float] = None, region=None):
        """Director on a (NZ, NY, NX) grid, layer 0 at the wafer.

        pixelsize (nm) / region (um) resample the lateral grid, see sample().
        Returns (n (NZ, NY, NX, 3) unit vectors, S (NY, NX), lc mask (NZ, NY, NX),
        pillar mask (NZ, NY, NX)).
        """
        d, hp = self.cell_thickness, min(self.pillar_height, self.cell_thickness)
        zc = (np.arange(nz) + 0.5) / nz * d
        _, _, mask, phi, S = self.sample(pixelsize, region)
        pillar3 = mask[None] & (zc[:, None, None] < hp)
        lc3 = ~pillar3
        tb, tt, tp = self.bottom_anchoring.tilt, self.top_anchoring.tilt, self.pillar_anchoring.tilt
        tilt_free = tb + (tt - tb) * zc / d
        if d > hp:
            tilt_top = tp + (tt - tp) * np.clip((zc - hp) / (d - hp), 0, 1)
        else:
            tilt_top = np.full(nz, tt)
        tilt = np.where(mask[None], tilt_top[:, None, None], tilt_free[:, None, None])
        az = phi[None] + self._twist() * (zc / d - 0.5)[:, None, None]
        if not self.has_inplane:
            az = np.zeros_like(az) + np.deg2rad(self.top_anchoring.azimuth)
        n = np.stack([np.cos(tilt) * np.cos(az), np.cos(tilt) * np.sin(az),
                      np.sin(tilt) * np.ones_like(az)], -1)
        n[pillar3] = 0.0
        return n, S, lc3, pillar3

    def to_dtmm_director(self, nz: int = 20, light_from: str = "top",
                         pixelsize: Optional[float] = None, region=None):
        """Director for dtmm.data.director2data (length = S^2 -> order S, dtmm
        convention) in the propagation frame, plus LC mask and keyword args.

        Usage:  director, mask, kw = cell.to_dtmm_director(30)
                block = dtmm.data.director2data(director, mask=mask, **kw(550))
        (kw is a function of wavelength giving no, ne, nhost = pillar index and
        the layer thickness in pixels).  Top medium and wafer must be added as
        extra blocks - to_optical_data() does all of this directly.
        """
        n, S, lc3, _ = self.director_3d(nz, pixelsize, region)
        n = n * (S**2)[None, :, :, None]
        n, lc3 = self._to_frame(n, lc3, light_from)
        px = self._hx * 1e3 if pixelsize is None else pixelsize

        def kw(wavelength):
            return dict(no=float(np.real(self.lc.n_o(wavelength))),
                        ne=float(np.real(self.lc.n_e(wavelength))),
                        nhost=float(np.real(self.pillar_material.n(wavelength))),
                        thickness=np.full(nz, self.cell_thickness * 1e3 / nz / px))
        return n, lc3, kw

    @staticmethod
    def _to_frame(n, mask, light_from):
        """Layer 0 = first layer met by the light.  For light from the top the
        sample is rotated by 180 deg about x (y -> -y, z -> -z), which keeps the
        frame right-handed (a plain z-flip would mirror twisted structures)."""
        if light_from == "bottom":
            return n, mask
        if light_from != "top":
            raise ValueError("light_from must be 'top' or 'bottom'")
        n = n[::-1, ::-1].copy()
        n[..., 1] *= -1
        n[..., 2] *= -1
        return n, mask[::-1, ::-1].copy()

    # ------------------------------------------------- optical data export
    def to_optical_data(self, wavelength: float = 550.0, nz: int = 20, pixelsize: Optional[float] = None,
                        region=None, light_from: str = "top", top_layer: float = 0.0,
                        substrate_layer: Optional[float] = None, order: bool = True,
                        complex_dtype: Optional[bool] = None) -> OpticalExport:
        """dtmm / dtmm2 optical data at one wavelength.

        wavelength : nm
        nz : LC sub-layers
        pixelsize : nm, lateral pixel size of the exported arrays; the in-plane
            field is resampled (default: the relaxation grid step, fine for
            the Jones/1D tools but too coarse for diffraction - for dtmm use
            pixelsize <~ wavelength / 2 and a `region` to limit the size)
        region : (x0, x1, y0, y1) um crop of the exported area
        light_from : "top" (reflection microscopy on the wafer) or "bottom"
        top_layer : um of top medium included as a block (0 -> use nin)
        substrate_layer : um of wafer included as a block; default for an
            absorbing wafer: ~6 absorption lengths, at most 5 um (Si: 5 um,
            Ag: ~0.08 um) so it is opaque; transparent wafer: 0 (-> nout)
        order : use the 2D order parameter S to reduce birefringence in defect cores

        Returns OpticalExport with .optical_data (list of (d, epsv, epsa) blocks,
        thickness in pixels), .nin, .nout, .pixelsize, .shape, .frame.
        """
        lam = float(wavelength)
        px = self._hx * 1e3 if pixelsize is None else float(pixelsize)
        nmax = float(np.max(np.real([self.lc.n_e(lam), self.top_material.n(lam)])))
        if px > lam / nmax:
            import warnings
            warnings.warn(f"pixelsize {px:.0f} nm > wavelength/n ({lam / nmax:.0f} nm): fine for "
                          "1D/Jones use, too coarse for diffractive dtmm propagation", stacklevel=2)
        n3, S, lc3, pillar3 = self.director_3d(nz, pixelsize, region)
        if lc3.size * 3 > 2e8:
            raise MemoryError(f"{lc3.shape} voxels is too large; use a coarser pixelsize, a "
                              "smaller region or fewer layers")
        S3 = np.broadcast_to(S if order else np.ones_like(S), lc3.shape)
        eo, ee = self.lc.n_o(lam) ** 2, self.lc.n_e(lam) ** 2
        ep = self.pillar_material.eps(lam)
        es, et = self.substrate_material.eps(lam), self.top_material.eps(lam)
        if complex_dtype is None:
            complex_dtype = any(np.iscomplexobj(v) for v in (eo, ee, ep, es, et))
        dt = complex if complex_dtype else float
        epsv = np.empty(lc3.shape + (3,), dt)
        epsv[lc3] = uniaxial_eigenvalues(S3[lc3], eo, ee)
        epsv[pillar3] = ep
        epsa = np.zeros(lc3.shape + (3,))
        nn = n3[lc3]
        epsa[lc3, 1] = np.arccos(np.clip(nn[:, 2], -1, 1))
        epsa[lc3, 2] = np.arctan2(nn[:, 1], nn[:, 0])
        # into the propagation frame (same transformation as the director)
        if light_from == "top":
            epsv = epsv[::-1, ::-1].copy()
            nvec = np.stack([np.sin(epsa[..., 1]) * np.cos(epsa[..., 2]),
                             np.sin(epsa[..., 1]) * np.sin(epsa[..., 2]),
                             np.cos(epsa[..., 1])], -1)[::-1, ::-1]
            nvec[..., 1:] *= -1
            epsa = np.zeros_like(epsa)
            epsa[..., 1] = np.arccos(np.clip(nvec[..., 2], -1, 1))
            epsa[..., 2] = np.arctan2(nvec[..., 1], nvec[..., 0])
            frame = "rotated 180 deg about x (y -> -y, z -> -z); layer 0 at the top"
        elif light_from == "bottom":
            frame = "sample frame; layer 0 at the wafer"
        else:
            raise ValueError("light_from must be 'top' or 'bottom'")
        shape = lc3.shape[1:]
        lc_block = (np.full(nz, self.cell_thickness * 1e3 / nz / px), epsv, epsa)

        def iso_block(eps, thick_um, name):
            ev = np.empty((1,) + shape + (3,), dt)
            ev[...] = eps
            return (np.array([thick_um * 1e3 / px]), ev, np.zeros((1,) + shape + (3,))), name

        if substrate_layer is None:
            k = float(np.imag(self.substrate_material.n(lam)))
            # ~6 absorption lengths (opaque, but no exponential overflow in
            # transfer matrices), at most 5 um; transparent wafer -> nout
            substrate_layer = min(5.0, 6 * lam * 1e-3 / (4 * np.pi * k)) if k > 0 else 0.0
        blocks, names = [], []
        first, last = ((self.top_material, top_layer, "top"), (self.substrate_material, substrate_layer, "substrate"))
        if light_from == "bottom":
            first, last = last, first
        if first[1] > 0:
            b, nm = iso_block(first[0].eps(lam), first[1], f"{first[2]} ({first[0].name}, {first[1]:g} um)")
            blocks.append(b)
            names.append(nm)
        blocks.append(lc_block)
        names.append(f"LC {self.lc.name} + pillars ({self.pillar_material.name}), "
                     f"{nz} x {self.cell_thickness / nz:.3g} um")
        if last[1] > 0:
            b, nm = iso_block(last[0].eps(lam), last[1], f"{last[2]} ({last[0].name}, {last[1]:g} um)")
            blocks.append(b)
            names.append(nm)
        nin = float(np.real(first[0].n(lam)))
        # medium beyond the last block; behind an included absorbing block the
        # field is ~0, so a neutral nout = 1 is used (avoids e.g. n = 0.12 for Ag)
        nout = 1.0 if (last[1] > 0 and last[0].is_absorbing(lam)) else float(np.real(last[0].n(lam)))
        aspect = self._hy / self._hx if (pixelsize is None and region is None) else 1.0
        return OpticalExport(blocks, px, nin, nout, shape, lam, names, frame, pixel_aspect=aspect)

    def column_block(self, ix: int, iy: int, wavelength: float = 550.0, nz: int = 20, **kw):
        """1D optical data (thickness_px (n,), epsv (n, 3), epsa (n, 3)) of the
        pixel column (ix, iy) in sample coordinates, all blocks concatenated,
        for dtmm2.tmm (kd = 2 pi / wavelength * thickness * pixelsize)."""
        out = self.to_optical_data(wavelength, nz, **kw)
        if out.frame.startswith("rotated"):
            iy = out.shape[0] - 1 - iy
        d = np.concatenate([b[0] for b in out.optical_data])
        ev = np.concatenate([np.broadcast_to(b[1], (len(b[0]),) + out.shape + (3,))[:, iy, ix]
                             for b in out.optical_data])
        ea = np.concatenate([np.broadcast_to(b[2], (len(b[0]),) + out.shape + (3,))[:, iy, ix]
                             for b in out.optical_data])
        return (d, ev, ea), out

    def column_response(self, ix: int, iy: int, wavelength: float = 550.0, nz: int = 40,
                        polarizer: float = 0.0, analyzer: Optional[float] = 90.0, **kw):
        """Exact Berreman 4x4 response of one pixel column (no diffraction).

        Semi-infinite media: the top medium on the illuminated side and the
        wafer on the far side (default; complex wafer index allowed).  With a
        finite, strongly absorbing substrate_layer the plain transfer matrix can
        lose precision for T (R stays accurate).  Returns dict(R, T, r, t) with R, T the analysed
        intensities (analyzer=None: total) and r, t the Jones matrices in the
        propagation frame (x, y' = -y for light from the top).
        """
        kw.setdefault("substrate_layer", 0.0)
        (d, ev, ea), out = self.column_block(ix, iy, wavelength, nz, **kw)
        eps = epsa_to_tensor(ev, ea)
        n_far = (self.substrate_material if kw.get("light_from", "top") == "top"
                 else self.top_material).n(wavelength)
        if kw["substrate_layer"] > 0:
            n_far = out.nout
        t, r, flux = berreman_rt(eps, d * out.pixelsize, wavelength, out.nin, n_far)
        P = np.array([np.cos(np.deg2rad(polarizer)), np.sin(np.deg2rad(polarizer))])
        if out.frame.startswith("rotated"):
            P[1] *= -1
        Et, Er = t @ P, r @ P
        if analyzer is None:
            R, T = np.sum(abs(Er) ** 2), flux * np.sum(abs(Et) ** 2)
        else:
            A = np.array([np.cos(np.deg2rad(analyzer)), np.sin(np.deg2rad(analyzer))])
            if out.frame.startswith("rotated"):
                A[1] *= -1  # analyser expressed in the propagation frame
            R, T = abs(A @ Er) ** 2, flux * abs(A @ Et) ** 2
        return dict(R=float(R), T=float(T), r=r, t=t)

    # ------------------------------------------------- quick POM image
    def pom_image(self, wavelengths=(610.0, 550.0, 465.0), mode: str = "auto",
                  polarizer: float = 0.0, analyzer: float = 90.0, nz: int = 30):
        """Fast crossed/parallel-polariser image (NY, NX, n_lambda), top view.
        mode: "reflection", "transmission" or "auto" (reflection if the wafer absorbs).

        Extended Jones calculus per pixel column (no diffraction, no multiple
        reflections): reflection = J^T r J with r the Fresnel coefficient at
        the wafer (LC column) or at the pillar top; transmission = J.
        Use dtmm with to_optical_data() for quantitative images.
        """
        if mode == "auto":  # reflection on absorbing/metal wafers, else transmission
            mode = "reflection" if self.substrate_material.is_absorbing(np.atleast_1d(wavelengths)[0]) \
                else "transmission"
        n3, S, lc3, pillar3 = self.director_3d(nz)
        dz = self.cell_thickness / nz
        Pv = np.array([np.cos(np.deg2rad(polarizer)), np.sin(np.deg2rad(polarizer))])
        Av = np.array([np.cos(np.deg2rad(analyzer)), np.sin(np.deg2rad(analyzer))])
        tilt = np.arcsin(np.clip(n3[..., 2], -1, 1))
        az = np.arctan2(n3[..., 1], n3[..., 0])
        out = []
        for lam in np.atleast_1d(wavelengths):
            ev = uniaxial_eigenvalues(S, np.real(self.lc.n_o(lam)) ** 2, np.real(self.lc.n_e(lam)) ** 2)
            no, ne = np.sqrt(ev[..., 0]), np.sqrt(ev[..., 2])
            k0 = 2 * np.pi / (lam * 1e-3)
            J = np.broadcast_to(np.eye(2, dtype=complex), self.shape + (2, 2)).copy()
            for k in range(nz):
                c, s = np.cos(az[k]), np.sin(az[k])
                neff = no * ne / np.sqrt(ne**2 * np.sin(tilt[k]) ** 2 + no**2 * np.cos(tilt[k]) ** 2)
                pe = np.where(lc3[k], np.exp(1j * k0 * dz * (neff - no)), 1.0)
                a = c * c * pe + s * s
                b = c * s * (pe - 1)
                d = s * s * pe + c * c
                Jk = np.stack([np.stack([a, b], -1), np.stack([b, d], -1)], -2)
                J = Jk @ J
            if mode == "reflection":
                n_lc = np.real(self.lc.n_o(lam))
                ns = self.substrate_material.n(lam)
                r_lc = (n_lc - ns) / (n_lc + ns)
                nt = np.real(self.top_material.n(lam))
                npil = self.pillar_material.n(lam)
                top_pillar = self._mask & (self.pillar_height >= self.cell_thickness)
                r_p = (nt - npil) / (nt + npil)
                r = np.where(top_pillar, r_p, r_lc)
                if self.pillar_height < self.cell_thickness:
                    n_p = (n_lc - npil) / (n_lc + npil)
                    r = np.where(self._mask, n_p, r)
                # J = J_up (wafer -> top); layers are symmetric so J_down = J^T
                M = J @ np.swapaxes(J, -1, -2) * r[..., None, None]
            elif mode == "transmission":  # light from the top through the wafer
                M = np.swapaxes(J, -1, -2)
            else:
                raise ValueError("mode must be 'reflection' or 'transmission'")
            out.append(np.abs(np.einsum("i,...ij,j->...", Av, M, Pv)) ** 2)
        return np.stack(out, -1)

    # ------------------------------------------------- plotting
    COLORS6 = ["#d62728", "#ff7f0e", "#bcbd22", "#2ca02c", "#1f77b4", "#9467bd"]

    def plot_lattice(self, ax=None, arrows=True):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        idx = self.orientation_index()
        cols = self.COLORS6 if self.m_fold == 6 else [self.COLORS6[k] for k in (0, 2, 3, 5)]
        for i, (x, y) in enumerate(self._pos):
            fc = "white" if self.occupancy[i] == 0 else cols[idx[i]]
            ax.add_patch(Circle((x, y), self.radius, fc=fc, ec="k", lw=0.5))
        if arrows and np.any(self.occupancy):
            ok = self.occupancy > 0
            d = _unit(self.dipole_angle()) * 0.8 * self.radius
            p = self._pos
            ax.quiver(p[ok, 0] - d[ok, 0] / 2, p[ok, 1] - d[ok, 1] / 2, d[ok, 0], d[ok, 1],
                      angles="xy", scale_units="xy", scale=1, width=0.004)
        ax.set_aspect("equal")
        ax.autoscale_view()
        return ax

    def plot_director(self, ax=None, every=4, image=None, show_defects=True):
        """Director lines over a POM image (default: reflection, crossed)."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        x, y = self._x, self._y
        img = self.pom_image() if image is None else image
        ax.imshow(img / max(img.max(), 1e-12), origin="lower", interpolation="nearest",
                  extent=(x[0] - self._hx / 2, x[-1] + self._hx / 2,
                          y[0] - self._hy / 2, y[-1] + self._hy / 2))
        if self.has_inplane and self.Q is not None:
            phi, _ = self.director_angle()
            X, Y = np.meshgrid(x, y)
            sl = (slice(None, None, every), slice(None, None, every))
            m = ~self._mask[sl]
            ax.quiver(X[sl][m], Y[sl][m], np.cos(phi[sl][m]), np.sin(phi[sl][m]),
                      headwidth=0, headlength=0, headaxislength=0, pivot="middle", color="w",
                      width=0.002, scale=1.2 / (every * self._hx), scale_units="xy")
            if show_defects:
                dfs = self.find_defects()
                for q, c in ((-1, "c"), (-0.5, "y"), (0.5, "m"), (1, "m")):
                    s = dfs[dfs[:, 2] == q]
                    ax.plot(s[:, 0], s[:, 1], "o", ms=4, mfc=c, mec="k", ls="")
        ax.set_aspect("equal")
        ax.set(xlabel="x (µm)", ylabel="y (µm)")
        return ax

    def summary(self) -> str:
        a = lambda an: an.kind + (f"@{an.azimuth:g}°" if an.kind == "planar" else "") + \
            (f", pretilt {an.pretilt:g}°" if an.pretilt else "")
        return "\n".join([
            f"PillarCell: {self.lattice} {self.n_pillars} pillars, d = {self.pillar_diameter:g} µm, "
            f"h = {self.pillar_height:g} µm, pitch = {self.pitch:g} µm, LC thickness {self.cell_thickness:g} µm"
            + (", periodic" if self.periodic else ""),
            f"  LC: {self.lc.name}   pillars: {self.pillar_material.name}   wafer: "
            f"{self.substrate_material.name}   top: {self.top_material.name}",
            f"  anchoring - pillars: {a(self.pillar_anchoring)}, wafer: {a(self.bottom_anchoring)}, "
            f"top: {a(self.top_anchoring)}",
            f"  grid {self.shape[1]} x {self.shape[0]}, step {self._hx:.3g} x {self._hy:.3g} µm, "
            f"xi = {self.xi:g} µm, in-plane field: {self.has_inplane}",
        ])
