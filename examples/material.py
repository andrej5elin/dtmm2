from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from __future__ import annotations

# ---- Material Data Class ----
@dataclass
class LCMaterial:
    """Nematic liquid-crystal material parameters.

    Refractive indices follow a three-term Cauchy model with wavelength in um:
        n(lambda) = A + B / lambda^2 + C / lambda^4
    """
    def __init__(self, 
        name: str = "generic",
        ne_cauchy: tuple = (1.70, 0., 0.),
        no_cauchy: tuple = (1.52, 0., 0.),
        F_constants: tuple = (6.4, 3., 10.),
        eps: tuple = (19., 6.7),
    ):
        self.name = name
        self._ne_cauchy = ne_cauchy
        self._no_cauchy = no_cauchy
        (self.K11, self.K22, self.K33) = F_constants
        (self.eps_par, self.eps_perp) = eps
        
    def ne(self, wavelength):
        lam = np.asarray(wavelength, dtype=float) * 1e-3
        A, B, C = self._ne_cauchy
        return A + B / lam**2 + C / lam**4
    
    def no(self, wavelength):
        lam = np.asarray(wavelength, dtype=float) * 1e-3
        A, B, C = self._no_cauchy
        return A + B / lam**2 + C / lam**4

    @property
    def delta_n(self, wavelength) -> np.ndarray:
        return self.ne(wavelength) - self.no(wavelength)
    
    @property
    def delta_eps(self) -> float:
        return self.eps_par - self.eps_perp
    
    # ---- Based on the paper with the pillars ----
    @classmethod
    def five_cb(cls) -> "LCMaterial":
        """5CB at ~25 C (Cauchy fit after Li & Wu; K and eps typical values)."""
        return cls(
            name="5CB",
            ne_cauchy=(1.6795, 0.0048, 0.0027),
            no_cauchy=(1.5187, 0.0016, 0.0011),
            K11=6.4, K22=3.0, K33=10.0,
            eps_par=19.5, eps_perp=6.7,
            gamma1=0.08,
        )

    @classmethod
    def e7(cls) -> "LCMaterial":
        """E7 at ~25 C (Cauchy fit after Li & Wu; K and eps typical values)."""
        return cls(
            name="E7",
            ne_cauchy=(1.6933, 0.0078, 0.0028),
            no_cauchy=(1.4994, 0.0070, 0.0004),
            K11=11.1, K22=6.5, K33=17.1,
            eps_par=19.0, eps_perp=5.2,
            gamma1=0.23,
        )

# ---- Helpers
def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], 
                     [s,  c]])

def _pol(angle_deg):
    rad = np.deg2rad(angle_deg)
    return np.array([np.cos(rad), np.sin(rad)])

def _kz(n, kx):
    """Normalised kz = sqrt(n^2 - kx^2), branch with Im >= 0 (decaying into +z)."""
    kz = np.sqrt(complex(n)**2 - kx**2 + 0j)
    if kz.imag < 0 or (kz.imag == 0 and kz.real < 0):
        kz = -kz
    return kz

def _iso_modes(n, kx):
    """Berreman field vectors psi = (Ex, Hy, Ey, -Hx) of isotropic plane waves.

    Columns: [p forward, s forward, p backward, s backward].  Normalised so
    that the time-averaged z-flux of a forward wave is proportional to Re(kz)
    (equal to cos(angle) * n for lossless media).
    """
    n = complex(n)
    kz = _kz(n, kx)
    return np.array(
        [
            [kz / n, 0, kz / n, 0],
            [   n,   0,   -n,   0],
            [   0,   1,    0,   1],
            [   0,  kz,    0, -kz],
        ], dtype=complex), kz

def _berreman_delta(eps, kz):
    """Berreman Delta matrices for an array of dielectric tensors (..., 3, 3)."""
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