"""
lcmaterials.py
==============

Optical (and LC elastic/dielectric) materials for cell models, with import
from files and conversion to the dielectric data used by dtmm / dtmm2.

Classes
-------
Dispersion          n(lambda): constant, Cauchy, Sellmeier, tabulated or any callable
IsotropicMaterial   glass, water, Si wafer, metal, polymer pillars, ...
LCMaterial          uniaxial liquid crystal: n_o, n_e, K11/K22/K33, eps_par/perp, ...

Loading
-------
get_material(x)   x = preset name ("silicon", "water", "bk7", ...), a file path
                  (.json or .csv/.txt), a number (constant index), a dict, or
                  an existing material.
                  A bare name that is not a preset is looked up as a file
                  in the folders of conf material_dirs (material.ini).
get_lc(x)         same for liquid crystals ("5CB", "E7", path, dict, or any
                  object with no(lambda) and ne(lambda) methods, e.g.
                  twisted_nematic.LCMaterial).

File formats
------------
JSON (isotropic)::

    {"type": "isotropic", "name": "Si",
     "n": {"model": "table", "wavelength_nm": [400, 500, 600],
           "n": [5.57, 4.30, 3.94], "k": [0.39, 0.07, 0.03]}}

JSON (liquid crystal)::

    {"type": "uniaxial", "name": "MyLC",
     "no": {"model": "cauchy", "coefficients": [1.50, 0.004, 0.0]},
     "ne": {"model": "cauchy", "coefficients": [1.70, 0.008, 0.0]},
     "K11": 10, "K22": 5, "K33": 15, "eps_par": 15, "eps_perp": 5}

CSV: whitespace- or comma-separated columns, optional header line.
  isotropic: wavelength, n [, k]        (refractiveindex.info export works)
  uniaxial:  wavelength, no, ne [, ko, ke]
  Wavelength unit is detected automatically (values < 50 -> um, else nm).

Dispersion models (wavelength in um inside the formulas):
  cauchy:    n = c0 + c1/l^2 + c2/l^4 + ...
  sellmeier: n^2 = 1 + sum_i B_i l^2 / (l^2 - C_i)
  table:     linear interpolation of n and k (n + i k)
Wavelengths in the public API are in nm.  A complex index n + i k means
absorption (positive k).

Preset values are approximate literature values; load measured data for
quantitative work.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

try:  # inside the package
    from . import conf
except ImportError:  # run as a script next to the files
    import conf


# ---------------------------------------------------------------------------
# Dispersion
# ---------------------------------------------------------------------------
class Dispersion:
    """Refractive index as a function of wavelength (nm)."""

    MODELS = ("constant", "cauchy", "sellmeier", "table", "callable")

    def __init__(self, model: str = "constant", value: complex = 1.0, coefficients=None,
                 B=None, C=None, wavelength_nm=None, n=None, k=None, func: Callable = None):
        if model not in self.MODELS:
            raise ValueError(f"unknown dispersion model {model!r}")
        self.model = model
        self.value = complex(value)
        self.coefficients = None if coefficients is None else np.asarray(coefficients, float)
        self.B = None if B is None else np.asarray(B, float)
        self.C = None if C is None else np.asarray(C, float)
        if model == "table":
            order = np.argsort(wavelength_nm)
            self.wavelength_nm = np.asarray(wavelength_nm, float)[order]
            self.n_table = np.asarray(n, float)[order]
            self.k_table = (np.zeros_like(self.n_table) if k is None
                            else np.asarray(k, float)[order])
        self.func = func

    # evaluation ------------------------------------------------------------
    def __call__(self, wavelength_nm):
        lam = np.asarray(wavelength_nm, dtype=float)
        if self.model == "constant":
            out = np.full(lam.shape, self.value)
        elif self.model == "cauchy":
            l2 = (lam * 1e-3) ** 2
            out = sum(c / l2**i for i, c in enumerate(self.coefficients)).astype(complex)
        elif self.model == "sellmeier":
            l2 = (lam * 1e-3) ** 2
            n2 = 1 + sum(b * l2 / (l2 - c) for b, c in zip(self.B, self.C))
            out = np.sqrt(n2.astype(complex))
        elif self.model == "table":
            if np.any(lam < self.wavelength_nm[0]) or np.any(lam > self.wavelength_nm[-1]):
                raise ValueError(f"wavelength {wavelength_nm} nm outside tabulated range "
                                 f"{self.wavelength_nm[0]:g}-{self.wavelength_nm[-1]:g} nm")
            out = (np.interp(lam, self.wavelength_nm, self.n_table)
                   + 1j * np.interp(lam, self.wavelength_nm, self.k_table))
        else:
            out = np.asarray(self.func(lam), dtype=complex)
        out = np.asarray(out)
        if np.all(out.imag == 0):
            out = out.real
        return out if out.ndim else out[()]

    def is_absorbing(self, wavelength_nm=550.0) -> bool:
        return bool(np.any(np.imag(self(wavelength_nm)) > 0))

    # (de)serialisation -----------------------------------------------------
    def to_dict(self) -> dict:
        if self.model == "constant":
            v = self.value
            return {"model": "constant", "value": v.real if v.imag == 0 else [v.real, v.imag]}
        if self.model == "cauchy":
            return {"model": "cauchy", "coefficients": self.coefficients.tolist()}
        if self.model == "sellmeier":
            return {"model": "sellmeier", "B": self.B.tolist(), "C": self.C.tolist()}
        if self.model == "table":
            return {"model": "table", "wavelength_nm": self.wavelength_nm.tolist(),
                    "n": self.n_table.tolist(), "k": self.k_table.tolist()}
        raise ValueError("a callable dispersion cannot be serialised; tabulate it first "
                         "with Dispersion.tabulate(...)")

    @classmethod
    def from_dict(cls, d: dict) -> "Dispersion":
        d = dict(d)
        model = d.pop("model", "constant")
        if model == "constant":
            v = d.get("value", 1.0)
            v = complex(*v) if isinstance(v, (list, tuple)) else complex(v)
            return cls("constant", value=v)
        if model == "table" and "wavelength_um" in d:
            d["wavelength_nm"] = np.asarray(d.pop("wavelength_um")) * 1e3
        return cls(model, **d)

    def tabulate(self, wavelength_nm) -> "Dispersion":
        n = np.asarray(self(wavelength_nm), dtype=complex)
        return Dispersion("table", wavelength_nm=wavelength_nm, n=n.real, k=n.imag)

    def __repr__(self):
        if self.model == "constant":
            return f"Dispersion(constant {self.value:g})"
        return f"Dispersion({self.model})"


def as_dispersion(x) -> Dispersion:
    """Number -> constant, (A, B, C...) -> Cauchy, dict -> from_dict,
    callable -> callable, str -> CSV file (2nd column n, 3rd k)."""
    if isinstance(x, Dispersion):
        return x
    if isinstance(x, (int, float, complex, np.number)):
        return Dispersion("constant", value=x)
    if isinstance(x, dict):
        return Dispersion.from_dict(x)
    if isinstance(x, (list, tuple, np.ndarray)):
        return Dispersion("cauchy", coefficients=x)
    if isinstance(x, str):
        wl, cols = read_table(x)
        return Dispersion("table", wavelength_nm=wl, n=cols[0],
                          k=cols[1] if len(cols) > 1 else None)
    if callable(x):
        return Dispersion("callable", func=x)
    raise TypeError(f"cannot interpret {x!r} as a dispersion")


def read_table(path: str):
    """Read a numeric table (wavelength first).  Returns (wavelength_nm, [columns])."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip().replace(",", " ").replace(";", " ")
            if not line or line[0] in "#%":
                continue
            try:
                rows.append([float(v) for v in line.split()])
            except ValueError:
                continue  # header or text line
    if not rows:
        raise ValueError(f"no numeric data in {path}")
    width = min(len(r) for r in rows)
    a = np.array([r[:width] for r in rows])
    wl = a[:, 0]
    if wl.max() < 50:  # micrometres
        wl = wl * 1e3
    return wl, [a[:, i] for i in range(1, width)]


# ---------------------------------------------------------------------------
# Isotropic material
# ---------------------------------------------------------------------------
@dataclass
class IsotropicMaterial:
    """Isotropic optical material (substrate, pillars, cover, surrounding medium)."""

    name: str = "material"
    index: Any = 1.5  # anything accepted by as_dispersion
    note: str = ""

    def __post_init__(self):
        self.index = as_dispersion(self.index)

    def n(self, wavelength_nm=550.0):
        return self.index(wavelength_nm)

    def eps(self, wavelength_nm=550.0):
        n = self.n(wavelength_nm)
        return n * n

    def is_absorbing(self, wavelength_nm=550.0) -> bool:
        return self.index.is_absorbing(wavelength_nm)

    def epsv(self, wavelength_nm=550.0):
        """dtmm eigenvalues (3,) of the dielectric tensor."""
        e = self.eps(wavelength_nm)
        return np.array([e, e, e])

    # io --------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"type": "isotropic", "name": self.name, "n": self.index.to_dict(),
                "note": self.note}

    @classmethod
    def from_dict(cls, d: dict) -> "IsotropicMaterial":
        return cls(name=d.get("name", "material"), index=as_dispersion(d.get("n", 1.0)),
                   note=d.get("note", ""))

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_file(cls, path: str, name: Optional[str] = None) -> "IsotropicMaterial":
        if path.lower().endswith(".json"):
            with open(path) as f:
                return cls.from_dict(json.load(f))
        return cls(name=name or os.path.splitext(os.path.basename(path))[0],
                   index=as_dispersion(path), note=f"loaded from {path}")


# ---------------------------------------------------------------------------
# Liquid crystal
# ---------------------------------------------------------------------------
@dataclass
class LCMaterial:
    """Uniaxial nematic liquid crystal.

    no, ne : anything accepted by as_dispersion (number, Cauchy tuple, dict,
             CSV path, callable).
    K11, K22, K33 : pN.  eps_par, eps_perp : static dielectric constants.
    gamma1 : Pa s.  pitch : um (chiral dopant, None = achiral).
    """

    name: str = "LC"
    no: Any = 1.52
    ne: Any = 1.70
    K11: float = 6.4
    K22: float = 3.0
    K33: float = 10.0
    eps_par: float = 19.0
    eps_perp: float = 6.7
    gamma1: float = 0.08
    pitch: Optional[float] = None
    note: str = ""

    def __post_init__(self):
        # stored as callable Dispersion objects: lc.no(550) works as in
        # twisted_nematic.LCMaterial
        self.no = as_dispersion(self.no)
        self.ne = as_dispersion(self.ne)

    def n_o(self, wavelength_nm=550.0):
        return self.no(wavelength_nm)

    def n_e(self, wavelength_nm=550.0):
        return self.ne(wavelength_nm)

    def delta_n(self, wavelength_nm=550.0):
        return np.real(self.n_e(wavelength_nm) - self.n_o(wavelength_nm))

    @property
    def delta_eps(self) -> float:
        return self.eps_par - self.eps_perp

    def epsv(self, wavelength_nm=550.0, order: float = 1.0):
        """dtmm eigenvalues (eps_o, eps_o, eps_e) for scalar order S (same
        rule as dtmm.data.uniaxial_order: S = 0 isotropic, S = 1 full)."""
        eo = self.n_o(wavelength_nm) ** 2
        ee = self.n_e(wavelength_nm) ** 2
        return uniaxial_eigenvalues(np.asarray(order), eo, ee)

    # io --------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k not in ("no", "ne")}
        d.update(type="uniaxial", no=self.no.to_dict(), ne=self.ne.to_dict())
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LCMaterial":
        d = {k: v for k, v in d.items() if k != "type"}
        d["no"] = as_dispersion(d.get("no", 1.52))
        d["ne"] = as_dispersion(d.get("ne", 1.70))
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_file(cls, path: str, **params) -> "LCMaterial":
        """JSON (full description) or CSV/TXT with columns wavelength, no, ne [, ko, ke].
        Extra keyword arguments (K11=..., eps_par=..., name=...) override/complete it."""
        if path.lower().endswith(".json"):
            with open(path) as f:
                d = json.load(f)
            d.update(params)
            return cls.from_dict(d)
        wl, cols = read_table(path)
        if len(cols) < 2:
            raise ValueError("LC table needs columns: wavelength, no, ne [, ko, ke]")
        ko = cols[2] if len(cols) > 3 else None
        ke = cols[3] if len(cols) > 3 else None
        no = Dispersion("table", wavelength_nm=wl, n=cols[0], k=ko)
        ne = Dispersion("table", wavelength_nm=wl, n=cols[1], k=ke)
        params.setdefault("name", os.path.splitext(os.path.basename(path))[0])
        params.setdefault("note", f"indices loaded from {path}")
        return cls(no=no, ne=ne, **params)

    @classmethod
    def from_object(cls, obj, **params) -> "LCMaterial":
        """Wrap any object with no(lambda_nm) and ne(lambda_nm) methods and,
        optionally, K11.. attributes (e.g. twisted_nematic.LCMaterial)."""
        keys = ("K11", "K22", "K33", "eps_par", "eps_perp", "gamma1", "pitch")
        kw = {k: getattr(obj, k) for k in keys if hasattr(obj, k)}
        kw.update(params)
        kw.setdefault("name", getattr(obj, "name", "LC"))
        no = getattr(obj, "no")
        ne = getattr(obj, "ne")
        return cls(no=as_dispersion(no), ne=as_dispersion(ne), **kw)


def uniaxial_eigenvalues(order, eo, ee):
    """eps eigenvalues (..., 3) for order S, matching dtmm.data.uniaxial_order."""
    order = np.asarray(order)
    m = (2 * eo + ee) / 3.0
    delta = ee - eo
    e1 = m - order * delta / 3.0
    e3 = m + 2.0 * order * delta / 3.0
    return np.stack(np.broadcast_arrays(e1, e1, e3), axis=-1)


# ---------------------------------------------------------------------------
# Presets (approximate values -- load measured data for quantitative work)
# ---------------------------------------------------------------------------
_ISO = {
    "air": dict(index=1.0),
    "vacuum": dict(index=1.0),
    "water": dict(index=(1.324, 0.00309), note="Cauchy fit, ~1.333 at 589 nm, approximate"),
    "glass": dict(index=1.52, note="generic glass"),
    "bk7": dict(index={"model": "sellmeier",
                       "B": [1.03961212, 0.231792344, 1.01046945],
                       "C": [0.00600069867, 0.0200179144, 103.560653]},
                note="Schott N-BK7 Sellmeier"),
    "fused_silica": dict(index={"model": "sellmeier",
                                "B": [0.6961663, 0.4079426, 0.8974794],
                                "C": [0.0684043**2, 0.1162414**2, 9.896161**2]},
                         note="Malitson 1965 Sellmeier"),
    "silicon": dict(index=4.08 + 0.04j,
                    note="crystalline Si near 550 nm, approximate; load a table for spectra"),
    "silver": dict(index=0.12 + 3.4j, note="Ag near 550 nm, approximate"),
    "gold": dict(index=0.43 + 2.45j, note="Au near 550 nm, approximate"),
    "su8": dict(index=1.59, note="SU-8 photoresist, approximate"),
    "pdms": dict(index=1.41, note="PDMS, approximate"),
}
_ISO_ALIASES = {"si": "silicon", "ag": "silver", "au": "gold", "h2o": "water",
                "su-8": "su8", "sio2": "fused_silica", "n-bk7": "bk7"}

_LC = {
    "5cb": dict(name="5CB", no=(1.5187, 0.0016, 0.0011), ne=(1.6795, 0.0048, 0.0027),
                K11=6.4, K22=3.0, K33=10.0, eps_par=19.5, eps_perp=6.7, gamma1=0.08,
                note="25 C; Cauchy after Li & Wu; K, eps typical values"),
    "e7": dict(name="E7", no=(1.4994, 0.0070, 0.0004), ne=(1.6933, 0.0078, 0.0028),
               K11=11.1, K22=6.5, K33=17.1, eps_par=19.0, eps_perp=5.2, gamma1=0.23,
               note="25 C; Cauchy after Li & Wu; K, eps typical values"),
}


MATERIAL_EXTENSIONS = (".json", ".csv", ".txt", ".dat")


def find_material_file(name: str) -> Optional[str]:
    """Look for `name` (with or without extension) in conf material_dirs."""
    for folder in conf.material_search_paths():
        for ext in ("",) + MATERIAL_EXTENSIONS:
            p = os.path.join(folder, name + ext)
            if os.path.isfile(p):
                return p
    return None


def list_presets():
    """Built-in presets and the files found in conf material_dirs."""
    files = []
    for folder in conf.material_search_paths():
        if os.path.isdir(folder):
            files += sorted(f for f in os.listdir(folder) if f.endswith(MATERIAL_EXTENSIONS))
    return {"isotropic": sorted(_ISO), "liquid_crystal": sorted(_LC), "files": files}


def get_material(x) -> IsotropicMaterial:
    """Preset name, file path, number, dict or IsotropicMaterial -> IsotropicMaterial."""
    if isinstance(x, IsotropicMaterial):
        return x
    if isinstance(x, dict):
        return IsotropicMaterial.from_dict(x)
    if isinstance(x, str):
        key = _ISO_ALIASES.get(x.lower(), x.lower())
        if key in _ISO:
            return IsotropicMaterial(name=key, **_ISO[key])
        path = x if os.path.exists(x) else find_material_file(x)
        if path:
            return IsotropicMaterial.from_file(path)
        raise ValueError(f"unknown material {x!r}; presets: {sorted(_ISO)}, "
                         f"searched {conf.material_search_paths()}")
    if hasattr(x, "n") and callable(getattr(x, "n")):
        return IsotropicMaterial(name=getattr(x, "name", "material"), index=x.n)
    return IsotropicMaterial(name=f"n={x}", index=as_dispersion(x))


def get_lc(x) -> LCMaterial:
    """Preset name, file path, dict, LCMaterial or any object with no()/ne()."""
    if isinstance(x, LCMaterial):
        return x
    if isinstance(x, dict):
        return LCMaterial.from_dict(x)
    if isinstance(x, str):
        if x.lower() in _LC:
            return LCMaterial(**_LC[x.lower()])
        path = x if os.path.exists(x) else find_material_file(x)
        if path:
            return LCMaterial.from_file(path)
        raise ValueError(f"unknown LC {x!r}; presets: {sorted(_LC)}, "
                         f"searched {conf.material_search_paths()}")
    if hasattr(x, "no") and hasattr(x, "ne"):
        return LCMaterial.from_object(x)
    raise TypeError(f"cannot interpret {x!r} as a liquid crystal")
