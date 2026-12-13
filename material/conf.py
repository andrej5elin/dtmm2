"""
Configuration and constants
===========================

Configuration of the `material` package (pillar_cell.py, lcmaterials.py),
modelled on dtmm2.conf.

Where the values come from (later ones override earlier ones):

1. the built-in defaults in DEFAULTS below,
2. the template material.ini shipped next to this file,
3. the user file ~/.material/material.ini (copied from the template on first
   import; the folder can be changed with the MATERIAL_CONFIG_DIR environment
   variable),
4. environment variables MATERIAL_<OPTION> (e.g. MATERIAL_WAVELENGTH=633),
5. set_* functions at runtime (set_option, set_wavelength, ...), which return
   the previous value, as in dtmm2.

Every function argument in pillar_cell.py / lcmaterials.py that is left as
None takes its value from here (get_default_config_option).

Usage::

    from material import conf
    conf.print_config()
    conf.set_wavelength(633)
    conf.set_option("lc", "E7")
    conf.load_config("my_project.ini")     # project-specific settings
    conf.save_config()                     # write current values to ~/.material
"""

from __future__ import annotations

import os
import shutil
import warnings
from configparser import ConfigParser

DATAPATH = os.path.dirname(os.path.abspath(__file__))


def get_home_dir():
    """Return user home directory."""
    try:
        path = os.path.expanduser("~")
    except Exception:
        path = ""
    for env_var in ("HOME", "USERPROFILE", "TMP"):
        if os.path.isdir(path):
            break
        path = os.environ.get(env_var, "")
    if path:
        return path
    raise RuntimeError("Please define environment variable $HOME")


#: home directory
HOMEDIR = get_home_dir()
#: user configuration folder
MATERIAL_CONFIG_DIR = os.environ.get("MATERIAL_CONFIG_DIR", os.path.join(HOMEDIR, ".material"))
#: user configuration file
CONF = os.path.join(MATERIAL_CONFIG_DIR, "material.ini")
#: template shipped with the package
CONF_TEMPLATE = os.path.join(DATAPATH, "material.ini")

# ---------------------------------------------------------------------------
# built-in defaults: section -> option -> (type, default)
# option names are unique across sections (flat access: MaterialConfig.nz)
# types: "int", "float", "bool", "str", "floats" (comma list), "paths" (os.pathsep / comma list)
# ---------------------------------------------------------------------------
DEFAULTS = {
    "core": {
        "verbose": ("int", 0),
    },
    "paths": {
        "material_dirs": ("paths", "~/.material/materials"),
    },
    "defaults": {
        "lc": ("str", "5CB"),
        "pillar_material": ("str", "silicon"),
        "substrate_material": ("str", "silicon"),
        "top_material": ("str", "water"),
        "pillar_anchoring": ("str", "homeotropic"),
        "bottom_anchoring": ("str", "homeotropic"),
        "top_anchoring": ("str", "degenerate"),
        "anchoring_strength": ("float", 0.02),
        "lattice": ("str", "hexagonal"),
        "pillar_diameter": ("float", 40.0),
        "pillar_height": ("float", 30.0),
        "pitch": ("float", 70.0),
        "n_cols": ("int", 6),
        "n_rows": ("int", 6),
        "periodic": ("bool", False),
    },
    "model": {
        "s0": ("float", 0.75),
        "xi_fraction": ("float", 0.05),
        "grid_factor": ("float", 1.5),
        "margin_fraction": ("float", 0.5),
        "defect_gap_fraction": ("float", 0.3),
        "relax_mode": ("str", "fixed"),
        "pin_defects": ("float", 0.0),
        "maxiter": ("int", 4000),
        "image_range": ("float", 1.6),
        "taper_inner": ("float", 2.0),
        "taper_outer": ("float", 3.5),
        "spiral_regularization": ("float", 0.05),
    },
    "xy": {
        "A": ("float", 0.5),
        "J": ("float", 1.0),
        "dt": ("float", 0.02),
        "max_steps": ("int", 20000),
        "tol": ("float", 1e-6),
        "flow_factor": ("float", 1.5),
        "jitter": ("float", 0.05),
        "front_step_fraction": ("float", 0.5),
        "steps_per_front": ("int", 200),
    },
    "optics": {
        "wavelength": ("float", 550.0),
        "nz": ("int", 20),
        "light_from": ("str", "top"),
        "top_layer": ("float", 0.0),
        "substrate_absorption_lengths": ("float", 6.0),
        "substrate_max_thickness": ("float", 5.0),
        "use_order": ("bool", True),
        "pom_wavelengths": ("floats", "610, 550, 465"),
        "pom_nz": ("int", 30),
        "pom_mode": ("str", "auto"),
        "column_nz": ("int", 40),
    },
}

_TYPES = {name: (section, typ) for section, opts in DEFAULTS.items() for name, (typ, _) in opts.items()}


def _convert(typ, value):
    """Convert a string (or value) to the option type."""
    if typ == "int":
        return int(float(value))
    if typ == "float":
        return float(value)
    if typ == "bool":
        if isinstance(value, str):
            v = value.strip().lower()
            if v in ("1", "true", "yes", "on"):
                return True
            if v in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"not a boolean: {value!r}")
        return bool(value)
    if typ == "floats":
        if isinstance(value, str):
            return tuple(float(v) for v in value.replace(";", ",").split(",") if v.strip())
        return tuple(float(v) for v in value)
    if typ == "paths":
        if isinstance(value, str):
            parts = [p.strip() for p in value.replace(",", os.pathsep).split(os.pathsep)]
        else:
            parts = list(value)
        return tuple(os.path.expanduser(p) for p in parts if p)
    return str(value).strip().strip('"').strip("'")


def _ensure_user_config():
    """Copy the template to the user folder on first use (as dtmm2 does)."""
    global CONF
    if os.path.exists(CONF):
        return
    try:
        os.makedirs(MATERIAL_CONFIG_DIR, exist_ok=True)
        shutil.copy(CONF_TEMPLATE, CONF)
    except Exception:
        warnings.warn("Could not copy config file in user's home directory! Is it writeable?",
                      stacklevel=2)
        CONF = CONF_TEMPLATE


_ensure_user_config()

#: the parsed ini files (template first, user file overrides it)
config = ConfigParser()
config.optionxform = str  # keep option case (A, J)
config.read([CONF_TEMPLATE, CONF])


def _readconfig(section, name, default):
    """Typed value from the parsed ini files; default on any problem."""
    typ = _TYPES[name][1]
    try:
        return _convert(typ, config.get(section, name))
    except Exception:
        return _convert(typ, default)


def _environ(name, value):
    """Environment override MATERIAL_<NAME>."""
    env = os.environ.get("MATERIAL_" + name.upper())
    if env is None:
        return value
    try:
        return _convert(_TYPES[name][1], env)
    except ValueError:
        warnings.warn(f"Environment variable MATERIAL_{name.upper()} was found, but its value "
                      "is not valid!", stacklevel=2)
        return value


class MaterialConfig(object):
    """Settings of the material package.  Use the set_* functions of this
    module to change them."""

    def __init__(self):
        self._load()

    def _load(self):
        for section, opts in DEFAULTS.items():
            for name, (typ, default) in opts.items():
                setattr(self, name, _environ(name, _readconfig(section, name, default)))

    def __getitem__(self, item):
        return self.__dict__[item]

    def as_dict(self):
        return dict(self.__dict__)

    def __repr__(self):
        return repr(self.__dict__)


#: a singleton holding the configuration
MaterialConfig = MaterialConfig()


def get_default_config_option(name, value=None):
    """Returns the configured default for `name` if `value` is None, else `value`."""
    return MaterialConfig[name] if value is None else value


def print_config():
    """Print the current configuration, section by section."""
    print(f"material configuration (user file: {CONF})")
    for section, opts in DEFAULTS.items():
        print(f"[{section}]")
        for name in opts:
            print(f"  {name} = {MaterialConfig[name]!r}")


# ---------------------------------------------------------------------------
# setters (each returns the previous value, as in dtmm2.conf)
# ---------------------------------------------------------------------------
def set_option(name, value):
    """Set any option by name; returns the previous value."""
    if name not in _TYPES:
        raise KeyError(f"unknown option {name!r}; options: {sorted(_TYPES)}")
    out = MaterialConfig[name]
    setattr(MaterialConfig, name, _convert(_TYPES[name][1], value))
    return out


def set_verbose(level):
    """Sets verbose level (0 = silent). Returns previous value."""
    return set_option("verbose", max(0, int(level)))


def set_wavelength(value):
    """Sets the default wavelength in nm. Returns previous value."""
    return set_option("wavelength", value)


def set_nz(value):
    """Sets the default number of LC sub-layers. Returns previous value."""
    return set_option("nz", value)


def set_lc(name):
    """Sets the default liquid crystal (preset name or file). Returns previous value."""
    return set_option("lc", name)


def set_materials(pillar=None, substrate=None, top=None):
    """Sets default pillar / substrate / top materials. Returns previous values."""
    out = (MaterialConfig.pillar_material, MaterialConfig.substrate_material,
           MaterialConfig.top_material)
    if pillar is not None:
        set_option("pillar_material", pillar)
    if substrate is not None:
        set_option("substrate_material", substrate)
    if top is not None:
        set_option("top_material", top)
    return out


def set_anchoring(pillar=None, bottom=None, top=None):
    """Sets default anchoring kinds. Returns previous values."""
    out = (MaterialConfig.pillar_anchoring, MaterialConfig.bottom_anchoring,
           MaterialConfig.top_anchoring)
    if pillar is not None:
        set_option("pillar_anchoring", pillar)
    if bottom is not None:
        set_option("bottom_anchoring", bottom)
    if top is not None:
        set_option("top_anchoring", top)
    return out


def add_material_dir(path):
    """Adds a folder searched for material files by name. Returns previous list."""
    out = MaterialConfig.material_dirs
    MaterialConfig.material_dirs = tuple(out) + (os.path.expanduser(path),)
    return out


def load_config(path):
    """Read an additional ini file (e.g. per project) on top of the current
    configuration.  Only options present in the file change."""
    parser = ConfigParser()
    parser.optionxform = str
    if not parser.read(path):
        raise FileNotFoundError(path)
    for section in parser.sections():
        for name, value in parser.items(section):
            if name in _TYPES:
                set_option(name, value)
            else:
                warnings.warn(f"unknown option {name!r} in [{section}] of {path}", stacklevel=2)


def save_config(path=None):
    """Write the current configuration to an ini file (default: the user file)."""
    path = CONF if path is None else path
    parser = ConfigParser()
    parser.optionxform = str
    for section, opts in DEFAULTS.items():
        parser.add_section(section)
        for name, (typ, _) in opts.items():
            v = MaterialConfig[name]
            if typ == "floats":
                v = ", ".join(f"{x:g}" for x in v)
            elif typ == "paths":
                v = os.pathsep.join(v)
            parser.set(section, name, str(v))
    with open(path, "w") as f:
        parser.write(f)
    return path


def reset_config():
    """Re-read the ini files and environment (discards runtime changes)."""
    config.read([CONF_TEMPLATE, CONF])
    MaterialConfig._load()


def material_search_paths():
    """Folders searched for material files given by name only."""
    return [p for p in MaterialConfig.material_dirs if p]
