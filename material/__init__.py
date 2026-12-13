"""
material
========

Liquid-crystal cell models compatible with dtmm and dtmm2.

Modules
-------
conf         configuration (material.ini, set_* functions), like dtmm2.conf
lcmaterials  optical / LC materials: presets, files, dispersion models
pillar_cell  PillarCell: LC cell with a micropillar array, director field,
             elastic-dipole (XY) model, export to dtmm / dtmm2 optical data
"""

from . import conf
from .conf import MaterialConfig, print_config, set_option
from .lcmaterials import (Dispersion, IsotropicMaterial, LCMaterial, get_lc, get_material,
                          list_presets)
from .pillar_cell import (Anchoring, OpticalExport, PillarCell, angle_to_clock, berreman_rt,
                          clock_to_angle, epsa_to_tensor)

__all__ = ["conf", "MaterialConfig", "print_config", "set_option", "Dispersion",
           "IsotropicMaterial", "LCMaterial", "get_lc", "get_material", "list_presets",
           "Anchoring", "OpticalExport", "PillarCell", "angle_to_clock", "berreman_rt",
           "clock_to_angle", "epsa_to_tensor"]
