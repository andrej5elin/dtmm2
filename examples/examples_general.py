"""General use of PillarCell: substitutable materials and anchoring, LC
imported from a file, export to dtmm / dtmm2.  Produces general_examples.png.

Run with dtmm and/or dtmm2 on the path to also execute the dtmm parts.
"""
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np

from lcmaterials import LCMaterial, list_presets
from pillar_cell import Anchoring, PillarCell

warnings.filterwarnings("ignore", message="pixelsize")  # coarse quick-look exports below
# harmless: dtmm stores effective-layer angles in a complex array (imaginary part 0)
warnings.filterwarnings("ignore", category=getattr(np, "exceptions", np).ComplexWarning, module=r"dtmm\.")
print("presets:", list_presets())

# --- 1. a liquid crystal imported from a file --------------------------------
my_lc = {"type": "uniaxial", "name": "MyLC",
         "no": {"model": "cauchy", "coefficients": [1.495, 0.0060, 0.0]},
         "ne": {"model": "cauchy", "coefficients": [1.690, 0.0090, 0.0010]},
         "K11": 12.0, "K22": 6.0, "K33": 18.0, "eps_par": 16.0, "eps_perp": 5.0}
with open("my_lc.json", "w") as f:
    json.dump(my_lc, f, indent=2)
lc = LCMaterial.from_file("my_lc.json")
print(f"{lc.name}: no = {lc.no(550):.4f}, ne = {lc.ne(550):.4f} at 550 nm")
# a measured table works the same way:  LCMaterial.from_file("lc_indices.csv", K11=...)
# (columns: wavelength, no, ne), and get_material("Si_green2008.csv") for an
# isotropic n,k table exported from refractiveindex.info.

# --- 2. four different cells ---------------------------------------------------
cells = {
    "Si pillars on Si, water on top\n(degenerate planar top), reflection":
        PillarCell.kara2025(n_cols=4, n_rows=4, periodic=True),
    "SU-8 pillars (planar walls) on glass,\nimported LC, transmission":
        PillarCell(lc="my_lc.json", pillar_material="su8", substrate_material="bk7",
                   top_material="water", pillar_anchoring="degenerate",
                   bottom_anchoring="homeotropic", top_anchoring="degenerate",
                   pillar_diameter=20, pillar_height=10, pitch=40, n_cols=4, n_rows=4,
                   periodic=True),
    "Si pillars on Si, rubbed cover glass\n(planar @ 30°) on top, reflection":
        PillarCell(lc="E7", pillar_material="silicon", substrate_material="silicon",
                   top_material="bk7", top_anchoring=Anchoring("planar", azimuth=30, strength=0.05),
                   n_cols=4, n_rows=4, periodic=True),
    "square lattice on Ag mirror, 5 µm LC\nover-layer, planar 0° / 90° (twisted)":
        PillarCell(lattice="square", lc="5CB", pillar_material="su8", substrate_material="silver",
                   top_material="bk7", cell_thickness=35,
                   bottom_anchoring=dict(kind="planar", azimuth=0, strength=0.05),
                   top_anchoring=dict(kind="planar", azimuth=90, strength=0.05),
                   n_cols=4, n_rows=4, periodic=True),
}

fig, axes = plt.subplots(1, 4, figsize=(20, 5.6))
for ax, (title, cell) in zip(axes, cells.items()):
    print("\n" + cell.summary())
    cell.set_uniform(6)
    cell.relax_q()
    cell.plot_director(ax=ax, every=3)
    ax.set_title(title, fontsize=10)

    # dtmm / dtmm2 optical data at 550 nm, light from the top
    out = cell.to_optical_data(wavelength=550, nz=20, light_from="top")  # grid-step pixels
    print("  optical data blocks:", out.layers)
    print(f"  pixelsize {out.pixelsize:.0f} nm, shape {out.shape}, nin {out.nin:.3f}, nout {out.nout:.3f}")

    # exact 1D response of one LC column (between pillars)
    ny, nx = cell.shape
    r = cell.column_response(nx // 2, ny // 2, 550, polarizer=0, analyzer=90)
    print(f"  centre column, crossed polarisers: R = {r['R']:.4f}, T = {r['T']:.4f}")

fig.tight_layout()
fig.savefig("general_examples.png", dpi=100)

# --- 3. handing the data to dtmm / dtmm2 ---------------------------------------
cell = cells[list(cells)[0]]
# for diffractive dtmm runs: pixels <~ wavelength/2 and a cropped region
p = cell.pillar_positions()[5]
out = cell.to_optical_data(wavelength=550, nz=20, pixelsize=250,
                           region=(p[0] - 35, p[0] + 35, p[1] - 35, p[1] + 35))
print("\nexport for dtmm:", out.shape, "pixels of", out.pixelsize, "nm;", out.layers)

def iso_field_matrix(tmm, n):
    """Field matrix of an isotropic medium (normal incidence), whichever way
    the installed dtmm2 version provides it."""
    if hasattr(tmm, "f_iso"):
        return tmm.f_iso(n=n)
    epsv = np.array([n * n] * 3, dtype=complex)
    epsa = np.zeros(3)
    if hasattr(tmm, "fmat"):
        return tmm.fmat(0.0, 0.0, epsv, epsa)
    if hasattr(tmm, "alphaf"):
        return tmm.alphaf(0.0, 0.0, epsv, epsa)[1]
    raise AttributeError("dtmm2.tmm has none of f_iso / fmat / alphaf")


try:  # dtmm2: 1D transfer matrices of one pixel column
    import dtmm2
    import dtmm2.tmm as tmm
    print("\nusing dtmm2 from", dtmm2.__file__)
    (d, epsv, epsa), o = cell.column_block(10, 10, 550, nz=20)
    try:
        kd = 2 * np.pi / 550 * d * o.pixelsize
        fin = iso_field_matrix(tmm, o.nin)
        fvin = tmm.E2fvec(np.array([1, 0], complex), fin, mode=+1)
        f0 = fvin.copy()
        tmm.transfer(fvin, kd, epsv, epsa, nin=o.nin, nout=o.nout, method="4x4")
        print("dtmm2 column reflectance:", float(-tmm.poynting(fvin - f0) / tmm.poynting(f0)))
    except (AttributeError, TypeError) as e:
        # a dtmm2 version with a different tmm API: report it (with the list of
        # functions it offers) and use the built-in Berreman solver instead
        print(f"this dtmm2 version has a different tmm API ({e}); built-in solver instead:")
        api = [n for n in dir(tmm) if not n.startswith("_") and callable(getattr(tmm, n))]
        print(f"dtmm2.tmm functions ({len(api)}):", ", ".join(api))
        from pillar_cell import berreman_rt, epsa_to_tensor
        _, r, _ = berreman_rt(epsa_to_tensor(epsv, epsa), d * o.pixelsize, 550, o.nin, o.nout)
        print("built-in column reflectance:", float(np.sum(abs(r @ np.array([1, 0])) ** 2)))
except ImportError:
    print("\n(dtmm2 not found)")

try:  # dtmm: full 3D diffractive simulation (reflection microscope)
    import dtmm
    # field data is a tuple (field, wavelengths, pixelsize) - pass it whole
    field_data_in = dtmm.illumination_data(out.shape, [out.wavelength], pixelsize=out.pixelsize,
                                           beta=0.0, phi=0.0, n=out.nin)
    # one merged block works with every dtmm version (PyPI 0.6.x needs it)
    optical_data = out.merged()
    # sub-steps ~ layer thickness in pixels (layers here are thicker than a pixel)
    nstep = np.maximum(1, np.ceil(optical_data[0])).astype(int)
    # npass > 1: reflected light is written back into field_data_in
    field_data_out = dtmm.transfer_field(field_data_in, optical_data, beta=0.0, phi=0.0,
                                         nin=out.nin, nout=out.nout, method="2x2",
                                         reflection=2, diffraction=1, npass=3, nstep=nstep)
    # reflection microscope image, crossed polarisers, viewed in the top medium
    viewer = dtmm.field_viewer(field_data_in, mode="r", n=out.nin, polarizer=0, analyzer=90)
    img = out.to_image_frame(viewer.calculate_image())  # back to the top-view frame
    plt.figure(figsize=(5, 5))
    plt.imshow(np.clip(img / img.max(), 0, 1), origin="lower")
    plt.title("dtmm reflection, crossed polarisers, 550 nm")
    plt.savefig("dtmm_reflection.png", dpi=100)
    print("dtmm reflection image saved to dtmm_reflection.png")
except ImportError:
    print("(dtmm not found)")
