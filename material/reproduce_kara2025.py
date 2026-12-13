"""Reproduce the main numerical results of Kara et al., Nat. Phys. 21, 1404 (2025)
with PillarCell.  Produces kara2025_reproduction.png.

(a) Relaxed director + reflection POM, dipoles written towards 6 o'clock (Fig. 1e,f/3a)
(b) XY quench (N-I-N transition, random start) on a 32x32 triangular lattice (Fig. 1g, Movie 2)
(c) Mean cluster size vs anisotropy A (Methods: larger A -> smaller clusters)
(d) Write / rewrite / overwrite / erase sequence (Fig. 3a, Extended Data Fig. 7)
(e) Droplet impact -> radial dipoles around a central pillar (Fig. 2a,b)
(f) Elastic energy: identical vs alternating signatures (model result, see notebook)
"""
import numpy as np
import matplotlib.pyplot as plt

from pillar_cell import PillarCell

rng = np.random.default_rng(0)
fig, ax = plt.subplots(2, 3, figsize=(17, 11))

# (a) director field and POM
cell = PillarCell.kara2025(n_cols=6, n_rows=6).set_uniform(6)
cell.relax_q()
cell.measure_dipoles()
cell.plot_director(ax=ax[0, 0], every=3)
ax[0, 0].set_title("(a) dipoles → 6 o'clock: relaxed director, reflection POM")

# (b) quench
A = 1.0
q = PillarCell.kara2025(n_cols=32, n_rows=32).erase(A=A, rng=1)
q.plot_lattice(ax=ax[0, 1], arrows=False)
ax[0, 1].set_title(f"(b) XY quench, A = {A}: {len(q.cluster_sizes())} clusters")
ax[0, 1].set_xticks([]), ax[0, 1].set_yticks([])

# (c) cluster size vs A
As = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
mean_size = []
for a in As:
    s = [PillarCell.kara2025(n_cols=32, n_rows=32).erase(A=a, rng=k).cluster_sizes().mean() for k in range(4)]
    mean_size.append(np.mean(s))
ax[0, 2].semilogy(As, mean_size, "o-")
ax[0, 2].set(xlabel="anisotropy A", ylabel="mean cluster size (pillars)",
             title="(c) metastable cluster size vs A")

# (d) write / rewrite / overwrite / erase
w = PillarCell.kara2025(n_cols=24, n_rows=24)
steps = [("quench", lambda c: c.erase(A=1.0, rng=2)),
         ("write 8", lambda c: c.slide_droplet(8, A=1.0)),
         ("rewrite 6", lambda c: c.slide_droplet(6, A=1.0)),
         ("overwrite 12", lambda c: c.slide_droplet(12, A=1.0)),
         ("erase", lambda c: c.erase(A=1.0, rng=3))]
colors = PillarCell.COLORS6
bottom = np.zeros(len(steps))
fr = []
for name, f in steps:
    f(w)
    hours, frac = w.orientation_histogram()
    fr.append(frac)
fr = np.array(fr)
for k in range(6):
    ax[1, 0].bar(range(len(steps)), fr[:, k], bottom=fr[:, :k].sum(1), color=colors[k],
                 label=f"{hours[k]:g} o'clock")
ax[1, 0].set_xticks(range(len(steps)), [s[0] for s in steps])
ax[1, 0].set(ylabel="fraction of dipoles", title="(d) write / rewrite / overwrite / erase")
ax[1, 0].legend(fontsize=8, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08))

# (e) droplet impact: outward radial flow
r = PillarCell.kara2025(n_cols=16, n_rows=16).set_uniform(6)
r.radial_flow(outward=True, A=1.0)
r.plot_lattice(ax=ax[1, 1])
ax[1, 1].set_title("(e) droplet impact: radial dipoles")
ax[1, 1].set_xticks([]), ax[1, 1].set_yticks([])

# (f) energy of identical vs alternating signatures
E = {}
for name in ("identical", "alternating"):
    c = PillarCell.kara2025(n_cols=6, n_rows=6).set_uniform(6)
    if name == "alternating":
        c.signature = np.where((np.arange(c.n_pillars) // c.n_rows) % 2 == 0, 1, -1)
    c.relax_q()
    E[name] = c.free_energy
ax[1, 2].bar(list(E), [E[k] - min(E.values()) for k in E], color=["#d62728", "#1f77b4"])
ax[1, 2].set(ylabel="ΔF (dimensionless, Eq. 2)",
             title="(f) identical vs alternating signatures\n(fixed-defect relaxation, model energy)")

fig.tight_layout()
fig.savefig("kara2025_reproduction.png", dpi=110)
print("cluster sizes:", dict(zip(As, np.round(mean_size, 1))))
print("energies:", E)
