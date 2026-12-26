# Supporting information: code, outputs and data

**An Energy–Order Diagram for Desorption from Heterogeneous Surfaces**

Author: Ivan E. Cunha, Independent Researcher, Florianópolis, Santa Catarina, Brazil.

Archived with the supplementary material on Zenodo: https://doi.org/10.5281/zenodo.25660894.

Status: article in preparation for submission. Section numbers S1 to S12 are those of the supplementary material of the article.

This archive contains the code of the numerical checks and of the analyses of published data, with their outputs, the
digitized data and the scripts of the figures. Everything is Python 3 (numpy, scipy, matplotlib; numba in `kinetic_mc/`,
mpmath in one script, Pillow in another; see `requirements.txt`). Each script is run from its own folder, for example
`cd law && python3 rate_coverage_law.py`. Random seeds are fixed in the scripts.

## Notation

With *n* the adsorbed amount (θ, the coverage) and *r* = −d*n*/d*t* the rate of desorption:

- local order: *s* = (∂ln *r*/∂ln *n*) at constant *T*;
- energy at fixed coverage: *E_r* = −*R* (∂ln *r*/∂(1/*T*)) at constant *n*;
- *k*: exponent of the edge of the distribution of site energies, *f*(*E*) ~ (*E*_max − *E*)^(*k* − 1).

The law checked here is *E_r* + *kRT s* = *E*_max for a layer in internal equilibrium, and *E*_max + *kRT* for isolated
sites (barrier equal to the site energy). In both limits, and between them when exchange reaches all sites, sites without lateral interactions give *s* ≥ 1. The diagram of *E_r*
against *RT s*, one point for each coverage, is the energy–order diagram; it is the counterpart, for rates, of the heat–slope plot
of adsorption at equilibrium (doi:10.26434/chemrxiv.15013228/v1).

## Where to find each section

| section | subject | scripts |
|---|---|---|
| Figs. 1 to 3 | the two limits, the diagram, the initial coverage | `law/fig_two_limits.py`, `law/fig_energy_order_diagram.py` |
| Fig. 4 | published rates | `measured_data/fig_measured_data.py` |
| S1 | derivations, prefactor, meaning of *E_r*, associative desorption | `law/activated_and_filling.py`, `law/energies_and_orders.py`, `robustness/prefactor.py`, `published_models/xia2007_uniform.py` |
| S2 | bound *s* ≥ 1 with partial exchange and its counterexample, order between initial coverages, layers prepared out of equilibrium, uncounted residue | `law/order_bound.py`, `law/rate_coverage_law.py`, `law/energies_and_orders.py`, `published_models/xia2007_uniform.py` |
| S3 | partial exchange (Fig. S1) | `law/rate_coverage_law.py`, `kinetic_mc/migration.py`, `kinetic_mc/exact_exchange.py` |
| S4 | rates under linear heating | `law/heating_ramps.py`, `law/descending_edges.py` |
| S5 | attraction on heterogeneous surfaces (Fig. S1d) | `kinetic_mc/attraction.py` |
| S6 | blind test (Fig. S2), errors of the points, robustness (Fig. S3), partial exchange in the reading | `blind_test/`, `robustness/` |
| S7 | energy window and transport | `law/energy_window.py` |
| S8 | small steps of pressure | `law/small_steps.py` |
| S9 | isoconversional energies | `law/isoconversional_edge.py` |
| S10 | tails and extreme value theory (Fig. S4), sites with a few energies | `law/extreme_value_domains.py`, `law/energies_and_orders.py`, `measured_data/zubkov2007.py index` |
| S11 | published model (Fig. S5) and measured data (Fig. S6) | `published_models/rudzinski2000.py`, `measured_data/` |

## Contents of the folders

The first lines of each script say what it computes and how to run it. Its printed output is in `*_output.txt`, next to it. Each figure is made by
one script, as a PDF, used in the article or in the supplementary material, and a PNG for reading here. The captions are in the texts.

**`law/`**: exact integrals.
- `rate_coverage_law.py`: the law from isolated sites to internal equilibrium, *k* = 1, 2, 3; the bound on random distributions; mean-field attraction.
- `energies_and_orders.py`: what *E_r* averages; the order read between initial coverages; layers prepared out of equilibrium; sites with a few energies; associative desorption.
- `order_bound.py`: checks of the proof of *s* ≥ 1 when exchange reaches all sites (one curve, two initial coverages, linear heating), the three-site counterexample for hops between neighbors, and random networks at low coverage.
- `activated_and_filling.py`: intercept for activated adsorption; effect of the initial coverage on isolated sites; exponential tail.
- `heating_ramps.py`: the law read from seven heating rates. `descending_edges.py`: what coinciding descending edges decide.
- `isoconversional_edge.py`: the edge in isoconversional energies and in the cumulants of the retention time.
- `extreme_value_domains.py`: edges, Gumbel-type tails, and power laws in the diagram.
- `energy_window.py`: energies seen in a given time, residence times on empty sites, diffusion times. `small_steps.py`: response to a small step of pressure.
- `fig_two_limits.py` (Fig. 1), `fig_energy_order_diagram.py` (Figs. 2 and 3), `fig_extreme_value_domains.py` (Fig. S4).

**`kinetic_mc/`**: kinetic Monte Carlo on a lattice of unequal sites with migration.
- `kernel.py` (the simulation), `reference.py` (exact curves without interaction), `surfaces.py` (runs; reading of *s* and *E_r*).
- `migration.py`: from isolated sites to internal equilibrium, random surfaces and patches. `exact_exchange.py`: finite migration without memory of the place.
- `attraction.py`: attraction between neighbors, smallest *s* and shift of the line. `fig_kinetic_mc.py` (Fig. S1).
- `migration.py read` and `attraction.py read` make the tables again from the simulated curves kept in `*_runs.npz`.

**`blind_test/`**: the line read from synthetic curves with noise.
- `forward.py` (exact curves, errors of the instrument), `protocol.py` (the reading), `train.py` (training systems, fixed seed).
- `1_generate.py`, `2_answer.py`, `3_open_key.py`: the test on 60 systems (`blind_curves.npz`, `blind_answers.json`, `blind_key.json`, `blind_output.txt`).
- `requirements_sweep.py`: what the line asks of the data. `error_correlation.py`: correlation of the errors of *E_r* and *RT s*. `fig_blind_test.py` (Fig. S2).
- The blind systems were drawn once from the entropy of the operating system, without a stored seed, so they cannot be drawn again. The protocol, the curves,
  and the SHA-256 of the key were recorded in the version history of the working repository before the answers, and the answers before the key. That history is not
  part of this archive, which holds the final files; `3_open_key.py` checks the key against its SHA-256.

**`robustness/`**: systems that depart from the assumptions, read by the protocol of `blind_test/`.
- `sites.py` (exact curves for any set of sites), `prefactor.py` (prefactor that varies from site to site), `tails.py` (Gaussian, exponential, cut and soft edges, a few stronger sites, two bands), `partial_exchange.py` (layers in neither limit), `fig_robustness.py` (Fig. S3).

**`published_models/`**: the law in models published by others.
- `rudzinski2000.py`: uniform distribution, Arrhenius plot at fixed coverage; reproduces Fig. 11 of the source and makes Fig. S5.
- `xia2007_uniform.py`: closed-form rate for a uniform distribution, two rate theories; effect of an uncounted residue.

**`measured_data/`**: published measurements. Digitized points are in `data/`.
- `smith2016.py`: local order on amorphous ice. `tait2005_parameters.py`: local order from published parameters.
- `tait2005_curves.py` (writes `tait2005_curves.json`): *s*, *E_r*, and effect of the initial coverage for six *n*-alkanes on MgO(100), with errors, models of isolated sites, and a control with simulated curves.
- `zubkov2007.py`: N2 on five films of porous amorphous ice. Tasks: `data` (diagram), `fit` and `constant` (distributions, with two forms of the sticking coefficient), `interaction` (the same with a mean-field interaction), `index` (tail index), `control` (made-up films, run by `zubkov2007_controls.sh`). Writes `zubkov2007_*.json`.
- `fig_measured_data.py` (Fig. 4), `fig_zubkov2007.py` (Fig. S6).
- `tait2005_digitize.py` and `zubkov2007_digitize.py`: digitization. They take the PDF of the article of Tait et al. and the image of Fig. 9 of the article of Zubkov et al., which are not distributed here.

## Reproducing

```
pip install -r requirements.txt
sh reproduce.sh
```

runs everything, except the drawing of the blind systems and the digitization, in the order in which the scripts depend on each other: about half an hour on
four cores. The outputs are written over those kept here, so `git diff` shows any difference.
`sh reproduce.sh law` runs one folder.

## Data

No new experimental data were generated. The CSV files hold points read from published figures, not the authors' original
data; the reading errors are stated in the scripts. Please cite the sources:

- S. L. Tait, Z. Dohnálek, C. T. Campbell, B. D. Kay, *J. Chem. Phys.* 122, 164708 (2005), doi:10.1063/1.1883630 (Figs. 5 and 6).
- R. S. Smith, R. A. May, B. D. Kay, *J. Phys. Chem. B* 120, 1979 (2016), doi:10.1021/acs.jpcb.5b10033 (Figs. 7 and 11).
- T. Zubkov, R. S. Smith, T. R. Engstrom, B. D. Kay, *J. Chem. Phys.* 127, 184707 (2007), doi:10.1063/1.2790432 (Fig. 9).
- W. Rudziński, T. Borowiecki, T. Pańczyk, A. Dominko, *Adv. Colloid Interface Sci.* 84, 1 (2000), doi:10.1016/S0001-8686(99)00022-6 (Fig. 11).

Rate equations used in `published_models/xia2007_uniform.py`: X. Xia et al., *Appl. Surf. Sci.* 253, 5851 (2007),
doi:10.1016/j.apsusc.2006.12.070; W. Rudziński, T. Pańczyk, *J. Phys. Chem. B* 104, 9149 (2000), doi:10.1021/jp000045m.

## License

- Code (`*.py`, `*.sh`): MIT License, in `LICENSE`.
- Printed outputs, computed data, digitized points, figures of the supplementary material (Figs. S1 to S6), and this text: Creative Commons Attribution 4.0
  International (CC BY 4.0), in `LICENSE-CC-BY-4.0.txt`. For the digitized points, please also cite the sources listed under Data.
- Figures of the article (`fig_two_limits`, `fig_energy_order_diagram`, `fig_initial_coverage`, `fig_measured_data`): not covered by these licenses. They are
  included for reading, and their reuse follows the terms of the article.

To cite: I. E. Cunha, "Supplementary material, code, and data for: An energy–order diagram for desorption from heterogeneous surfaces," Zenodo (2026),
https://doi.org/10.5281/zenodo.25660894.

## Note on the use of AI tools

The scripts were written, and the published figures digitized, with the assistance of an AI model (Claude Opus 5.6, Anthropic) under the author's direction.
