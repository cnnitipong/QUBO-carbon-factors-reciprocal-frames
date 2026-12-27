# QUBO sizing of multi-material reciprocal frames for carbon, energy and stiffness

Analysis code, input data and results for the paper

> N. Praphaphankul and K. Tiprak, *Carbon, energy and stiffness trade-offs in multi-material reciprocal frames: a stress-gated QUBO formulation with constructability coupling*, manuscript for *Engineering Structures*, 2026.

Every group of members of a three-dimensional reciprocal frame (nexorade) takes one material and section from a catalogue of steel tubes, glulam rectangles and, optionally, reclaimed steel lots. The choice is written as a quadratic unconstrained binary optimisation problem with embodied carbon, embodied energy and the virtual work of the loads as objectives. One frame analysis of the current design supplies

- the change in virtual work for every group and option (frozen displacements),
- a stress gate that removes options with a utilisation above one (frozen forces),
- a deflection inequality with timber creep (adjoint analysis and binary slack bits).

The problem is solved by simulated annealing with a greedy descent on an ordinary computer. Every proposed design is analysed again, and only designs that pass both limit states are reported.

## Install and test

```bash
pip install -r requirements.txt
python src/test_model.py       # geometry, symmetry, equilibrium
python src/test_fastcore.py    # fast code against the reference implementation
```

`numpy` is enough for the searches. `scipy` makes them faster and `openseespy` is needed only for the verification.

## Use it on one frame

```python
import sys; sys.path.insert(0, 'src')
import campaign as K, fastcore as C, mo2_lib as L

space = K.space('sq2')                                # 'fan', 'sq2', 'sq5', 'hex' or 'dome'
log = []
for weights in ((.8, .1, .1), (.4, .2, .4), (.1, .1, .8)):   # carbon, energy, stiffness
    C.qubo_run(space, weights, 'ws', seed=0, log=log)
for r in L.front(log):
    print(round(r['ec']), 'kgCO2e', round(r['vw']), 'Nm', [space.cat[i]['label'] for i in r['idx']])
```

For another frame, write a generator that returns an `RFModel` (see `src/nexorade.py`) and add it to `model()` in `src/mo2_lib.py`. The catalogue and the emission factors are in `MAT` and `catalogue()` in the same file.

## Frames

| Key | Frame | Members | Groups | Reference length (m) | Plan area (m2) |
|---|---|---|---|---|---|
| `fan` | fan unit | 4 | 4 | 2.0 | 8.0 |
| `sq2` | square frame, 2 x 2 fans | 12 | 6 | 7.5 | 56.2 |
| `sq5` | square frame, 5 x 5 fans | 60 | 15 | 9.0 | 81.0 |
| `hex` | hexagonal frame, 54 fans | 90 | 15 | 12.0 | 93.5 |
| `dome` | dome, 54 fans, rise 3.15 m | 90 | 15 | 18.5 | 268.8 |

The characteristic area load is 1.0 kN/m2 (0.5 permanent, 0.5 variable) plus self-weight. The limits are a utilisation of one at 1.5 times the load and a final deflection of L/250 with k_def = 0.6.

## Emission factors per kilogram (modules A1 to A3)

| Material | Carbon (kgCO2e) | Energy (MJ) | Source |
|---|---|---|---|
| Steel tube | 1.55 | 21.5 | ICE v3 (carbon), ICE v2 (energy) |
| Steel tube, electric-arc furnace | 0.47 | 10.0 | ICE v2 |
| Reclaimed tube, low / high | 0.10 / 0.33 | 1.5 / 4.0 | carbon after Berglund-Brown and Ochsendorf (2025); energy assumed |
| Glulam GL24h | 0.512 | 12.0 | ICE v3 (carbon), ICE v2 (energy) |
| Glulam with stored carbon | -0.896 | 12.0 | ICE v3 |

## Studies

Run times are for eight cores of a desktop computer unless stated otherwise.

| Study | Script | Result | Time |
|---|---|---|---|
| Model tests | `test_model.py`, `test_fastcore.py` | printed | 1 min, one core |
| All 16.8 million designs of `sq2`, nine scenarios | `enumerate_sq2.py` | `data/exact_sq2.json` | 15 min |
| Accuracy of the surrogates and of the annealing | `checks.py` | `data/checks/` | 4 min |
| All designs of `fan`; QUBO, NSGA-II and random search, 30 seeds; reclaimed lots; section types | `campaign.py` | `data/runs/` | 4 h |
| NSGA-II from the uniform designs, the same with the computing time of a QUBO sweep, ablation | `extras.py` | `data/runs/` | 2 h |
| Exchange search for the lowest carbon, 27 studies | `min_carbon.py` | `data/min_carbon/` | 30 min |
| Plain descent with 165 analyses | `descent165.py` | `data/descent165.json` | 1 min, one core |
| Exact minimum of `sq2` for tighter deflection limits | `target_sq2.py` | `data/target_sq2.json` | 3 min, one core |
| Computing times | `timing.py` | `data/timing.json` | 9 min, one free core |
| Statistics of all studies | `aggregate.py` | `data/summary.json` | 1 min, one core |
| Parts of the utilisation by member group | `components.py` | `data/components.json` | seconds |
| Effect of modelling assumptions | `sensitivity.py` | `data/sensitivity.json` | seconds |
| Comparison with OpenSees | `verify_opensees.py` | `verification/opensees_check.json` | seconds |

`sh run_all.sh 8` runs everything in this order. Each file in `data/runs` holds the front of one run (`front`), its hypervolume (`hv`) and every analysed design (`evals`: option string, carbon, energy, virtual work, utilisation, final deflection, admissible). The long runs of NSGA-II (`long_*`, `time*`) hold the front only, and `exact.json` holds all designs of the fan unit.

## Code

| File | Content |
|---|---|
| `frame3d.py` | three-dimensional frame analysis |
| `reciprocal_geom.py`, `nexorade.py` | frame model, fan unit and the larger frames |
| `sections.py` | steel tubes |
| `mo2_lib.py`, `qubo.py` | reference implementation of the catalogue, the checks and the binary problem |
| `fastcore.py` | vectorised version used for all runs |

## Author and licence

Nitipong Praphaphankul, Faculty of Architecture, Chulalongkorn University. MIT licence, see `LICENSE`. To cite the code, see `CITATION.cff`.
