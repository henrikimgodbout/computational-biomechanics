# Computational Biomechanics

Two small biomechanics case studies in Python, rebuilt from UBC Biomedical Engineering coursework. Each comes with tests and figures you can regenerate.

| Case study | Question | What it shows |
|---|---|---|
| [Head Injury Criterion](#1-head-injury-criterion-hic) | How severe is each head impact in a set of acceleration traces? | Numerical integration, verification against closed-form results, a 60x faster algorithm |
| [Knee loading in cutting postures](#2-knee-loading-in-static-cutting-postures) | Does shank angle change knee loading during a soccer-style cut? | Force-plate processing, a simple musculoskeletal model, constrained optimisation, and checking earlier results against the raw data |

```bash
pip install -r requirements.txt
python -m pytest          # 14 tests
python hic/run_hic.py     # HIC results and figures
python acl/run_acl.py     # knee-loading results and figures
```

---

## 1. Head Injury Criterion (HIC)

<img src="figures/hic_example_impact.png" width="560" alt="Synthetic head impact with its HIC window highlighted">

HIC is a standard measure of head-impact severity used in helmet and vehicle-safety testing:

$$\mathrm{HIC} = \max_{t_1, t_2}\; (t_2 - t_1)\left[\frac{1}{t_2 - t_1}\int_{t_1}^{t_2} a(t)\,dt\right]^{2.5}, \qquad t_2 - t_1 \le 36\ \text{ms}$$

with acceleration $a$ in g. The search covers every allowed start and end time, so the calculation grows quickly with the number of samples.

**Origin.** This rebuilds a BMEG course assignment that computed HIC for 829 recorded impacts (160 samples each at 3200 Hz). The course data is not public, so this version uses a **synthetic dataset with the same structure**: half-sine pulses with random peaks, durations and onsets plus sensor noise ([`hic/synthetic.py`](hic/synthetic.py)). The numbers describe made-up impacts, not real athletes.

**Two implementations, identical results** ([`hic/hic.py`](hic/hic.py))

- `hic_bruteforce`: a direct double loop over every (t₁, t₂) pair. Easy to check by eye, used as the reference.
- `hic_vectorized`: computes the cumulative integral once, then evaluates every window of a given length across all impacts in one array operation.

| | Runtime, 829 impacts | Agreement |
|---|---|---|
| Brute-force loop | ~4.5 s | reference |
| Vectorized | ~0.07 s (**about 60x faster**) | max relative difference 1.6 × 10⁻¹⁵ |

*Measured on a standard cloud CPU. Times vary by machine.*

**Checked against the original assignment.** I reran this code on the real course dataset, which is not included here. It flags the **same 15 impacts with HIC > 100** as my original 2025 solution. It takes **0.06 s instead of ~24 s** for the original triple loop on the same machine, about **400x faster**. The original averaged raw samples, while this version uses trapezoidal integration. That changes individual HIC values by 0.3% at the median, but not which impacts exceed 100.

**Verification** ([`tests/test_hic.py`](tests/test_hic.py))

- A square pulse of amplitude A and duration T ≤ 36 ms has the exact answer HIC = T·A^2.5, and both methods match it.
- For long pulses the window is capped at 36 ms.
- At 3200 Hz, half-sine pulses agree within 2% with a 20x finer sampling.
- The vectorized and brute-force methods return the same HIC and the same window for every test impact.

<img src="figures/hic_distribution.png" width="560" alt="Distribution of HIC values across synthetic impacts">

**Limits.** HIC summarises one acceleration trace. It is not a diagnosis, and thresholds such as HIC = 100 are screening flags, not injury predictions.

---

## 2. Knee loading in static cutting postures

<img src="figures/acl_knee_moment.png" width="560" alt="External knee moment by posture, original report versus re-analysis">

**Question.** Cutting manoeuvres are a common setting for non-contact ACL injuries. Does the angle between the shank and the ground change how much the knee is loaded?

**Experiment** (BMEG 330 group project, 2 students). One participant (me) held three static cutting postures on a force plate: a self-selected **normal** cut (shank at 54° to the ground), an **upright** cut (77°) and a **low** cut (37°). Shank angles were measured from posture photos.

**Pipeline** ([`acl/acl_model.py`](acl/acl_model.py))

1. Load the six force-plate channels (AMTI BP400600, 1000 Hz) and find the steadiest loaded one-second window (least variation in vertical force while the participant is on the plate).
2. Average forces and moments, and compute the centre of pressure: COPₓ = −Mᵧ/F_z, COPᵧ = Mₓ/F_z.
3. Model the shank-foot segment (0.54 m) as a rigid link from the ground contact to the knee. The vertical ground reaction force then acts at a horizontal lever arm L·cos θ from the knee.
4. Estimate quadriceps (vastus lateralis) and hamstring (biceps femoris long head) forces by minimising F²_VL + F²_BF. The constraints are knee-moment balance, hamstrings ≥ 20% of quadriceps, and both forces ≥ 0, with moment arms from the literature (40 mm and 26 mm). The closed-form solution is checked against a numerical optimiser (SciPy SLSQP).

**Results**

| Posture | Shank angle | Vertical force | Lever arm | External knee moment | F_VL | F_BF |
|---|---|---|---|---|---|---|
| Normal | 54° | 632 N (0.79 BW) | 0.32 m | **201 N·m** | 5.8 kN | 1.2 kN |
| Upright | 77° | 762 N (0.95 BW) | 0.12 m | **90 N·m** | 2.6 kN | 0.5 kN |
| Low | 37° | 538 N (0.67 BW) | 0.43 m | **231 N·m** | 6.6 kN | 1.3 kN |

A more upright shank gave the lowest knee moment, less than half that of the normal and low cuts, even though the participant put the most weight through the leg in that posture. The difference comes from geometry: an inclined shank moves the ground reaction force further from the knee.

### Checking the original results against the raw data

The original report reached the same ranking (upright lowest) but with moments roughly twice as large. It explained the low cut's high moment by a higher vertical force. Re-processing the raw files showed why both differ:

<img src="figures/acl_force_windows.png" width="620" alt="Vertical force traces showing the window used originally (before stepping on the plate) and the loaded window used here">

- **The original averages came from the first 0.5 s (500 samples) of each file, recorded before the participant stepped on the plate.** The averages of channel 2 over those samples reproduce the report's "vertical force" exactly (−1.258, −2.518 and −1.368, reported as kN). The vertical force was about 0 N at that point.
- **Channel 3 is the vertical force.** It rises to about body weight (798 N) when the participant stands on the plate. Channel 2 is a small horizontal force.
- **The lever arm mixed axes.** The original used |COPₓ − 0.05 m|, where 0.05 m was half the segment's width. Here the lever arm comes from the shank angle and segment length.
- **The low cut did not have the highest vertical force.** It had the lowest (538 N), so its high knee moment comes from its long lever arm, not from extra force.

The conclusion holds, and its explanation is now correct. [`tests/test_acl.py`](tests/test_acl.py) checks the original values against the raw data.

**Assumptions and limits**

- Channel order [Fx, Fy, Fz, Mx, My, Mz] in N and N·m and the 1000 Hz sampling rate were confirmed from the plate's original `.bsf` recordings, which store the same samples in lb and in-lb.
- The low-cut file contained the same 30,000-sample trial four times. One copy is used.
- This is one participant (me) in static postures with a 2-muscle model. Muscle forces are comparative model outputs, not measurements, and none of this predicts ACL injury.
- The model ignores the horizontal ground reaction force's contribution to the knee moment, so it slightly over- or under-estimates the moment depending on sign convention.

**Contribution.** Course project with teammate Josh Njongwe. I designed the experiment, was the participant on the force plate, calculated the shank angles and wrote the background, methods and discussion. The original analysis used hand calculations, with MATLAB for the muscle-force optimisation. This Python re-analysis, including the raw-data check, was done independently after the course.

---

## Repository layout

```
hic/            HIC implementations, synthetic data generator, analysis script
acl/            force-plate model, analysis script, data/ (three raw trials)
figures/        figures produced by the scripts
tests/          pytest checks for both case studies
```

## Tools

Python · NumPy · SciPy · Matplotlib · pytest. Developed with help from an AI assistant (Claude) for code review, testing and documentation. All results were rerun and checked.

## References

- Krevolin, Pandy & Pearce (2004), *Moment arm of the patellar tendon in the human knee*, J. Biomech. 37(5).
- Yu et al. (1999), *Lower extremity biomechanics during cutting tasks*, Clin. Biomech. 14(7).
- Colby et al. (2000), *Electromyographic and kinematic analysis of cutting maneuvers*, Am. J. Sports Med. 28(2).
- Versace (1971), *A review of the severity index*, SAE Technical Paper 710881 (origin of HIC).
