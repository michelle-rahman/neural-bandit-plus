# COMSW4726 Deep Learning for Data Science Final Project -- NeuralBandit Reproduction and Extensions

Reproduction and extension of *"A Neural Networks Committee for the Contextual Bandit Problem"* (Allesiardo, Féraud, Bouneffouf, 2014), for COMS 4726 Deep Learning (Michelle Rahman).

Everything is implemented using NumPy and evaluated on the Forest Cover Type dataset as a contextual bandit: 7 actions (the 7 cover types), reward 1 when the chosen action equals the true class, and regret measured against a 93% offline reference.

The accompanying paper is in [`paper/`](paper/) (`main.pdf`, with the LaTeX source `main.tex` and `references.bib`).

## What this repository contains

- **Reproduction** of the paper's algorithms (NeuralBandit1, 2 and 3 with EXP3) and its baselines (Banditron, LinUCB, CTS), on stationary data and non-stationary data.
- **Adopted readings of NB2 and NB3**: the same experiments with alternative readings of the NB2 and NB3 pseudocode, chosen after the literal reading failed to reproduce the paper's results.
- **Extension 1: importance-weight clipping** on NB1, NB2 and NB3. The update weight 1/P_t(k) can reach about 1,400 for explored actions. Clipping it at 2 reduces the variance at the cost of a biased update.
- **Extension 2: Adam and AdamW for NB1.** An adaptive optimizer that is much less sensitive to the weight's scale.
- **Extension 3: Adam with clipping on NB1.**

## Repository structure

```
notebooks/
  COMSW4726_final_project.ipynb          # the whole project: code, experiments, tables, diagnostics
paper/
  main.pdf, main.tex, references.bib     # the paper (ACM format)
figures/
  fig_reproduction_regret.png            # reproduction of the paper: NB1, NB2, NB3 against baselines
  fig_clipping_regret.png                # cumulative regret with and without clipping for NB1, NB2, NB3
  fig_nb1extension_accuracies.png        # NB1 accuracy by update rule (SGD, clipping, Adam, AdamW, Adam + clipping)
  fig_nb1extension_regret.png            # NB1 cumulative regret by update rule
results/
  summary.csv                            # stationary accuracy and drift regret, mean and std over seeds
  summary_full.csv                       # accuracy and final regret on both streams, mean and std over seeds
  grid_audit.json                        # NB1 hyperparameter audit (seed 0, 100k steps)
  grid_audit_clip.json                   # clipping cap audit
  grid_audit_adam.json                   # Adam learning-rate audit
  grid_audit_cts.json                    # CTS exploration-scale audit
requirements.txt
README.md
```

## Experimental setup

Scaled down from the paper to fit a free Colab CPU:

| | Paper | This reproduction |
|---|---|---|
| Steps per run | about 2.25M | 200,000 |
| Runs per algorithm | 10 | 3 |
| Accuracy window | last 100,000 | last 50,000 |
| Drift period (non-stationary) | 500,000 | 50,000 (3 drifts per run) |

Drift is a circular shift of the class labels. Spread is the population standard deviation over seeds (`np.std`, dividing by n), which is about 18% smaller than the sample form for 3 seeds. The notebook's *Deviations from the Paper's Setup* table lists every difference.

## Results

Mean ± std over 3 seeds, 200,000 steps. Stationary accuracy is over the last 50,000 steps; drift accuracy is the mean over the whole run, so it blends the phases. Regret is the final cumulative regret. The same table is in [`results/summary_full.csv`](results/summary_full.csv).

| Algorithm | Stationary accuracy | Stationary regret | Drift accuracy | Drift regret |
|---|---|---|---|---|
| Random | 0.144 ± 0.003 | 157,464 ± 170 | 0.143 ± 0.000 | 157,417 ± 36 |
| Always majority | 0.487 ± 0.001 | 88,449 ± 133 | 0.229 ± 0.000 | 140,124 ± 33 |
| Banditron | 0.519 ± 0.015 | 87,293 ± 328 | 0.411 ± 0.015 | 103,763 ± 3,079 |
| LinUCB | 0.719 ± 0.003 | 43,086 ± 98 | 0.422 ± 0.021 | 101,589 ± 4,181 |
| CTS | 0.716 ± 0.001 | 43,525 ± 462 | 0.424 ± 0.010 | 101,210 ± 2,073 |
| NB1 | 0.405 ± 0.058 | 105,087 ± 11,531 | 0.151 ± 0.055 | 155,821 ± 11,047 |
| NB2 (literal reading) | 0.553 ± 0.012 | 83,238 ± 2,341 | 0.424 ± 0.008 | 101,147 ± 1,578 |
| NB3 (literal reading) | 0.405 ± 0.048 | 103,936 ± 9,306 | 0.162 ± 0.050 | 153,596 ± 10,033 |
| NB2 (adopted reading) | 0.628 ± 0.017 | 66,928 ± 3,904 | 0.510 ± 0.047 | 84,063 ± 9,350 |
| NB3 (adopted reading) | 0.637 ± 0.047 | 64,167 ± 9,759 | 0.492 ± 0.058 | 87,669 ± 11,601 |
| NB1 + cap 2 | 0.707 ± 0.003 | 47,557 ± 104 | 0.529 ± 0.029 | 80,093 ± 5,783 |
| NB2 (adopted) + cap 2 | 0.737 ± 0.002 | 43,286 ± 205 | 0.642 ± 0.021 | 57,567 ± 4,261 |
| NB3 (adopted) + cap 2 | 0.729 ± 0.003 | 46,292 ± 116 | 0.656 ± 0.003 | 54,816 ± 639 |
| NB1 + Adam | 0.727 ± 0.006 | 43,771 ± 430 | 0.645 ± 0.003 | 56,919 ± 493 |
| NB1 + AdamW | 0.687 ± 0.005 | 49,720 ± 619 | 0.625 ± 0.003 | 60,913 ± 575 |
| NB1 + Adam + cap 2 | 0.752 ± 0.002 | 39,338 ± 148 | 0.660 ± 0.037 | 53,910 ± 7,470 |

### Figures

**Reproduction.** Cumulative regret of Random, Banditron, LinUCB, CTS, NB1, NB2 and NB3 (adopted readings) on the stationary and non-stationary streams.

![Reproduction: cumulative regret](figures/fig_reproduction_regret.png)

**Extension 1: importance-weight clipping.** Dashed lines are without clipping, solid lines with cap 2.

![Importance-weight clipping: cumulative regret](figures/fig_clipping_regret.png)

**Extension 2 and 3: Adam, AdamW and Adam with clipping on NB1.**

![NB1 update rules: accuracy](figures/fig_nb1extension_accuracies.png)

![NB1 update rules: cumulative regret](figures/fig_nb1extension_regret.png)

### Main findings

- The literal reading of the NB2 and NB3 pseudocode does not reproduce the paper's results (NB3 behaves like plain NB1). The adopted readings reproduce the non-stationary ordering (NB2 and NB3 beat Banditron) but not the paper's stationary accuracies (about 76% and 73%). The readings were adopted after seeing results, and NB3's adopted reading is the one least supported by the paper's Algorithm 3.
- Unclipped NB1 collapses. Clipping at 2 or using Adam removes the collapse, and Adam with cap 2 reaches 0.752 stationary accuracy, above LinUCB (0.719), with the lowest final regret on the stationary stream (39,338 against 43,086 for LinUCB).
- Under drift, clipped NB2 and NB3 and the Adam variants end with roughly half of LinUCB's regret. Adam with cap 2 has a larger spread across seeds there (± 7,470) and is within noise of clipped NB3.

## How to run

1. Open `notebooks/COMSW4726_final_project.ipynb` in Google Colab (a CPU runtime is enough).
2. Run the cells from top to bottom. Step 0 mounts Google Drive; all results are saved under `MyDrive/nb_project/`.
3. Every full run is saved and skipped if it already exists, so rerunning a cell reloads saved results. The complete set of runs takes several hours of CPU time, mostly the NB2 and NB3 runs.
4. If the Colab runtime resets, rerun the definition cells and the setup cell that redefines `FACTORIES` and the result loaders, then the cells that register the Adam algorithms and CTS. Saved results on Drive load without rerunning any experiment.

The dataset is downloaded with `sklearn.datasets.fetch_covtype` and binarized in the notebook (Step 1 and 2); the cached copy is `covtype_binary.npz` on Drive.

Dependencies are in `requirements.txt` (NumPy, pandas, matplotlib, scikit-learn). The notebook was run on Google Colab.

## Limitations

- 3 seeds, 200,000 steps and a 50,000-step drift period, compared with 10 runs, about 2.25M steps and a 500,000-step period in the paper. Run length was not tested for the adopted NB2 and NB3.
- Adam and AdamW were tested on NB1 only, not inside the NB2 and NB3 committees.
- Update variance was not measured directly (only rewards were saved), so the variance explanation for the clipping and Adam gains is inferred from the outcomes.
- The literal-versus-adopted readings, and the Eq. 1 greedy-arm reading, are open interpretation choices; only the first was tested.

## References

- Allesiardo, R., Féraud, R., and Bouneffouf, D. *A Neural Networks Committee for the Contextual Bandit Problem.* Neural Information Processing (ICONIP 2014), LNCS 8834, pp. 374-381, Springer, 2014.
- Blackard, J. *Covertype* [Dataset]. UCI Machine Learning Repository, 1998. https://doi.org/10.24432/C50K5N
