# Cross-fitted topology evaluation

This offline extension complements the original exploratory notebook. Its
probability plots used predictions on all available events, including training
rows; the new pipeline assigns every event a prediction from an outer fold in
which that event was held out. The original figures have not been regenerated.

## Run

```bash
python -m pip install -r requirements.txt
python evaluate_topology.py data/raw/data.tab --folds 5 --output topology_report.json
python -m unittest discover -s tests
```

Provide the IceCube data table referenced by the original README. Expected
columns are `energy` (finite, strictly positive), `drlogl` (finite), and
`reconstruction` (Track or Shower). Track is explicitly the positive class.
Log-energy and reconstruction quality are model inputs. Event-level folds
assume independent events; if multiple rows represent the same observation,
grouped splitting would be necessary.

Four fixed baselines share the same stratified outer folds:

- Energy-only logistic regression (ablation).
- Logistic regression with both features.
- A class-balanced random forest.
- The same forest strategy with sigmoid probability calibration, fit using
  inner cross-validation within each outer training fold.

The JSON report provides average precision, ROC AUC, balanced accuracy, Brier
score, log loss, calibration bins and expected calibration error. Calibration
is assessed on held-out events; with a small dataset, estimates can be noisy
and are descriptive. Class-balanced raw-model scores need not represent
physical event probabilities. These results do not estimate the underlying
neutrino population independently of detector selection.

The stress test varies drlogl on held-out events using 0, 0.1, 0.25 and 0.5
times the training-fold standard deviation, with a shared seeded perturbation.
No model is retrained on noisy test events. This is a sensitivity experiment,
not a detector noise simulation. Energy summaries report observed Track
fractions with descriptive Wilson intervals and mean out-of-fold model scores;
the intervals are not uncertainty bounds for the model's predictions.

All tests use synthetic data; no new IceCube performance or scientific results
are claimed until the observational table is supplied and evaluated.
