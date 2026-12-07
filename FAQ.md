# FAQ

### Is this a satisfaction classifier?

No. The dataset is called Airline Passenger Satisfaction, but the target is `Class` (Business, Eco, Eco Plus). The `satisfaction` column is removed from the features. The README notes that any screenshot showing `satisfied` / `neutral or dissatisfied` classes is an old image, not a result of this project.

### Why does the Random Forest have higher accuracy but lower F1 macro?

Eco Plus is about 7% of the data. The MLP uses balanced class weights (`compute_class_weight`) in its loss; the Random Forest runs with default scikit-learn settings and no class weights. In the committed reports the forest finds 1% of Eco Plus passengers and the tuned MLP 41%, so the forest wins on overall accuracy and loses on the macro average. The conclusions printed by `experiment.py` list the missing `class_weight="balanced"` on the forest as an uneven comparison.

### Why are there 19,483 test rows when `test.csv` has 25,976?

The two Kaggle files are combined (129,880 rows) and re-split 70/15/15. The test split is 15% of the total.

### Will I get exactly the same numbers?

Not necessarily. `ustaw_seedy` seeds Python's `random` and NumPy, and the split and Random Forest use `random_state=42`, but PyTorch is not seeded and the committed run used Apple's MPS backend. MLP results can shift slightly between runs and devices.

### How long does a run take?

It trains 18 grid configurations plus the baseline and tuned models on about 91,000 rows. A GPU (CUDA or MPS) is picked automatically when available; on CPU, and in Docker, expect a much longer run.

### The dashboard says there are no results.

Results are committed, so this only happens if `results/airline/` was deleted. Run `python3 run_experiment.py` or use the sidebar button.

### Can I open the notebook to see results?

The notebook in `docs/` has no saved outputs. Use the files in `results/airline/` or run it yourself.

### Does running the experiment modify tracked files?

Yes. It overwrites the CSV, TXT, JSON and PNG files in `results/airline/`.
