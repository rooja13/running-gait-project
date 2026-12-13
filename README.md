# Running Analysis Gait Project

## Run the prediction UI

Create and activate the project environment, then launch Streamlit from the
repository root:

```powershell
conda env create -f environment.yml
conda activate gait_ml
streamlit run app/app.py
```

The UI loads the fitted QDA, logistic-regression, and random-forest artifacts
from their respective `results` folders. If an artifact is missing, run its
training script from the repository root to regenerate it.