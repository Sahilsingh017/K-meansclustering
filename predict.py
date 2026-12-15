from pathlib import Path
import joblib
import pandas as pd

path = Path(__file__).resolve().parent / 'models/kmeans_model.pkl'
if not path.exists():
    raise SystemExit('Run python main.py first.')
bundle = joblib.load(path)
income = float(input('Annual income in thousands of dollars: '))
score = float(input('Spending score (1-100): '))
if income < 0 or not 1 <= score <= 100:
    raise SystemExit('Invalid income or spending score.')
X = pd.DataFrame([[income, score]], columns=bundle['features'])
cluster = bundle['model'].predict(bundle['scaler'].transform(X))[0]
print('Predicted customer cluster:', cluster)
