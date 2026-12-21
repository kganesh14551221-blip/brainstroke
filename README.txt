Brain Stroke Prediction - Flask app (rebuilt from the project report)

Files
- app.py                 Flask backend (typos from the report fixed)
- templates/index.html   Health data form (10 inputs)
- train_model.py         Trains 4 models on stroke.csv, prints real metrics, saves model.pkl
- test.py                Quick check: GET / works; /predict needs model.pkl
- report_extracted.md    Text extracted from "final doc team-3.docx"

Missing (not in the uploaded zip)
- stroke.csv  -> your dataset; put it next to train_model.py
- model.pkl   -> created by train_model.py (or use your own from the notebooks)

Run
  pip install flask scikit-learn
  python train_model.py   # creates model.pkl and model_results.csv
  python app.py           # open http://127.0.0.1:5000
