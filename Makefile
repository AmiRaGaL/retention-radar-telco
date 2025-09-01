.PHONY: train api app drift

train:
\tpython -m src.train

api:
\tuvicorn src.serve_api:app --host 0.0.0.0 --port 8000

app:
\tstreamlit run app/streamlit_app.py

drift:
\tpython -m src.drift_report
