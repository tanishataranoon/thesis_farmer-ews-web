# Krishi early warning - online demo

Website of the thesis "Explainable 7-day early warning of drought, heatwave and compound dry-hot
events for 16 districts of northwest Bangladesh" (University of Asia Pacific).

This repository holds only the website and forecasts that were already made. The forecasting
model runs on the researchers' computer once a day; `outputs/web/live/predictions_live.csv`
is updated after each run.

Run locally:   pip install -r requirements.txt   then   python app/server.py
Public mode:   python app/server.py --online      (used by Render)

The Gemini key is read from the environment variable GEMINI_API_KEY. It is not in this repository.
Research demo only - not an official warning service.
