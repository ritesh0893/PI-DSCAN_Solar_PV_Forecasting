# PI-DSCAN_Solar_PV_Forecasting
PI-DSCAN forecasts short-term solar power using a physics-informed dual-stream cross-attention network, embedding clear-sky and ramp-rate constraints into its loss. Validated across four climates against six baselines, it shows strong ramp-safety and median-error performance, plus incidental resilience to sensor-spoofing attacks
PI-DSCAN: Physics-Informed Dual-Stream Cross-Attention Network for Cyber-Resilient Solar Power Forecasting

M.Tech dissertation project — "Physics-Informed Dual-Stream Attention Networks for Cyber-Resilient Solar Power Forecasting Under Severe Weather Transients."

Presented by Ritesh Kumar (24901723), under the supervision of Dr. Banalaxmi Brahma, Department of Computer Science and Engineering, Dr. B. R. Ambedkar National Institute of Technology Jalandhar.

📖 Overview

PI-DSCAN is a deep learning architecture for short-term (15-minute-ahead) solar power forecasting that embeds physical constraints directly into training, rather than relying purely on data-driven learning. It:

Splits the input into a trend stream and a weather-residual stream, fused via bidirectional cross-attention, to avoid one signal dominating training.
Trains with PIRRL (Physics-Informed Ramp-Rate Limiting) loss — an asymmetric ramp-rate penalty plus a clear-sky ceiling penalty, both derived from pvlib's physical irradiance model and calibrated per site from each site's own training data.
Produces a point forecast plus P10/P90 uncertainty quantiles via softplus-constrained heads, guaranteeing valid interval ordering by construction.
Is validated against 6 baselines (Persistence, Vanilla-LSTM, CNN-LSTM, XGBoost, Transformer-PV, iTransformer) across 4 climatically distinct sites, and stress-tested against a simulated sensor-spoofing (False Data Injection) attack.
📂 Repository Structure
├── PI_DSCAN_v23_calibrated_THESIS.ipynb   # Main pipeline — Alice Springs, Jalandhar, Singapore
├── PI_DSCAN_Yulara_THESIS.ipynb           # Same pipeline applied to the Yulara site (real DKASC data)
├── tables.txt                             # Raw console output / result tables from the main run
├── yulara_final.txt                       # Raw console output / result tables from the Yulara run
├── PI_DSCAN_Viva_Voce_APA_final_REVISED_numbered_refs_1.pptx  # Presentation deck
└── README.md

Each notebook runs the same 15-phase pipeline end-to-end:

Phase	What it does
0–1	Environment setup, data loading (real SCADA data or synthetic pvlib-generated data)
2	pvlib clear-sky physics coupling and weather-regime labelling (clear / transient / overcast)
4–5	Trend/residual decomposition, tensor windowing and train/val/test splitting
6–7	PI-DSCAN architecture (dual-stream Bi-LSTM + cross-attention) and PIRRL loss
8	Multi-site, multi-model training (PI-DSCAN + 6 baselines)
9, 9c, 9e, 9f	Metrics evaluation, post-hoc bias calibration, OOF-stacked fusion (PI-DSCAN+), quantile uncertainty evaluation
12–13	Ablation study, per-regime RMSE decomposition, multi-seed stability check, parameter-capacity diagnostics
—	Cyber-resilience (FDI attack) demonstration
Appendix	Auto-generated thesis figures (architecture diagram, learning curves, rank heatmap, ablation chart, etc.)
⚙️ Requirements
Python 3.9+
Jupyter Notebook or JupyterLab (or VS Code with the Jupyter extension)

Core libraries used across the notebooks:

bash
pip install tensorflow numpy pandas scikit-learn xgboost pvlib matplotlib seaborn scipy statsmodels

If you hit an import error for a specific package not listed here, check the first code cell of each notebook (# ── INSTALL DEPENDENCIES ──) — it installs anything else required.

▶️ How to Run
Clone the repository and open it in Jupyter/JupyterLab/VS Code.
Install dependencies (see above).
Run notebooks top to bottom, in cell order — later phases depend on variables (trained models, tensors, dataframes) created in earlier phases within the same kernel session. Do not skip cells or run out of order.
Start with PI_DSCAN_v23_calibrated_THESIS.ipynb (covers Alice Springs, Jalandhar, Singapore).
Run PI_DSCAN_Yulara_THESIS.ipynb separately (independent kernel session) for the Yulara site.
Expect a full run to take a while — training runs all 7 models (PI-DSCAN + 6 baselines) per site, plus ablation and multi-seed stability checks. A GPU is recommended but not required.
Generated figures/tables print inline and are also assembled in the appendix phase at the end of each notebook.

Note on data: Alice Springs and Yulara use real PV/weather data (sourced from DKASC — Desert Knowledge Australia Solar Centre); Jalandhar and Singapore use pvlib-generated synthetic data driven by each site's real latitude/longitude and clear-sky model, since real historical PV datasets weren't available for those locations. This is disclosed explicitly in the notebooks and thesis.

📊 Key Results (summary)
Site	PI-DSCAN RMSE rank (of 7)	Notes
Alice Springs	4th	Only neural model with positive (over-prediction) bias
Yulara	3rd	Independent within-climate generalization test
Jalandhar	4th	Ramp threshold saturates at ceiling (smoother monsoon transitions)
Singapore	1st (clear regime)	4th in overcast regime
Ablation study: cross-attention is the single largest contributor to accuracy; removing PIRRL barely changes RMSE (it targets ramp-safety, not average accuracy).
Statistical significance: 18/18 Wilcoxon signed-rank comparisons vs. baselines are significant (p < 0.05); PI-DSCAN wins the median-absolute-error comparison in 15 of 18.
Fusion (PI-DSCAN+): OOF-stacked ensemble with XGBoost matches or beats individual baselines at 3 of 4 sites.
Cyber-resilience case study: under a simulated sensor-spoofing attack, PI-DSCAN's clear-sky ceiling constraint suppressed the falsified reading, while a physics-blind LSTM baseline propagated it — an illustrative finding, not a full security audit.

Disclosed limitations: underperformance at Yulara relative to a simple LSTM baseline; ramp-threshold saturation at Jalandhar/Singapore; raw quantile-interval coverage not yet calibrated to nominal targets.

🧾 Citation

If you use or reference this work, please cite:

Kumar, R. (2025). Physics-Informed Dual-Stream Attention Networks for Cyber-Resilient
Solar Power Forecasting Under Severe Weather Transients. M.Tech Dissertation,
Dr. B. R. Ambedkar National Institute of Technology Jalandhar.
📬 Contact

Ritesh Kumar — Roll No. 24901723, Department of Computer Science and Engineering, NIT Jalandhar. For questions about running the code or reproducing results, please open a GitHub Issue on this repository.
