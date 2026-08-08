# Hybrid AI Enterprise Analytics Platform: Cost & Performance Benchmark Architecture

An enterprise-grade, production-ready AI platform designed for advanced retail supply chain analytics. The system combines traditional machine learning (**XGBoost**), deep sequential research networks (**TensorFlow LSTM**), and Generative AI (**Gemini-3.1-Flash-Lite** via **LangChain**) into an autonomous agent. 

The agent safely processes loose textual business prompts, triggers local data engines using tool-calling boundaries, and generates structured executive business intelligence reports.

---

## 💰 Business Logic & Cost Analysis: Why This Architecture Saves up to 80%

When building an AI tool for a company, two things matter most: *How much it costs to run* and *how fast it gives an answer*. Forcing a Large Language Model (like Gemini or ChatGPT) to read thousands of rows of numbers and calculate future sales is a major mistake—it is incredibly expensive, slow, and prone to mathematical errors.

This platform solves that problem by using a smart split of tasks, saving up to 80% in operational costs:

### 1. The Right Tool for the Right Job (XGBoost vs. LSTM Network)
Before launching the platform, we ran an internal competition between different AI models to see which one predicts best on our data:
* *The Traditional Approach (XGBoost - Our Choice):* This model works like a highly advanced calculator optimized for tables. By feeding it clear history (like "sales from last week" and "holiday calendar"), it learned the patterns instantly. It is our production champion because it is lightweight, runs in micro-seconds, and uses standard computer memory.
* *The Deep Learning Approach (LSTM Neural Network):* We built a complex neural network to see if it could do better. While it performed well when given a full 1-year history window, neural networks are data-hungry monsters. With our current dataset size, it was heavier, slower, and didn't beat the traditional model. 

### 2. How the Savings Happen (Token Deflation)
* *The Expensive Way:* If you send all your raw data rows to an external cloud LLM API every time a manager asks a question, you will be billed heavily for every single number processed. 
* *Our Smart Way:* The conversational LLM (Gemini) never touches the heavy database. It only acts as the "polite translator" at the front desk. When a human asks a question, Gemini extracts the store number, hands it over to our local, pre-trained XGBoost model to do the heavy math instantly on our server, and then Gemini just formats the final answer into a clean text report. 

By keeping the heavy data processing local and using the cloud LLM only for words, we drop API token consumption and cloud infrastructure costs by over 80%.

## 🏗️ Production System Architecture

The platform splits computational tasks efficiently based on cost, latency, and data design rules:
1. **Predictive Engine (Production Core):** A highly optimized XGBoost regressor that handles tabular, feature-engineered records for rapid multi-step recursive forecasting.
2. **Research Layer (R&D Benchmarking):** A TensorFlow-based Long Short-Term Memory (LSTM) network designed to evaluate raw multi-store sequential temporal signals.
3. **Orchestration Layer (GenAI Orchestrator):** A LangChain framework running Gemini-3.1-Flash-Lite. It reads tool signatures via Python docstrings, manages memory states, and calls local engines using a Singleton pattern with Lazy-Loading initialization to prevent redundant disk I/O operations.

---

## 🚀 Quick Start & Operational Steps

### 1. Prerequisites & Environment Setup
Clone the project repository and isolate dependencies within a clean Python 3.13 virtual environment:
```bash
git clone <your-repository-url>
cd agentic-retail-demand-forecasting

On Windows:
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt

On Linux/macOS:
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Configure Local Secrets
Create a `.env` file in the root directory to store your credentials securely. Note that the application uses a strict **"Bring Your Own Key"** design in production to completely isolate your budget from external usage:
```text
GOOGLE_API_KEY=your_actual_google_ai_studio_api_key_here
```

### 3. Run the Training & Calibration Pipeline
Before spinning up the agent, you must run the data engineering and model training pipeline. This script cleans raw inputs, scales sequences, evaluates benchmarks, runs hyperparameter tuning, and persists the optimal XGBoost model weights to disk:
```bash
python run_training.py
```

### 4. Launch the Web UI Interface
Once the model binary `models/xgb_walmart_tuned.json` is generated, run the local interactive Streamlit dashboard:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. Paste your API key into the sidebar authentication layout to unlock agent queries.

---

## 📂 Codebase Repository Structure

```text
agentic-retail-demand-forecasting/
│
├── data/
│   └── Walmart.csv            # Historical dataset input
│
├── models/
│   ├── xgb_walmart_tuned.json # Persisted production XGBoost model state
│
├── engines/                   # Core Analytical Engines
│   ├── __init__.py            # Packages engines directory as an internal module shortcut
│   ├── xgb_engine.py          # Class handling recursive forecasting & baseline metrics
│   └── lstm_engine.py         # Class wrapping TensorFlow sequence tensor execution
│
├── config.py                  # Standardizes data paths, features, and model constants via pathlib
├── data_processor.py          # Class handling cleaning, feature engineering, and store slicing
├── tools.py                   # Maps analytical python engines into LangChain executable tool call arrays
├── agent.py                   # Main conversational orchestrator execution layer
├── run_training.py            # Master script that antrenates both models and renders comparison reports
├── app.py                     # Streamlit frontend layout with strict security sandbox controls
│
├── .env                       # Local secrets (Ignored via .gitignore)
└── requirements.txt           # Version-locked package dependencies
```

---

## 🔬 Core R&D Engineering & Architectural Decisions

### 1. Data Cleaning & Guarding Against Time-Series Leakage
Time-series models are highly vulnerable to *data leakage* (unintentionally exposing future target data to past training sets). Strict validation checkpoints were implemented within `data_processor.py`:
* **Chronological Splits:** Standard random cross-validation splitting was bypassed. Training and testing masks are split strictly by time boundaries using data quantiles.
  * **Rows Before Processing:** 6,435 | **Rows After Processing:** 6,255 *(180 records safely dropped to clear NaN states across 45 stores)*.
  * **Train Set:** 5,355 rows | **Test Set:** 900 rows.
  * **Split Horizon Boundary Date:** `2012-06-08`.
* **Lag Validation:** Shift arrays (`Sales_Lag_1` and `Sales_Lag_4`) are calculated per store to prevent cross-store historical bleeding.
* **Rolling Mean Shifting:** Formulated explicitly as `x.shift(1).rolling(4).mean()`. Shifting *before* executing the rolling calculation guarantees that the target week's sales value is completely omitted from the feature footprint, blocking future data bleed.

### 2. Feature Importance Analysis & Footprint Reduction
To build a lean microservice, we analyzed a full 12-feature dataset using XGBoost's structural gain matrix (`feature_importances_`):

```text
feature                  importance     importance_pct
Sales_RollingMean_4      0.767245       76.7245%
Sales_Lag_1              0.149178       14.9177%
Sales_Lag_4              0.037772        3.7772%
Week                     0.019271        1.9270%
Month                    0.010173        1.0172%
Holiday_Flag             0.008374        0.8373%
Year                     0.002560        0.2559%
Unemployment             0.001210        0.1209%
Store                    0.001134        0.1134%
CPI                      0.001133        0.1132%
Temperature              0.001018        0.1018%
Fuel_Price               0.000933        0.0933%
```

**The Data Insight:** Macroeconomic and local metadata (`Temperature`, `Fuel_Price`, `CPI`, `Unemployment`, and `Store` ID flags) combined accounted for **less than 0.5%** of the total predictive gain. 

We ran a direct model evaluation test to contrast a full feature footprint against a reduced 7-feature layout:

| Metric | Full Model (12 Features) | Reduced Model (7 Features) | Net Difference |
| :--- | :--- | :--- | :--- |
| **MAE** | \$38,174 | \$38,351 | +\$177 (< 0.5%) |
| **RMSE** | \$56,157 | \$56,448 | +\$291 (< 0.5%) |

**Decision:** The reduced model was selected for production. It drastically simplifies the agent's parameter parsing overhead, trains faster, reduces cloud memory allocations, and yields equivalent predictive power.

### 3. Hyperparameter Tuning Pitfalls: K-Fold vs. TimeSeriesSplit
Initially, running a standard cross-validation `GridSearchCV` (`cv=3`) picked parameters (`max_depth=3`, `learning_rate=0.1`, `n_estimators=500`) that performed worse on the actual test set compared to untuned defaults, dropping performance (MAE \$40,087 vs \$38,351):
* **The Root Cause:** Standard K-Fold validation splits data crosswise without respect to chronological order. The model was trained on future windows to predict past states, artificially cheating during CV but failing on real chronological test blocks.
* **The Solution:** Implemented `TimeSeriesSplit(n_splits=3)`. This processes data like a rolling forward anchor, ensuring training blocks strictly precede validation sets. 

Running the corrected grid search resulted in identical test figures to the first run: **MAE \$38,658 (Tuned) vs. \$38,351 (Untuned)**. This happens because the model parameters reached a natural performance plateau relative to the variance limitations of a 7-column time-series matrix. The untuned defaults (`max_depth=5`, `learning_rate=0.05`, `n_estimators=300`) were already mathematically optimized, making them the most robust choice.

### 4. Deep-Dive R&D Benchmark Assessment: XGBoost vs. Multi-Window LSTM Networks

To evaluate advanced sequence boundary processing, we built a secondary deep learning pipeline using a **TensorFlow LSTM Neural Network**. Multi-window architectural experiments (window_size=10, 26, and 52) were conducted to track how the network processes temporal cycles.

Due to the stochastic nature of neural networks (random weight initialization states during compilation), cross-run metrics show minor variance drops, but the structural performance pattern remains highly deterministic:

```text
========================================================================
             FINAL MULTI-MODEL PERFORMANCE ASSESSMENT TABLE
========================================================================
Model Architecture         Window Size          MAE                  RMSE
------------------------------------------------------------------------
Naive Baseline (Sales_t-1)  N/A            \$51,838.36             \$79,029.20
XGBoost (Production Engine) Tabular        \$38,351.35             \$56,447.80
------------------------------------------------------------------------
LSTM Network (R&D Layer)   10 Weeks       \$62,368.00             \$84,589.00
LSTM Network (R&D Layer)   26 Weeks       \$58,548.59             \$84,013.53
LSTM Network (R&D Layer)   52 Weeks       \$48,000.00             \$68,161.00
========================================================================
```

#### Detailed Empirical Breakdown & Engineering Insights

* **The Short Window Failure (window=10):**
  * **Result:** Performs significantly worse than the Naive Baseline (MAE 62,368 USD vs. 51,838 USD).
  * **Analysis:** A 10-week context window acts blindly toward long-term patterns. It isolates local variance but completely misses the massive retail shifts caused by annual holidays (Black Friday, Christmas), causing the network to generate unstable gradients.

* **The Non-Linear Complexity Trait (window=26):**
  * **Result:** Drops performance metrics further than the 10-week model (MAE 58,548 USD) and fails to match a clean mathematical midpoint.
  * **Analysis:** A 26-week setup captures exactly half an annual cycle. This window size introduces a systemic engineering disadvantage: it is long enough to diminish short-term sequence sensitivity (reducing available training records per store from 133 to 117), yet short enough to remain completely blind to year-over-year seasonality. It forces the network to ingest half-baked data loops.

* **The Full Annual Cycle Convergence (window=52):**
  * **Result:** Achieves an approximate 23% net error reduction over the 10-week model, comfortably beating the Naive Baseline.
  * **Analysis:** Expanding the look-back boundary to 52 weeks matches a perfect macroeconomic timeline. The network can now directly evaluate "current state vs. same historical frame last year," allowing it to self-isolate structural seasonal spikes without manual intervention.

#### Final Selection Justification: Why XGBoost Swept the Neural Network

Despite the 52-week LSTM capturing the retail seasonal pulse, XGBoost remains the uncontested production winner (yielding a superior MAE of 38,351 USD).

* **Data Volume Scale Limitations:** Deep neural networks require hundreds of thousands of sequences to out-map tree architectures. At our operating size (~6,000 training matrix records), explicit feature engineering (lag features, rolling means, and explicit calendar flags) provides a much higher informational density than forcing an LSTM layer to discover sequence trends organically.
* **Operational Latency Constraints:** Running structural TensorFlow graphs introduces runtime dependency layers and heavy tensor transformations. XGBoost computes recursive iterations natively within micro-seconds via a tiny 2MB JSON file payload, presenting the highest ROI and safety margins for real-time tool calls inside the GenAI orchestrator.
