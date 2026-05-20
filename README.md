# Smart Agriculture Decision Support System

**Course:** Artificial Intelligence (OEL - CLO2)  
**Institution:** Bahria University, Islamabad Campus  
**Department:** Software Engineering  

A multi-model AI pipeline integrating Decision Tree Classification, KMeans Clustering, and Linear Regression into a single Tkinter desktop application for precision agriculture decision support.

---

## System Architecture

```
smart_agri/
├── data/                          # Dataset and metadata
│   └── crop_recommendation.csv    # Real-world agricultural dataset (Kaggle)
├── src/
│   ├── preprocessing.py           # Data engineering layer
│   ├── models.py                  # Algorithmic core (DT, KMeans/KNN, LR)
│   ├── gui.py                     # Tkinter presentation layer
│   └── utils.py                   # Shared utilities
├── models/                        # Serialised model artifacts (joblib)
├── results/                       # Evaluation plots and metrics.json
├── download_dataset.py            # One-click dataset downloader
├── train_all.py                   # One-shot training pipeline
├── requirements.txt
├── LICENSE
└── README.md
```

### Data Flow

```
Raw CSV
  -> preprocessing.py  (imputation, outlier removal, scaling, encoding)
  -> models.py         (train DT, KMeans, LR -> serialise to models/)
  -> gui.py            (load serialised models -> interactive inference)
```

---

## Installation & Execution

### Step 1 - Clone the repo

```bash
git clone https://github.com/<your-username>/smart_agri.git
cd smart_agri
```

### Step 2 - Create and activate virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### Step 3 - Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 - Download dataset

```bash
python download_dataset.py
```

### Step 5 - Train all models

```bash
python train_all.py
```

### Step 6 - Launch the GUI

```bash
python src/gui.py
```

---

## Dataset

**Crop Recommendation Dataset** - sourced from public Kaggle repository (also mirrored on UCI).  
2200 records, 7 soil/climate features, 22 crop classes.

| Feature     | Description                    | Unit   |
|-------------|--------------------------------|--------|
| N           | Nitrogen content               | kg/ha  |
| P           | Phosphorous content            | kg/ha  |
| K           | Potassium content              | kg/ha  |
| temperature | Ambient temperature            | °C     |
| humidity    | Relative humidity              | %      |
| ph          | Soil pH                        | -      |
| rainfall    | Annual rainfall                | mm     |
| label       | Recommended crop (target)      | -      |

---

## Algorithmic Rationale

### Decision Tree Classifier
Selected for interpretability (feature importance is human-readable) and zero feature distribution assumptions. Max depth capped at 8 to prevent overfitting on 2200 samples.

### KMeans Clustering
Unsupervised segmentation of soil profiles into 4 agronomic zones. Silhouette score used to validate cluster cohesion. A KNN classifier wraps the cluster assignments for fast inference on new inputs.

### Linear Regression
Synthetic yield (t/ha) derived from a linear combination of scaled features with Gaussian noise, mimicking real yield distributions. RMSE, MAE, and R2 reported.

---

## Performance Summary

| Model         | Metric             | Value  |
|---------------|--------------------|--------|
| Decision Tree | Accuracy           | ~0.98  |
| Decision Tree | F1 (weighted)      | ~0.98  |
| KMeans        | Silhouette (test)  | ~0.30  |
| Linear Reg    | R2                 | ~0.75  |
| Linear Reg    | RMSE               | ~0.90  |

*(Exact values printed after running train_all.py)*

---

## GUI Features

- Sliders and numeric entry for all 7 input parameters
- Live prediction: crop recommendation, soil zone, yield with confidence interval
- Embedded matplotlib tabs: feature importance, cluster scatter (PCA), residual analysis
- Live polar radar chart that reflects current input values

---

## Future Work

1. **IoT Sensor Integration** - Replace manual slider input with real-time MQTT data streams from field sensors (soil moisture, NPK probes, weather stations). The modular preprocessing pipeline supports this extension with minimal changes.

2. **Ensemble and Deep Learning Upgrade** - Replace the Decision Tree with a Random Forest or Gradient Boosting ensemble, and the linear regressor with an LSTM trained on time-series yield data, to capture seasonal and spatial non-linearities currently unmodelled.

---

## License

MIT License - see `LICENSE` file.
