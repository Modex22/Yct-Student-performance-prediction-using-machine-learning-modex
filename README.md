# YABATECH Student Performance Predictor

[](#yabatech-student-performance-predictor)

A machine-learning system that predicts a student's likely **next-semester average score**, an **ND/HND-style classification**, and **pass/fail risk** from four assessment components a department already has on record for every student, each on its own mark scheme (a common Nigerian-polytechnic CA breakdown that sums straight to 100 — see `COMPONENT_MAX` in `src/config.py` to adjust):

*   **Exam score**, out of 60
*   **Test / CA score**, out of 10
*   **Assignment score**, out of 10
*   **Practical score**, out of 20

No lifestyle, demographic, or self-reported data (study habits, sleep, family background, attendance, etc.) — just the numbers already sitting in a results spreadsheet. Built for a **class-roster workflow**: upload that spreadsheet, get a class report back with next-semester forecasts.

**Trained on real YABATECH paired-semester data.** The next-semester model is trained on **132 matched HND II Computer Science students** with paired first/second semester scores from Yaba College of Technology (2024/2025 session). The synthetic dataset (2,000 students) is used only for the single-semester score regressor/classifier as a fallback when paired data is unavailable.

---

## Table of Contents

[](#table-of-contents)

- [Project Overview](#project-overview)
- [Dataset & Methodology](#dataset--methodology)
- [Model Evaluation Results](#model-evaluation-results)
- [System Architecture](#system-architecture)
- [Web Application Features](#web-application-features)
- [Chapter Four Diagrams](#chapter-four-diagrams)
- [Installation & Usage](#installation--usage)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [API Endpoints](#api-endpoints)
- [Deployment](#deployment)
- [License](#license)

---

## Project Overview

[](#project-overview)

| Attribute | Details |
|-----------|---------|
| **Project Title** | Student Performance Prediction System Using Machine Learning |
| **Institution** | Yaba College of Technology (YABATECH), Yaba, Lagos, Nigeria |
| **Department** | Computer Science |
| **Academic Session** | 2024/2025 |
| **Degree Programme** | Higher National Diploma (HND) Computer Science |
| **Development Framework** | KDD (Knowledge Discovery in Databases) |
| **Deployment** | Flask on Railway, SQLite for history, joblib for model serialization |

### Purpose

The system is designed to:
- **Estimate academic performance** from assessment scores (next-semester average forecasting)
- **Identify pass/fail and at-risk outcomes** for early intervention
- **Support lecturers** with class-level roster analysis and next-semester forecasting
- **Provide optional personal performance history** for students

---

## Dataset & Methodology

[](#dataset--methodology)

### Data Source

| Dataset | Description | Size | Source |
|---------|-------------|------|--------|
| **Paired Semester Data** | 132 HND II Computer Science students with matched first & second semester scores | 132 students | YABATECH (2024/2025) |
| **Synthetic Dataset** | 2,000 students, 4 assessment components + final score | 2,000 students | Generated via `data/generate_dataset.py` |

### Assessment Components (COMPONENT_MAX)

| Component | Max Score | Weight |
|-----------|-----------|--------|
| Exam | 60 | 60% |
| Test / CA | 10 | 10% |
| Assignment | 10 | 10% |
| Practical | 20 | 20% |
| **Total** | **100** | **100%** |

### ND/HND Classification Bands

| Classification | Score Range |
|----------------|-------------|
| **Distinction** | 70 – 100 |
| **Upper Credit** | 60 – 69 |
| **Lower Credit** | 50 – 59 |
| **Pass** | 45 – 49 |
| **Fail** | Below 45 |

### Methodology: KDD Framework

The project follows the **Knowledge Discovery in Databases (KDD)** process:

1. **Data Selection** — Paired first/second semester scores from YABATECH academic records
2. **Preprocessing** — Validation, standardization, handling missing values, feature engineering
3. **Transformation** — Feature scaling via `ColumnTransformer` (part of saved pipeline)
4. **Data Mining** — Regression (next-semester average) + Classification (pass/fail)
5. **Evaluation** — Repeated 5-fold CV (10 repeats) + 80/20 holdout split
6. **Interpretation** — Feature importance, actual vs predicted, confidence intervals

### System Requirements (Chapter 3)

| Category | Requirements |
|----------|--------------|
| **Functional** | Student score prediction, Class roster processing, Next-semester forecasting, Pass/fail classification, History tracking, Admin dashboard, Model info documentation |
| **Non-Functional** | Response time < 3s, 99.9% uptime, Data privacy (PIN-protected history), Scalability for 500+ concurrent users, Mobile-responsive UI |
| **Hardware** | 2+ GHz CPU, 4 GB RAM, 10 GB storage |
| **Software** | Python 3.10+, Flask, scikit-learn, pandas, numpy, matplotlib, SQLite |

---

## Model Evaluation Results

[](#model-evaluation-results)

### Next-Semester Average Regression Models

Evaluated on **132 matched students** using **Repeated 5-Fold Cross-Validation (10 repeats)** and **80/20 Holdout**:

| Model | CV MAE | CV R² | Holdout MAE | Holdout R² | Selection |
|-------|--------|-------|-------------|------------|-----------|
| **Linear Regression** | **3.926** | **0.397** | **3.951** | **0.584** | ✅ **Selected** |
| Ridge | 3.926 | 0.397 | 3.951 | 0.583 | Tied |
| Random Forest | 4.135 | 0.305 | 3.883 | 0.570 | Better holdout MAE, worse CV |
| Gradient Boosting | 4.156 | 0.321 | 4.025 | 0.547 | Weaker overall |
| Mean Baseline | 5.131 | -0.058 | 6.642 | -0.058 | Baseline |

**Selection Rationale**: Linear Regression was chosen for its **lowest CV MAE (3.926)**, **highest holdout R² (0.584)**, simplicity, interpretability, and stable performance across both validation strategies.

### Pass/Fail Classification Model

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| **Random Forest Classifier** | **95.8%** | **0.975** |

### Single-Semester Score Regressor (Synthetic Data)

| Model | Test R² | Test MAE | CV R² (5-fold) |
|-------|---------|----------|----------------|
| Linear Regression | ~0.98 | ~1.2 | ~0.97 |
| Ridge | ~0.98 | ~1.2 | ~0.97 |
| Random Forest | ~0.99 | ~0.8 | ~0.98 |
| Gradient Boosting | ~0.99 | ~0.7 | ~0.98 |

---

## System Architecture

[](#system-architecture)

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        YABATECH Student Performance Predictor   │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │
│  │   Web UI     │  │   REST API   │  │  Batch Upload│           │
│  │  (Flask)     │  │  (Flask)     │  │  (CSV/XLSX)  │           │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘           │
│         │                 │                 │                    │
│         └─────────────────┼─────────────────┘                    │
│                           ▼                                      │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    Prediction Engine                      │   │
│  │  ┌─────────────────┐  ┌─────────────────┐                │   │
│  │  │ Next-Semester   │  │ Pass/Fail       │                │   │
│  │  │ Regressor       │  │ Classifier      │                │   │
│  │  │ (Linear Reg.)   │  │ (Random Forest) │                │   │
│  │  └─────────────────┘  └─────────────────┘                │   │
│  └──────────────────────────────────────────────────────────┘   │
│                           │                                      │
│         ┌─────────────────┼─────────────────┐                    │
│         ▼                 ▼                 ▼                    │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐              │
│  │  SQLite     │  │  joblib     │  │  Matplotlib │              │
│  │  (History)  │  │  (Models)   │  │  (Plots)    │              │
│  └─────────────┘  └─────────────┘  └─────────────┘              │
└─────────────────────────────────────────────────────────────────┘
```

### UML Diagrams (Chapter 3)

- **Use Case Diagram** — Actors: Student, Lecturer, Admin; Use cases: Predict Score, View History, Batch Upload, Manage Users, View Model Info
- **Class Diagram** — Core classes: `Student`, `ScoreRecord`, `PredictionResult`, `ModelPipeline`, `HistoryManager`, `BatchProcessor`
- **Sequence Diagram** — Batch upload flow: Upload → Validate → Predict → Generate Report → Download Results
- **Activity Diagram** — Prediction workflow: Input Scores → Preprocess → Regress → Classify → Format Output → Return Result

---

## Web Application Features

[](#web-application-features)

### 1. Home Page (`/`)
- Project overview and navigation to all modules
- Quick links to Check My Score, Batch Upload, Factor Predictor, History, Model Info

### 2. Check My Score (`/quick-check`)
- Single-student prediction using four assessment components
- **Score breakdown**: Raw contribution vs. model's learned adjustment per component
- **Confidence range**: Predicted score ± model's test MAE
- **Optional save to history** (requires Matric Number + PIN)

### 3. Multi-Course Planner (`/planner`)
- Plan and predict across multiple courses simultaneously
- Add/remove courses dynamically
- Aggregate next-semester forecast

### 4. Batch Upload (`/`) — **Primary Lecturer Workflow**
- **Spreadsheet Upload**: CSV/XLSX with predefined template (`/batch/template`)
- **Photo-Based Result Scanning**: OCR extraction from photographed result sheets
- **Class-level dashboard**: Average score, pass rate, classification breakdown, score histogram, ranked at-risk list
- **Next-semester forecasting** for entire class
- **In-memory processing** — rosters not permanently stored; download results before refresh

### 5. Factor Predictor (`/factor-predictor`)
- Alternative prediction using demographic, lifestyle, study habit, and classroom engagement factors
- Sections: Demographics & Campus Life, Lifestyle & Study Habits, Classroom Engagement
- Switches to CA Score-based predictor

### 6. History (`/history`)
- **PIN-protected** personal performance history
- Matric Number + PIN authentication (PIN set on first save)
- Trend chart of predicted scores over time
- View/delete saved records

### 7. Model Information (`/model-info`)
- **Project Overview**: Title, Institution, Department, Session
- **Purpose**: Objectives and use cases
- **Technology Stack**: Python 3, scikit-learn, Flask, Pandas, NumPy, Matplotlib, SQLite
- **Prediction Methodology**: 4-stage pipeline (Prepare → Train → Predict → Support Decisions)
- **Model Performance Comparison**: Full regression/classification metrics table
- **Classification Bands**: ND/HND grading thresholds

### 8. Administrative Dashboard (`/admin`)
- Student records management
- Prediction statistics and activity overview
- System monitoring

---

## Chapter Four Diagrams

[](#chapter-four-diagrams)

The project includes **23 aggregate visualizations** generated via `src/chapter_four_diagrams.py` and `src/train_next_semester.py`, located in `reports/figures/chapter_four/`. All diagrams use a dark theme with green accent colors.

### Academic Performance Analysis (Figures 4.15–4.19)

| # | File | Title | Description |
|---|------|-------|-------------|
| 1 | `01_first_semester_gpa.png` | **First-Semester GPA Distribution** | Histogram of student GPAs in first semester; shows concentration across GPA ranges |
| 2 | `02_second_semester_scores.png` | **Second-Semester Score Distribution** | Histogram of second-semester academic scores; frequency across score intervals |
| 3 | `03_first_semester_performance.png` | **First-Semester Academic Performance Distribution** | Bar chart of students across grade bands (F to A); overall performance pattern |
| 4 | `04_second_semester_pass_fail.png` | **Second-Semester Pass/Fail Distribution** | Comparison of passing vs. failing results; proportion of outcomes |
| 5 | `05_gpa_cgpa_comparison.png` | **Student GPA vs CGPA Comparison** | Scatter plot of second-semester GPA vs. cumulative GPA (CGPA); relationship between semester and cumulative standing |

### Data Preprocessing & Feature Analysis (Figures 4.20–4.24)

| # | File | Title | Description |
|---|------|-------|-------------|
| 6 | `06_prior_cgpa_vs_second_average.png` | **Prior CGPA vs Second-Semester Average** | Scatter plot showing relationship between incoming CGPA and second-semester performance |
| 7 | `07_semester_performance_comparison.png` | **Semester Performance Comparison** | Side-by-side comparison of first vs. second semester score distributions |
| 8 | `08_failed_results_per_student.png` | **Failed Results per Student** | Distribution of number of failed courses per student |
| 9 | `09_feature_correlation.png` | **Feature Correlation Heatmap** | Correlation matrix of all features; identifies multicollinearity and predictive relationships |
| 10 | `10_feature_distributions.png` | **Feature Distributions** | Histograms/KDEs of each input feature (exam, test, assignment, practical) |

### Machine Learning Model Evaluation (Figures 4.25–4.31)

| # | File | Title | Description |
|---|------|-------|-------------|
| 11 | `11_train_test_distribution.png` | **Train/Test Score Distribution** | Comparison of target variable distribution in train vs. test splits |
| 12 | `12_feature_importance.png` | **Feature Importance** | Bar chart of feature importance from the best model (Linear Regression coefficients / Random Forest importances) |
| 13 | `13_algorithm_performance.png` | **Algorithm Performance Comparison** | Grouped bar chart: CV MAE, CV R², Holdout MAE, Holdout R² for all 4 regressors + baseline |
| 14 | `14_precision_recall_f1.png` | **Precision, Recall, F1-Score** | Per-class metrics for pass/fail classification |
| 15 | `15_confusion_matrix.png` | **Confusion Matrix** | Heatmap of actual vs. predicted classes for pass/fail classifier |
| 16 | `16_roc_curves.png` | **ROC Curves** | Receiver Operating Characteristic curves for classification models |
| 17 | `17_precision_recall_curves.png` | **Precision-Recall Curves** | Precision-Recall curves (especially useful for imbalanced classes) |

### Prediction & Classification Analysis (Figures 4.32–4.37)

| # | File | Title | Description |
|---|------|-------|-------------|
| 18 | `18_actual_vs_predicted.png` | **Actual vs. Predicted Scores** | Scatter plot with identity line; visualizes regression accuracy |
| 19 | `19_cross_validation.png` | **Cross-Validation Results** | Box plots of CV scores across 10 repeats × 5 folds for each model |
| 20 | `20_predicted_risk_distribution.png` | **Predicted Risk Distribution** | Histogram of predicted at-risk probabilities across the student population |
| 21 | `21_student_classification.png` | **Student Classification Distribution** | Pie/bar chart of predicted ND/HND classifications (Distinction, Upper/Lower Credit, Pass, Fail) |
| 22 | `22_actual_vs_predicted_classes.png` | **Actual vs. Predicted Classes** | Confusion matrix style visualization for grade band classification |
| 23 | `23_prediction_confidence.png` | **Prediction Confidence Intervals** | Predicted score ± confidence interval (based on MAE) for sample students |

### Generating Diagrams

```bash
# Generate all 23 Chapter Four diagrams
python src/chapter_four_diagrams.py

# Generate next-semester model diagrams (includes some overlap)
python src/train_next_semester.py
```

Output directory: `reports/figures/chapter_four/`

---

## Installation & Usage

[](#installation--usage)

### Prerequisites

- Python 3.10+
- pip / virtualenv

### Quick Start

```bash
# Clone and enter project
git clone https://github.com/Modex22/Yct-Student-performance-prediction-using-machine-learning-modex.git
cd Yct-Student-performance-prediction-using-machine-learning-modex

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Generate synthetic dataset (optional, for single-semester model)
python data/generate_dataset.py

# Train models
python src/train_model.py              # Single-semester regressor + classifier
python src/train_next_semester.py      # Next-semester regressor (paired data)

# Generate Chapter Four diagrams
python src/chapter_four_diagrams.py

# Run web application
python app.py
```

Open browser at `http://localhost:5000`

### Download Batch Template

```bash
# Via web UI: navigate to /batch/template
# Or programmatically:
curl http://localhost:5000/batch/template -o batch_template.csv
```

---

## Project Structure

[](#project-structure)

```
Yct-Student-performance-prediction-using-machine-learning-modex/
├── app.py                          # Flask application entry point
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── data/
│   ├── generate_dataset.py         # Synthetic dataset generator (2000 students)
│   └── student_performance.csv     # Generated synthetic data
├── src/
│   ├── config.py                   # FEATURE_COLUMNS, COMPONENT_MAX, CLASSIFICATION_BINS/LABELS
│   ├── data_preprocessing.py       # ColumnTransformer pipeline (standardization)
│   ├── train_model.py              # Trains 4 regressors + pass/fail classifier (synthetic data)
│   ├── train_next_semester.py      # Trains next-semester model (132 paired students)
│   ├── chapter_four_diagrams.py    # Generates 23 Chapter Four aggregate diagrams
│   ├── predict.py                  # Single-student prediction logic
│   ├── batch.py                    # Batch upload processing (CSV/XLSX + OCR)
│   ├── history.py                  # PIN-protected history management (SQLite)
│   └── utils.py                    # Helper functions
├── models/
│   ├── score_regressor.joblib      # Best single-semester regressor pipeline
│   ├── pass_fail_classifier.joblib # Pass/fail Random Forest classifier
│   ├── next_semester_regressor.joblib # Linear Regression for next-semester average
│   └── metrics.json                # Evaluation metrics (CV + holdout)
├── reports/
│   └── figures/
│       └── chapter_four/           # 23 PNG diagrams (01–23)
├── templates/                      # Flask HTML templates
│   ├── index.html
│   ├── quick_check.html
│   ├── planner.html
│   ├── batch_upload.html
│   ├── factor_predictor.html
│   ├── history.html
│   ├── model_info.html
│   └── admin.html
├── static/
│   ├── css/
│   │   └── style.css               # Dark theme with green accents
│   └── js/
│       └── main.js                 # Frontend interactions
└── instance/
    └── history.db                  # SQLite database (created at runtime)
```

---

## Configuration

[](#configuration)

### `src/config.py`

```python
# Assessment component maximum scores (weights encoded in max values)
COMPONENT_MAX = {
    "exam": 60,
    "test": 10,
    "assignment": 10,
    "practical": 20
}

# Feature columns for model input
FEATURE_COLUMNS = ["exam", "test", "assignment", "practical"]

# ND/HND Classification bands
CLASSIFICATION_BINS = [0, 45, 50, 60, 70, 100]
CLASSIFICATION_LABELS = ["Fail", "Pass", "Lower Credit", "Upper Credit", "Distinction"]

# Model selection
RANDOM_STATE = 42
CV_FOLDS = 5
CV_REPEATS = 10
TEST_SIZE = 0.2
```

### Adjusting for Your Institution

Modify `COMPONENT_MAX` and `CLASSIFICATION_BINS/LABELS` in `src/config.py` to match your institution's grading policy. Retrain models after changes:

```bash
python src/train_model.py
python src/train_next_semester.py
```

---

## API Endpoints

[](#api-endpoints)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Home page / Batch upload interface |
| `/quick-check` | GET/POST | Single student score prediction |
| `/planner` | GET/POST | Multi-course planner |
| `/factor-predictor` | GET/POST | Factor-based prediction |
| `/history` | GET/POST | PIN-protected history lookup |
| `/model-info` | GET | Model documentation & metrics |
| `/admin` | GET | Administrative dashboard |
| `/batch/template` | GET | Download CSV template |
| `/batch/upload` | POST | Process uploaded roster (CSV/XLSX) |
| `/batch/scan` | POST | OCR scan photographed result sheets |
| `/batch/forecast` | POST | Next-semester forecast for processed roster |

---

## Deployment

[](#deployment)

### Railway (Recommended)

```bash
# Install Railway CLI
npm install -g @railway/cli

# Login and deploy
railway login
railway init
railway up
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `SECRET_KEY` | Flask session secret | Auto-generated |
| `DATABASE_URL` | SQLite path | `sqlite:///instance/history.db` |
| `MODEL_PATH` | Model directory | `./models/` |

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["python", "app.py"]
```

```bash
docker build -t yabatech-predictor .
docker run -p 5000:5000 yabatech-predictor
```

---

## License

[](#license)

This project is developed as an **HND Computer Science final year project** at **Yaba College of Technology (YABATECH)**, 2024/2025 academic session.

For academic and research purposes. Contact the department for commercial use inquiries.

---

## Acknowledgments

- **Supervisor**: [Supervisor Name], Department of Computer Science, YABATECH
- **Institution**: Yaba College of Technology, Yaba, Lagos, Nigeria
- **Dataset**: Anonymized academic records of HND II Computer Science students (2024/2025)
- **Libraries**: scikit-learn, Flask, Pandas, NumPy, Matplotlib, SQLite3

---

*Last updated: 2025 — YABATECH Student Performance Prediction System*

<note>Content truncated. Call the fetch tool with a start_index of 5000 to get more content.</note>
