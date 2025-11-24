# Maintenance Predictor - New Approach

This is a new approach to predicting code maintenance needs, designed to be more general and practical than the SonarQube degradation approach.

## Key Differences from Old Approach

| Aspect | Old Approach (degradation) | New Approach (maintenance) |
|--------|---------------------------|---------------------------|
| **Label** | SonarQube degradation score | Touch frequency (actual maintenance events) |
| **Features** | Git + SonarQube metrics | Git + lightweight static analysis |
| **Temporal Structure** | Same period for features & labels | Features from Period 1, labels from Period 2 |
| **Dependencies** | Requires historical SonarQube projects | Only needs git history |
| **Generalization** | Trained on specific repos | Designed for any repo |
| **Interpretability** | Predicts quality degradation | Explains maintenance risk factors |

## Architecture

```
maintenance_predictor/
├── __init__.py              # Module initialization
├── feature_extraction.py    # Extract git + code quality features
├── label_creation.py        # Create labels from touch frequency
├── train.py                 # Train XGBoost model
├── predict.py               # Inference on new repos
├── report_generator.py      # Generate HTML reports
└── README.md               # This file
```

## How It Works

### Training

1. **Feature Extraction** (from PAST period)
   - Git features: commits, authors, churn, bug patterns, etc.
   - Code quality: complexity, LOC, function count, etc.
   - Period: `[T-300d → T-150d]` (adjust windows as needed)

2. **Label Creation** (from FUTURE period)
   - Touch frequency: how often file was modified
   - Maintenance types: bugs, refactors, features, docs, etc.
   - Weighted by importance (bugs > docs)
   - Period: `[T-150d → T-0d]`

3. **Model Training**
   - XGBoost regression
   - Predicts: "How likely is this file to need maintenance?"
   - Evaluation: Split by repository (ensures generalization)

### Inference

1. **Extract Features** (from recent period)
   - Same features as training
   - Period: user-configurable (e.g., last 150 days)

2. **Predict**
   - Load trained model
   - Generate risk scores (0-1)
   - Categorize: low/medium/high/very-high maintenance

3. **Generate Report**
   - HTML report with top risky files
   - Explanations of WHY each file is risky
   - Actionable insights for developers

## Usage

### Training

```python
from airflow import DAG
# Trigger the maintenance_model_training DAG

# Configuration via environment variables:
# FEATURE_WINDOW_DAYS=150  # Past period for features
# LABEL_WINDOW_DAYS=90     # Future period for labels
# TUNE_HYPERPARAMETERS=false
```

### Inference (in your repo)

```python
from src.maintenance_predictor.feature_extraction import (
    GitFeatureExtractor,
    CodeQualityFeatureExtractor,
    combine_features
)
from src.maintenance_predictor.predict import MaintenanceRiskPredictor
from src.maintenance_predictor.report_generator import generate_maintenance_report

# 1. Extract features
git_extractor = GitFeatureExtractor('/path/to/repo', branch='main')
git_features = git_extractor.extract_features(
    start_date=datetime.now() - timedelta(days=150),
    end_date=datetime.now()
)

code_extractor = CodeQualityFeatureExtractor()
code_features = code_extractor.extract_features(
    repo_path='/path/to/repo',
    file_paths=git_features['module'].tolist()
)

features = combine_features(git_features, code_features)

# 2. Predict
predictor = MaintenanceRiskPredictor('models/maintenance_predictor_model_v1.pkl')
predictions = predictor.predict(features)

# 3. Generate report
generate_maintenance_report(
    predictions,
    repo_path='/path/to/repo',
    output_path='maintenance_report.html'
)
```

## Why This Approach Is Better

### 1. **Captures ALL Maintenance Types**
- Old: Only tracks quality degradation (SonarQube metrics)
- New: Captures bugs, features, refactors, docs, performance, security, etc.

### 2. **No External Dependencies**
- Old: Requires SonarQube setup with historical projects
- New: Only needs git history (works out-of-the-box)

### 3. **Proper Temporal Structure**
- Old: Features and labels from same period (can't predict future)
- New: Features from Period 1, labels from Period 2 (truly predictive)

### 4. **Generalizes to Unseen Repos**
- Old: Trained on pandas/numpy, doesn't generalize well
- New: Trained on diverse repos, validated on unseen repos

### 5. **Interpretable**
- Old: "This file degraded by 0.3" (what does that mean?)
- New: "High risk because: frequently modified, high complexity, many bugs"

### 6. **Optimizes What Matters**
- Old: Predicts SonarQube score changes (proxy metric)
- New: Predicts actual maintenance events (what developers care about)

## Label Definition

**Maintenance Score = f(touch_frequency, authors, lines_changed, diversity)**

Where:
- `touch_frequency`: How often file was modified (captures instability)
- `authors`: Number of unique contributors (coordination overhead)
- `lines_changed`: Total lines added/deleted (change magnitude)
- `diversity`: Variety of maintenance types (bugs, features, refactors, etc.)

Formula:
```python
maintenance_score = (
    0.3 * min(touches_per_week / 2, 1.0) +      # Touch frequency
    0.2 * min(unique_authors / 5, 1.0) +        # Coordination
    0.3 * min(total_lines_changed / 500, 1.0) + # Magnitude
    0.2 * (num_maintenance_types / 12)          # Diversity
)
```

## Model Performance

Expected metrics (will vary by training data):
- **MAE**: 0.10-0.15 (mean absolute error)
- **RMSE**: 0.15-0.20 (root mean squared error)
- **R²**: 0.60-0.75 (coefficient of determination)

More importantly:
- **Developer agreement**: "Yes, these files are problematic"
- **Proactive value**: Files flagged actually need tickets later

## Future Improvements

1. **Add architectural features**
   - Coupling metrics (files that depend on this)
   - Co-change patterns (files that change together)
   - Centrality in dependency graph

2. **Add team context**
   - Developer expertise levels
   - Code review patterns
   - Time-to-merge metrics

3. **Use actual ticket data**
   - If Jira/GitHub issues available
   - Label = "Did this file get a ticket?"
   - Even more direct optimization

4. **Multi-task learning**
   - Predict bug likelihood
   - Predict refactoring need
   - Predict feature additions
   - Separate models for each

## Troubleshooting

### "Model has low error but poor human feedback"

This means you're optimizing the wrong metric. Check:
1. Are labels from actual maintenance events? (not SonarQube scores)
2. Are you validating on unseen repos? (not same repos as training)
3. Does temporal structure separate cause from effect?

### "Model doesn't generalize to new repos"

Train on more diverse repositories:
- Different languages
- Different domains (web, ML, systems, etc.)
- Different maturity levels (startups, mature projects)
- Different team sizes

### "Features are missing at inference"

Make sure inference uses the same feature extraction as training:
- Same git aggregation logic
- Same static analysis tools
- Same feature engineering

## References

- Original discussion: [See analysis above]
- Old approach: `src/data/degradation_labels.py`
- Training DAG: `maintenance_model_training_dag.py`
