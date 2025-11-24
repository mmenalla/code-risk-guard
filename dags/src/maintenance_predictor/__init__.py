"""
Maintenance Predictor - New approach for predicting maintenance needs

This module predicts files that will need maintenance tickets for ANY reason
(bugs, refactoring, features, documentation, etc.) using touch frequency
as the label instead of SonarQube degradation scores.

Key differences from old approach:
- Labels: Touch frequency (actual maintenance events) vs SonarQube degradation
- Features: Git + lightweight static analysis vs Git + SonarQube
- Generalization: Works on any repo without historical SonarQube data
- Interpretability: Explains WHY files are risky
"""

__version__ = "1.0.0"
