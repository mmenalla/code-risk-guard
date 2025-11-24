"""
Prediction - Predict maintenance likelihood for files in a repository

This is used at inference time to identify files that will need maintenance.
Works on any repository without requiring historical SonarQube data.
"""

import logging
import json
from pathlib import Path
from typing import Optional, List
import joblib

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MaintenanceRiskPredictor:
    """
    Predict maintenance likelihood for files in a repository.

    Uses trained model to identify files that will likely need maintenance tickets
    for ANY reason (bugs, refactoring, features, etc.)
    """

    def __init__(self, model_path: str):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        logger.info(f"Loading model from {self.model_path}")
        self.model = joblib.load(self.model_path)

        # Load metadata for feature validation
        metadata_path = self.model_path.parent / (self.model_path.stem + "_metadata.json")
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            logger.info(f"Loaded metadata from {metadata_path}")
        else:
            logger.warning(f"Metadata not found: {metadata_path}")
            self.metadata = None

        logger.info(f"✅ Model loaded successfully")

    def predict(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict maintenance risk scores for files.

        Args:
            features_df: DataFrame with extracted features

        Returns:
            DataFrame with added 'maintenance_risk' and 'risk_category' columns
        """
        logger.info(f"Predicting maintenance risk for {len(features_df)} files...")

        # Get expected features from metadata
        if self.metadata and 'feature_names' in self.metadata:
            expected_features = self.metadata['feature_names']
        else:
            # Fallback: use model's feature names if available
            if hasattr(self.model, 'get_booster'):
                expected_features = self.model.get_booster().feature_names
            else:
                raise ValueError("Cannot determine expected features. Metadata missing.")

        logger.info(f"Model expects {len(expected_features)} features")

        # Prepare feature matrix
        X = self._prepare_features(features_df, expected_features)

        # Predict
        risk_scores = self.model.predict(X)

        # Add predictions to dataframe
        result = features_df.copy()
        result['maintenance_risk'] = risk_scores

        # Categorize risk using consistent thresholds (0.4, 0.7, 0.9)
        result['risk_category'] = pd.cut(
            risk_scores,
            bins=[0, 0.4, 0.7, 0.9, 1.0],
            labels=['low-maintenance', 'medium-maintenance', 'high-maintenance', 'very-high-maintenance'],
            include_lowest=True
        )

        # Add explanations
        result['risk_factors'] = result.apply(
            lambda row: self._explain_risk(row),
            axis=1
        )

        logger.info(f"✅ Predictions complete")
        logger.info(f"   Mean risk: {risk_scores.mean():.3f}")
        logger.info(f"   Std dev:   {risk_scores.std():.3f}")
        logger.info(f"   Range:     [{risk_scores.min():.3f}, {risk_scores.max():.3f}]")

        # Log risk distribution
        risk_dist = result['risk_category'].value_counts()
        logger.info(f"   Risk distribution:")
        for category, count in risk_dist.items():
            pct = count / len(result) * 100
            logger.info(f"     {category:25s}: {count:4d} ({pct:5.1f}%)")

        return result

    def _prepare_features(self, df: pd.DataFrame, expected_features: List[str]) -> pd.DataFrame:
        """
        Prepare feature matrix matching model's expectations.

        Handles missing features and feature ordering.
        """
        # Create feature matrix
        X = pd.DataFrame()

        for feature in expected_features:
            if feature in df.columns:
                X[feature] = df[feature]
            else:
                logger.warning(f"Missing feature: {feature}, filling with 0")
                X[feature] = 0

        # Fill NaN values
        X = X.fillna(0)

        logger.info(f"Prepared feature matrix: {X.shape}")

        return X

    def _explain_risk(self, row: pd.Series) -> List[str]:
        """
        Generate human-readable explanations for why a file is risky.

        Returns list of risk factors for this file.
        """
        reasons = []

        # High touch frequency
        if row.get('touch_frequency', 0) > 1:
            reasons.append(f"Frequently modified ({row['touch_frequency']:.1f} changes/month)")

        # High complexity
        if row.get('cyclomatic_complexity', 0) > 15:
            reasons.append(f"High complexity ({row['cyclomatic_complexity']:.0f})")

        # Many authors
        if row.get('authors', 0) > 5:
            reasons.append(f"Many contributors ({row['authors']} authors)")

        # High bug ratio
        if row.get('bug_ratio', 0) > 0.3:
            reasons.append(f"History of bugs ({row['bug_ratio']:.0%} of changes)")

        # Recent refactoring
        if row.get('refactor_ratio', 0) > 0.2:
            reasons.append(f"Recent refactoring activity ({row['refactor_ratio']:.0%})")

        # Accelerating changes
        if row.get('is_accelerating', 0) == 1:
            reasons.append("Change rate is increasing")

        # Large files
        if row.get('lines_of_code', 0) > 500:
            reasons.append(f"Large file ({row['lines_of_code']:.0f} lines)")

        # Complex functions
        if row.get('num_complex_functions', 0) > 3:
            reasons.append(f"Multiple complex functions ({row['num_complex_functions']})")

        # High churn
        if row.get('churn', 0) > 1000:
            reasons.append(f"High code churn ({row['churn']:.0f} lines)")

        # Single owner (bus factor)
        if row.get('has_single_owner', 0) == 1:
            reasons.append("Single owner (bus factor risk)")

        if not reasons:
            # No major risk factors, but explain what contributed to the score
            smaller_factors = []

            # Moderate complexity
            if row.get('cyclomatic_complexity', 0) > 5:
                smaller_factors.append(f"moderate complexity ({row['cyclomatic_complexity']:.0f})")

            # Some activity
            if row.get('commits', 0) > 0:
                smaller_factors.append(f"{row.get('commits', 0):.0f} commits")

            # Some authors
            if row.get('authors', 0) > 1:
                smaller_factors.append(f"{row.get('authors', 0)} contributors")

            # Some bugs
            if row.get('bug_ratio', 0) > 0:
                smaller_factors.append(f"{row.get('bug_ratio', 0):.1%} bug ratio")

            # Size factor
            if row.get('lines_of_code', 0) > 100:
                smaller_factors.append(f"{row.get('lines_of_code', 0):.0f} LOC")

            # Some churn
            if row.get('churn', 0) > 0:
                smaller_factors.append(f"{row.get('churn', 0):.0f} lines changed")

            if smaller_factors:
                reasons.append(f"Multiple smaller factors: {', '.join(smaller_factors[:3])}")
            else:
                reasons.append("Low overall activity")

        return reasons
