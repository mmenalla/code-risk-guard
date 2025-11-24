"""
Model Training - Train XGBoost model to predict maintenance likelihood

Uses actual maintenance events (file touches) as labels instead of
SonarQube degradation scores.
"""

import logging
import os
import re
from pathlib import Path
from typing import Optional
import joblib
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils.config import Config

logger = logging.getLogger(__name__)


class MaintenanceModelTrainer:
    """
    Train model to predict maintenance likelihood based on git + code features.

    Key improvements over old approach:
    - Labels from actual maintenance events (not SonarQube scores)
    - Features include code quality metrics (not just git)
    - Trained for generalization (diverse repos)
    """

    def __init__(self, model_path: str = None, tune_hyperparameters: bool = False):
        if model_path:
            self.model_path = Path(model_path)
        else:
            self.model_path = Config.MODELS_DIR / "maintenance_predictor_model.pkl"

        self.model = None
        self.tune_hyperparameters = tune_hyperparameters
        self.feature_names = None

    def train(
        self,
        df: pd.DataFrame,
        label_col: str = 'maintenance_label'
    ) -> dict:
        """
        Train model to predict maintenance likelihood.

        Args:
            df: DataFrame with features and labels
            label_col: Name of the label column

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"🚀 Training maintenance prediction model on {len(df)} samples")

        # Define feature columns (exclude metadata and label)
        exclude_cols = [
            'module', 'repo_name', 'label_source', 'risk_category',
            label_col, 'window_start', 'window_end', 'window_id',
            'created_at', 'first_commit', 'last_commit'  # Exclude datetime columns
        ]

        # First pass: exclude metadata columns
        candidate_cols = [c for c in df.columns if c not in exclude_cols]

        # Second pass: only keep numeric columns (XGBoost requirement)
        feature_cols = []
        for col in candidate_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                feature_cols.append(col)
            elif pd.api.types.is_bool_dtype(df[col]):
                feature_cols.append(col)
            else:
                logger.debug(f"Excluding non-numeric column: {col} (dtype: {df[col].dtype})")

        # Build feature matrix
        X = df[feature_cols].fillna(0)
        y = df[label_col]

        self.feature_names = feature_cols

        logger.info(f"Features: {len(feature_cols)}")
        logger.info(f"  Git features: {sum(1 for c in feature_cols if any(x in c for x in ['commit', 'author', 'churn', 'bug']))}")
        logger.info(f"  Code features: {sum(1 for c in feature_cols if any(x in c for x in ['complexity', 'lines', 'function']))}")

        # Split by repo if available (for better generalization testing)
        if 'repo_name' in df.columns:
            train_repos = df['repo_name'].unique()[:int(len(df['repo_name'].unique()) * 0.8)]
            test_repos = [r for r in df['repo_name'].unique() if r not in train_repos]

            X_train = X[df['repo_name'].isin(train_repos)]
            y_train = y[df['repo_name'].isin(train_repos)]
            X_test = X[df['repo_name'].isin(test_repos)]
            y_test = y[df['repo_name'].isin(test_repos)]

            logger.info(f"Split by repo: {len(train_repos)} train repos, {len(test_repos)} test repos")
        else:
            # Fallback to random split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

        logger.info(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

        # Train model
        if self.tune_hyperparameters:
            self.model = self._tune_model(X_train, y_train)
        else:
            self.model = xgb.XGBRegressor(
                objective='reg:squarederror',
                eval_metric='rmse',
                n_estimators=300,
                max_depth=7,
                learning_rate=0.03,
                min_child_weight=2,
                subsample=0.85,
                colsample_bytree=0.85,
                gamma=0.05,
                reg_alpha=0.05,
                reg_lambda=1.5,
                random_state=42,
                tree_method='hist'
            )

            self.model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False
            )

        logger.info(f"✅ Training completed")

        # Feature importance
        self._log_feature_importance(X_train.columns)

        # Save model
        model_path = self._save_model()

        # Save metadata (for calibration at inference)
        self._save_metadata(X_train, y_train, model_path)

        # Evaluate
        metrics = self._evaluate(X_test, y_test, model_path)

        return metrics

    def _tune_model(self, X_train, y_train):
        """
        Tune hyperparameters using RandomizedSearchCV.
        """
        from sklearn.model_selection import RandomizedSearchCV

        logger.info("🔍 Starting hyperparameter tuning...")

        param_distributions = {
            'n_estimators': [200, 300, 400, 500],
            'max_depth': [5, 6, 7, 8, 9],
            'learning_rate': [0.01, 0.03, 0.05, 0.07, 0.1],
            'min_child_weight': [1, 2, 3, 4],
            'subsample': [0.7, 0.8, 0.85, 0.9],
            'colsample_bytree': [0.7, 0.8, 0.85, 0.9],
            'gamma': [0, 0.05, 0.1, 0.2],
            'reg_alpha': [0, 0.05, 0.1, 0.5],
            'reg_lambda': [0.5, 1.0, 1.5, 2.0],
        }

        base_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            eval_metric='rmse',
            random_state=42,
            tree_method='hist'
        )

        random_search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_distributions,
            n_iter=20,
            scoring='r2',
            cv=3,
            verbose=1,
            random_state=42,
            n_jobs=-1
        )

        random_search.fit(X_train, y_train)

        logger.info(f"✅ Best R² from tuning: {random_search.best_score_:.4f}")
        logger.info(f"✅ Best hyperparameters:")
        for param, value in random_search.best_params_.items():
            logger.info(f"   {param:20s}: {value}")

        return random_search.best_estimator_

    def _log_feature_importance(self, feature_names):
        """
        Log feature importance for interpretability.
        """
        if not hasattr(self.model, 'feature_importances_'):
            return

        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        logger.info(f"\n🎯 Top 10 Most Important Features:")
        for idx, row in feature_importance.head(10).iterrows():
            logger.info(f"   {row['feature']:30s}: {row['importance']:.4f}")

    def _save_model(self) -> str:
        """
        Save model with versioning.

        Returns:
            Path to saved model
        """
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        # Versioned save
        base_name = self.model_path.stem
        ext = self.model_path.suffix
        existing = list(self.model_path.parent.glob(f"{base_name}_v*{ext}"))

        pattern = re.compile(rf"{base_name}_v(\d+){ext}")
        version_numbers = [int(m.group(1)) for f in existing if (m := pattern.match(f.name))]
        next_version = max(version_numbers, default=0) + 1

        new_model_path = self.model_path.parent / f"{base_name}_v{next_version}{ext}"
        joblib.dump(self.model, new_model_path)

        logger.info(f"💾 Model saved to {new_model_path}")

        return str(new_model_path)

    def _save_metadata(self, X_train, y_train, model_path: str):
        """
        Save training metadata for inference calibration.
        """
        # Get training predictions for calibration statistics
        train_preds = self.model.predict(X_train)

        metadata = {
            # Label statistics
            'label_mean': float(y_train.mean()),
            'label_std': float(y_train.std()),
            'label_min': float(y_train.min()),
            'label_max': float(y_train.max()),

            # Prediction statistics (for calibration)
            'pred_mean': float(train_preds.mean()),
            'pred_std': float(train_preds.std()),
            'pred_min': float(train_preds.min()),
            'pred_max': float(train_preds.max()),

            # Model info
            'n_features': len(self.feature_names),
            'feature_names': self.feature_names,
        }

        metadata_path = Path(model_path).parent / (Path(model_path).stem + "_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"💾 Metadata saved to {metadata_path}")

    def _evaluate(self, X_test, y_test, model_path: str) -> dict:
        """
        Evaluate model on test set.
        """
        y_pred = self.model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        logger.info(f"\n📊 Model Performance:")
        logger.info(f"   MAE:  {mae:.4f}")
        logger.info(f"   RMSE: {rmse:.4f}")
        logger.info(f"   R²:   {r2:.4f}")

        # Log to MongoDB
        from src.data.save_incremental_labeled_data import log_model_metrics

        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
        }

        log_model_metrics(
            metrics=metrics,
            model_name=Path(model_path).stem,
            label_source_filter='touch_frequency',
            training_samples=len(X_test) + len(self.model.get_booster().get_dump())
        )

        return metrics
