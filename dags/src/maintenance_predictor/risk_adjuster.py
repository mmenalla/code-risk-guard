"""
Risk Adjuster - Post-processing adjustments for context-aware risk scoring.

This module applies discounts and adjustments to model predictions based on:
- Project age (early-stage projects have natural high churn)
- File age (new files in old projects have expected high churn)
- Commit message semantics (distinguish features from bugs)
"""

import subprocess
import logging
from pathlib import Path
from typing import Tuple, Optional
import pandas as pd
from datetime import datetime
import re

logger = logging.getLogger(__name__)


class RiskAdjuster:
    """
    Apply context-aware adjustments to maintenance risk predictions.

    Handles:
    - Early-stage project discount (50% for projects < 30 days)
    - New file discount (30% for files < 30 days in old projects)
    - Commit message semantic analysis (feature vs bug classification)
    """

    # Commit message patterns for semantic classification
    BUG_PATTERNS = [
        r'^fix:',
        r'^bug:',
        r'^hotfix:',
        r'^bugfix:',
        r'^error:',
        r'^patch:',
        r'\bfix\b.*\bbug\b',
        r'\bfix\b.*\berror\b',
        r'\bfix\b.*\bissue\b',
        r'\bfix\b.*\bcrash\b',
        r'\bfix\b.*\bfail',
    ]

    FEATURE_PATTERNS = [
        r'^feat:',
        r'^feature:',
        r'^add:',
        r'^new:',
        r'^implement:',
        r'^enhance:',
        r'^improvement:',
        r'^update:',
        r'^refactor:',
        r'^refactoring:',
        r'^chore:',
        r'^docs:',
        r'^style:',
        r'^test:',
        r'^perf:',
        r'^build:',
        r'^ci:',
    ]

    def __init__(self, repo_path: str):
        """
        Initialize risk adjuster for a repository.

        Args:
            repo_path: Path to git repository
        """
        self.repo_path = Path(repo_path).resolve()
        self._project_age = None
        self._bug_regex = re.compile('|'.join(self.BUG_PATTERNS), re.IGNORECASE)
        self._feature_regex = re.compile('|'.join(self.FEATURE_PATTERNS), re.IGNORECASE)

    def get_project_age_days(self) -> Optional[int]:
        """
        Get days since first commit in repository (across all branches).

        Returns:
            Days since first commit, or None if unable to determine
        """
        if self._project_age is not None:
            return self._project_age

        try:
            # Get all commits sorted by date, then take the oldest one
            # Using --date-order and tail ensures we get the absolute oldest commit
            result = subprocess.run(
                ['git', 'log', '--all', '--format=%at', '--date-order'],
                capture_output=True,
                text=True,
                cwd=self.repo_path,
                timeout=30
            )

            if result.returncode != 0 or not result.stdout.strip():
                logger.warning("Unable to get commit timestamps")
                return None

            # Parse all timestamps and find the oldest one
            timestamps = [int(line.strip()) for line in result.stdout.strip().split('\n') if line.strip()]
            if not timestamps:
                logger.warning("No commits found in repository")
                return None

            first_commit_ts = min(timestamps)
            current_ts = datetime.now().timestamp()
            days = (current_ts - first_commit_ts) / 86400

            self._project_age = int(days)
            logger.info(f"Project age: {self._project_age} days (from first commit across all branches)")
            return self._project_age

        except Exception as e:
            logger.error(f"Error calculating project age: {e}")
            return None

    def get_file_age_days(self, file_path: str) -> Optional[int]:
        """
        Get days since file was first created (first commit across all branches).

        Args:
            file_path: Relative path to file from repo root

        Returns:
            Days since file creation, or None if unable to determine
        """
        try:
            # Use --all to search across all branches
            result = subprocess.run(
                ['git', 'log', '--all', '--reverse', '--format=%at', '--max-count=1', '--', file_path],
                capture_output=True,
                text=True,
                cwd=self.repo_path,
                timeout=10
            )

            if result.returncode != 0 or not result.stdout.strip():
                # File might not exist in git history
                return None

            first_commit_ts = int(result.stdout.strip().split()[0])
            current_ts = datetime.now().timestamp()
            days = (current_ts - first_commit_ts) / 86400

            return int(days)

        except Exception as e:
            logger.debug(f"Error calculating file age for {file_path}: {e}")
            return None

    def classify_commit_message(self, message: str) -> str:
        """
        Classify commit message as bug fix, feature, or unknown.

        Args:
            message: Commit message text

        Returns:
            'bug', 'feature', or 'unknown'
        """
        message_lower = message.lower().strip()

        # Check bug patterns first (more specific)
        if self._bug_regex.search(message_lower):
            return 'bug'

        # Check feature patterns
        if self._feature_regex.search(message_lower):
            return 'feature'

        return 'unknown'

    def get_commit_history(self, file_path: str, max_commits: int = 100, since_date: str = None) -> list:
        """
        Get commit messages for a file (across all branches).

        Args:
            file_path: Relative path to file from repo root
            max_commits: Maximum number of commits to retrieve
            since_date: Optional date to filter commits (format: 'YYYY-MM-DD')

        Returns:
            List of commit messages
        """
        try:
            # Build git log command
            cmd = ['git', 'log', '--all', f'--max-count={max_commits}', '--format=%s']

            # Add time filter if provided (to match git feature extraction window)
            if since_date:
                cmd.append(f'--since={since_date}')

            cmd.extend(['--', file_path])

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=self.repo_path,
                timeout=30
            )

            if result.returncode != 0:
                return []

            messages = [line.strip() for line in result.stdout.strip().split('\n') if line.strip()]
            return messages

        except Exception as e:
            logger.debug(f"Error getting commit history for {file_path}: {e}")
            return []

    def calculate_bug_ratio(self, file_path: str, max_commits: int = 100, since_date: str = None) -> Tuple[float, int, int, int]:
        """
        Calculate the ratio of bug fixes to total commits.

        Args:
            file_path: Relative path to file from repo root
            max_commits: Maximum number of commits to analyze
            since_date: Optional date to filter commits (format: 'YYYY-MM-DD')

        Returns:
            Tuple of (bug_ratio, bug_count, feature_count, unknown_count)
        """
        messages = self.get_commit_history(file_path, max_commits, since_date)

        if not messages:
            return 0.0, 0, 0, 0

        bug_count = 0
        feature_count = 0
        unknown_count = 0

        for message in messages:
            classification = self.classify_commit_message(message)
            if classification == 'bug':
                bug_count += 1
            elif classification == 'feature':
                feature_count += 1
            else:
                unknown_count += 1

        total = len(messages)
        bug_ratio = bug_count / total if total > 0 else 0.0

        return bug_ratio, bug_count, feature_count, unknown_count

    def apply_adjustments(
        self,
        predictions_df: pd.DataFrame,
        file_column: str = 'file',
        risk_column: str = 'maintenance_risk',
        window_days: int = None
    ) -> pd.DataFrame:
        """
        Apply all risk adjustments to predictions DataFrame.

        Args:
            predictions_df: DataFrame with predictions
            file_column: Name of column containing file paths
            risk_column: Name of column containing risk scores (0-1)
            window_days: Optional time window (days) to match git feature extraction

        Returns:
            DataFrame with added columns:
            - project_age_days: Age of project
            - file_age_days: Age of each file
            - bug_ratio: Ratio of bug fixes to total commits
            - early_stage_discount: Discount applied for early-stage project
            - new_file_discount: Discount applied for new files
            - adjusted_risk: Final adjusted risk score
            - adjustment_reason: Human-readable explanation
        """
        df = predictions_df.copy()

        # Get project age
        project_age = self.get_project_age_days()
        df['project_age_days'] = project_age

        # Determine if early-stage project
        is_early_stage = project_age is not None and project_age < 30

        # Calculate since_date for bug ratio (to match git feature window)
        since_date = None
        if window_days:
            from datetime import datetime, timedelta
            since_date = (datetime.now() - timedelta(days=window_days)).strftime('%Y-%m-%d')
            logger.info(f"Using time window for bug ratio: {window_days} days (since {since_date})")

        logger.info(f"Applying risk adjustments (project age: {project_age} days, early-stage: {is_early_stage})")

        # Reset index to ensure alignment when adding adjustment columns
        df = df.reset_index(drop=True)

        # Process each file
        adjustments = []
        for idx, row in df.iterrows():
            file_path = row[file_column]
            original_risk = row[risk_column]

            # Get file age
            file_age = self.get_file_age_days(file_path)

            # Calculate bug ratio (using same time window as git features)
            bug_ratio, bug_count, feature_count, unknown_count = self.calculate_bug_ratio(file_path, since_date=since_date)

            # Determine discount
            early_stage_discount = 0.0
            new_file_discount = 0.0
            bug_ratio_adjustment = 0.0
            adjustment_reason = []

            # Early-stage project discount (50%)
            if is_early_stage:
                early_stage_discount = 0.5
                adjustment_reason.append(f"Early-stage project ({project_age}d old) - 50% discount")

            # Tiered new file discounts in mature projects
            # Files 0-180 days old get graduated discounts
            elif file_age is not None and project_age is not None and project_age > 365:
                if file_age < 30:
                    new_file_discount = 0.4  # 40% for very new files
                    adjustment_reason.append(f"Very new file ({file_age}d old) in mature project - 40% discount")
                elif file_age < 90:
                    new_file_discount = 0.3  # 30% for new files
                    adjustment_reason.append(f"New file ({file_age}d old) in mature project - 30% discount")
                elif file_age < 180:
                    new_file_discount = 0.15  # 15% for recently added files
                    adjustment_reason.append(f"Recently added file ({file_age}d old) in mature project - 15% discount")

            # Bug ratio adjustment (for files with low bug ratio, reduce risk)
            # Only apply if we have enough commit history (at least 5 commits)
            total_commits = bug_count + feature_count + unknown_count
            if total_commits >= 5 and bug_ratio < 0.2 and early_stage_discount == 0 and new_file_discount == 0:
                # Low bug ratio (< 20%) suggests healthy development, not technical debt
                # Apply discount based on how low the bug ratio is
                if bug_ratio < 0.05:  # < 5% bugs
                    bug_ratio_adjustment = 0.3  # 30% discount
                    adjustment_reason.append(f"Very low bug ratio ({bug_ratio:.1%}) - 30% discount")
                elif bug_ratio < 0.1:  # < 10% bugs
                    bug_ratio_adjustment = 0.2  # 20% discount
                    adjustment_reason.append(f"Low bug ratio ({bug_ratio:.1%}) - 20% discount")
                elif bug_ratio < 0.2:  # < 20% bugs
                    bug_ratio_adjustment = 0.1  # 10% discount
                    adjustment_reason.append(f"Below-average bug ratio ({bug_ratio:.1%}) - 10% discount")

            # Calculate adjusted risk
            if early_stage_discount > 0:
                adjusted_risk = original_risk * (1 - early_stage_discount)
            elif new_file_discount > 0:
                adjusted_risk = original_risk * (1 - new_file_discount)
            elif bug_ratio_adjustment > 0:
                adjusted_risk = original_risk * (1 - bug_ratio_adjustment)
            else:
                adjusted_risk = original_risk

            # Safety check: adjusted_risk should never exceed original_risk
            if adjusted_risk > original_risk:
                logger.warning(f"File {file_path}: adjusted_risk ({adjusted_risk:.3f}) > original_risk ({original_risk:.3f}), capping to original")
                adjusted_risk = original_risk

            # Add bug ratio info
            total_commits = bug_count + feature_count + unknown_count
            if total_commits > 0:
                adjustment_reason.append(
                    f"Commits: {bug_count} bugs, {feature_count} features, "
                    f"{unknown_count} other ({bug_ratio:.1%} bug ratio)"
                )

            adjustments.append({
                'file_age_days': file_age,
                'bug_ratio': bug_ratio,
                'bug_count': bug_count,
                'feature_count': feature_count,
                'unknown_count': unknown_count,
                'early_stage_discount': early_stage_discount,
                'new_file_discount': new_file_discount,
                'bug_ratio_discount': bug_ratio_adjustment,
                'adjusted_risk': adjusted_risk,
                'adjustment_reason': '; '.join(adjustment_reason) if adjustment_reason else 'No adjustment'
            })

        # Add adjustment columns
        adjustment_df = pd.DataFrame(adjustments)
        for col in adjustment_df.columns:
            df[col] = adjustment_df[col]

        # Log statistics
        total_files = len(df)
        early_stage_files = (df['early_stage_discount'] > 0).sum()
        new_file_files = (df['new_file_discount'] > 0).sum()
        bug_ratio_files = (df['bug_ratio_discount'] > 0).sum()
        avg_bug_ratio = df['bug_ratio'].mean()

        logger.info(f"Adjustment statistics:")
        logger.info(f"  Total files: {total_files}")
        logger.info(f"  Early-stage discount applied: {early_stage_files} files")
        logger.info(f"  New file discount applied: {new_file_files} files")
        logger.info(f"  Bug ratio discount applied: {bug_ratio_files} files")
        logger.info(f"  Average bug ratio: {avg_bug_ratio:.1%}")
        logger.info(f"  Average risk before: {df[risk_column].mean():.3f}")
        logger.info(f"  Average risk after: {df['adjusted_risk'].mean():.3f}")

        return df


def adjust_predictions(
    predictions_df: pd.DataFrame,
    repo_path: str,
    file_column: str = 'file',
    risk_column: str = 'maintenance_risk',
    window_days: int = None
) -> pd.DataFrame:
    """
    Convenience function to apply risk adjustments.

    Args:
        predictions_df: DataFrame with predictions
        repo_path: Path to git repository
        file_column: Name of column containing file paths
        risk_column: Name of column containing risk scores
        window_days: Optional time window (days) to match git feature extraction

    Returns:
        DataFrame with adjustments applied
    """
    adjuster = RiskAdjuster(repo_path)
    return adjuster.apply_adjustments(predictions_df, file_column, risk_column, window_days)
