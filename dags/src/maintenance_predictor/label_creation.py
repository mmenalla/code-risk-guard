"""
Label Creation - Calculate maintenance labels from actual file changes

Instead of SonarQube degradation, we use "touch frequency" as a proxy
for maintenance needs. Files that are modified frequently for ANY reason
(bugs, features, refactors, etc.) consume maintenance effort.
"""

import logging
from typing import Dict, List, Set
from datetime import datetime, timedelta
import pandas as pd
from git import Repo

logger = logging.getLogger(__name__)

# Maintenance signal keywords
MAINTENANCE_SIGNALS = {
    # Corrective maintenance (fixing problems)
    'bug_fixes': ['fix', 'bug', 'patch', 'hotfix', 'bugfix', 'correction'],
    'security_fixes': ['security', 'vulnerability', 'cve', 'exploit', 'xss', 'sql injection'],
    'performance_fixes': ['performance', 'slow', 'optimize', 'speed', 'memory leak'],

    # Adaptive maintenance (adapting to change)
    'refactoring': ['refactor', 'restructure', 'cleanup', 'improve', 'reorganize'],
    'dependency_updates': ['upgrade', 'update', 'bump', 'dependency', 'npm update', 'pip upgrade'],
    'api_changes': ['breaking change', 'api change', 'deprecate', 'migration'],

    # Perfective maintenance (enhancement)
    'feature_modifications': ['modify', 'enhance', 'extend', 'improve', 'update'],
    'code_quality': ['lint', 'style', 'format', 'code quality', 'prettier', 'black'],
    'test_additions': ['add test', 'test coverage', 'missing test', 'unit test'],

    # Preventive maintenance (avoiding future problems)
    'documentation': ['doc', 'documentation', 'comment', 'readme', 'docstring'],
    'technical_debt': ['debt', 'todo', 'fixme', 'hack', 'workaround', 'temporary'],
}


class MaintenanceLabelCreator:
    """
    Creates maintenance labels based on actual file touch frequency.

    Label represents: "How much maintenance will this file need in the NEXT period?"
    Measured by: Number and type of changes in the future time window.
    """

    def __init__(self, repo_path: str):
        self.repo_path = repo_path
        self.repo = Repo(repo_path)
        logger.info(f"Initialized MaintenanceLabelCreator for {repo_path}")

    def create_labels(
        self,
        features_df: pd.DataFrame,
        label_window_days: int = 90
    ) -> pd.DataFrame:
        """
        Create maintenance labels for files in the features DataFrame.

        For each file:
        - Calculate how often it was touched in the NEXT period (label window)
        - Weight by type of maintenance (bugs=high, docs=low)
        - Normalize to 0-1 scale

        Args:
            features_df: DataFrame with 'module' column (file paths)
            label_window_days: Days into the future to measure maintenance

        Returns:
            DataFrame with added 'maintenance_label' column
        """
        df = features_df.copy()

        logger.info(f"Creating maintenance labels for {len(df)} files")
        logger.info(f"Label window: next {label_window_days} days")

        # Define label period (FUTURE from feature extraction end date)
        label_end = datetime.now()
        label_start = label_end - timedelta(days=label_window_days)

        logger.info(f"Label period: {label_start.date()} → {label_end.date()}")

        labeled_count = 0

        for idx, row in df.iterrows():
            file_path = row['module']

            try:
                maintenance_score = self.calculate_maintenance_label(
                    file_path,
                    label_start,
                    label_end
                )

                if maintenance_score is not None:
                    df.at[idx, 'maintenance_label'] = maintenance_score
                    df.at[idx, 'label_source'] = 'touch_frequency'
                    labeled_count += 1

            except Exception as e:
                logger.debug(f"Error labeling {file_path}: {e}")
                continue

        logger.info(f"✅ Successfully labeled {labeled_count}/{len(df)} files")

        # Log label distribution
        if labeled_count > 0:
            label_stats = df['maintenance_label'].describe()
            logger.info(f"📊 Label statistics:")
            logger.info(f"   Mean: {label_stats['mean']:.3f}")
            logger.info(f"   Std:  {label_stats['std']:.3f}")
            logger.info(f"   Min:  {label_stats['min']:.3f}")
            logger.info(f"   Max:  {label_stats['max']:.3f}")

            # Create risk categories using consistent thresholds (0.4, 0.7, 0.9)
            df['risk_category'] = pd.cut(
                df['maintenance_label'],
                bins=[0, 0.4, 0.7, 0.9, 1.0],
                labels=['low-maintenance', 'medium-maintenance', 'high-maintenance', 'very-high-maintenance'],
                include_lowest=True
            )

            risk_dist = df['risk_category'].value_counts().to_dict()
            logger.info(f"📊 Risk distribution: {risk_dist}")

        return df

    def calculate_maintenance_label(
        self,
        file_path: str,
        start_date: datetime,
        end_date: datetime
    ) -> float:
        """
        Calculate maintenance score for a single file.

        Score is based on:
        1. Touch frequency (how often modified)
        2. Unique authors (coordination overhead)
        3. Lines changed (magnitude of changes)
        4. Maintenance type diversity (variety of issues)

        Returns:
            Float 0-1 where higher = more maintenance needed
        """
        try:
            # Get all commits touching this file in the label period
            commits_touching_file = list(
                self.repo.iter_commits(
                    since=start_date.strftime('%Y-%m-%d'),
                    until=end_date.strftime('%Y-%m-%d'),
                    paths=file_path
                )
            )

            if not commits_touching_file:
                return 0.0  # File not touched = no maintenance needed

            # 1. Touch frequency
            total_touches = len(commits_touching_file)

            # 2. Unique authors (coordination complexity)
            unique_authors = len(set(c.author.email for c in commits_touching_file))

            # 3. Total lines changed
            total_lines_changed = 0
            for commit in commits_touching_file:
                if file_path in commit.stats.files:
                    total_lines_changed += commit.stats.files[file_path]['lines']

            # 4. Maintenance type diversity
            maintenance_types = self._classify_maintenance_types(commits_touching_file)
            diversity_score = len(maintenance_types) / len(MAINTENANCE_SIGNALS)

            # Calculate weighted maintenance score (0-1 scale)
            window_days = (end_date - start_date).days
            touches_per_week = (total_touches / window_days) * 7

            # Weighted combination
            maintenance_score = min(
                0.3 * min(touches_per_week / 2, 1.0) +           # Touch frequency (cap at 2/week)
                0.2 * min(unique_authors / 5, 1.0) +             # Coordination overhead (cap at 5)
                0.3 * min(total_lines_changed / 500, 1.0) +      # Change magnitude (cap at 500)
                0.2 * diversity_score,                            # Variety of maintenance types
                1.0
            )

            return maintenance_score

        except Exception as e:
            logger.debug(f"Error calculating label for {file_path}: {e}")
            return None

    def _classify_maintenance_types(self, commits: List) -> Set[str]:
        """
        Classify commits by maintenance type based on commit messages.

        Returns:
            Set of maintenance type names
        """
        maintenance_types = set()

        for commit in commits:
            msg = commit.message.lower()

            for mtype, keywords in MAINTENANCE_SIGNALS.items():
                if any(kw in msg for kw in keywords):
                    maintenance_types.add(mtype)

        return maintenance_types

    @staticmethod
    def create_maintenance_report(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
        """
        Create a report of files with highest predicted maintenance needs.

        Args:
            df: DataFrame with maintenance labels
            top_n: Number of top files to return

        Returns:
            DataFrame with top maintenance-prone files
        """
        if 'maintenance_label' not in df.columns:
            logger.error("DataFrame missing 'maintenance_label' column")
            return pd.DataFrame()

        # Filter to only files with labels
        labeled_df = df[df['label_source'] == 'touch_frequency'].copy()

        if labeled_df.empty:
            logger.warning("No files with maintenance labels found")
            return pd.DataFrame()

        # Sort by maintenance score (highest first)
        labeled_df = labeled_df.sort_values('maintenance_label', ascending=False)

        # Select relevant columns for report
        report_cols = [
            'module',
            'repo_name',
            'maintenance_label',
            'risk_category',
            'commits',
            'authors',
            'churn',
            'bug_commits',
            'refactor_commits',
        ]

        available_cols = [col for col in report_cols if col in labeled_df.columns]
        report_df = labeled_df[available_cols].head(top_n)

        logger.info(f"📊 Top {top_n} maintenance-prone files:")
        for idx, row in report_df.iterrows():
            logger.info(f"   {row['module']}: score={row['maintenance_label']:.3f} ({row['risk_category']})")

        return report_df
