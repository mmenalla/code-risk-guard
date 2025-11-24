"""
Feature Extraction - Extract git, code, and architectural features

Features are extracted from a PAST time window to predict FUTURE maintenance.
This creates proper temporal separation for prediction.
"""

import logging
import os
from typing import Dict, Optional, List
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import numpy as np
from git import Repo

logger = logging.getLogger(__name__)


class GitFeatureExtractor:
    """
    Extract features from git history that predict future maintenance needs.

    Features capture patterns like:
    - Change frequency (instability)
    - Team dynamics (coordination)
    - Change types (bugs, features, refactors)
    - Temporal trends (accelerating changes)
    """

    def __init__(self, repo_path: str, branch: str = "main"):
        self.repo_path = repo_path
        self.repo = Repo(repo_path)
        self.branch = branch
        logger.info(f"Initialized GitFeatureExtractor for {repo_path}")

    def extract_features(
        self,
        start_date: datetime,
        end_date: datetime,
        max_commits: int = 10000
    ) -> pd.DataFrame:
        """
        Extract git features for all files in the time window.

        Args:
            start_date: Start of feature extraction window
            end_date: End of feature extraction window
            max_commits: Maximum commits to analyze

        Returns:
            DataFrame with one row per file, columns are features
        """
        logger.info(f"Extracting git features: {start_date.date()} → {end_date.date()}")

        # Get commits in the time window
        commits = list(
            self.repo.iter_commits(
                self.branch,
                max_count=max_commits,
                since=start_date.strftime('%Y-%m-%d'),
                until=end_date.strftime('%Y-%m-%d')
            )
        )

        logger.info(f"Found {len(commits)} commits in feature window")

        if not commits:
            logger.warning("No commits found in feature window")
            return pd.DataFrame()

        # Aggregate commit data by file
        file_stats = self._aggregate_by_file(commits)

        # Convert to DataFrame
        records = []
        for file_path, stats in file_stats.items():
            if self._is_source_file(file_path):
                features = self._calculate_features(stats, start_date, end_date)
                features['module'] = file_path
                records.append(features)

        df = pd.DataFrame(records)
        logger.info(f"Extracted features for {len(df)} files")

        return df

    def _aggregate_by_file(self, commits: List) -> Dict:
        """
        Aggregate commit information by file.
        """
        file_stats = {}

        for commit in commits:
            commit_date = commit.committed_datetime
            if commit_date.tzinfo is not None:
                commit_date = commit_date.astimezone().replace(tzinfo=None)

            author = commit.author.email
            message = commit.message.lower()

            # Classify commit type
            is_bug_fix = any(kw in message for kw in ['fix', 'bug', 'patch', 'hotfix'])
            is_feature = any(kw in message for kw in ['feat', 'feature', 'add', 'implement'])
            is_refactor = any(kw in message for kw in ['refactor', 'clean', 'improve'])

            # Get file changes
            if commit.parents:
                parent = commit.parents[0]
                try:
                    diffs = parent.diff(commit, create_patch=True)
                except:
                    continue

                for diff in diffs:
                    filepath = diff.b_path or diff.a_path
                    if not filepath:
                        continue

                    # Initialize file stats
                    if filepath not in file_stats:
                        file_stats[filepath] = {
                            'lines_added': 0,
                            'lines_deleted': 0,
                            'commits': 0,
                            'authors': set(),
                            'bug_commits': 0,
                            'feature_commits': 0,
                            'refactor_commits': 0,
                            'first_commit': commit_date,
                            'last_commit': commit_date,
                            'commit_dates': []
                        }

                    stats = file_stats[filepath]

                    # Update stats
                    if diff.diff:
                        try:
                            diff_text = diff.diff.decode('utf-8', errors='ignore')
                            lines_added = sum(1 for line in diff_text.split('\n')
                                            if line.startswith('+') and not line.startswith('+++'))
                            lines_deleted = sum(1 for line in diff_text.split('\n')
                                              if line.startswith('-') and not line.startswith('---'))
                            stats['lines_added'] += lines_added
                            stats['lines_deleted'] += lines_deleted
                        except:
                            pass

                    stats['commits'] += 1
                    stats['authors'].add(author)
                    stats['commit_dates'].append(commit_date)

                    if is_bug_fix:
                        stats['bug_commits'] += 1
                    if is_feature:
                        stats['feature_commits'] += 1
                    if is_refactor:
                        stats['refactor_commits'] += 1

                    stats['first_commit'] = min(stats['first_commit'], commit_date)
                    stats['last_commit'] = max(stats['last_commit'], commit_date)

        return file_stats

    def _calculate_features(
        self,
        stats: Dict,
        start_date: datetime,
        end_date: datetime
    ) -> Dict:
        """
        Calculate features from aggregated file statistics.
        """
        window_days = (end_date - start_date).days
        days_active = max((stats['last_commit'] - stats['first_commit']).days, 1)
        num_authors = len(stats['authors'])
        num_commits = stats['commits']

        # Apply minimum commit threshold for churn metrics
        # Files with <5 commits don't have reliable churn history
        MIN_COMMITS_FOR_CHURN = 5
        churn_applicable = num_commits >= MIN_COMMITS_FOR_CHURN

        features = {
            # Basic activity metrics
            'commits': num_commits,
            'authors': num_authors,
            'lines_added': stats['lines_added'],
            'lines_deleted': stats['lines_deleted'],
            'churn': stats['lines_added'] + stats['lines_deleted'],

            # Commit type distribution
            'bug_commits': stats['bug_commits'],
            'feature_commits': stats['feature_commits'],
            'refactor_commits': stats['refactor_commits'],

            # Derived metrics
            'bug_ratio': stats['bug_commits'] / num_commits if num_commits > 0 else 0,
            'refactor_ratio': stats['refactor_commits'] / num_commits if num_commits > 0 else 0,
            'feature_ratio': stats['feature_commits'] / num_commits if num_commits > 0 else 0,

            # Activity intensity
            'touch_frequency': (num_commits / window_days) * 30,  # Touches per month
            # Only calculate churn_per_commit for files with sufficient history
            # For files with <5 commits, use a low baseline value instead of inflating initial file size
            'churn_per_commit': (
                (stats['lines_added'] + stats['lines_deleted']) / num_commits
                if churn_applicable
                else min((stats['lines_added'] + stats['lines_deleted']) / max(num_commits, 1), 100)  # Cap at 100 for new files
            ),
            'lines_per_author': stats['lines_added'] / num_authors if num_authors > 0 else 0,

            # Temporal metrics
            'days_active': days_active,
            'commits_per_day': num_commits / days_active,
            'days_since_last_change': (end_date - stats['last_commit']).days,

            # Team dynamics
            'has_single_owner': 1 if num_authors == 1 else 0,
            'is_high_coordination': 1 if num_authors > 5 else 0,

            # Change patterns
            'is_accelerating': self._is_change_rate_increasing(stats['commit_dates']),
            'change_type_diversity': len([c for c in [stats['bug_commits'], stats['feature_commits'], stats['refactor_commits']] if c > 0]) / 3.0,
        }

        # NEW: Interaction features for better risk detection
        # These help identify "new complex files" that need attention
        features['rapid_growth_indicator'] = stats['lines_added'] / max(num_commits, 1)
        features['churn_instability'] = features['churn_per_commit'] * features['touch_frequency']
        features['maturity_score'] = min(num_commits / 20.0, 1.0)  # 0-1 scale, caps at 20 commits
        features['size_to_maturity_ratio'] = stats['lines_added'] / max(num_commits, 1)

        return features

    def _is_change_rate_increasing(self, commit_dates: List[datetime]) -> int:
        """
        Check if the rate of changes is accelerating over time.

        Returns 1 if accelerating, 0 otherwise.
        """
        if len(commit_dates) < 4:
            return 0

        # Split into two halves
        mid = len(commit_dates) // 2
        first_half = commit_dates[:mid]
        second_half = commit_dates[mid:]

        # Compare rates
        first_half_days = (max(first_half) - min(first_half)).days or 1
        second_half_days = (max(second_half) - min(second_half)).days or 1

        first_rate = len(first_half) / first_half_days
        second_rate = len(second_half) / second_half_days

        return 1 if second_rate > first_rate * 1.5 else 0

    def _is_source_file(self, filepath: str) -> bool:
        """
        Check if file is a source code file.
        """
        source_extensions = {
            '.py', '.js', '.ts', '.java', '.cpp', '.c', '.h', '.hpp',
            '.cs', '.rb', '.go', '.rs', '.php', '.swift', '.kt', '.scala',
            '.r', '.m', '.jsx', '.tsx', '.vue', '.sol'
        }
        ext = Path(filepath).suffix.lower()
        return ext in source_extensions


class CodeQualityFeatureExtractor:
    """
    Extract code quality features using lightweight static analysis.

    Uses tools that don't require setup (no SonarQube):
    - lizard: Multi-language complexity analysis
    - TypeScript type safety analysis
    """

    def __init__(self):
        """Initialize with type safety analyzer."""
        from .type_analyzer import TypeSafetyAnalyzer
        self.type_analyzer = TypeSafetyAnalyzer()

    def extract_features(self, repo_path: str, file_paths: List[str]) -> pd.DataFrame:
        """
        Extract code quality features for given files.

        Args:
            repo_path: Path to repository
            file_paths: List of file paths (relative to repo root)

        Returns:
            DataFrame with code quality features
        """
        logger.info(f"Extracting code quality features for {len(file_paths)} files")

        records = []

        for file_path in file_paths:
            full_path = os.path.join(repo_path, file_path)

            if not os.path.exists(full_path):
                continue

            try:
                features = self._extract_file_features(full_path)

                # Add type safety analysis
                type_features = self.type_analyzer.analyze_file(full_path)
                features.update(type_features)

                features['module'] = file_path
                records.append(features)
            except Exception as e:
                logger.debug(f"Error extracting features for {file_path}: {e}")
                continue

        df = pd.DataFrame(records)
        logger.info(f"✅ Extracted code quality features for {len(df)} files")

        return df

    def _extract_file_features(self, file_path: str) -> Dict:
        """
        Extract code quality features from a single file.
        """
        try:
            # Use lizard for multi-language complexity analysis
            import lizard
            analysis = lizard.analyze_file(file_path)

            # Check if lizard actually analyzed the file (NLOC > 0)
            if analysis.nloc > 0:
                features = {
                    # Complexity metrics
                    'cyclomatic_complexity': analysis.average_cyclomatic_complexity,
                    'max_function_complexity': max(
                        (f.cyclomatic_complexity for f in analysis.function_list),
                        default=0
                    ),
                    'num_complex_functions': sum(
                        1 for f in analysis.function_list
                        if f.cyclomatic_complexity > 15
                    ),

                    # Size metrics
                    'lines_of_code': analysis.nloc,
                    'num_functions': len(analysis.function_list),
                    'avg_function_length': analysis.nloc / max(len(analysis.function_list), 1),

                    # Maintainability indicators
                    'has_long_functions': 1 if any(f.nloc > 50 for f in analysis.function_list) else 0,
                    'has_long_parameter_lists': 1 if any(f.parameter_count > 5 for f in analysis.function_list) else 0,
                }
                return features
            else:
                # Lizard returned 0 NLOC - fall back to simple line counting
                logger.debug(f"Lizard analysis failed for {file_path}, using fallback")
                raise ValueError("Lizard analysis returned 0 NLOC")

        except Exception as e:
            logger.debug(f"Lizard failed for {file_path}: {e}, using fallback line counting")
            # Fallback: Count lines manually (better than returning all 0s)
            return self._fallback_line_counting(file_path)

    def _fallback_line_counting(self, file_path: str) -> Dict:
        """
        Fallback method: Count lines of code when lizard fails.
        Better than returning all 0s for TypeScript/JSX files.
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()

            # Count non-empty, non-comment lines
            code_lines = 0
            for line in lines:
                stripped = line.strip()
                # Skip empty lines and common comment patterns
                if stripped and not stripped.startswith(('//  ', '/*', '*', '#')):
                    code_lines += 1

            # Estimate complexity based on line count
            # Files >300 LOC are considered risky
            estimated_complexity = code_lines / 100  # Rough heuristic

            return {
                'cyclomatic_complexity': estimated_complexity,
                'max_function_complexity': 0,  # Can't determine without parsing
                'num_complex_functions': 0,
                'lines_of_code': code_lines,
                'num_functions': 0,  # Can't determine without parsing
                'avg_function_length': 0,
                'has_long_functions': 1 if code_lines > 300 else 0,  # Flag large files
                'has_long_parameter_lists': 0,
            }

        except Exception as e:
            logger.warning(f"Fallback line counting failed for {file_path}: {e}")
            return {
                'cyclomatic_complexity': 0,
                'max_function_complexity': 0,
                'num_complex_functions': 0,
                'lines_of_code': 0,
                'num_functions': 0,
                'avg_function_length': 0,
                'has_long_functions': 0,
                'has_long_parameter_lists': 0,
            }


def combine_features(git_df: pd.DataFrame, code_df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine git and code quality features into a single DataFrame.

    Args:
        git_df: DataFrame with git features
        code_df: DataFrame with code quality features

    Returns:
        Combined DataFrame
    """
    logger.info("Combining git and code quality features")

    # Merge on 'module' column
    combined = git_df.merge(code_df, on='module', how='left')

    # Fill missing code features with 0 (file might not have code metrics)
    code_cols = code_df.columns.drop('module')
    combined[code_cols] = combined[code_cols].fillna(0)

    # Calculate complexity_per_commit interaction feature
    # This helps identify new complex files that need extra scrutiny
    combined['complexity_per_commit'] = (
        combined['cyclomatic_complexity'] / combined['commits'].replace(0, 1)
    )

    logger.info(f"✅ Combined features: {len(combined)} files, {len(combined.columns)} features")

    return combined
