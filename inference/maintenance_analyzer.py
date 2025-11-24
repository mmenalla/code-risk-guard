#!/usr/bin/env python3
"""
Maintenance Risk Analyzer - Standalone Script

Analyzes a git repository to identify files that will likely need maintenance
tickets for ANY reason (bugs, features, refactoring, documentation, etc.).

This is the new approach that uses touch frequency labels instead of
SonarQube degradation scores.

Usage:
    python maintenance_analyzer.py --repo-path /path/to/repo --model-path /path/to/model.pkl

Requirements:
    - GitPython
    - pandas
    - xgboost
    - joblib
    - lizard (for code complexity analysis)
"""

import argparse
import logging
import sys
import os
from datetime import datetime, timedelta
from pathlib import Path

# Add parent directory to path to import from dags/src
sys.path.insert(0, str(Path(__file__).parent.parent / 'dags'))

from src.maintenance_predictor.feature_extraction import (
    GitFeatureExtractor,
    CodeQualityFeatureExtractor,
    combine_features
)
from src.maintenance_predictor.predict import MaintenanceRiskPredictor
from src.maintenance_predictor.report_generator import generate_maintenance_report

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze repository for maintenance risk",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python maintenance_analyzer.py --repo-path /path/to/repo --model-path ../dags/src/models/artifacts/maintenance_predictor_model_v1.pkl

  # Specify branch and time window
  python maintenance_analyzer.py --repo-path /path/to/repo --model-path model.pkl --branch develop --window-days 180

  # Custom output location
  python maintenance_analyzer.py --repo-path /path/to/repo --model-path model.pkl --output reports/

  # Show more files in report
  python maintenance_analyzer.py --repo-path /path/to/repo --model-path model.pkl --top-n 100

Key Differences from Old Approach (predictmeifyoucan.py):
  - Predicts maintenance likelihood (not SonarQube degradation)
  - No SonarQube needed (only git + lightweight static analysis)
  - Explains WHY files are risky (not just a score)
  - Works on any repo without setup
        """
    )

    parser.add_argument(
        "--repo-path",
        required=True,
        help="Path to local git repository to analyze"
    )

    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to trained model file (.pkl)"
    )

    parser.add_argument(
        "--branch",
        default="main",
        help="Git branch to analyze (default: main)"
    )

    parser.add_argument(
        "--window-days",
        type=int,
        default=150,
        help="Time window in days for analysis (default: 150)"
    )

    parser.add_argument(
        "--max-commits",
        type=int,
        default=10000,
        help="Maximum number of commits to analyze (default: 10000)"
    )

    parser.add_argument(
        "--output",
        default="maintenance_report.html",
        help="Output file path for HTML report (default: maintenance_report.html)"
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=50,
        help="Number of top risky files to include in report (default: 50)"
    )

    args = parser.parse_args()

    logger.info(f"\n{'='*80}")
    logger.info(f"MAINTENANCE RISK ANALYSIS")
    logger.info(f"{'='*80}\n")

    try:
        # Validate inputs
        repo_path = Path(args.repo_path)
        if not repo_path.exists():
            logger.error(f"Repository path does not exist: {repo_path}")
            sys.exit(1)

        model_path = Path(args.model_path)
        if not model_path.exists():
            logger.error(f"Model not found: {model_path}")
            sys.exit(1)

        # Step 1: Extract features
        logger.info(f"\n{'='*80}")
        logger.info(f"STEP 1: EXTRACT FEATURES")
        logger.info(f"{'='*80}")
        logger.info(f"Repository: {repo_path}")
        logger.info(f"Branch: {args.branch}")
        logger.info(f"Time window: Last {args.window_days} days")
        logger.info(f"Max commits: {args.max_commits}")

        # Extract git features
        logger.info("\n📊 Extracting git features...")
        git_extractor = GitFeatureExtractor(str(repo_path), branch=args.branch)

        end_date = datetime.now()
        start_date = end_date - timedelta(days=args.window_days)

        git_features = git_extractor.extract_features(
            start_date=start_date,
            end_date=end_date,
            max_commits=args.max_commits
        )

        if git_features.empty:
            logger.error("No git features extracted. Repository may be empty or have no commits in the time window.")
            sys.exit(1)

        logger.info(f"✅ Extracted git features for {len(git_features)} files")

        # Extract code quality features
        logger.info("\n🔍 Extracting code quality features...")
        code_extractor = CodeQualityFeatureExtractor()
        code_features = code_extractor.extract_features(
            repo_path=str(repo_path),
            file_paths=git_features['module'].tolist()
        )

        logger.info(f"✅ Extracted code quality features for {len(code_features)} files")

        # Combine features
        logger.info("\n🔗 Combining features...")
        features = combine_features(git_features, code_features)
        logger.info(f"✅ Combined features: {len(features)} files, {len(features.columns)} features")

        # Step 2: Predict maintenance risk
        logger.info(f"\n{'='*80}")
        logger.info(f"STEP 2: PREDICT MAINTENANCE RISK")
        logger.info(f"{'='*80}")

        predictor = MaintenanceRiskPredictor(str(model_path))
        predictions = predictor.predict(features)

        logger.info(f"✅ Generated predictions for {len(predictions)} files")

        # Step 3: Generate report
        logger.info(f"\n{'='*80}")
        logger.info(f"STEP 3: GENERATE REPORT")
        logger.info(f"{'='*80}")

        report_path = generate_maintenance_report(
            predictions_df=predictions,
            repo_path=str(repo_path),
            output_path=args.output,
            top_n=args.top_n
        )

        # Print summary
        logger.info(f"\n{'='*80}")
        logger.info(f"MAINTENANCE RISK SUMMARY")
        logger.info(f"{'='*80}")
        logger.info(f"Repository: {repo_path.name}")
        logger.info(f"Total files analyzed: {len(predictions)}")
        logger.info(f"Time window: {args.window_days} days")

        # Risk distribution
        risk_dist = predictions['risk_category'].value_counts().sort_index()
        logger.info(f"\n📊 Risk Distribution:")
        for category, count in risk_dist.items():
            pct = count / len(predictions) * 100
            logger.info(f"  {category:25s}: {count:5d} ({pct:5.1f}%)")

        # Top 10 most risky files
        logger.info(f"\n🔥 Top 10 Files Needing Maintenance:")
        logger.info(f"{'-'*80}")
        top_10 = predictions.nlargest(10, 'maintenance_risk')
        for idx, row in top_10.iterrows():
            logger.info(f"  {row['maintenance_risk']:.3f} - {row['risk_category']:25s} - {row['module']}")
            # Show top risk factor
            if isinstance(row['risk_factors'], list) and row['risk_factors']:
                logger.info(f"         └─ {row['risk_factors'][0]}")

        logger.info(f"\n{'='*80}")
        logger.info(f"✅ Analysis complete!")
        logger.info(f"📄 Report saved to: {report_path}")
        logger.info(f"🌐 Open in browser: file://{Path(report_path).resolve()}")
        logger.info(f"{'='*80}\n")

    except KeyboardInterrupt:
        logger.info("\n\n⚠️  Interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n❌ Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
