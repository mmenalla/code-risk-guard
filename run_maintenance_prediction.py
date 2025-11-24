#!/usr/bin/env python3
"""
Quick script to run maintenance predictions on a repository.

Usage:
    python run_maintenance_prediction.py [--repo-path PATH] [--output FILE]
"""

import sys
import os
from pathlib import Path

# Add dags to path
sys.path.insert(0, str(Path(__file__).parent / 'dags'))

import argparse
import logging
from datetime import datetime, timedelta

from src.maintenance_predictor.feature_extraction import (
    GitFeatureExtractor,
    CodeQualityFeatureExtractor,
    combine_features
)
from src.maintenance_predictor.predict import MaintenanceRiskPredictor
from src.maintenance_predictor.report_generator import generate_maintenance_report

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description='Run maintenance risk predictions on a repository'
    )
    parser.add_argument(
        '--repo-path',
        default='.',
        help='Path to repository to analyze (default: current directory)'
    )
    parser.add_argument(
        '--model-path',
        default=None,
        help='Path to model file (default: latest maintenance_predictor_model)'
    )
    parser.add_argument(
        '--branch',
        default='main',
        help='Branch to analyze (default: main)'
    )
    parser.add_argument(
        '--window-days',
        type=int,
        default=150,
        help='Analysis window in days (default: 150)'
    )
    parser.add_argument(
        '--output',
        default='maintenance_report.html',
        help='Output HTML report file (default: maintenance_report.html)'
    )
    parser.add_argument(
        '--top-n',
        type=int,
        default=50,
        help='Number of top risky files in report (default: 50)'
    )

    args = parser.parse_args()

    # Find latest model if not specified
    if args.model_path is None:
        models_dir = Path(__file__).parent / 'dags' / 'src' / 'models' / 'artifacts'
        models = sorted(models_dir.glob('maintenance_predictor_model_v*.pkl'))
        if not models:
            logger.error("No trained models found!")
            logger.error(f"Expected location: {models_dir}")
            logger.error("Please train a model first using: airflow dags trigger maintenance_model_training")
            sys.exit(1)

        # Get latest version
        args.model_path = max(models, key=lambda p: int(p.stem.split('_v')[-1]))
        logger.info(f"Using latest model: {args.model_path.name}")

    repo_path = Path(args.repo_path).resolve()

    logger.info(f"\n{'='*80}")
    logger.info(f"MAINTENANCE RISK ANALYSIS")
    logger.info(f"{'='*80}")
    logger.info(f"Repository: {repo_path}")
    logger.info(f"Branch: {args.branch}")
    logger.info(f"Model: {Path(args.model_path).name}")
    logger.info(f"Window: {args.window_days} days")
    logger.info(f"{'='*80}\n")

    try:
        # Step 1: Extract features
        logger.info("📊 Step 1: Extracting features...")

        # Git features
        logger.info("  - Extracting git history...")
        git_extractor = GitFeatureExtractor(str(repo_path), branch=args.branch)

        end_date = datetime.now()
        start_date = end_date - timedelta(days=args.window_days)

        git_features = git_extractor.extract_features(
            start_date=start_date,
            end_date=end_date,
            max_commits=10000
        )

        if git_features.empty:
            logger.error("❌ No git features extracted. Repository may have no commits in time window.")
            sys.exit(1)

        logger.info(f"  ✅ Extracted git features for {len(git_features)} files")

        # Code quality features
        logger.info("  - Analyzing code quality...")
        code_extractor = CodeQualityFeatureExtractor()
        code_features = code_extractor.extract_features(
            repo_path=str(repo_path),
            file_paths=git_features['module'].tolist()
        )

        logger.info(f"  ✅ Extracted code features for {len(code_features)} files")

        # Combine
        features = combine_features(git_features, code_features)
        logger.info(f"  ✅ Combined: {len(features)} files, {len(features.columns)} features")

        # Step 2: Predict
        logger.info("\n🔮 Step 2: Predicting maintenance risk...")
        predictor = MaintenanceRiskPredictor(str(args.model_path))
        predictions = predictor.predict(features)

        logger.info(f"  ✅ Generated predictions for {len(predictions)} files")

        # Step 3: Generate report
        logger.info("\n📄 Step 3: Generating report...")
        output_path = generate_maintenance_report(
            predictions_df=predictions,
            repo_path=str(repo_path),
            output_path=args.output,
            top_n=args.top_n
        )

        # Summary
        logger.info(f"\n{'='*80}")
        logger.info(f"✅ ANALYSIS COMPLETE")
        logger.info(f"{'='*80}")
        logger.info(f"Files analyzed: {len(predictions)}")

        risk_dist = predictions['risk_category'].value_counts()
        logger.info(f"\nRisk Distribution:")
        for category in ['low-maintenance', 'medium-maintenance', 'high-maintenance', 'very-high-maintenance']:
            count = risk_dist.get(category, 0)
            pct = count / len(predictions) * 100 if len(predictions) > 0 else 0
            logger.info(f"  {category:25s}: {count:5d} ({pct:5.1f}%)")

        # Top 10 risky files
        logger.info(f"\n🔥 Top 10 Files Needing Maintenance:")
        top_10 = predictions.nlargest(10, 'maintenance_risk')
        for idx, row in top_10.iterrows():
            logger.info(f"  {row['maintenance_risk']:.3f} - {row['module']}")

        logger.info(f"\n📊 Report saved to: {output_path}")
        logger.info(f"🌐 Open: file://{Path(output_path).resolve()}")
        logger.info(f"{'='*80}\n")

    except KeyboardInterrupt:
        logger.info("\n⚠️  Interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n❌ Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
