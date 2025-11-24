#!/usr/bin/env python3
"""
Compare Old vs New Model Predictions

Generates a side-by-side comparison report showing:
- Old model (degradation score)
- New model (maintenance risk)
"""

import sys
import subprocess
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import logging

# Add dags to path
sys.path.insert(0, str(Path(__file__).parent / 'dags'))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_old_model(repo_path: str, model_path: str, branch: str = 'main', window_days: int = 150) -> pd.DataFrame:
    """Run degradation model and return predictions."""
    logger.info(f"Running DEGRADATION model (quality-based) with {window_days} day window...")

    # Get repo name for CSV detection
    repo_name = Path(repo_path).name

    # Delete old CSV files for this repo to ensure fresh run
    old_csvs = list(Path('inference').glob(f'{repo_name}_predictions_*.csv'))
    for old_csv in old_csvs:
        old_csv.unlink()
        logger.info(f"  Deleted old CSV: {old_csv}")

    # Run predictmeifyoucan.py
    result = subprocess.run([
        'python', 'inference/predictmeifyoucan.py',
        '--repo-path', repo_path,
        '--model-path', model_path,
        '--branch', branch,
        '--window-size-days', str(window_days),
    ], capture_output=True, text=True, cwd=Path.cwd())

    if result.returncode != 0:
        logger.error(f"Degradation model failed: {result.stderr}")
        raise RuntimeError(f"Degradation model prediction failed: {result.stderr}")

    # Find the generated CSV for this repo (check both inference/ and current dir)
    csv_files = sorted(Path('inference').glob(f'{repo_name}_predictions_*.csv'))
    if not csv_files:
        # Check current directory
        csv_files = sorted(Path('.').glob(f'{repo_name}_predictions_*.csv'))
    if not csv_files:
        # Try without repo name prefix (generic pattern)
        csv_files = sorted(Path('inference').glob('*_predictions_*.csv'))
    if not csv_files:
        csv_files = sorted(Path('.').glob('*_predictions_*.csv'))
    if not csv_files:
        raise FileNotFoundError("Degradation model didn't generate CSV output")

    latest_csv = csv_files[-1]
    logger.info(f"  ✅ Degradation model CSV: {latest_csv}")

    # Read predictions
    df = pd.read_csv(latest_csv)
    return df


def run_new_model(repo_path: str, model_path: str, window_days: int = 150, branch: str = 'main') -> pd.DataFrame:
    """Run maintenance model and return predictions."""
    logger.info("Running MAINTENANCE model (activity-based)...")

    from src.maintenance_predictor.feature_extraction import (
        GitFeatureExtractor,
        CodeQualityFeatureExtractor,
        combine_features
    )
    from src.maintenance_predictor.predict import MaintenanceRiskPredictor
    from datetime import datetime, timedelta

    # Extract features
    git_extractor = GitFeatureExtractor(repo_path, branch=branch)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=window_days)

    git_features = git_extractor.extract_features(start_date=start_date, end_date=end_date, max_commits=10000)

    code_extractor = CodeQualityFeatureExtractor()
    code_features = code_extractor.extract_features(
        repo_path=repo_path,
        file_paths=git_features['module'].tolist()
    )

    features = combine_features(git_features, code_features)

    # Predict
    predictor = MaintenanceRiskPredictor(model_path)
    predictions = predictor.predict(features)

    logger.info(f"  ✅ Maintenance model predictions: {len(predictions)} files")

    return predictions


def generate_comparison_html(old_df: pd.DataFrame, new_df: pd.DataFrame, repo_path: str, output_path: str,
                            excluded_df: pd.DataFrame = None, filter_mode: str = 'production_risk'):
    """Generate side-by-side HTML comparison report."""

    repo_name = Path(repo_path).name
    timestamp = datetime.now()

    # Merge dataframes on module/file path
    old_df = old_df.rename(columns={
        'module': 'file',
        'degradation_score': 'old_score',
        'risk_category': 'old_category'
    })
    new_df = new_df.rename(columns={
        'module': 'file',
        'maintenance_risk': 'new_score',
        'risk_category': 'new_category'
    })

    # Merge - keep all columns from new_df for feature display
    # Reset indices to avoid misalignment issues
    old_df_merge = old_df[['file', 'old_score', 'old_category']].reset_index(drop=True)
    new_df_merge = new_df.reset_index(drop=True)

    comparison = pd.merge(
        old_df_merge,
        new_df_merge,  # Keep all columns including features
        on='file',
        how='outer'
    )

    # Fill NaN - convert category columns to string first
    comparison['old_score'] = comparison['old_score'].fillna(0)
    comparison['new_score'] = comparison['new_score'].fillna(0)
    comparison['old_category'] = comparison['old_category'].astype(str).fillna('unknown')
    comparison['new_category'] = comparison['new_category'].astype(str).fillna('unknown')

    # Normalize old score from [-1, +1] to [0, 1] scale
    comparison['old_score_normalized'] = (comparison['old_score'] + 1) / 2

    # Map both models to unified categories based on 0-1 normalized scale
    # Use consistent thresholds (0.3, 0.6, 0.85) across all risk categorizations
    def map_to_unified_category(score):
        """Map normalized score (0-1) to unified risk category."""
        if score < 0.3:
            return 'Low Risk'
        elif score < 0.6:
            return 'Medium Risk'
        elif score < 0.85:
            return 'High Risk'
        else:
            return 'Very High Risk'

    comparison['old_unified_category'] = comparison['old_score_normalized'].apply(map_to_unified_category)
    comparison['new_unified_category'] = comparison['new_score'].apply(map_to_unified_category)

    # Sort by adjusted risk score (descending), fall back to new score if adjusted_risk not available
    sort_column = 'adjusted_risk' if 'adjusted_risk' in comparison.columns else 'new_score'
    comparison = comparison.sort_values(sort_column, ascending=False)

    # Debug: Check for cases where adjusted_risk > new_score
    if 'adjusted_risk' in comparison.columns:
        invalid_adjustments = comparison[comparison['adjusted_risk'] > comparison['new_score']]
        if len(invalid_adjustments) > 0:
            logger.warning(f"Found {len(invalid_adjustments)} files where adjusted_risk > new_score (should be impossible!)")
            for _, row in invalid_adjustments.head(3).iterrows():
                logger.warning(f"  {row['file']}: new_score={row['new_score']:.3f}, adjusted_risk={row['adjusted_risk']:.3f}")

    # Calculate statistics - unified categories
    old_unified_dist = comparison['old_unified_category'].value_counts().to_dict()
    new_unified_dist = comparison['new_unified_category'].value_counts().to_dict()

    logger.info(f"Generating comparison report for {repo_name}...")
    logger.info(f"  Files in degradation model: {len(old_df)}")
    logger.info(f"  Files in maintenance model: {len(new_df)}")
    logger.info(f"  Files in both: {len(comparison)}")
    logger.info(f"  Unified categories - Degradation: {old_unified_dist}")
    logger.info(f"  Unified categories - Maintenance: {new_unified_dist}")

    # Generate HTML
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Model Comparison: Degradation vs Maintenance - {repo_name}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            color: #333;
        }}

        .container {{
            max-width: 1600px;
            margin: 0 auto;
            background: white;
            border-radius: 12px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            overflow: hidden;
        }}

        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}

        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
        }}

        .header .subtitle {{
            font-size: 1.3em;
            margin: 15px 0;
            opacity: 0.95;
        }}

        .comparison-section {{
            padding: 30px;
        }}

        .model-stats {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-bottom: 40px;
        }}

        .model-card {{
            background: #f8f9fa;
            padding: 25px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}

        .model-card h2 {{
            font-size: 1.5em;
            margin-bottom: 20px;
            color: #333;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }}

        .model-card.old {{
            border-left: 5px solid #ff9800;
        }}

        .model-card.new {{
            border-left: 5px solid #28a745;
        }}

        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
            gap: 15px;
            margin-top: 15px;
        }}

        .stat-item {{
            text-align: center;
            padding: 15px;
            background: white;
            border-radius: 6px;
        }}

        .stat-value {{
            font-size: 2em;
            font-weight: bold;
            margin: 5px 0;
        }}

        .stat-label {{
            font-size: 0.85em;
            color: #666;
            text-transform: uppercase;
        }}

        .comparison-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}

        .comparison-table thead {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }}

        .comparison-table th {{
            padding: 15px;
            text-align: left;
            font-weight: 600;
        }}

        .comparison-table td {{
            padding: 15px;
            border-bottom: 1px solid #ddd;
        }}

        .comparison-table tbody tr:hover {{
            background: #f8f9fa;
        }}

        .file-path {{
            font-family: 'Monaco', 'Courier New', monospace;
            font-size: 0.95em;
            color: #333;
            font-weight: 500;
        }}

        .score {{
            font-size: 1.2em;
            font-weight: bold;
            padding: 5px 10px;
            border-radius: 4px;
            display: inline-block;
            min-width: 60px;
            text-align: center;
        }}

        .badge {{
            display: inline-block;
            padding: 5px 12px;
            border-radius: 12px;
            font-size: 0.85em;
            font-weight: 600;
            color: white;
            text-align: center;
        }}

        /* Old model categories */
        .old-improved {{ background: #28a745; }}
        .old-stable {{ background: #6c757d; }}
        .old-degraded {{ background: #ff9800; }}
        .old-severely-degraded {{ background: #dc3545; }}

        /* New model categories */
        .new-low-maintenance {{ background: #28a745; }}
        .new-medium-maintenance {{ background: #ffc107; color: #333; }}
        .new-high-maintenance {{ background: #ff9800; }}
        .new-very-high-maintenance {{ background: #dc3545; }}

        /* Unified risk categories (0-1 scale) */
        .unified-low-risk {{ background: #28a745; }}
        .unified-medium-risk {{ background: #ffc107; color: #333; }}
        .unified-high-risk {{ background: #ff9800; }}
        .unified-very-high-risk {{ background: #dc3545; }}

        .risk-factors {{
            font-size: 0.9em;
            color: #666;
            margin-top: 5px;
            max-width: 400px;
        }}

        .risk-factors li {{
            margin: 3px 0;
        }}

        .section-title {{
            font-size: 1.8em;
            margin: 30px 0 20px 0;
            color: #333;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }}

        .key-differences {{
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 20px;
            margin: 20px 0;
            border-radius: 4px;
        }}

        .key-differences h3 {{
            color: #856404;
            margin-bottom: 15px;
        }}

        .key-differences ul {{
            margin-left: 20px;
        }}

        .key-differences li {{
            margin: 8px 0;
            color: #856404;
        }}

        .footer {{
            padding: 20px 30px;
            background: #f8f9fa;
            border-top: 1px solid #dee2e6;
            text-align: center;
            color: #666;
            font-size: 0.9em;
        }}

        .model-label {{
            font-weight: 600;
            color: #667eea;
            margin-right: 10px;
        }}

        /* Expandable feature details */
        .details-row {{
            display: none;
            background: #f8f9fa;
        }}

        .details-row.show {{
            display: table-row;
        }}

        .details-content {{
            padding: 20px;
            border-left: 3px solid #667eea;
        }}

        .feature-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
            margin-top: 10px;
        }}

        .feature-item {{
            background: white;
            padding: 10px;
            border-radius: 4px;
            border-left: 3px solid #28a745;
        }}

        .feature-item.high {{
            border-left-color: #dc3545;
        }}

        .feature-item.medium {{
            border-left-color: #ffc107;
        }}

        .feature-name {{
            font-size: 0.85em;
            color: #666;
            margin-bottom: 5px;
        }}

        .feature-value {{
            font-size: 1.2em;
            font-weight: bold;
            color: #333;
        }}

        .toggle-details {{
            cursor: pointer;
            color: #667eea;
            text-decoration: underline;
            font-size: 0.9em;
            margin-top: 5px;
            display: inline-block;
        }}

        .toggle-details:hover {{
            color: #764ba2;
        }}
    </style>
    <script>
        function toggleDetails(fileId) {{
            const detailsRow = document.getElementById('details-' + fileId);
            const toggleLink = document.getElementById('toggle-' + fileId);
            if (detailsRow.classList.contains('show')) {{
                detailsRow.classList.remove('show');
                toggleLink.textContent = '▼ Show all features';
            }} else {{
                detailsRow.classList.add('show');
                toggleLink.textContent = '▲ Hide features';
            }}
        }}
    </script>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔄 Model Comparison Report</h1>
            <div class="subtitle">Degradation Model vs Maintenance Model</div>
            <div class="subtitle">{repo_name}</div>
            <div style="opacity: 0.85; margin-top: 10px;">Generated on {timestamp.strftime('%Y-%m-%d %H:%M:%S')}</div>
        </div>

        <div class="comparison-section">
            <div class="key-differences">
                <h3>🔑 Unified Risk Categories (0-1 Scale)</h3>
                <ul>
                    <li><strong>Low Risk (0.0-0.29):</strong> Minimal maintenance expected. Degradation: Improved quality. Maintenance: Low burden.</li>
                    <li><strong>Medium Risk (0.3-0.59):</strong> Moderate maintenance expected. Degradation: Stable quality. Maintenance: Medium burden.</li>
                    <li><strong>High Risk (0.6-0.84):</strong> Significant maintenance expected. Degradation: Quality decline. Maintenance: High burden.</li>
                    <li><strong>Very High Risk (0.85-1.0):</strong> Critical maintenance needed. Degradation: Severe decline. Maintenance: Very high burden.</li>
                    <li><strong>Note:</strong> Degradation model scores are normalized from [-1, +1] to [0, 1] scale for comparison. Both Maintenance Risk and Adjusted Risk use these same thresholds.</li>
                </ul>
            </div>

            <div class="model-stats">
                <div class="model-card old">
                    <h2>📊 Degradation Model (Quality-Based)</h2>
                    <div class="stat-grid">
                        <div class="stat-item">
                            <div class="stat-label">Total Files</div>
                            <div class="stat-value">{len(old_df)}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Mean Normalized Score</div>
                            <div class="stat-value">{comparison['old_score_normalized'].mean():.3f}</div>
                        </div>
                    </div>
                    <div style="margin-top: 20px;">
                        <div class="stat-label" style="margin-bottom: 10px;">Unified Risk Distribution:</div>
"""

    # Add old model unified distribution
    for category in ['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']:
        count = old_unified_dist.get(category, 0)
        total = len(comparison[comparison['old_score_normalized'].notna()])
        pct = count / total * 100 if total > 0 else 0
        badge_class = category.lower().replace(' ', '-')
        html += f'                        <div class="stat-item"><span class="badge unified-{badge_class}">{category}</span> {count} ({pct:.0f}%)</div>\n'

    html += f"""
                    </div>
                </div>

                <div class="model-card new">
                    <h2>📊 Maintenance Model (Activity-Based)</h2>
                    <div class="stat-grid">
                        <div class="stat-item">
                            <div class="stat-label">Total Files</div>
                            <div class="stat-value">{len(new_df)}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Mean Score</div>
                            <div class="stat-value">{new_df['new_score'].mean():.3f}</div>
                        </div>
                    </div>
                    <div style="margin-top: 20px;">
                        <div class="stat-label" style="margin-bottom: 10px;">Unified Risk Distribution:</div>
"""

    # Add new model unified distribution
    for category in ['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']:
        count = new_unified_dist.get(category, 0)
        total = len(comparison[comparison['new_score'].notna()])
        pct = count / total * 100 if total > 0 else 0
        badge_class = category.lower().replace(' ', '-')
        html += f'                        <div class="stat-item"><span class="badge unified-{badge_class}">{category}</span> {count} ({pct:.0f}%)</div>\n'

    html += """
                    </div>
                </div>
            </div>
"""

    # Add adjusted risk statistics if available
    if 'adjusted_risk' in comparison.columns and 'adjusted_risk_category' in comparison.columns:
        adjusted_dist = comparison['adjusted_risk_category'].value_counts().to_dict()
        adjusted_mean = comparison['adjusted_risk'].mean()

        # Calculate discount statistics
        early_stage_files = (comparison['early_stage_discount'] > 0).sum() if 'early_stage_discount' in comparison.columns else 0
        new_file_files = (comparison['new_file_discount'] > 0).sum() if 'new_file_discount' in comparison.columns else 0
        bug_ratio_files = (comparison['bug_ratio_discount'] > 0).sum() if 'bug_ratio_discount' in comparison.columns else 0
        total_adjusted = early_stage_files + new_file_files + bug_ratio_files

        html += f"""
            <div class="model-section" style="border-left-color: #9c27b0;">
                <div class="model-header">
                    <h2>📊 Adjusted Risk Scores</h2>
                    <p>Context-aware adjustments based on project age, file age, and commit semantics</p>
                </div>
                <div class="model-content">
                    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px;">
                        <div class="stat-item">
                            <div class="stat-label">Mean Adjusted Score</div>
                            <div class="stat-value">{adjusted_mean:.3f}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Early-Stage Discounts</div>
                            <div class="stat-value">{early_stage_files} files</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">New File Discounts</div>
                            <div class="stat-value">{new_file_files} files</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Bug Ratio Discounts</div>
                            <div class="stat-value">{bug_ratio_files} files</div>
                        </div>
                    </div>
                    <div style="margin-top: 15px; padding: 10px; background: #f0f0f0; border-radius: 5px;">
                        <strong>{total_adjusted}</strong> files received adjustments ({total_adjusted / len(comparison) * 100:.1f}% of total)
                    </div>
                    <div style="margin-top: 20px;">
                        <div class="stat-label" style="margin-bottom: 10px;">Adjusted Risk Distribution:</div>
"""

        # Add adjusted risk distribution
        for category in ['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']:
            count = adjusted_dist.get(category, 0)
            total = len(comparison[comparison['adjusted_risk'].notna()])
            pct = count / total * 100 if total > 0 else 0
            badge_class = category.lower().replace(' ', '-')
            html += f'                        <div class="stat-item"><span class="badge unified-{badge_class}">{category}</span> {count} ({pct:.0f}%)</div>\n'

        html += """
                    </div>
                </div>
            </div>
"""

    # Add excluded files section if filtering is active
    if excluded_df is not None and len(excluded_df) > 0 and filter_mode != 'all':
        from src.maintenance_predictor.file_classifier import FileClassifier
        classifier = FileClassifier()

        excluded_by_category = excluded_df.groupby('file_category').size().to_dict()
        total_excluded = len(excluded_df)

        html += f"""
            <div class="key-differences" style="background: #e3f2fd; border-left-color: #2196f3;">
                <h3>ℹ️ Filtered Files (Filter Mode: {filter_mode})</h3>
                <p style="margin-bottom: 15px;">
                    <strong>{total_excluded} files</strong> were excluded from the comparison based on file classification.
                    These files have maintenance activity but are not included in production risk assessment.
                </p>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 15px; margin-top: 15px;">
"""

        for category, count in sorted(excluded_by_category.items(), key=lambda x: -x[1]):
            profile = classifier.get_risk_profile(category)
            pct = count / total_excluded * 100
            html += f"""
                    <div style="background: white; padding: 15px; border-radius: 6px; border-left: 3px solid #2196f3;">
                        <div style="font-weight: 600; color: #1976d2; margin-bottom: 5px;">{category.replace('_', ' ').title()}</div>
                        <div style="font-size: 1.5em; font-weight: bold; color: #333;">{count} files ({pct:.0f}%)</div>
                        <div style="font-size: 0.85em; color: #666; margin-top: 5px;">{profile['description']}</div>
                    </div>
"""

        html += """
                </div>
            </div>
"""

    html += """
            <h2 class="section-title">📋 File-by-File Comparison</h2>
            <p style="margin-bottom: 20px; color: #666;">
                Files are sorted by <strong>Adjusted Risk</strong> score (highest first).
                All risk categories use unified thresholds: Low (0.0-0.29), Medium (0.3-0.59), High (0.6-0.84), Very High (0.85-1.0).
            </p>

            <table class="comparison-table">
                <thead>
                    <tr>
                        <th style="width: 20%;">File Path</th>
                        <th style="width: 8%;">Degradation Score<br/><small>(-1 to +1)</small></th>
                        <th style="width: 8%;">Degradation Norm<br/><small>(0 to 1)</small></th>
                        <th style="width: 10%;">Degradation Risk</th>
                        <th style="width: 8%;">Maintenance Score<br/><small>(0 to 1)</small></th>
                        <th style="width: 8%;">Adjusted Score<br/><small>(0 to 1)</small></th>
                        <th style="width: 10%;">Maintenance Risk</th>
                        <th style="width: 10%;">Adjusted Risk</th>
                        <th style="width: 18%;">Risk Factors</th>
                    </tr>
                </thead>
                <tbody>
"""

    # Add comparison rows
    for idx, row in comparison.iterrows():
        # Format old score
        old_score_color = '#dc3545' if row['old_score'] > 0.1 else '#ffc107' if row['old_score'] > 0 else '#28a745'
        old_score_str = f"{row['old_score']:+.3f}" if row['old_score'] != 0 else "0.000"

        # Format normalized old score (0-1 scale) - use same color scheme as new model
        old_norm_score = row['old_score_normalized']
        old_norm_color = '#dc3545' if old_norm_score > 0.7 else '#ff9800' if old_norm_score > 0.5 else '#ffc107' if old_norm_score > 0.3 else '#28a745'

        # Format new score
        new_score_color = '#dc3545' if row['new_score'] > 0.7 else '#ff9800' if row['new_score'] > 0.5 else '#ffc107' if row['new_score'] > 0.3 else '#28a745'

        # Format adjusted score (if available)
        adjusted_score = row.get('adjusted_risk', row['new_score'])
        if pd.isna(adjusted_score):
            adjusted_score = row['new_score']
        # Ensure adjusted_score never exceeds new_score (adjustments only reduce risk)
        if adjusted_score > row['new_score']:
            logger.warning(f"File {row['file']}: adjusted_risk ({adjusted_score:.3f}) > new_score ({row['new_score']:.3f}), using new_score")
            adjusted_score = row['new_score']
        adjusted_score_color = '#dc3545' if adjusted_score > 0.7 else '#ff9800' if adjusted_score > 0.5 else '#ffc107' if adjusted_score > 0.3 else '#28a745'

        # Calculate adjusted risk category from the actual adjusted_score (not from DataFrame column)
        # This ensures category matches the displayed score, especially after safety capping
        if adjusted_score < 0.3:
            adjusted_risk_category = 'Low Risk'
        elif adjusted_score < 0.6:
            adjusted_risk_category = 'Medium Risk'
        elif adjusted_score < 0.85:
            adjusted_risk_category = 'High Risk'
        else:
            adjusted_risk_category = 'Very High Risk'

        # Get unified category badge classes
        old_unified_cat = row['old_unified_category'].lower().replace(' ', '-')
        old_unified_badge_class = f"unified-{old_unified_cat}"

        new_unified_cat = row['new_unified_category'].lower().replace(' ', '-')
        new_unified_badge_class = f"unified-{new_unified_cat}"

        adjusted_cat = adjusted_risk_category.lower().replace(' ', '-')
        adjusted_badge_class = f"unified-{adjusted_cat}"

        # Risk factors
        risk_factors = row.get('risk_factors', [])
        try:
            if isinstance(risk_factors, str):
                risk_factors = [risk_factors]
            elif not isinstance(risk_factors, list):
                risk_factors = []
        except:
            risk_factors = []
        risk_factors_html = ""
        if risk_factors and len(risk_factors) > 0:
            risk_factors_html = "<ul class='risk-factors'>"
            for factor in risk_factors[:3]:  # Show top 3
                risk_factors_html += f"<li>{factor}</li>"
            risk_factors_html += "</ul>"

        # Create unique file ID for toggle functionality
        file_id = f"file_{idx}"

        # Build feature details HTML
        feature_names = [
            'commits', 'authors', 'lines_added', 'lines_deleted', 'churn',
            'bug_commits', 'feature_commits', 'refactor_commits',
            'bug_ratio', 'refactor_ratio', 'feature_ratio',
            'touch_frequency', 'churn_per_commit', 'lines_per_author',
            'days_active', 'commits_per_day', 'days_since_last_change',
            'has_single_owner', 'is_high_coordination', 'is_accelerating', 'change_type_diversity',
            'cyclomatic_complexity', 'max_function_complexity', 'num_complex_functions',
            'lines_of_code', 'num_functions', 'avg_function_length',
            'has_long_functions', 'has_long_parameter_lists'
        ]

        features_html = ""
        for feat in feature_names:
            val = row.get(feat, 0)
            if pd.isna(val):
                val = 0

            # Determine if this is a high/medium/low value (for color coding)
            severity = "low"
            if feat in ['bug_ratio', 'refactor_ratio'] and val > 0.3:
                severity = "high"
            elif feat in ['bug_ratio', 'refactor_ratio'] and val > 0.15:
                severity = "medium"
            elif feat in ['cyclomatic_complexity'] and val > 15:
                severity = "high"
            elif feat in ['cyclomatic_complexity'] and val > 8:
                severity = "medium"
            elif feat in ['touch_frequency'] and val > 1:
                severity = "high"
            elif feat in ['lines_of_code'] and val > 500:
                severity = "high"
            elif feat in ['lines_of_code'] and val > 200:
                severity = "medium"
            elif feat in ['authors'] and val > 5:
                severity = "high"
            elif feat in ['authors'] and val > 2:
                severity = "medium"
            elif feat in ['is_accelerating', 'has_single_owner', 'is_high_coordination'] and val == 1:
                severity = "high"

            # Format value based on type
            if feat in ['bug_ratio', 'refactor_ratio', 'feature_ratio']:
                val_str = f"{val:.1%}"
            elif feat in ['touch_frequency', 'churn_per_commit', 'lines_per_author', 'commits_per_day', 'avg_function_length']:
                val_str = f"{val:.2f}"
            elif feat in ['has_single_owner', 'is_high_coordination', 'is_accelerating', 'has_long_functions', 'has_long_parameter_lists']:
                val_str = "Yes" if val == 1 else "No"
            else:
                val_str = f"{val:.0f}"

            feat_display = feat.replace('_', ' ').title()
            features_html += f"""
                <div class="feature-item {severity}">
                    <div class="feature-name">{feat_display}</div>
                    <div class="feature-value">{val_str}</div>
                </div>
            """

        # Pre-compute adjustment display values to handle missing columns gracefully
        proj_age = row.get('project_age_days')
        proj_age_display = f"{proj_age} days" if pd.notna(proj_age) else 'N/A'

        file_age = row.get('file_age_days')
        file_age_display = f"{file_age} days" if pd.notna(file_age) else 'N/A'

        bug_ratio = row.get('bug_ratio')
        bug_ratio_display = f"{bug_ratio:.1%}" if pd.notna(bug_ratio) else 'N/A'

        bug_count = row.get('bug_count')
        bug_count_display = int(bug_count) if pd.notna(bug_count) else 'N/A'

        feature_count = row.get('feature_count')
        feature_count_display = int(feature_count) if pd.notna(feature_count) else 'N/A'

        # Calculate total discount
        discount_keys = ['early_stage_discount', 'new_file_discount', 'bug_ratio_discount']
        if all(pd.notna(row.get(k)) for k in discount_keys):
            total_discount = sum(row.get(k, 0) for k in discount_keys)
            discount_display = f"{total_discount:.1%}"
        else:
            discount_display = 'N/A'

        adjustment_reason = row.get('adjustment_reason')
        if pd.isna(adjustment_reason) or not adjustment_reason or adjustment_reason == 'No adjustment':
            # If no adjustment data OR no adjustment was applied
            # Check if we have bug ratio info at least
            if pd.notna(bug_count) and pd.notna(feature_count):
                total_commits = int(bug_count) + int(feature_count) + row.get('unknown_count', 0)
                if total_commits > 0:
                    adjustment_reason = f"No discount applied. Commits: {int(bug_count)} bugs, {int(feature_count)} features, {int(row.get('unknown_count', 0))} other ({bug_ratio:.1%} bug ratio)"
                else:
                    adjustment_reason = "No adjustment applied (insufficient commit history)"
            else:
                adjustment_reason = 'No adjustment data available (file may not have been processed)'

        html += f"""
                    <tr>
                        <td>
                            <div class="file-path">{row['file']}</div>
                            <a class="toggle-details" id="toggle-{file_id}" onclick="toggleDetails('{file_id}')">▼ Show all features & adjustments</a>
                        </td>
                        <td><span class="score" style="color: {old_score_color};">{old_score_str}</span></td>
                        <td><span class="score" style="color: {old_norm_color};">{old_norm_score:.3f}</span></td>
                        <td><span class="badge {old_unified_badge_class}">{row['old_unified_category']}</span></td>
                        <td><span class="score" style="color: {new_score_color};">{row['new_score']:.3f}</span></td>
                        <td><span class="score" style="color: {adjusted_score_color};">{adjusted_score:.3f}</span></td>
                        <td><span class="badge {new_unified_badge_class}">{row['new_unified_category']}</span></td>
                        <td><span class="badge {adjusted_badge_class}">{adjusted_risk_category}</span></td>
                        <td>
                            {risk_factors_html}
                        </td>
                    </tr>
                    <tr class="details-row" id="details-{file_id}">
                        <td colspan="9">
                            <div class="details-content">
                                <h3 style="margin-bottom: 15px;">File Details: {row['file']}</h3>
                                <div style="background: #f8f9fa; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
                                    <h4 style="margin-bottom: 10px;">Risk Adjustments</h4>
                                    <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;">
                                        <div><strong>Project Age:</strong> {proj_age_display}</div>
                                        <div><strong>File Age:</strong> {file_age_display}</div>
                                        <div><strong>Bug Ratio:</strong> {bug_ratio_display}</div>
                                        <div><strong>Bug Commits:</strong> {bug_count_display}</div>
                                        <div><strong>Feature Commits:</strong> {feature_count_display}</div>
                                        <div><strong>Discount Applied:</strong> {discount_display}</div>
                                    </div>
                                    <p style="margin-top: 10px; font-size: 0.9em; color: #666;"><strong>Reason:</strong> {adjustment_reason}</p>
                                </div>
                                <h4 style="margin-bottom: 10px;">All Features</h4>
                                <div class="feature-grid">
                                    {features_html}
                                </div>
                            </div>
                        </td>
                    </tr>
"""

    html += """
                </tbody>
            </table>
        </div>

        <div class="footer">
            <p><strong>Code Risk Guard - Model Comparison</strong></p>
            <p style="margin-top: 10px;">
                <span class="model-label">Old Model:</span> XGBoost Degradation Predictor (SonarQube-based)<br/>
                <span class="model-label">New Model:</span> XGBoost Maintenance Predictor (Git + Code Quality)
            </p>
            <p style="margin-top: 15px; font-size: 0.85em; color: #888;">
                Note: Scores measure different aspects and cannot be directly compared.<br/>
                Old model: Quality degradation | New model: Overall maintenance burden
            </p>
        </div>
    </div>
</body>
</html>
"""

    # Write to file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    logger.info(f"✅ Comparison report saved to {output_path}")
    logger.info(f"🔗 file://{output_path.resolve()}")

    return str(output_path)


def generate_executive_summary(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    repo_path: str,
    output_path: str,
    excluded_df: pd.DataFrame = None,
    filter_mode: str = 'production_risk'
) -> str:
    """
    Generate concise executive summary report for managers.
    Shows only: File, Model A Score, Model A Risk, Model B Score, Model B Risk, Key Factors
    """
    repo_name = Path(repo_path).name
    timestamp = datetime.now()

    # Merge old and new model predictions
    old_df = old_df.rename(columns={'module': 'file', 'degradation_score': 'old_score', 'risk_category': 'old_category'})
    new_df = new_df.rename(columns={'module': 'file', 'maintenance_risk': 'new_score', 'risk_category': 'new_category'})

    old_df_merge = old_df[['file', 'old_score', 'old_category']].reset_index(drop=True)
    new_df_merge = new_df.reset_index(drop=True)
    comparison = old_df_merge.merge(new_df_merge, on='file', how='inner')

    # Normalize old scores to 0-1 scale
    comparison['old_score_normalized'] = (comparison['old_score'] + 1) / 2

    # Map old scores to unified risk categories
    def map_to_unified_category(score):
        """Map normalized score (0-1) to unified risk category."""
        if score < 0.3:
            return 'Low Risk'
        elif score < 0.6:
            return 'Medium Risk'
        elif score < 0.85:
            return 'High Risk'
        else:
            return 'Very High Risk'

    comparison['old_unified_category'] = comparison['old_score_normalized'].apply(map_to_unified_category)

    # Get adjusted scores
    comparison['adjusted_score'] = comparison.get('adjusted_risk', comparison['new_score'])

    # Sort by adjusted risk (highest first)
    sort_column = 'adjusted_score' if 'adjusted_score' in comparison.columns else 'new_score'
    comparison = comparison.sort_values(sort_column, ascending=False)

    # Prepare output path
    base_path = Path(output_path).parent
    base_name = Path(output_path).stem
    exec_output = base_path / f"{base_name}_executive.html"

    logger.info(f"Generating executive summary: {exec_output}")

    # Build HTML
    html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Executive Summary - {repo_name}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif;
            background: #f5f5f5;
            padding: 20px;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
        }}
        .header h1 {{ font-size: 2em; margin-bottom: 10px; }}
        .header .subtitle {{ font-size: 1.1em; opacity: 0.9; }}
        .content {{ padding: 30px; }}
        .summary-box {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 6px;
            margin-bottom: 25px;
            border-left: 4px solid #667eea;
        }}
        .summary-box h3 {{ margin-bottom: 15px; color: #333; }}
        .stats {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-top: 15px;
        }}
        .stat-item {{
            background: white;
            padding: 15px;
            border-radius: 4px;
            text-align: center;
        }}
        .stat-value {{ font-size: 2em; font-weight: bold; color: #667eea; }}
        .stat-label {{ font-size: 0.9em; color: #666; margin-top: 5px; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
            font-size: 0.95em;
        }}
        th {{
            background: #667eea;
            color: white;
            padding: 12px 8px;
            text-align: left;
            font-weight: 600;
        }}
        td {{
            padding: 10px 8px;
            border-bottom: 1px solid #eee;
        }}
        tr:hover {{ background: #f8f9fa; }}
        .badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 12px;
            font-size: 0.85em;
            font-weight: 600;
        }}
        .low-risk {{ background: #d4edda; color: #155724; }}
        .medium-risk {{ background: #fff3cd; color: #856404; }}
        .high-risk {{ background: #f8d7da; color: #721c24; }}
        .very-high-risk {{ background: #dc3545; color: white; }}
        .score {{ font-family: 'Monaco', 'Courier New', monospace; font-weight: 600; }}
        .file-path {{
            font-family: 'Monaco', 'Courier New', monospace;
            font-size: 0.9em;
            color: #333;
        }}
        .risk-factors {{
            font-size: 0.85em;
            color: #666;
            max-width: 250px;
        }}
        .risk-factors li {{ margin: 2px 0; }}
        .section {{
            margin-bottom: 30px;
        }}
        .section-header {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 6px;
            margin-bottom: 15px;
            border-left: 4px solid #667eea;
        }}
        .section-header h3 {{
            margin: 0;
            color: #333;
        }}
        .expandable {{
            margin-top: 10px;
        }}
        .expand-button {{
            background: #667eea;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 4px;
            cursor: pointer;
            font-size: 0.9em;
            margin-top: 5px;
        }}
        .expand-button:hover {{
            background: #5568d3;
        }}
        .expandable-content {{
            display: none;
            margin-top: 15px;
            padding: 15px;
            background: #f8f9fa;
            border-radius: 4px;
        }}
        .expandable-content.show {{
            display: block;
        }}
        .feature-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 10px;
            font-size: 0.85em;
        }}
        .feature-item {{
            background: white;
            padding: 8px;
            border-radius: 4px;
            border-left: 3px solid #667eea;
        }}
        .feature-label {{
            font-weight: 600;
            color: #666;
        }}
        .feature-value {{
            color: #333;
        }}
        .filtered-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
            font-size: 0.9em;
        }}
        .filtered-table th {{
            background: #667eea;
            color: white;
            padding: 10px 8px;
            text-align: left;
            font-weight: 600;
        }}
        .filtered-table td {{
            padding: 8px;
            border-bottom: 1px solid #eee;
        }}
        .adjustment-info {{
            font-size: 0.85em;
            color: #666;
            margin-top: 5px;
        }}
    </style>
    <script>
        function toggleExpand(id) {{
            const content = document.getElementById(id);
            const button = event.target;
            if (content.classList.contains('show')) {{
                content.classList.remove('show');
                button.textContent = button.textContent.replace('▲', '▼');
            }} else {{
                content.classList.add('show');
                button.textContent = button.textContent.replace('▼', '▲');
            }}
        }}
    </script>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 Executive Summary: Model Comparison</h1>
            <div class="subtitle">{repo_name} | {timestamp.strftime('%Y-%m-%d %H:%M')}</div>
        </div>

        <div class="content">
            <div class="summary-box">
                <h3>📌 Overview</h3>
                <p><strong>Model A (Degradation):</strong> Quality-based risk prediction using SonarQube metrics</p>
                <p><strong>Model B (Maintenance):</strong> Activity-based risk prediction using Git history + Code quality</p>
                <div class="stats">
                    <div class="stat-item">
                        <div class="stat-value">{len(comparison)}</div>
                        <div class="stat-label">Files Analyzed</div>
                    </div>
"""

    # Add stats for excluded files
    if excluded_df is not None and len(excluded_df) > 0:
        html += f"""
                    <div class="stat-item">
                        <div class="stat-value">{len(excluded_df)}</div>
                        <div class="stat-label">Files Filtered Out</div>
                    </div>
"""

    # Count high-risk files
    high_risk_a = (comparison['old_score_normalized'] >= 0.7).sum()
    high_risk_b = (comparison['adjusted_score'] >= 0.7).sum()

    html += f"""
                    <div class="stat-item">
                        <div class="stat-value">{high_risk_a}</div>
                        <div class="stat-label">Model A High Risk</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">{high_risk_b}</div>
                        <div class="stat-label">Model B High Risk</div>
                    </div>
                </div>
            </div>"""

    # Add Adjusted Risk Scores section
    adjusted_files = comparison[comparison.get('adjusted_risk', comparison['new_score']) != comparison['new_score']]
    if len(adjusted_files) > 0:
        html += f"""
            <div class="section">
                <div class="section-header">
                    <h3>⚖️ Adjusted Risk Scores</h3>
                </div>
                <p style="color: #666; margin-bottom: 10px;">
                    <strong>{len(adjusted_files)}</strong> files had risk scores adjusted based on context:
                </p>
                <ul style="color: #666; margin-left: 20px;">"""

        early_stage_count = adjusted_files[adjusted_files.get('early_stage_discount', 0) > 0].shape[0] if 'early_stage_discount' in adjusted_files.columns else 0
        new_file_count = adjusted_files[adjusted_files.get('new_file_discount', 0) > 0].shape[0] if 'new_file_discount' in adjusted_files.columns else 0
        bug_ratio_count = adjusted_files[adjusted_files.get('bug_ratio_discount', 0) > 0].shape[0] if 'bug_ratio_discount' in adjusted_files.columns else 0

        if early_stage_count > 0:
            html += f"<li><strong>{early_stage_count}</strong> files: Early-stage project discount (50% reduction)</li>"
        if new_file_count > 0:
            html += f"<li><strong>{new_file_count}</strong> files: New file in mature project (30% reduction)</li>"
        if bug_ratio_count > 0:
            html += f"<li><strong>{bug_ratio_count}</strong> files: Low bug ratio discount (10-30% reduction)</li>"

        avg_reduction = ((comparison['new_score'] - comparison.get('adjusted_risk', comparison['new_score'])).mean() * 100) if 'adjusted_risk' in comparison.columns else 0
        html += f"""
                </ul>
                <p style="color: #666; margin-top: 10px;">
                    Average risk reduction: <strong>{avg_reduction:.1f}%</strong>
                </p>
            </div>"""

    # Add Filtered Files section
    if excluded_df is not None and len(excluded_df) > 0:
        # Get category counts
        category_counts = {}
        if 'category' in excluded_df.columns:
            category_counts = excluded_df['category'].value_counts().to_dict()

        html += f"""
            <div class="section">
                <div class="section-header">
                    <h3>🗂️ Filtered Files</h3>
                </div>
                <p style="color: #666; margin-bottom: 10px;">
                    <strong>{len(excluded_df)}</strong> files were filtered out (mode: <strong>{filter_mode}</strong>):
                </p>
                <div class="stats" style="margin: 15px 0;">"""

        for category, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
            html += f"""
                    <div class="stat-item">
                        <div class="stat-value">{count}</div>
                        <div class="stat-label">{category.replace('_', ' ').title()}</div>
                    </div>"""

        html += """
                </div>
                <button class="expand-button" onclick="toggleExpand('filtered-files')">▼ Show all filtered files</button>
                <div id="filtered-files" class="expandable-content">
                    <table class="filtered-table">
                        <thead>
                            <tr>
                                <th>File Path</th>
                                <th>Category</th>
                                <th>Reason</th>
                            </tr>
                        </thead>
                        <tbody>"""

        for idx, row in excluded_df.head(50).iterrows():  # Limit to first 50 for performance
            file_path = row.get('file', row.get('module', 'Unknown'))
            category = row.get('category', 'Unknown')
            # Handle NaN/float categories
            if pd.isna(category):
                category = 'Unknown'
            elif not isinstance(category, str):
                category = str(category)
            reason = row.get('reason', 'N/A')
            # Handle NaN/float reasons
            if pd.isna(reason):
                reason = 'N/A'
            elif not isinstance(reason, str):
                reason = str(reason)
            html += f"""
                            <tr>
                                <td><div class="file-path">{file_path}</div></td>
                                <td>{category.replace('_', ' ').title()}</td>
                                <td style="font-size: 0.85em; color: #666;">{reason}</td>
                            </tr>"""

        if len(excluded_df) > 50:
            html += f"""
                            <tr>
                                <td colspan="3" style="text-align: center; color: #999; font-style: italic;">
                                    ... and {len(excluded_df) - 50} more files
                                </td>
                            </tr>"""

        html += """
                        </tbody>
                    </table>
                </div>
            </div>"""

    html += """
            <h3 style="margin-bottom: 15px;">🎯 Top Risk Files</h3>
            <p style="color: #666; margin-bottom: 15px;">Sorted by Model B (Adjusted) Risk Score - Highest First</p>

            <table>
                <thead>
                    <tr>
                        <th style="width: 30%;">File Path</th>
                        <th style="width: 10%;">Model A Score</th>
                        <th style="width: 12%; border-right: 3px solid #667eea;">Model A Risk</th>
                        <th style="width: 10%;">Model B Score</th>
                        <th style="width: 12%;">Model B Risk</th>
                        <th style="width: 26%;">Key Risk Factors</th>
                    </tr>
                </thead>
                <tbody>
"""

    # Add table rows
    for idx, row in comparison.iterrows():
        file_path = row['file']
        row_id = f"row-{idx}"

        # Model A (Degradation)
        old_score = row['old_score_normalized']
        old_risk = row.get('old_unified_category', 'Medium Risk')  # Use actual category
        old_badge_class = old_risk.lower().replace(' ', '-')

        # Model B (Maintenance)
        adj_score = row.get('adjusted_risk', row['new_score'])
        if pd.isna(adj_score):
            adj_score = row['new_score']
        if adj_score > row['new_score']:
            adj_score = row['new_score']

        # Recalculate adjusted risk category
        if adj_score < 0.3:
            adj_risk = 'Low Risk'
        elif adj_score < 0.6:
            adj_risk = 'Medium Risk'
        elif adj_score < 0.85:
            adj_risk = 'High Risk'
        else:
            adj_risk = 'Very High Risk'
        adj_badge_class = adj_risk.lower().replace(' ', '-')

        # Risk factors (limit to top 3)
        risk_factors = row.get('risk_factors', [])
        if isinstance(risk_factors, str):
            risk_factors = [risk_factors]
        elif not isinstance(risk_factors, list):
            risk_factors = []
        risk_factors_html = ""
        if risk_factors and len(risk_factors) > 0:
            risk_factors_html = "<ul class='risk-factors'>"
            for factor in risk_factors[:3]:
                risk_factors_html += f"<li>{factor}</li>"
            risk_factors_html += "</ul>"
        else:
            risk_factors_html = "<span style='color: #999;'>No specific factors</span>"

        # Build adjustment info
        adjustment_info = ""
        if 'adjustment_reason' in row and pd.notna(row['adjustment_reason']) and row['adjustment_reason'] != 'No adjustment':
            adjustment_info = f"<div class='adjustment-info'><strong>Adjustments:</strong> {row['adjustment_reason']}</div>"

        html += f"""
                    <tr>
                        <td>
                            <div class="file-path">{file_path}</div>
                            <button class="expand-button" onclick="toggleExpand('{row_id}')">▼ Show all features & adjustments</button>
                            {adjustment_info}
                        </td>
                        <td><span class="score">{old_score:.3f}</span></td>
                        <td style="border-right: 3px solid #667eea;"><span class="badge {old_badge_class}">{old_risk}</span></td>
                        <td><span class="score">{adj_score:.3f}</span></td>
                        <td><span class="badge {adj_badge_class}">{adj_risk}</span></td>
                        <td>{risk_factors_html}</td>
                    </tr>
                    <tr>
                        <td colspan="6" style="padding: 0; border: none;">
                            <div id="{row_id}" class="expandable-content">
                                <div class="feature-grid">"""

        # Add all available features from the row
        feature_columns = [
            ('commits_in_window', 'Commits in Window'),
            ('authors_in_window', 'Number of Authors'),
            ('lines_of_code', 'Lines of Code'),
            ('cyclomatic_complexity', 'Cyclomatic Complexity'),
            ('max_function_complexity', 'Max Function Complexity'),
            ('num_functions', 'Number of Functions'),
            ('churn_rate', 'Churn Rate'),
            ('bug_ratio', 'Bug Ratio'),
            ('bug_count', 'Bug Commits'),
            ('feature_count', 'Feature Commits'),
            ('unknown_count', 'Other Commits'),
            ('file_age_days', 'File Age (days)'),
            ('project_age_days', 'Project Age (days)'),
            ('early_stage_discount', 'Early Stage Discount'),
            ('new_file_discount', 'New File Discount'),
            ('bug_ratio_discount', 'Bug Ratio Discount'),
        ]

        for col, label in feature_columns:
            if col in row and pd.notna(row[col]):
                value = row[col]
                if isinstance(value, (int, float)):
                    if col.endswith('_ratio') or col.endswith('_discount'):
                        display_value = f"{value:.1%}" if value > 0 else "0%"
                    elif col.endswith('_days'):
                        display_value = f"{int(value)} days"
                    elif col.endswith('_count'):
                        display_value = str(int(value))
                    elif isinstance(value, float):
                        display_value = f"{value:.2f}"
                    else:
                        display_value = str(value)
                else:
                    display_value = str(value)

                html += f"""
                                    <div class="feature-item">
                                        <span class="feature-label">{label}:</span>
                                        <span class="feature-value">{display_value}</span>
                                    </div>"""

        html += """
                                </div>
                            </div>
                        </td>
                    </tr>
"""

    html += """
                </tbody>
            </table>
        </div>
    </div>
</body>
</html>
"""

    # Write to file
    with open(exec_output, 'w', encoding='utf-8') as f:
        f.write(html)

    logger.info(f"✅ Executive summary saved to {exec_output}")
    return str(exec_output)


def main():
    import argparse
    import time

    parser = argparse.ArgumentParser(description='Compare old vs new model predictions')
    parser.add_argument('--repo-path', required=True, help='Path to repository')
    parser.add_argument('--old-model', default='dags/src/models/artifacts/xgboost_degradation_model_v18.pkl')
    parser.add_argument('--new-model', default='dags/src/models/artifacts/maintenance_predictor_model_v5.pkl')
    parser.add_argument('--output', default=None, help='Output file path (default: auto-generated)')
    parser.add_argument('--output-dir', default='comparison_reports', help='Output directory (default: comparison_reports)')
    parser.add_argument('--window-days', type=int, default=150)
    parser.add_argument('--branch', default='main', help='Git branch to analyze (default: main)')
    parser.add_argument('--filter', default='production_risk',
                       choices=['all', 'production_risk', 'tests_only', 'infrastructure_only'],
                       help='Filter mode: all=show all files, production_risk=exclude tests/docs (default), tests_only=only test files, infrastructure_only=only IaC')
    parser.add_argument('--exclude-deleted', action='store_true',
                       help='Exclude files that no longer exist on disk (only analyze current files)')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate output filename if not provided
    if args.output is None:
        repo_name = Path(args.repo_path).name
        epoch = int(time.time())
        args.output = output_dir / f"{repo_name}_comparison_{epoch}.html"
    else:
        args.output = output_dir / args.output

    logger.info("="*80)
    logger.info("MODEL COMPARISON: OLD vs NEW")
    logger.info("="*80)
    logger.info(f"Repository: {args.repo_path}")
    logger.info(f"Branch: {args.branch}")
    logger.info(f"Old model: {args.old_model}")
    logger.info(f"New model: {args.new_model}")
    logger.info(f"Output: {args.output}")
    logger.info(f"Window: {args.window_days} days")
    logger.info(f"Filter: {args.filter}")
    logger.info("="*80)

    try:
        # Run new model first (cleaner implementation)
        new_df = run_new_model(args.repo_path, args.new_model, args.window_days, args.branch)

        # Run old model
        old_df = run_old_model(args.repo_path, args.old_model, args.branch, args.window_days)

        # Apply file classification and filtering
        from src.maintenance_predictor.file_classifier import filter_predictions, get_filtered_predictions
        from src.maintenance_predictor.risk_adjuster import adjust_predictions

        logger.info("")
        logger.info("="*80)
        logger.info("APPLYING FILE CLASSIFICATION AND FILTERING")
        logger.info("="*80)

        # Filter new model predictions (keep category info for excluded files stats)
        new_df_classified = filter_predictions(new_df, mode=args.filter)
        new_df_filtered = new_df_classified[new_df_classified['included']].copy()
        new_df_excluded = new_df_classified[~new_df_classified['included']].copy()

        # Get file column name (handle both 'file' and 'module')
        file_col = 'file' if 'file' in new_df_filtered.columns else 'module'

        # Exclude deleted files if requested
        if args.exclude_deleted:
            logger.info("")
            logger.info("="*80)
            logger.info("EXCLUDING DELETED FILES")
            logger.info("="*80)

            repo_path = Path(args.repo_path).resolve()
            deleted_files = []
            existing_files = []

            for file_path in new_df_filtered[file_col]:
                full_path = repo_path / file_path
                if full_path.exists():
                    existing_files.append(file_path)
                else:
                    deleted_files.append(file_path)

            if deleted_files:
                logger.info(f"Found {len(deleted_files)} deleted files (not on disk):")
                for f in deleted_files[:10]:  # Show first 10
                    logger.info(f"  - {f}")
                if len(deleted_files) > 10:
                    logger.info(f"  ... and {len(deleted_files) - 10} more")

                # Move deleted files to excluded dataframe
                deleted_mask = new_df_filtered[file_col].isin(deleted_files)
                new_df_deleted = new_df_filtered[deleted_mask].copy()
                new_df_deleted['category'] = 'deleted_file'
                new_df_deleted['reason'] = 'File no longer exists on disk'
                new_df_excluded = pd.concat([new_df_excluded, new_df_deleted], ignore_index=True)

                # Keep only existing files
                new_df_filtered = new_df_filtered[~deleted_mask].copy()

                logger.info(f"Excluded {len(deleted_files)} deleted files")
                logger.info(f"Remaining files to analyze: {len(new_df_filtered)}")
            else:
                logger.info("No deleted files found - all files exist on disk")

        # Filter old model predictions (same files as new model for fair comparison)
        old_df_filtered = old_df[old_df['module'].isin(new_df_filtered[file_col])].copy()

        logger.info("")
        logger.info("="*80)
        logger.info("APPLYING CONTEXT-AWARE RISK ADJUSTMENTS")
        logger.info("="*80)

        # Apply risk adjustments (project age, file age, commit semantics)
        # Note: column is still named 'maintenance_risk' at this point (rename happens in generate_comparison_html)
        if 'maintenance_risk' not in new_df_filtered.columns:
            logger.warning(f"maintenance_risk column not found! Available columns: {new_df_filtered.columns.tolist()}")
        new_df_filtered = adjust_predictions(
            new_df_filtered,
            repo_path=args.repo_path,
            file_column=file_col,
            risk_column='maintenance_risk',
            window_days=args.window_days  # Pass window to match git feature extraction
        )

        # Recalculate risk categories based on adjusted risk
        # Use consistent thresholds (0.3, 0.6, 0.85) across all risk categorizations
        def categorize_adjusted_risk(score):
            if score < 0.3:
                return 'Low Risk'
            elif score < 0.6:
                return 'Medium Risk'
            elif score < 0.85:
                return 'High Risk'
            else:
                return 'Very High Risk'

        new_df_filtered['adjusted_risk_category'] = new_df_filtered['adjusted_risk'].apply(categorize_adjusted_risk)

        logger.info("")

        # Generate comparison (pass both filtered and excluded data)
        output_path = generate_comparison_html(
            old_df_filtered,
            new_df_filtered,
            args.repo_path,
            str(args.output),
            excluded_df=new_df_excluded,
            filter_mode=args.filter
        )

        # Generate executive summary for managers
        exec_summary_path = generate_executive_summary(
            old_df_filtered,
            new_df_filtered,
            args.repo_path,
            str(args.output),
            excluded_df=new_df_excluded,
            filter_mode=args.filter
        )

        logger.info("="*80)
        logger.info("✅ COMPARISON COMPLETE")
        logger.info("="*80)
        logger.info(f"Detailed Report: file://{Path(output_path).resolve()}")
        logger.info(f"Executive Summary: file://{Path(exec_summary_path).resolve()}")

    except Exception as e:
        logger.error(f"❌ Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
