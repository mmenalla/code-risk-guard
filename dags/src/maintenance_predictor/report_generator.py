"""
Report Generator - Create HTML reports for maintenance risk analysis

Generates human-readable reports that explain which files need maintenance and why.
"""

import logging
from datetime import datetime
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


def generate_maintenance_report(
    predictions_df: pd.DataFrame,
    repo_path: str,
    output_path: str = 'maintenance_report.html',
    top_n: int = 50
) -> str:
    """
    Generate comprehensive HTML report of maintenance risks.

    Args:
        predictions_df: DataFrame with predictions and risk factors
        repo_path: Path to analyzed repository
        output_path: Path to save HTML report
        top_n: Number of top risky files to include

    Returns:
        Path to generated report
    """
    repo_name = Path(repo_path).name
    timestamp = datetime.now()

    # Sort by risk and take top N
    top_risks = predictions_df.nlargest(top_n, 'maintenance_risk')

    logger.info(f"Generating maintenance report for {repo_name}")
    logger.info(f"Including top {len(top_risks)} high-risk files")

    # Generate HTML
    html = _generate_html(top_risks, repo_name, timestamp, len(predictions_df))

    # Write to file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    logger.info(f"✅ Report saved to {output_path}")
    logger.info(f"🔗 file://{output_path.resolve()}")

    return str(output_path)


def _generate_html(df: pd.DataFrame, repo_name: str, timestamp: datetime, total_files: int) -> str:
    """
    Generate HTML content for the report.
    """
    # Calculate statistics
    risk_dist = df['risk_category'].value_counts()
    mean_risk = df['maintenance_risk'].mean()

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Maintenance Risk Report - {repo_name}</title>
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
            max-width: 1400px;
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

        .header .repo-name {{
            font-size: 1.3em;
            font-weight: 500;
            margin: 15px 0;
            opacity: 0.95;
        }}

        .header .subtitle {{
            opacity: 0.85;
            font-size: 0.95em;
        }}

        .stats {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            padding: 30px;
            background: #f8f9fa;
        }}

        .stat-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            text-align: center;
        }}

        .stat-card .value {{
            font-size: 2.2em;
            font-weight: bold;
            margin: 10px 0;
        }}

        .stat-card .label {{
            color: #666;
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}

        .stat-card.low-maintenance .value {{ color: #28a745; }}
        .stat-card.medium-maintenance .value {{ color: #ffc107; }}
        .stat-card.high-maintenance .value {{ color: #ff9800; }}
        .stat-card.very-high-maintenance .value {{ color: #dc3545; }}

        .section {{
            padding: 30px;
        }}

        .section-title {{
            font-size: 1.8em;
            margin-bottom: 20px;
            color: #333;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }}

        .file-card {{
            border: 1px solid #ddd;
            border-radius: 8px;
            padding: 20px;
            margin: 20px 0;
            background: #f9f9f9;
            transition: transform 0.2s, box-shadow 0.2s;
        }}

        .file-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }}

        .file-card.very-high-maintenance {{ border-left: 5px solid #dc3545; }}
        .file-card.high-maintenance {{ border-left: 5px solid #ff9800; }}
        .file-card.medium-maintenance {{ border-left: 5px solid #ffc107; }}
        .file-card.low-maintenance {{ border-left: 5px solid #28a745; }}

        .file-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
        }}

        .file-name {{
            font-family: 'Monaco', 'Courier New', monospace;
            font-size: 1.1em;
            font-weight: 600;
            color: #333;
            flex: 1;
        }}

        .risk-score {{
            font-size: 1.8em;
            font-weight: bold;
            padding: 10px 20px;
            border-radius: 6px;
            background: white;
        }}

        .risk-score.very-high-maintenance {{ color: #dc3545; }}
        .risk-score.high-maintenance {{ color: #ff9800; }}
        .risk-score.medium-maintenance {{ color: #ffc107; }}
        .risk-score.low-maintenance {{ color: #28a745; }}

        .risk-factors {{
            background: white;
            padding: 15px;
            border-radius: 6px;
            margin-top: 10px;
        }}

        .risk-factors-title {{
            font-weight: 600;
            margin-bottom: 10px;
            color: #555;
        }}

        .risk-factors ul {{
            list-style: none;
            padding: 0;
        }}

        .risk-factors li {{
            padding: 8px 0;
            padding-left: 25px;
            position: relative;
            color: #666;
        }}

        .risk-factors li:before {{
            content: "⚠️";
            position: absolute;
            left: 0;
        }}

        .metrics {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin-top: 15px;
        }}

        .metric {{
            padding: 12px;
            background: white;
            border-radius: 6px;
            text-align: center;
        }}

        .metric-label {{
            font-size: 0.85em;
            color: #666;
            margin-bottom: 5px;
        }}

        .metric-value {{
            font-size: 1.3em;
            font-weight: bold;
            color: #333;
        }}

        .footer {{
            padding: 20px 30px;
            background: #f8f9fa;
            border-top: 1px solid #dee2e6;
            text-align: center;
            color: #666;
            font-size: 0.9em;
        }}

        .badge {{
            display: inline-block;
            padding: 5px 12px;
            border-radius: 12px;
            font-size: 0.85em;
            font-weight: 600;
            color: white;
        }}

        .badge.very-high-maintenance {{ background: #dc3545; }}
        .badge.high-maintenance {{ background: #ff9800; }}
        .badge.medium-maintenance {{ background: #ffc107; color: #333; }}
        .badge.low-maintenance {{ background: #28a745; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔧 Maintenance Risk Report</h1>
            <div class="repo-name">{repo_name}</div>
            <div class="subtitle">Generated on {timestamp.strftime('%Y-%m-%d %H:%M:%S')}</div>
        </div>

        <div class="stats">
            <div class="stat-card">
                <div class="label">Total Files Analyzed</div>
                <div class="value">{total_files}</div>
            </div>
            <div class="stat-card low-maintenance">
                <div class="label">Low Maintenance</div>
                <div class="value">{risk_dist.get('low-maintenance', 0)}</div>
            </div>
            <div class="stat-card medium-maintenance">
                <div class="label">Medium Maintenance</div>
                <div class="value">{risk_dist.get('medium-maintenance', 0)}</div>
            </div>
            <div class="stat-card high-maintenance">
                <div class="label">High Maintenance</div>
                <div class="value">{risk_dist.get('high-maintenance', 0)}</div>
            </div>
            <div class="stat-card very-high-maintenance">
                <div class="label">Very High Maintenance</div>
                <div class="value">{risk_dist.get('very-high-maintenance', 0)}</div>
            </div>
            <div class="stat-card">
                <div class="label">Mean Risk Score</div>
                <div class="value" style="color: {'#dc3545' if mean_risk > 0.5 else '#ffc107' if mean_risk > 0.3 else '#28a745'}">{mean_risk:.2f}</div>
            </div>
        </div>

        <div class="section">
            <h2 class="section-title">High-Risk Files (Most Likely to Need Maintenance)</h2>
            <p style="margin-bottom: 20px; color: #666;">
                These files are predicted to need maintenance tickets based on their activity patterns,
                code complexity, and historical maintenance needs. Prioritize these for review, refactoring, or additional testing.
            </p>
"""

    # Add file cards
    for idx, row in df.iterrows():
        risk_category = row['risk_category']

        html += f"""
            <div class="file-card {risk_category}">
                <div class="file-header">
                    <div class="file-name">{row['module']}</div>
                    <div class="risk-score {risk_category}">{row['maintenance_risk']:.2f}</div>
                </div>

                <div>
                    <span class="badge {risk_category}">{risk_category.replace('-', ' ').title()}</span>
                </div>

                <div class="risk-factors">
                    <div class="risk-factors-title">Why this file is at risk:</div>
                    <ul>
"""

        # Add risk factors
        risk_factors = row.get('risk_factors', [])
        if isinstance(risk_factors, str):
            # Handle case where risk_factors might be a string
            risk_factors = [risk_factors]

        for factor in risk_factors[:5]:  # Show top 5 factors
            html += f"                        <li>{factor}</li>\n"

        html += """
                    </ul>
                </div>

                <div class="metrics">
"""

        # Add key metrics
        metrics = [
            ('Complexity', row.get('cyclomatic_complexity', 0), ':.0f'),
            ('Commits', row.get('commits', 0), ':.0f'),
            ('Authors', row.get('authors', 0), ':.0f'),
            ('Lines of Code', row.get('lines_of_code', 0), ':.0f'),
            ('Churn', row.get('churn', 0), ':.0f'),
            ('Bug Ratio', row.get('bug_ratio', 0), ':.1%'),
        ]

        for label, value, fmt in metrics:
            try:
                formatted_value = f"{value:{fmt}}"
            except:
                formatted_value = str(value)

            html += f"""
                    <div class="metric">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{formatted_value}</div>
                    </div>
"""

        html += """
                </div>
            </div>
"""

    html += """
        </div>

        <div class="footer">
            <p><strong>Code Risk Guard - Maintenance Predictor</strong></p>
            <p>Powered by XGBoost | Predicts maintenance needs based on git history and code quality</p>
            <p style="margin-top: 10px; font-size: 0.85em;">
                This report identifies files likely to need maintenance tickets for any reason:
                bugs, refactoring, features, documentation, performance, security, etc.
            </p>
        </div>
    </div>
</body>
</html>
"""

    return html
