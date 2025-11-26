from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator

from src.data.save_incremental_labeled_data import push_to_mongo, log_model_predictions, get_latest_model_from_metrics
from src.data.github_client import GitHubDataCollector
from src.data.git_commit_client import GitCommitCollector
from src.llm.ticket_generator import JiraTicketGenerator
from src.utils.config import Config

import os
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Import degradation model predictor from inference directory
# Handle both local development and Airflow container paths
dag_dir = Path(__file__).parent
# In Airflow container: /opt/airflow/dags, inference should be at /opt/airflow/inference
# In local dev: dags/../inference
project_root = dag_dir.parent
inference_dir = project_root / "inference"

# Try multiple paths for different environments
possible_paths = [
    Path("/opt/airflow") / "inference",  # Airflow container absolute path (preferred)
    inference_dir,  # Local: code-risk-guard/inference
    dag_dir.parent.parent / "inference",  # Alternative local path
]

inference_path = None
for path in possible_paths:
    if path.exists() and (path / "predictmeifyoucan.py").exists():
        inference_path = path
        break

if inference_path:
    sys.path.insert(0, str(inference_path))
    from predictmeifyoucan import StandaloneRiskPredictor, FeatureEngineer as DegradationFeatureEngineer
    logger.info(f"Loaded degradation model classes from: {inference_path}")
else:
    # Last resort: try importing directly (if inference is in PYTHONPATH)
    try:
        from predictmeifyoucan import StandaloneRiskPredictor, FeatureEngineer as DegradationFeatureEngineer
        logger.info("Loaded degradation model classes from PYTHONPATH")
    except ImportError:
        raise ImportError(
            f"Could not find inference directory or predictmeifyoucan module. "
            f"Tried paths: {possible_paths}. "
            f"Please ensure inference directory is accessible to Airflow."
        )
MONGO_URI = "mongodb://admin:admin@mongo:27017/risk_model_db?authSource=admin"
REPO = os.getenv("GITHUB_REPO")

# ---------------------------------------------------------------------
# Task Functions
# ---------------------------------------------------------------------

def fetch_latest_github_data(**context):
    """Fetch latest data: either commits (from local repo) or PRs (from GitHub API).
    
    For degradation model: uses time window approach (default 150 days) to match training.
    """
    os.makedirs(Config.DATA_DIR, exist_ok=True)
    raw_path = Config.DATA_DIR / "inference_raw_data.parquet"
    
    # Degradation model uses 150-day window by default (matches predictmeifyoucan.py)
    window_size_days = getattr(Config, 'WINDOW_SIZE_DAYS', 150)
    
    if Config.USE_COMMITS:
        # Fetch commit data from local repository (matches degradation model approach)
        from src.data.git_commit_client import GitCommitCollector
        
        if not Config.REPO_PATH:
            raise ValueError("REPO_PATH is required when USE_COMMITS=true")
        
        logger.info(f"🔄 Fetching commits from local repository: {Config.REPO_PATH}")
        logger.info(f"Branch: {Config.BRANCH_NAME}, Max commits: {Config.MAX_COMMITS}")
        logger.info(f"Time window: {window_size_days} days (degradation model)")
        
        collector = GitCommitCollector(
            repo_path=Config.REPO_PATH,
            branch=Config.BRANCH_NAME
        )
        # Use since_days to match degradation model time window approach
        raw_df = collector.fetch_commit_data(
            max_commits=Config.MAX_COMMITS,
            since_days=window_size_days
        )
        
        if raw_df.empty:
            logger.warning("No commits fetched from local repository.")
            return
        
        # Ensure repo_name is set
        if 'repo_name' not in raw_df.columns:
            raw_df['repo_name'] = Path(Config.REPO_PATH).name
        
        raw_df.to_parquet(raw_path, index=False)
        logger.info(f"✅ Saved commit data: {len(raw_df)} files from {raw_df['commits'].sum():.0f} commits")
    else:
        # Fetch PR data from GitHub API
        logger.info(f"🔄 Fetching PRs merged in the last {Config.SINCE_DAYS} days...")
        collector = GitHubDataCollector()
        raw_df = collector.fetch_pr_data_for_repo(repo_name=REPO, since_days=Config.SINCE_DAYS)

        if raw_df.empty:
            logger.warning("No PRs fetched from GitHub.")
            return

        raw_df.to_parquet(raw_path, index=False)
        logger.info(f"✅ Fetched {len(raw_df)} PRs and saved to {raw_path}")

    context['ti'].xcom_push(key='inference_raw_path', value=str(raw_path))


def generate_features(**context):
    raw_path = context['ti'].xcom_pull(key='inference_raw_path')
    if not raw_path or not os.path.exists(raw_path):
        raise FileNotFoundError("Missing raw data file for feature generation.")

    df = pd.read_parquet(raw_path)
    data_type = "commits" if Config.USE_COMMITS else "PRs"
    logger.info(f"Loaded {len(df)} raw {data_type} records for feature engineering.")

    # Use degradation model feature engineering (matches predictmeifyoucan.py)
    fe = DegradationFeatureEngineer()
    feature_df = fe.transform(df)
    
    data_type = "commits" if Config.USE_COMMITS else "GitHub PRs"
    logger.info(f"✅ Generated degradation model features for {data_type} (same as training)")

    feature_path = Config.DATA_DIR / "inference_features.parquet"
    feature_df.to_parquet(feature_path, index=False)

    context['ti'].xcom_push(key='inference_feature_path', value=str(feature_path))
    logger.info(f"Generated {len(feature_df.columns)} features for {len(feature_df)} records. Saved to {feature_path}")


def predict_risk(**context):
    """Use the latest trained degradation model to predict degradation scores."""
    feature_path = context['ti'].xcom_pull(key='inference_feature_path')
    feature_df = pd.read_parquet(feature_path)
    data_type = "commits" if Config.USE_COMMITS else "PRs"
    logger.info(f"Running inference on {len(feature_df)} {data_type} records...")

    # Prefer v2 model as specified, with fallback to latest from metrics or file system
    model_dir = Path(Config.MODELS_DIR)
    v2_model = model_dir / "xgboost_degradation_model_multiwindow_v2.pkl"
    
    # Check if v2 exists and is not empty
    if v2_model.exists() and v2_model.stat().st_size > 0:
        latest_model = v2_model
        logger.info(f"Using specified degradation model: {latest_model.name}")
    else:
        # Fallback: try to get from metrics
        latest_model = get_latest_model_from_metrics("xgboost_degradation_model")
        if not latest_model:
            # Fallback: try to find model file directly (prefer v2, then latest)
            models = sorted(model_dir.glob("xgboost_degradation_model*.pkl"))
            # Filter out empty files
            valid_models = [m for m in models if m.stat().st_size > 0]
            if not valid_models:
                raise FileNotFoundError("No degradation model found! Expected xgboost_degradation_model*.pkl")
            # Prefer v2 if valid, otherwise use latest
            v2_candidates = [m for m in valid_models if 'v2' in m.name]
            if v2_candidates:
                latest_model = v2_candidates[0]
                logger.info(f"Using v2 degradation model: {latest_model.name}")
            else:
                latest_model = max(valid_models, key=lambda p: p.stat().st_mtime)
                logger.warning(f"v2 not available, using latest file: {latest_model.name}")
        else:
            logger.info(f"Using latest degradation model from metrics: {latest_model.name}")

    # Use StandaloneRiskPredictor (degradation model predictor)
    predictor = StandaloneRiskPredictor(model_path=str(latest_model))
    predictions_df = predictor.predict(feature_df)

    # Ensure repo_name is present for mongo logging
    if 'repo_name' not in predictions_df.columns:
        if Config.USE_COMMITS and Config.REPO_PATH:
            repo_name = Path(Config.REPO_PATH).name
            predictions_df['repo_name'] = repo_name
        else:
            predictions_df['repo_name'] = REPO

    logger.info(
        f"Predicted degradation scores — mean: {predictions_df['degradation_score'].mean():.3f}, "
        f"std: {predictions_df['degradation_score'].std():.3f}, "
        f"range: [{predictions_df['degradation_score'].min():.3f}, {predictions_df['degradation_score'].max():.3f}]"
    )

    predictions_path = Config.DATA_DIR / "inference_predictions.parquet"
    predictions_df.to_parquet(predictions_path, index=False)
    context['ti'].xcom_push(key='predictions_path', value=str(predictions_path))

    logger.info(f"Predictions saved to {predictions_path}")

    # Log predictions to MongoDB with degradation_score
    repo_name = predictions_df['repo_name'].iloc[0] if 'repo_name' in predictions_df.columns else REPO
    id_mapping = log_model_predictions(
        predictions_df=predictions_df,
        feature_df=feature_df,
        repo_name=repo_name,
        model_name=latest_model.stem
    )
    context['ti'].xcom_push(key='prediction_id_mapping', value=id_mapping)

    logger.info(f"Logged {len(id_mapping)} model predictions to MongoDB.")




def generate_jira_tickets(**context):
    """Generate AI-based Jira tickets for high-risk modules."""
    if not Config.GENERATE_TICKETS:
        logger.info("Ticket generation is disabled (GENERATE_TICKETS=False). Skipping ticket generation.")
        return

    predictions_path = context['ti'].xcom_pull(key='predictions_path')
    if not predictions_path or not os.path.exists(predictions_path):
        raise FileNotFoundError("Missing predictions file for Jira ticket generation.")
    prediction_id_mapping = context['ti'].xcom_pull(key='prediction_id_mapping', default={})

    predictions_df = pd.read_parquet(predictions_path)
    # For degradation model: positive scores indicate degradation (risk)
    # Use degradation_score >= 0.1 as threshold (matches predictmeifyoucan.py categorization)
    degradation_threshold = getattr(Config, 'DEGRADATION_SCORE_THRESHOLD', 0.1)
    high_risk_df = predictions_df[predictions_df['degradation_score'] >= degradation_threshold]
    data_type = "commits" if Config.USE_COMMITS else "PRs"
    logger.info(f"Identified {len(high_risk_df)} high-risk {data_type} for potential tickets.")
    logger.info(f"Using degradation score threshold: {degradation_threshold}")

    if high_risk_df.empty:
        logger.info(f"No high-risk {data_type} detected. Skipping Jira ticket creation.")
        return

    ticket_generator = JiraTicketGenerator()
    tickets = []

    for _, row in high_risk_df.iterrows():
        module = row["module"]
        prediction_id = prediction_id_mapping.get(module)

        context_data = {
            "recent_churn": row.get("churn", row.get("lines_changed", 0)),
            "bug_ratio": row.get("bug_ratio", 0),
            "recent_prs": row.get("commits", row.get("pr_count", 0)),
            "degradation_score": float(row.get("degradation_score", 0)),
            "code_snippet": GitHubDataCollector().get_code_snippet_from_github(
                REPO, row["module"], ref=row.get("base_ref", "main")
            ) if not Config.USE_COMMITS else None,
        }

        # Use degradation_score as risk_score for ticket generation
        degradation_score = float(row.get("degradation_score", 0))
        # Normalize degradation score to 0-1 range for compatibility (degradation is typically -0.5 to +0.5)
        normalized_risk = max(0.0, min(1.0, (degradation_score + 0.5) / 1.0))

        tickets.append({
            "module": row["module"],
            "risk_score": normalized_risk,
            "degradation_score": degradation_score,
            "prediction_id": str(prediction_id) if prediction_id else None,
            "repo_name": row.get("repo_name", REPO),
            "context": context_data,
        })

    logger.info(f"Generating LLM-based Jira ticket drafts for {len(tickets)} high-risk modules...")
    ticket_drafts = ticket_generator.generate_tickets_bulk(tickets, num_of_tickets=Config.NUM_TICKETS_PER_MODULE)
    ticket_drafts = [{**t, "is_deleted": False} for t in ticket_drafts]

    push_to_mongo(
        pd.DataFrame(ticket_drafts),
        mongo_uri=MONGO_URI,
        mongo_db="risk_model_db",
        mongo_collection="ticket_drafts",
    )

    logger.info(f"Stored {len(ticket_drafts)} ticket drafts to MongoDB (ticket_drafts collection).")


# ---------------------------------------------------------------------
# DAG Definition
# ---------------------------------------------------------------------

default_args = {
    "owner": "megi",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 0,
}

with DAG(
    dag_id="risk_model_inference_dag",
    description="Weekly inference using the latest degradation model to predict code quality degradation and generate Jira ticket drafts for risky code changes (commits or PRs).",
    schedule="@weekly",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args=default_args,
) as dag:

    fetch_task = PythonOperator(
        task_id="fetch_data",
        python_callable=fetch_latest_github_data,
        provide_context=True,
    )

    feature_task = PythonOperator(
        task_id="generate_features",
        python_callable=generate_features,
        provide_context=True,
    )

    predict_task = PythonOperator(
        task_id="predict_risk",
        python_callable=predict_risk,
        provide_context=True,
    )

    jira_task = PythonOperator(
        task_id="generate_jira_tickets",
        python_callable=generate_jira_tickets,
        provide_context=True,
    )

    fetch_task >> feature_task >> predict_task >> jira_task
