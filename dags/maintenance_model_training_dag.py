"""
Maintenance Model Training DAG - New Approach

Trains a model to predict maintenance likelihood using touch frequency labels.

Key differences from old degradation DAG:
1. Labels: Touch frequency (actual maintenance events) vs SonarQube degradation
2. Features: Git + lightweight static analysis vs Git + SonarQube
3. Temporal structure: Features from Period 1, Labels from Period 2 (proper prediction)
4. Generalization: Designed to work on any repo without historical data

Workflow:
1. Verify repositories have sufficient git history
2. Extract features from PAST period (git + code quality)
3. Create labels from FUTURE period (touch frequency)
4. Aggregate data from all repos
5. Train XGBoost regression model
6. Evaluate and save model
"""

import os
import logging
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.task_group import TaskGroup

from src.utils.config import Config
from src.maintenance_predictor.feature_extraction import (
    GitFeatureExtractor,
    CodeQualityFeatureExtractor,
    combine_features
)
from src.maintenance_predictor.label_creation import MaintenanceLabelCreator
from src.maintenance_predictor.train import MaintenanceModelTrainer
from src.data.save_incremental_labeled_data import push_to_mongo

logger = logging.getLogger(__name__)

# Configuration
FEATURE_WINDOW_DAYS = int(os.getenv("FEATURE_WINDOW_DAYS", "150"))  # Past period for features
LABEL_WINDOW_DAYS = int(os.getenv("LABEL_WINDOW_DAYS", "90"))      # Future period for labels
MAX_COMMITS = int(os.getenv("MAX_COMMITS", "10000"))
TUNE_HYPERPARAMETERS = os.getenv("TUNE_HYPERPARAMETERS", "false").lower() == "true"

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'retries': 0,
}


def verify_repos(**context):
    """
    Verify that repositories exist and have sufficient git history.
    """
    logger.info("🔍 Verifying repositories...")

    missing_repos = []
    insufficient_history = []
    valid_repos = []

    for i, repo_name in enumerate(Config.REPO_NAMES):
        repo_path = f"{Config.REPO_BASE_DIR}/{repo_name}"

        # Check if repo exists
        if not os.path.exists(repo_path):
            missing_repos.append(repo_name)
            continue

        # Check if it's a valid git repo
        try:
            from git import Repo
            repo = Repo(repo_path)

            # Check if repo has enough history
            # We need FEATURE_WINDOW_DAYS + LABEL_WINDOW_DAYS of history
            required_days = FEATURE_WINDOW_DAYS + LABEL_WINDOW_DAYS
            cutoff_date = datetime.now() - timedelta(days=required_days)

            commits = list(repo.iter_commits(max_count=1, until=cutoff_date))

            if not commits:
                insufficient_history.append((repo_name, required_days))
                continue

            valid_repos.append(repo_name)
            logger.info(f"✅ {repo_name}: Valid repository with sufficient history")

        except Exception as e:
            logger.error(f"❌ {repo_name}: Error - {e}")
            missing_repos.append(repo_name)

    # Report results
    if missing_repos:
        logger.error(f"❌ Missing repositories: {missing_repos}")

    if insufficient_history:
        logger.warning(f"⚠️  Repositories with insufficient history:")
        for repo, days in insufficient_history:
            logger.warning(f"   {repo}: needs {days} days of history")

    if not valid_repos:
        raise ValueError("No valid repositories found for training!")

    logger.info(f"✅ Found {len(valid_repos)} valid repositories for training")

    # Push to XCom
    context['task_instance'].xcom_push(key='valid_repos', value=valid_repos)


def extract_features_task(repo_name: str, **context):
    """
    Extract git and code quality features from a repository.

    Features are extracted from the PAST period (for predicting FUTURE maintenance).
    """
    logger.info(f"🔄 Extracting features for: {repo_name}")

    # Get repo configuration
    repo_path = f"{Config.REPO_BASE_DIR}/{repo_name}"
    branch = Config.get_branch_for_repo(repo_name)

    # Define feature extraction period (PAST)
    # We extract features from an older time window to predict future maintenance
    now = datetime.now()
    feature_end = now - timedelta(days=LABEL_WINDOW_DAYS)  # End before label period
    feature_start = feature_end - timedelta(days=FEATURE_WINDOW_DAYS)

    logger.info(f"Feature period: {feature_start.date()} → {feature_end.date()}")
    logger.info(f"Label period will be: {feature_end.date()} → {now.date()}")

    # Extract git features
    git_extractor = GitFeatureExtractor(repo_path, branch)
    git_features_df = git_extractor.extract_features(
        start_date=feature_start,
        end_date=feature_end,
        max_commits=MAX_COMMITS
    )

    if git_features_df.empty:
        logger.warning(f"No git features extracted for {repo_name}")
        context['task_instance'].xcom_push(
            key=f'{repo_name}_features',
            value=None
        )
        return

    # Extract code quality features
    code_extractor = CodeQualityFeatureExtractor()
    code_features_df = code_extractor.extract_features(
        repo_path=repo_path,
        file_paths=git_features_df['module'].tolist()
    )

    # Combine features
    combined_df = combine_features(git_features_df, code_features_df)
    combined_df['repo_name'] = repo_name

    logger.info(f"✅ Extracted features for {len(combined_df)} files from {repo_name}")

    # Push to XCom
    context['task_instance'].xcom_push(
        key=f'{repo_name}_features',
        value=combined_df.to_dict('records')
    )


def create_labels_task(repo_name: str, **context):
    """
    Create maintenance labels for files in a repository.

    Labels are created from the FUTURE period (what we want to predict).
    """
    logger.info(f"🏷️  Creating labels for: {repo_name}")

    # Pull features from XCom
    features_data = context['task_instance'].xcom_pull(
        task_ids=f'extract_features.extract_{repo_name}',
        key=f'{repo_name}_features'
    )

    if not features_data:
        logger.warning(f"No features found for {repo_name}, skipping labeling")
        return

    import pandas as pd
    features_df = pd.DataFrame(features_data)

    # Get repo configuration
    repo_path = f"{Config.REPO_BASE_DIR}/{repo_name}"

    # Create labels from FUTURE period
    label_creator = MaintenanceLabelCreator(repo_path)
    labeled_df = label_creator.create_labels(
        features_df,
        label_window_days=LABEL_WINDOW_DAYS
    )

    # Filter to only files with labels
    labeled_df = labeled_df[labeled_df['label_source'] == 'touch_frequency']

    if labeled_df.empty:
        logger.warning(f"No files labeled for {repo_name}")
        return

    logger.info(f"✅ Labeled {len(labeled_df)} files for {repo_name}")

    # Push to XCom
    context['task_instance'].xcom_push(
        key=f'{repo_name}_labeled',
        value=labeled_df.to_dict('records')
    )


def aggregate_data(**context):
    """
    Aggregate labeled data from all repositories.
    """
    import pandas as pd

    logger.info("🔄 Aggregating data from all repositories...")

    all_labeled_data = []

    # Get valid repos from verification step
    valid_repos = context['task_instance'].xcom_pull(
        task_ids='verify_repos',
        key='valid_repos'
    )

    for repo_name in valid_repos:
        labeled_data = context['task_instance'].xcom_pull(
            task_ids=f'create_labels.label_{repo_name}',
            key=f'{repo_name}_labeled'
        )

        if labeled_data:
            df = pd.DataFrame(labeled_data)
            all_labeled_data.append(df)
            logger.info(f"  {repo_name}: {len(df)} samples")

    if not all_labeled_data:
        raise ValueError("No labeled data collected from any repository!")

    # Combine all data
    combined_df = pd.concat(all_labeled_data, ignore_index=True)

    logger.info(f"\n📊 DATA SUMMARY")
    logger.info(f"   Total samples: {len(combined_df)}")
    logger.info(f"   Unique files: {combined_df['module'].nunique()}")
    logger.info(f"   Repositories: {combined_df['repo_name'].nunique()}")

    # Log label distribution
    if 'maintenance_label' in combined_df.columns:
        label_stats = combined_df['maintenance_label'].describe()
        logger.info(f"\n📊 Label statistics:")
        logger.info(f"   Mean: {label_stats['mean']:.4f}")
        logger.info(f"   Std:  {label_stats['std']:.4f}")
        logger.info(f"   Min:  {label_stats['min']:.4f}")
        logger.info(f"   Max:  {label_stats['max']:.4f}")

    if 'risk_category' in combined_df.columns:
        risk_dist = combined_df['risk_category'].value_counts().to_dict()
        logger.info(f"📊 Risk distribution: {risk_dist}")

    # Save to MongoDB
    logger.info("\n💾 Saving data to MongoDB...")
    push_to_mongo(
        combined_df,
        mongo_uri=os.getenv('MONGO_URI', 'mongodb://admin:admin@mongo:27017/risk_model_db?authSource=admin'),
        mongo_db=os.getenv('MONGO_DB', 'risk_model_db'),
        mongo_collection="labeled_maintenance_data"
    )

    # Convert datetime columns to strings for XCom
    xcom_df = combined_df.copy()
    for col in xcom_df.columns:
        if pd.api.types.is_datetime64_any_dtype(xcom_df[col]):
            xcom_df[col] = xcom_df[col].astype(str)

    # Push to XCom
    context['task_instance'].xcom_push(
        key='combined_labeled_data',
        value=xcom_df.to_dict('records')
    )


def train_model(**context):
    """
    Train maintenance prediction model.
    """
    import pandas as pd

    logger.info("🚀 Training maintenance prediction model...")

    # Pull aggregated data from XCom
    labeled_data = context['task_instance'].xcom_pull(
        task_ids='aggregate_data',
        key='combined_labeled_data'
    )

    if not labeled_data:
        raise ValueError("No labeled data available for training!")

    df = pd.DataFrame(labeled_data)

    logger.info(f"📊 Training with {len(df)} samples from {df['repo_name'].nunique()} repositories")

    # Initialize trainer
    model_path = Config.MODELS_DIR / "maintenance_predictor_model.pkl"
    trainer = MaintenanceModelTrainer(
        model_path=str(model_path),
        tune_hyperparameters=TUNE_HYPERPARAMETERS
    )

    if TUNE_HYPERPARAMETERS:
        logger.info("🔍 Hyperparameter tuning ENABLED (this will take longer)")

    # Train model
    metrics = trainer.train(df, label_col='maintenance_label')

    logger.info("✅ Model training completed")
    logger.info(f"📊 Performance metrics:")
    logger.info(f"   MAE:  {metrics.get('mae', 'N/A')}")
    logger.info(f"   RMSE: {metrics.get('rmse', 'N/A')}")
    logger.info(f"   R²:   {metrics.get('r2', 'N/A')}")


# Define DAG
with DAG(
    'maintenance_model_training',
    default_args=default_args,
    description='Train model to predict maintenance likelihood using touch frequency labels (new approach)',
    schedule_interval=None,
    catchup=False,
    tags=['ml', 'training', 'maintenance', 'new-approach']
) as dag:

    # Task 1: Verify repositories
    verify_task = PythonOperator(
        task_id='verify_repos',
        python_callable=verify_repos,
        provide_context=True
    )

    # Task Group 2: Extract features (parallel for each repo)
    with TaskGroup('extract_features') as extract_group:
        for repo_name in Config.REPO_NAMES:
            PythonOperator(
                task_id=f'extract_{repo_name}',
                python_callable=extract_features_task,
                op_kwargs={'repo_name': repo_name},
                provide_context=True
            )

    # Task Group 3: Create labels (parallel for each repo)
    with TaskGroup('create_labels') as label_group:
        for repo_name in Config.REPO_NAMES:
            PythonOperator(
                task_id=f'label_{repo_name}',
                python_callable=create_labels_task,
                op_kwargs={'repo_name': repo_name},
                provide_context=True
            )

    # Task 4: Aggregate data
    aggregate_task = PythonOperator(
        task_id='aggregate_data',
        python_callable=aggregate_data,
        provide_context=True
    )

    # Task 5: Train model
    train_task = PythonOperator(
        task_id='train_model',
        python_callable=train_model,
        provide_context=True
    )

    # Define dependencies
    verify_task >> extract_group >> label_group >> aggregate_task >> train_task
