"""Wrapper to expose reusable prediction function for the DAG and tests.

This reuses classes from `predictmeifyoucan.py` to avoid duplicating model/feature logic.
Provides generate_predictions(...) which can write results to Mongo or save CSV.
"""
from datetime import datetime
import os
import uuid
from typing import List, Optional

import pandas as pd
from pymongo import MongoClient

# Import from the standalone script to reuse logic
from predictmeifyoucan import fetch_commits, StandaloneRiskPredictor, save_predictions


def _make_prediction_records(pred_df: pd.DataFrame, model_name: str) -> List[dict]:
    """Convert prediction dataframe to list of documents suitable for Mongo insertion.

    Adds: prediction_id, predicted_risk, degradation_score (same as predicted risk for
    degradation models), model_name, created_at and preserves module/repo_name.
    """
    records = []
    now = datetime.utcnow()
    for _, row in pred_df.iterrows():
        module = row.get('module')
        # For degradation model: use degradation_score, fallback to risk_score
        if 'degradation_score' in row and pd.notnull(row.get('degradation_score')):
            degradation_score = float(row.get('degradation_score'))
            predicted_risk = degradation_score  # Same value for compatibility
        elif 'risk_score' in row and pd.notnull(row.get('risk_score')):
            predicted_risk = float(row.get('risk_score'))
            degradation_score = predicted_risk
        else:
            degradation_score = None
            predicted_risk = None

        rec = {
            'prediction_id': str(uuid.uuid4()),
            'module': module,
            'predicted_risk': predicted_risk,
            'degradation_score': degradation_score,  # degradation model score
            'model_name': model_name,
            'repo_name': row.get('repo_name'),
            'created_at': now,
            'metadata': {
                'source': 'inference_wrapper',
            }
        }
        records.append(rec)
    return records


def generate_predictions(
    repo_path: str,
    model_path: str,
    branch: str = 'main',
    max_commits: int = 300,
    write_mongo: bool = False,
    mongo_uri: Optional[str] = None,
    mongo_db: str = 'risk_model_db',
    mongo_collection: str = 'model_predictions',
    output_csv: Optional[str] = None,
    model_name: Optional[str] = None,
) -> List[dict]:
    """Run predictions for a repository and optionally write to Mongo / CSV.

    Returns list of inserted/created prediction documents.
    """
    # 1) Fetch commits
    df = fetch_commits(repo_path=repo_path, branch=branch, max_commits=max_commits)
    if df.empty:
        return []

    # 2) Predict using the StandaloneRiskPredictor
    predictor = StandaloneRiskPredictor(model_path=model_path)
    pred_df = predictor.predict(df)

    # 3) Optionally save CSV
    if output_csv:
        # reuse save_predictions helper to produce a timestamped file
        save_predictions(pred_df, output_csv)

    # 4) Prepare records
    name = model_name or os.path.basename(model_path)
    records = _make_prediction_records(pred_df, name)

    # 5) Optionally write to Mongo
    if write_mongo:
        uri = mongo_uri or os.getenv('MONGO_URI', 'mongodb://admin:admin@localhost:27017/risk_model_db?authSource=admin')
        client = MongoClient(uri)
        db = client[mongo_db]
        col = db[mongo_collection]
        if records:
            col.insert_many(records)

    return records


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Wrapper to generate predictions programmatically')
    parser.add_argument('--repo-path', required=True)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--branch', default='main')
    parser.add_argument('--max-commits', type=int, default=300)
    parser.add_argument('--output-csv', default=None, help='Directory or file path to save CSV')
    parser.add_argument('--write-mongo', action='store_true')
    parser.add_argument('--mongo-uri', default=None)
    parser.add_argument('--mongo-db', default='risk_model_db')
    parser.add_argument('--mongo-collection', default='model_predictions')
    args = parser.parse_args()

    recs = generate_predictions(
        repo_path=args.repo_path,
        model_path=args.model_path,
        branch=args.branch,
        max_commits=args.max_commits,
        write_mongo=args.write_mongo,
        mongo_uri=args.mongo_uri,
        mongo_db=args.mongo_db,
        mongo_collection=args.mongo_collection,
        output_csv=args.output_csv,
    )
    print(f"Generated {len(recs)} predictions")
