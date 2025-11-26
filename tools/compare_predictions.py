"""Parity tool: run baseline (example.sh) and/or pipeline wrapper, then compare results.

This script can:
- run the baseline `inference/example.sh` and pick the newest CSV under `inference/results/`
- optionally call the pipeline wrapper (`inference.predict.generate_predictions`) which can write results to Mongo
- compare deterministic fields and ignore timestamps like `created_at`

Examples:
  # run baseline, run wrapper (which writes to Mongo), then compare using Mongo
  python tools/compare_predictions.py --run-example --run-wrapper --write-mongo --repo-path /abs/path/to/repo --model-path dags/src/models/artifacts/xgboost_degradation_model_multiwindow_v2.pkl --mongo-uri "mongodb://admin:admin@localhost:27017"

  # compare an existing CSV to Mongo
  python tools/compare_predictions.py --csv inference/results/predictions_123.csv --mongo-uri "mongodb://admin:admin@localhost:27017"
"""

import argparse
import subprocess
import time
from pathlib import Path
from typing import List

import pandas as pd
from pymongo import MongoClient


# Deterministic fields to compare. Adjust if your CSV / pipeline use different names.
COMPARE_COLUMNS: List[str] = [
    'module',
    'predicted_risk',
    'degradation_score',
    'model_name',
]


def run_example_and_get_csv(results_dir: str = 'inference/results') -> str:
    # Run from the inference directory to ensure correct paths
    script_dir = Path(__file__).parent.parent / 'inference'
    cmd = ['bash', 'example.sh']
    print('Running baseline example:', ' '.join(cmd))
    print(f'Working directory: {script_dir}')
    subprocess.check_call(cmd, cwd=str(script_dir))
    # wait briefly for the file to appear
    time.sleep(0.5)
    p = Path(results_dir)
    files = sorted(p.glob('*.csv'), key=lambda f: f.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f'No CSV files found in {results_dir} after running example.sh')
    print('Found baseline CSV:', files[0])
    return str(files[0])


def run_wrapper(repo_path: str, model_path: str, branch: str, max_commits: int, write_mongo: bool, mongo_uri: str, output_csv: str = None):
    print('Running wrapper generate_predictions...')
    # Add inference directory to path
    import sys
    inference_dir = Path(__file__).parent.parent / 'inference'
    if str(inference_dir) not in sys.path:
        sys.path.insert(0, str(inference_dir))
    from predict import generate_predictions

    generate_predictions(
        repo_path=repo_path,
        model_path=model_path,
        branch=branch,
        max_commits=max_commits,
        write_mongo=write_mongo,
        mongo_uri=mongo_uri,
        output_csv=output_csv,
    )


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def load_mongo(uri: str, db: str, collection: str, limit: int = 10000) -> pd.DataFrame:
    client = MongoClient(uri)
    docs = list(client[db][collection].find().limit(limit))
    if not docs:
        return pd.DataFrame()
    df = pd.DataFrame(docs)
    if '_id' in df.columns:
        df = df.drop(columns=['_id'])
    return df


def compare_dataframes(df_base: pd.DataFrame, df_pipe: pd.DataFrame, compare_cols: List[str]) -> dict:
    # Handle CSV from example.sh which has degradation_score but not predicted_risk
    if 'degradation_score' in df_base.columns and 'predicted_risk' not in df_base.columns:
        df_base['predicted_risk'] = df_base['degradation_score']
    
    # ensure columns exist
    for c in compare_cols:
        if c not in df_base.columns:
            df_base[c] = None
        if c not in df_pipe.columns:
            df_pipe[c] = None

    # normalize numeric fields and filter out NaN modules
    df_base = df_base[df_base['module'].notna()].copy()
    df_pipe = df_pipe[df_pipe['module'].notna()].copy()
    
    for c in compare_cols:
        try:
            df_base[c] = pd.to_numeric(df_base[c], errors='coerce').round(6)
        except Exception:
            pass
        try:
            df_pipe[c] = pd.to_numeric(df_pipe[c], errors='coerce').round(6)
        except Exception:
            pass

    # Compare on module + degradation_score (or predicted_risk if degradation_score not available)
    # This is the key comparison for degradation model
    score_col = 'degradation_score' if 'degradation_score' in df_base.columns else 'predicted_risk'
    
    base_set = set()
    for _, r in df_base.iterrows():
        module = r.get('module')
        if pd.isna(module) or module == 'nan' or module == '':
            continue
        module = str(module).strip()
        score = r.get(score_col)
        if module and pd.notna(score) and score != 'nan':
            try:
                base_set.add((module, round(float(score), 6)))
            except (ValueError, TypeError):
                continue

    pipe_set = set()
    for _, r in df_pipe.iterrows():
        module = r.get('module')
        if pd.isna(module) or module == 'nan' or module == '':
            continue
        module = str(module).strip()
        # For pipeline, prefer degradation_score, fallback to predicted_risk
        score = r.get('degradation_score') if 'degradation_score' in r else r.get('predicted_risk')
        if module and pd.notna(score) and score != 'nan':
            try:
                pipe_set.add((module, round(float(score), 6)))
            except (ValueError, TypeError):
                continue

    return {
        'base_count': len(base_set),
        'pipe_count': len(pipe_set),
        'only_in_base': base_set - pipe_set,
        'only_in_pipe': pipe_set - base_set,
    }


def main():
    parser = argparse.ArgumentParser(description='Run parity test between baseline example.sh and pipeline predictions')
    parser.add_argument('--run-example', action='store_true', help='Run inference/example.sh to produce baseline CSV')
    parser.add_argument('--csv', help='Baseline CSV path (if not running example)')
    parser.add_argument('--run-wrapper', action='store_true', help='Run the pipeline wrapper before comparing')
    parser.add_argument('--repo-path', default='.', help='Repo path to pass to wrapper')
    parser.add_argument('--model-path', default='dags/src/models/artifacts/xgboost_degradation_model_multiwindow_v2.pkl')
    parser.add_argument('--branch', default='main')
    parser.add_argument('--max-commits', type=int, default=300)
    parser.add_argument('--write-mongo', action='store_true', help='Have the wrapper write to Mongo')
    parser.add_argument('--output-csv', default=None, help='Optional output CSV path from wrapper')
    parser.add_argument('--mongo-uri', default='mongodb://admin:admin@localhost:27017', help='Mongo connection URI')
    parser.add_argument('--mongo-db', default='risk_model_db')
    parser.add_argument('--mongo-collection', default='model_predictions')
    parser.add_argument('--results-dir', default='inference/results')
    args = parser.parse_args()

    # 1) Baseline CSV
    if args.run_example:
        baseline_csv = run_example_and_get_csv(results_dir=args.results_dir)
    else:
        if not args.csv:
            raise SystemExit('Either --run-example or --csv must be provided')
        baseline_csv = args.csv

    print('Baseline CSV:', baseline_csv)

    # 2) Optionally run wrapper
    if args.run_wrapper:
        run_wrapper(repo_path=args.repo_path, model_path=args.model_path, branch=args.branch, max_commits=args.max_commits, write_mongo=args.write_mongo, mongo_uri=args.mongo_uri, output_csv=args.output_csv)

    # 3) Load baseline and pipeline
    df_base = load_csv(baseline_csv)

    if args.write_mongo or args.run_wrapper:
        df_pipe = load_mongo(args.mongo_uri, args.mongo_db, args.mongo_collection)
    else:
        if args.output_csv and Path(args.output_csv).exists():
            df_pipe = load_csv(args.output_csv)
        else:
            df_pipe = load_mongo(args.mongo_uri, args.mongo_db, args.mongo_collection)

    if df_base.empty:
        raise SystemExit('Baseline CSV is empty')
    if df_pipe.empty:
        raise SystemExit('Pipeline predictions are empty (no CSV or Mongo documents)')

    res = compare_dataframes(df_base, df_pipe, COMPARE_COLUMNS)

    print(f"Baseline unique rows: {res['base_count']}")
    print(f"Pipeline unique rows: {res['pipe_count']}")
    print(f"Only in baseline (count): {len(res['only_in_base'])}")
    print(f"Only in pipeline (count): {len(res['only_in_pipe'])}")
    if res['only_in_base']:
        print('\nSamples only in baseline:')
        for s in list(res['only_in_base'])[:20]:
            print(s)
    if res['only_in_pipe']:
        print('\nSamples only in pipeline:')
        for s in list(res['only_in_pipe'])[:20]:
            print(s)


if __name__ == '__main__':
    main()
