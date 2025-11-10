#!/usr/bin/env python3
"""
Benchmark: TabPFN vs Traditional ML Models
Compare TabPFN against XGBoost, LightGBM, CatBoost, Random Forest
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import time
import warnings
warnings.filterwarnings('ignore')

# Import TabPFN (prefer Cloud API)
try:
    from tabpfn_client import TabPFNClassifier as TabPFNCloudClassifier
    import tabpfn_client
    import os
    TABPFN_AVAILABLE = True
    TABPFN_TYPE = "Cloud API"

    # Setup authentication
    access_token = os.getenv('TABPFN_API_KEY')
    if access_token:
        try:
            tabpfn_client.set_access_token(access_token)
        except Exception as e:
            print(f"⚠️  TabPFN auth warning: {e}")
except ImportError:
    try:
        from tabpfn import TabPFNClassifier as TabPFNCloudClassifier
        TABPFN_AVAILABLE = True
        TABPFN_TYPE = "Local"
    except ImportError:
        TABPFN_AVAILABLE = False
        TABPFN_TYPE = "N/A"

# Import gradient boosting libraries
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


def benchmark_model(model, X_train, X_test, y_train, y_test, model_name):
    """Benchmark a single model"""

    print(f"Testing {model_name}...", end=' ')

    # Training
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time

    # Prediction
    start_time = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_time

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"✓ Acc: {accuracy:.4f}")

    return {
        'model': model_name,
        'accuracy': accuracy,
        'f1_score': f1,
        'train_time': train_time,
        'pred_time': pred_time,
        'total_time': train_time + pred_time
    }


def run_benchmark(X_train, X_test, y_train, y_test, dataset_name="Unknown"):
    """Run benchmark on all available models"""

    print(f"\n{'='*70}")
    print(f"BENCHMARK: {dataset_name}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"{'='*70}\n")

    results = []

    # 1. TabPFN
    if TABPFN_AVAILABLE:
        try:
            model = TabPFNCloudClassifier()
            result = benchmark_model(model, X_train, X_test, y_train, y_test, "TabPFN")
            results.append(result)
        except Exception as e:
            print(f"TabPFN failed: {e}")

    # 2. XGBoost
    if XGBOOST_AVAILABLE:
        try:
            model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                verbosity=0
            )
            result = benchmark_model(model, X_train, X_test, y_train, y_test, "XGBoost")
            results.append(result)
        except Exception as e:
            print(f"XGBoost failed: {e}")

    # 3. LightGBM
    if LIGHTGBM_AVAILABLE:
        try:
            model = lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                verbosity=-1
            )
            result = benchmark_model(model, X_train, X_test, y_train, y_test, "LightGBM")
            results.append(result)
        except Exception as e:
            print(f"LightGBM failed: {e}")

    # 4. CatBoost
    if CATBOOST_AVAILABLE:
        try:
            model = cb.CatBoostClassifier(
                iterations=100,
                depth=6,
                learning_rate=0.1,
                random_state=42,
                verbose=False
            )
            result = benchmark_model(model, X_train, X_test, y_train, y_test, "CatBoost")
            results.append(result)
        except Exception as e:
            print(f"CatBoost failed: {e}")

    # 5. Random Forest (baseline)
    try:
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        result = benchmark_model(model, X_train, X_test, y_train, y_test, "Random Forest")
        results.append(result)
    except Exception as e:
        print(f"Random Forest failed: {e}")

    return results


def print_results(results):
    """Print formatted results table"""

    if not results:
        print("No results to display")
        return

    df = pd.DataFrame(results)

    # Sort by accuracy
    df = df.sort_values('accuracy', ascending=False)

    print(f"\n{'='*70}")
    print("RESULTS (sorted by accuracy)")
    print(f"{'='*70}")

    # Format output
    print(f"\n{'Model':<20} {'Accuracy':<12} {'F1 Score':<12} {'Train (s)':<12} {'Pred (s)':<12}")
    print('-' * 70)

    for _, row in df.iterrows():
        print(f"{row['model']:<20} {row['accuracy']:.4f}       {row['f1_score']:.4f}       "
              f"{row['train_time']:>8.3f}     {row['pred_time']:>8.3f}")

    # Winner
    winner = df.iloc[0]
    print(f"\n🏆 Best Accuracy: {winner['model']} ({winner['accuracy']:.4f})")

    # Speed winner
    fastest = df.loc[df['total_time'].idxmin()]
    print(f"⚡ Fastest: {fastest['model']} ({fastest['total_time']:.3f}s total)")

    # TabPFN specific analysis
    tabpfn_row = df[df['model'] == 'TabPFN']
    if not tabpfn_row.empty:
        tabpfn = tabpfn_row.iloc[0]
        tabpfn_rank = df[df['model'] == 'TabPFN'].index[0] + 1

        print(f"\n📊 TabPFN Analysis:")
        print(f"   Rank: {tabpfn_rank}/{len(df)}")
        print(f"   Accuracy: {tabpfn['accuracy']:.4f}")

        if tabpfn_rank == 1:
            print(f"   Status: 🥇 BEST ACCURACY")
        else:
            best_acc = df.iloc[0]['accuracy']
            diff = (best_acc - tabpfn['accuracy']) * 100
            print(f"   Gap to best: -{diff:.2f}%")


def main():
    """Run comprehensive benchmark"""

    print("""
╔════════════════════════════════════════════════════════════════╗
║     TabPFN vs Traditional ML Models Benchmark                  ║
╚════════════════════════════════════════════════════════════════╝
    """)

    # Check availability
    print("Available models:")
    print(f"  TabPFN:       {'✅ (' + TABPFN_TYPE + ')' if TABPFN_AVAILABLE else '❌'}")
    print(f"  XGBoost:      {'✅' if XGBOOST_AVAILABLE else '❌'}")
    print(f"  LightGBM:     {'✅' if LIGHTGBM_AVAILABLE else '❌'}")
    print(f"  CatBoost:     {'✅' if CATBOOST_AVAILABLE else '❌'}")
    print(f"  Random Forest: ✅")

    if not any([TABPFN_AVAILABLE, XGBOOST_AVAILABLE, LIGHTGBM_AVAILABLE, CATBOOST_AVAILABLE]):
        print("\n❌ No models available for comparison!")
        print("   Install at least one: pip install xgboost lightgbm catboost")
        return

    # Test 1: Synthetic data (small)
    print("\n" + "="*70)
    print("TEST 1: Synthetic Data (Small)")
    print("="*70)

    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=3,
        n_classes=2,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results1 = run_benchmark(X_train, X_test, y_train, y_test, "Synthetic (1000x20)")
    print_results(results1)

    # Test 2: Breast Cancer (real dataset)
    print("\n" + "="*70)
    print("TEST 2: Breast Cancer Dataset")
    print("="*70)

    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    results2 = run_benchmark(X_train, X_test, y_train, y_test, "Breast Cancer")
    print_results(results2)

    # Test 3: Larger synthetic dataset
    print("\n" + "="*70)
    print("TEST 3: Synthetic Data (Large)")
    print("="*70)

    X, y = make_classification(
        n_samples=5000,
        n_features=50,
        n_informative=35,
        n_redundant=10,
        n_classes=2,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results3 = run_benchmark(X_train, X_test, y_train, y_test, "Synthetic (5000x50)")
    print_results(results3)

    # Overall summary
    print("\n" + "="*70)
    print("OVERALL SUMMARY")
    print("="*70)

    all_results = results1 + results2 + results3
    df_all = pd.DataFrame(all_results)

    # Average by model
    summary = df_all.groupby('model').agg({
        'accuracy': 'mean',
        'f1_score': 'mean',
        'total_time': 'mean'
    }).round(4)

    summary = summary.sort_values('accuracy', ascending=False)

    print("\nAverage Performance Across All Tests:")
    print(summary)

    print("\n" + "="*70)
    print("Recommendations:")
    print("="*70)
    print("""
    🎯 TabPFN advantages:
       - Zero hyperparameter tuning
       - Fast training on small-medium datasets
       - Strong out-of-box performance
       - In-context learning (no retraining needed)

    ⚡ When to use XGBoost/LightGBM instead:
       - Very large datasets (>10K rows)
       - Need for model interpretation (SHAP values)
       - Production systems with strict latency requirements
       - When you have time for hyperparameter tuning
    """)


if __name__ == "__main__":
    main()
