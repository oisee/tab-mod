#!/usr/bin/env python3
"""
🔥 Foundation Models Battle: TabPFN vs TabICL
Сравнение двух лучших in-context learning моделей для табличных данных
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import time
import warnings
import os
warnings.filterwarnings('ignore')

# Import TabPFN
try:
    from tabpfn_client import TabPFNClassifier as TabPFN
    import tabpfn_client
    TABPFN_AVAILABLE = True
    TABPFN_TYPE = "Cloud API"

    # Setup auth
    access_token = os.getenv('TABPFN_API_KEY')
    if access_token:
        try:
            tabpfn_client.set_access_token(access_token)
        except Exception as e:
            print(f"⚠️  TabPFN auth warning: {e}")
except ImportError:
    TABPFN_AVAILABLE = False
    TABPFN_TYPE = "N/A"

# Import TabICL
try:
    from tabicl import TabICLClassifier as TabICL
    TABICL_AVAILABLE = True
except ImportError:
    TABICL_AVAILABLE = False
    print("⚠️  TabICL not available. Install: pip install tabicl")


def benchmark_model(model, X_train, X_test, y_train, y_test, model_name):
    """Benchmark a single model"""

    print(f"Testing {model_name}...", end=' ', flush=True)

    try:
        # Training
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        # Prediction
        start = time.time()
        y_pred = model.predict(X_test)
        pred_time = time.time() - start

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        print(f"✓ Acc: {accuracy:.4f}, Time: {train_time + pred_time:.2f}s")

        return {
            'model': model_name,
            'accuracy': accuracy,
            'f1_score': f1,
            'train_time': train_time,
            'pred_time': pred_time,
            'total_time': train_time + pred_time,
            'success': True
        }

    except Exception as e:
        print(f"❌ Failed: {str(e)[:50]}")
        return {
            'model': model_name,
            'success': False,
            'error': str(e)
        }


def run_benchmark(X_train, X_test, y_train, y_test, dataset_name):
    """Run benchmark on both models"""

    print(f"\n{'='*70}")
    print(f"BENCHMARK: {dataset_name}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"{'='*70}\n")

    results = []

    # TabPFN
    if TABPFN_AVAILABLE:
        try:
            model = TabPFN()
            result = benchmark_model(model, X_train, X_test, y_train, y_test, "TabPFN (Cloud)")
            results.append(result)
        except Exception as e:
            print(f"TabPFN failed: {e}")

    # TabICL
    if TABICL_AVAILABLE:
        try:
            model = TabICL()
            result = benchmark_model(model, X_train, X_test, y_train, y_test, "TabICL")
            results.append(result)
        except Exception as e:
            print(f"TabICL failed: {e}")

    return results


def print_results(results, title=""):
    """Print formatted results"""

    if not results:
        return

    successful = [r for r in results if r.get('success', False)]
    if not successful:
        print("No successful results")
        return

    df = pd.DataFrame(successful)
    df = df.sort_values('accuracy', ascending=False)

    print(f"\n{'='*70}")
    print(f"RESULTS: {title}")
    print(f"{'='*70}")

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


def main():
    """Run comprehensive benchmark"""

    print("""
╔═══════════════════════════════════════════════════════════════╗
║   Foundation Models Battle: TabPFN vs TabICL                  ║
╚═══════════════════════════════════════════════════════════════╝
    """)

    print("Available models:")
    print(f"  TabPFN:  {'✅ ' + TABPFN_TYPE if TABPFN_AVAILABLE else '❌'}")
    print(f"  TabICL:  {'✅' if TABICL_AVAILABLE else '❌'}")

    if not TABPFN_AVAILABLE and not TABICL_AVAILABLE:
        print("\n❌ No models available!")
        return

    all_results = []

    # Test 1: Small dataset (1K rows)
    print("\n" + "="*70)
    print("TEST 1: Small Dataset (1K rows × 20 features)")
    print("="*70)

    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_classes=2,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results = run_benchmark(X_train, X_test, y_train, y_test, "Synthetic (1K×20)")
    print_results(results, "Small Dataset")
    all_results.extend(results)

    # Test 2: Medium dataset (5K rows)
    print("\n" + "="*70)
    print("TEST 2: Medium Dataset (5K rows × 30 features)")
    print("="*70)

    X, y = make_classification(
        n_samples=5000,
        n_features=30,
        n_informative=20,
        n_classes=2,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results = run_benchmark(X_train, X_test, y_train, y_test, "Synthetic (5K×30)")
    print_results(results, "Medium Dataset")
    all_results.extend(results)

    # Test 3: Large dataset (20K rows) - TabICL's sweet spot!
    print("\n" + "="*70)
    print("TEST 3: Large Dataset (20K rows × 50 features)")
    print("="*70)

    X, y = make_classification(
        n_samples=20000,
        n_features=50,
        n_informative=35,
        n_classes=2,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results = run_benchmark(X_train, X_test, y_train, y_test, "Synthetic (20K×50)")
    print_results(results, "Large Dataset")
    all_results.extend(results)

    # Test 4: Real dataset - Breast Cancer
    print("\n" + "="*70)
    print("TEST 4: Real Dataset - Breast Cancer")
    print("="*70)

    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    results = run_benchmark(X_train, X_test, y_train, y_test, "Breast Cancer")
    print_results(results, "Breast Cancer")
    all_results.extend(results)

    # Overall Summary
    successful = [r for r in all_results if r.get('success', False)]
    if successful:
        print("\n" + "="*70)
        print("OVERALL SUMMARY")
        print("="*70)

        df = pd.DataFrame(successful)
        summary = df.groupby('model').agg({
            'accuracy': 'mean',
            'f1_score': 'mean',
            'total_time': 'mean'
        }).round(4)
        summary = summary.sort_values('accuracy', ascending=False)

        print("\nAverage Performance Across All Tests:")
        print(summary)

        print("\n" + "="*70)
        print("KEY INSIGHTS")
        print("="*70)

        print("""
🎯 TabPFN Strengths:
   - State-of-art accuracy on small datasets (<10K rows)
   - Zero configuration needed
   - Cloud API - no local GPU required
   - Best for: Quick experiments, proof-of-concepts

⚡ TabICL Strengths:
   - Scales to 500K rows (50x more than TabPFN!)
   - Faster on large datasets (>10K rows)
   - Column-then-row attention (memory efficient)
   - Best for: Large-scale production, big data

💡 When to use each:
   < 5K rows:    TabPFN (better accuracy)
   5K-50K rows:  TabICL (faster, scalable)
   > 50K rows:   TabICL (only option)

🔮 Production recommendation:
   Use TabPFN for prototyping, TabICL for scaling
        """)


if __name__ == "__main__":
    main()
