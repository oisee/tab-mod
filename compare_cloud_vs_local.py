#!/usr/bin/env python3
"""
Сравнение TabPFN: Cloud API vs Local (CPU/GPU)
"""

import sys
import os
import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Import both versions
try:
    from tabpfn_client import TabPFNClassifier as TabPFNCloud
    import tabpfn_client
    CLOUD_AVAILABLE = True
except ImportError:
    CLOUD_AVAILABLE = False
    print("⚠️  tabpfn-client not available")

try:
    from tabpfn import TabPFNClassifier as TabPFNLocal
    import torch
    LOCAL_AVAILABLE = True

    # Detect GPU: CUDA (NVIDIA) or MPS (Apple Silicon)
    # NOTE: MPS is disabled by default due to poor performance with TabPFN
    # Set ENABLE_MPS=1 environment variable to enable MPS testing
    ENABLE_MPS = os.getenv('ENABLE_MPS', '0') == '1'

    if torch.cuda.is_available():
        GPU_AVAILABLE = True
        GPU_TYPE = 'cuda'
        GPU_NAME = torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available() and ENABLE_MPS:
        GPU_AVAILABLE = True
        GPU_TYPE = 'mps'
        GPU_NAME = 'Apple M-series GPU (Metal)'
    elif torch.backends.mps.is_available() and not ENABLE_MPS:
        # MPS available but disabled
        GPU_AVAILABLE = False
        GPU_TYPE = 'mps'
        GPU_NAME = 'Apple M-series GPU (Metal) - DISABLED'
    else:
        GPU_AVAILABLE = False
        GPU_TYPE = 'cpu'
        GPU_NAME = 'CPU only'
except ImportError:
    LOCAL_AVAILABLE = False
    GPU_AVAILABLE = False
    GPU_TYPE = 'cpu'
    GPU_NAME = 'N/A'
    print("⚠️  tabpfn (local) not available")

print("""
╔═══════════════════════════════════════════════════════════╗
║   TabPFN Benchmark: Cloud API vs Local                    ║
╚═══════════════════════════════════════════════════════════╝
""")

# System info
print("🖥️  System Information:")
print(f"   Cloud API:    {'✅ Available' if CLOUD_AVAILABLE else '❌ Not available'}")
print(f"   Local (CPU):  {'✅ Available' if LOCAL_AVAILABLE else '❌ Not available'}")
print(f"   Local (GPU):  {'✅ Available' if GPU_AVAILABLE else '❌ Not available'}")

if GPU_AVAILABLE:
    print(f"\n🎮 GPU Information:")
    print(f"   Type:         {GPU_TYPE.upper()}")
    print(f"   Device:       {GPU_NAME}")
    if GPU_TYPE == 'cuda':
        print(f"   VRAM:         {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"   CUDA version: {torch.version.cuda}")
    elif GPU_TYPE == 'mps':
        print(f"   Backend:      Metal Performance Shaders")
        print(f"   PyTorch:      {torch.__version__}")
elif LOCAL_AVAILABLE:
    print(f"\n💻 Running on CPU only")
    if GPU_TYPE == 'mps':
        print(f"   Note: MPS available but disabled (poor TabPFN performance)")
        print(f"   To enable: ENABLE_MPS=1 python compare_cloud_vs_local.py")
    else:
        print(f"   Note: No GPU detected")

if not CLOUD_AVAILABLE and not LOCAL_AVAILABLE:
    print("\n❌ No TabPFN version available!")
    sys.exit(1)

# Setup access token for cloud API
if CLOUD_AVAILABLE:
    access_token = os.getenv('TABPFN_API_KEY')
    if access_token:
        try:
            tabpfn_client.set_access_token(access_token)
            print("\n🔑 Cloud API: Authenticated")
        except Exception as e:
            print(f"\n⚠️  Cloud API: Authentication failed ({e})")
            CLOUD_AVAILABLE = False
    else:
        print("\n⚠️  Cloud API: No TABPFN_API_KEY set, skipping cloud tests")
        CLOUD_AVAILABLE = False


def benchmark_model(clf, X_train, X_test, y_train, y_test, name):
    """Run benchmark on a single configuration"""

    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"{'='*60}")

    try:
        # Training
        print("   Training...", end=' ', flush=True)
        start = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - start
        print(f"✓ ({train_time:.3f}s)")

        # Prediction
        print("   Predicting...", end=' ', flush=True)
        start = time.time()
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)
        pred_time = time.time() - start
        print(f"✓ ({pred_time:.3f}s)")

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        print(f"\n   📊 Results:")
        print(f"      Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"      F1 Score:  {f1:.4f}")
        print(f"      Train:     {train_time:.3f}s")
        print(f"      Predict:   {pred_time:.3f}s")
        print(f"      Total:     {train_time + pred_time:.3f}s")

        return {
            'name': name,
            'accuracy': accuracy,
            'f1_score': f1,
            'train_time': train_time,
            'pred_time': pred_time,
            'total_time': train_time + pred_time,
            'success': True
        }

    except Exception as e:
        print(f"\n   ❌ Failed: {e}")
        return {
            'name': name,
            'success': False,
            'error': str(e)
        }


def run_comparison(n_samples=1000, n_features=20):
    """Run comparison across different configurations"""

    print(f"\n{'='*60}")
    print(f"Dataset: {n_samples} samples × {n_features} features")
    print(f"{'='*60}")

    # Generate data
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=int(n_features * 0.7),
        n_redundant=int(n_features * 0.2),
        n_classes=2,
        random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"   Train: {X_train.shape}")
    print(f"   Test:  {X_test.shape}")
    print(f"   Total cells: {(X_train.shape[0] + X_test.shape[0]) * X_train.shape[1]:,}")

    results = []

    # 1. Cloud API
    if CLOUD_AVAILABLE:
        clf = TabPFNCloud()
        result = benchmark_model(clf, X_train, X_test, y_train, y_test, "Cloud API")
        results.append(result)

    # 2. Local CPU
    if LOCAL_AVAILABLE:
        clf = TabPFNLocal(device='cpu', n_estimators=4)
        result = benchmark_model(clf, X_train, X_test, y_train, y_test, "Local (CPU)")
        results.append(result)

    # 3. Local GPU (if available)
    if GPU_AVAILABLE:
        gpu_name = f"Local (GPU - {GPU_TYPE.upper()})"
        clf = TabPFNLocal(device=GPU_TYPE, n_estimators=8)
        result = benchmark_model(clf, X_train, X_test, y_train, y_test, gpu_name)
        results.append(result)

    return results


# Run benchmarks on different dataset sizes
all_results = []

# Test 1: Small dataset
print("\n" + "="*60)
print("TEST 1: Small Dataset (1K samples)")
print("="*60)
results = run_comparison(n_samples=1000, n_features=20)
all_results.extend(results)

# Test 2: Medium dataset
print("\n" + "="*60)
print("TEST 2: Medium Dataset (5K samples)")
print("="*60)
results = run_comparison(n_samples=5000, n_features=30)
all_results.extend(results)

# Test 3: Large dataset (only if GPU available, otherwise too slow)
if GPU_AVAILABLE or CLOUD_AVAILABLE:
    print("\n" + "="*60)
    print("TEST 3: Large Dataset (10K samples)")
    print("="*60)
    results = run_comparison(n_samples=10000, n_features=50)
    all_results.extend(results)

# Summary
print("\n" + "="*60)
print("SUMMARY")
print("="*60)

successful_results = [r for r in all_results if r.get('success', False)]

if successful_results:
    df = pd.DataFrame(successful_results)

    # Group by configuration
    summary = df.groupby('name').agg({
        'accuracy': 'mean',
        'f1_score': 'mean',
        'train_time': 'mean',
        'pred_time': 'mean',
        'total_time': 'mean'
    }).round(4)

    print("\n📊 Average Performance:")
    print(summary.to_string())

    # Winner analysis
    print("\n🏆 Winners:")

    # Best accuracy
    best_acc_idx = df['accuracy'].idxmax()
    best_acc = df.loc[best_acc_idx]
    print(f"   Accuracy:  {best_acc['name']} ({best_acc['accuracy']:.4f})")

    # Fastest
    fastest_idx = df['total_time'].idxmin()
    fastest = df.loc[fastest_idx]
    print(f"   Speed:     {fastest['name']} ({fastest['total_time']:.3f}s)")

    # Best balance (accuracy/time ratio)
    df['score'] = df['accuracy'] / (df['total_time'] + 0.1)  # Add small epsilon
    best_balance_idx = df['score'].idxmax()
    best_balance = df.loc[best_balance_idx]
    print(f"   Balance:   {best_balance['name']} (score: {best_balance['score']:.3f})")

print("\n" + "="*60)
print("RECOMMENDATIONS")
print("="*60)

print("""
🎯 When to use each:

Cloud API:
  ✅ No local GPU available
  ✅ Quick experimentation
  ✅ Don't want to install local models (~1GB+)
  ✅ Up to 100M cells/day free tier
  ⚠️  Requires internet connection
  ⚠️  Data sent to remote server

Local CPU:
  ✅ Offline inference needed
  ✅ Data privacy requirements
  ✅ Small datasets (<1K rows)
  ⚠️  Slower than GPU (2-10x)
  ⚠️  Large model download (~1GB)

Local GPU (RTX 4060Ti):
  ✅ Best performance (5-10x speedup)
  ✅ Offline + private
  ✅ Large datasets (>5K rows)
  ✅ Production deployment
  ✅ Batch processing
  ⚠️  Requires CUDA setup
  ⚠️  VRAM usage (~2-4GB)
""")

print("\n💡 For your RTX 4060Ti (16GB VRAM):")
print("   - Perfect for TabPFN local inference")
print("   - Can handle datasets up to ~50K rows")
print("   - 5-10x faster than CPU")
print("   - Full privacy + offline operation")

print("\n📚 Next steps:")
print("   1. Test on your SAP data")
print("   2. Run full benchmark: python benchmark_comparison.py")
print("   3. Build production API with FastAPI")
