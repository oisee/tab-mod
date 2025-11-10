#!/usr/bin/env python3
"""
Quick CUDA test - проверка TabPFN на GPU
"""

import torch
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time

print("""
╔═══════════════════════════════════════════╗
║   TabPFN CUDA Quick Test                  ║
╚═══════════════════════════════════════════╝
""")

# 1. Проверка CUDA
print("🔍 Checking CUDA availability...")
if not torch.cuda.is_available():
    print("❌ CUDA not available!")
    print("\n💡 Install PyTorch with CUDA:")
    print("   pip install torch --index-url https://download.pytorch.org/whl/cu118")
    exit(1)

print(f"✅ CUDA available: {torch.cuda.is_available()}")
print(f"   GPU: {torch.cuda.get_device_name(0)}")
print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print(f"   CUDA version: {torch.version.cuda}")

# 2. Import TabPFN
try:
    from tabpfn import TabPFNClassifier
    print("\n✅ TabPFN imported successfully")
except ImportError:
    print("\n❌ TabPFN not installed!")
    print("   pip install tabpfn")
    exit(1)

# 3. Генерация данных
print("\n📊 Generating test data...")
X, y = make_classification(
    n_samples=5000,
    n_features=30,
    n_informative=20,
    n_redundant=5,
    n_classes=2,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"   Train: {X_train.shape}")
print(f"   Test:  {X_test.shape}")

# 4. Test CUDA vs CPU
print("\n" + "="*50)
print("BENCHMARK: CUDA vs CPU")
print("="*50)

# CPU baseline
print("\n🖥️  Testing on CPU...")
clf_cpu = TabPFNClassifier(device='cpu', n_estimators=4)

start = time.time()
clf_cpu.fit(X_train, y_train)
train_time_cpu = time.time() - start

start = time.time()
y_pred_cpu = clf_cpu.predict(X_test)
pred_time_cpu = time.time() - start

acc_cpu = accuracy_score(y_test, y_pred_cpu)

print(f"   Accuracy: {acc_cpu:.4f}")
print(f"   Train:    {train_time_cpu:.3f}s")
print(f"   Predict:  {pred_time_cpu:.3f}s")
print(f"   Total:    {train_time_cpu + pred_time_cpu:.3f}s")

# CUDA
print("\n🎮 Testing on CUDA...")
clf_cuda = TabPFNClassifier(device='cuda', n_estimators=8)

# Warm up
_ = clf_cuda.fit(X_train[:100], y_train[:100])
torch.cuda.synchronize()

start = time.time()
clf_cuda.fit(X_train, y_train)
torch.cuda.synchronize()
train_time_cuda = time.time() - start

start = time.time()
y_pred_cuda = clf_cuda.predict(X_test)
torch.cuda.synchronize()
pred_time_cuda = time.time() - start

acc_cuda = accuracy_score(y_test, y_pred_cuda)

print(f"   Accuracy: {acc_cuda:.4f}")
print(f"   Train:    {train_time_cuda:.3f}s")
print(f"   Predict:  {pred_time_cuda:.3f}s")
print(f"   Total:    {train_time_cuda + pred_time_cuda:.3f}s")

# Speedup
total_cpu = train_time_cpu + pred_time_cpu
total_cuda = train_time_cuda + pred_time_cuda
speedup = total_cpu / total_cuda

print("\n" + "="*50)
print("RESULTS")
print("="*50)
print(f"🚀 CUDA Speedup: {speedup:.1f}x faster than CPU")
print(f"   CPU:  {total_cpu:.3f}s")
print(f"   CUDA: {total_cuda:.3f}s")
print(f"   Saved: {total_cpu - total_cuda:.3f}s ({(1 - total_cuda/total_cpu)*100:.1f}% faster)")

if acc_cuda >= acc_cpu - 0.01:
    print(f"\n✅ Accuracy maintained: {acc_cuda:.4f}")
else:
    print(f"\n⚠️  Accuracy difference: CPU {acc_cpu:.4f} vs CUDA {acc_cuda:.4f}")

# VRAM usage
print(f"\n💾 VRAM usage:")
print(f"   Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
print(f"   Reserved:  {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")

print("\n" + "="*50)
print("✅ Test completed successfully!")
print("="*50)

print("\n📚 Next steps:")
print("   1. Run full comparison: python compare_cloud_vs_local.py")
print("   2. Test on your data: see README.md")
print("   3. Benchmark vs XGBoost: python benchmark_comparison.py")
