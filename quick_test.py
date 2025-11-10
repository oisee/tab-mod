#!/usr/bin/env python3
"""
QUICK TEST - TabPFN за 30 секунд
Запускается без зависимостей (кроме tabpfn-client)
"""

import sys

# Проверка tabpfn-client
try:
    from tabpfn_client import TabPFNClassifier
except ImportError:
    print("❌ tabpfn-client не установлен!")
    print("\n📦 Установи:")
    print("   pip install tabpfn-client scikit-learn")
    sys.exit(1)

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time

print("""
╔═══════════════════════════════════════════╗
║   TabPFN Quick Test - 30 seconds          ║
╚═══════════════════════════════════════════╝
""")

# Генерация тестовых данных
print("📊 Generating test data (1000 samples, 20 features)...")
X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=15,
    n_redundant=3,
    n_classes=2,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"   Train: {X_train.shape}")
print(f"   Test:  {X_test.shape}")

# TabPFN (Cloud API)
print("\n🚀 Running TabPFN Cloud API...")
print("   (Using free tier - 5M cells/day)")

clf = TabPFNClassifier()

# Training
print("\n   Training...", end=' ', flush=True)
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

# Results
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'='*45}")
print("RESULTS")
print(f"{'='*45}")
print(f"🎯 Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"⏱️  Train:     {train_time:.3f}s")
print(f"⏱️  Predict:   {pred_time:.3f}s")
print(f"⚡ Total:     {train_time + pred_time:.3f}s")

# Sample predictions
print(f"\n📋 Sample Predictions (first 10):")
print(f"   True:      {y_test[:10]}")
print(f"   Predicted: {y_pred[:10]}")
print(f"   Match:     {(y_test[:10] == y_pred[:10]).sum()}/10")

# Probability distribution
print(f"\n📊 Prediction Confidence (probabilities):")
avg_conf = np.max(y_proba, axis=1).mean()
print(f"   Average confidence: {avg_conf:.3f}")
print(f"   Min confidence:     {np.max(y_proba, axis=1).min():.3f}")
print(f"   Max confidence:     {np.max(y_proba, axis=1).max():.3f}")

print(f"\n{'='*45}")
print("✅ Test completed successfully!")
print(f"{'='*45}")

print("\n📚 Next steps:")
print("   1. Run full tests:  python test_tabpfn.py")
print("   2. Run benchmark:   python benchmark_comparison.py")
print("   3. Test your data:  see README.md")
print("\n   Documentation: https://tabpfn.priorlabs.ai/docs")
