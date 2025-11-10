#!/usr/bin/env python3
"""
QUICK TEST - TabPFN с явным access token
Запускается без интерактивной авторизации через браузер
"""

import sys
import os

# Проверка tabpfn-client
try:
    from tabpfn_client import TabPFNClassifier
    import tabpfn_client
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
║   TabPFN Quick Test - with Access Token   ║
╚═══════════════════════════════════════════╝
""")

# Установить access token явно (non-interactive)
access_token = os.getenv('TABPFN_API_KEY')

if not access_token:
    print("❌ TABPFN_API_KEY not set!")
    print("\n💡 Set it with:")
    print("   export TABPFN_API_KEY='your_token_here'")
    sys.exit(1)

print("🔑 Setting access token...")
try:
    tabpfn_client.set_access_token(access_token)
    print("✅ Access token set successfully")
except Exception as e:
    print(f"❌ Failed to set access token: {e}")
    print("\n💡 Alternative: Let TabPFN handle authentication automatically")
    print("   Remove the token setting and use browser auth")

# Генерация тестовых данных
print("\n📊 Generating test data (1000 samples, 20 features)...")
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
print("   (Using authenticated access)")

clf = TabPFNClassifier()

# Training
print("\n   Training...", end=' ', flush=True)
start = time.time()
try:
    clf.fit(X_train, y_train)
    train_time = time.time() - start
    print(f"✓ ({train_time:.3f}s)")
except Exception as e:
    print(f"\n❌ Training failed: {e}")
    sys.exit(1)

# Prediction
print("   Predicting...", end=' ', flush=True)
start = time.time()
try:
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    pred_time = time.time() - start
    print(f"✓ ({pred_time:.3f}s)")
except Exception as e:
    print(f"\n❌ Prediction failed: {e}")
    sys.exit(1)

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
