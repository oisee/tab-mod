#!/usr/bin/env python3
"""
TabPFN Testing Script
Supports both Cloud API and Local inference
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import time
import os
from pathlib import Path

# Detect available TabPFN versions
try:
    from tabpfn_client import TabPFNClassifier as TabPFNCloudClassifier
    CLOUD_AVAILABLE = True
except ImportError:
    CLOUD_AVAILABLE = False
    print("⚠️  tabpfn-client not installed. Cloud API unavailable.")
    print("   Install: pip install tabpfn-client")

try:
    from tabpfn import TabPFNClassifier as TabPFNLocalClassifier
    import torch
    LOCAL_AVAILABLE = True
    GPU_AVAILABLE = torch.cuda.is_available()
except ImportError:
    LOCAL_AVAILABLE = False
    GPU_AVAILABLE = False
    print("⚠️  tabpfn not installed. Local inference unavailable.")
    print("   Install: pip install tabpfn")


class TabPFNTester:
    """Unified tester for TabPFN (cloud and local)"""

    def __init__(self, mode='auto', api_key=None):
        """
        Initialize TabPFN tester

        Args:
            mode: 'cloud', 'local', or 'auto' (default)
            api_key: TabPFN Cloud API key (optional, reads from env)
        """
        self.mode = mode
        self.api_key = api_key or os.getenv('TABPFN_API_KEY')
        self.classifier = None

        # Auto-detect best available mode
        if mode == 'auto':
            if CLOUD_AVAILABLE and self.api_key:
                self.mode = 'cloud'
            elif LOCAL_AVAILABLE:
                self.mode = 'local'
            else:
                raise RuntimeError("No TabPFN version available!")

        self._init_classifier()

    def _init_classifier(self):
        """Initialize classifier based on mode"""
        if self.mode == 'cloud':
            if not CLOUD_AVAILABLE:
                raise RuntimeError("Cloud API not available. Install: pip install tabpfn-client")

            # Cloud API handles authentication automatically from env
            self.classifier = TabPFNCloudClassifier()
            print(f"✅ TabPFN Cloud API initialized")
            print(f"   Free tier: 5M cells/day")

        elif self.mode == 'local':
            if not LOCAL_AVAILABLE:
                raise RuntimeError("Local TabPFN not available. Install: pip install tabpfn")

            device = 'cuda' if GPU_AVAILABLE else 'cpu'
            self.classifier = TabPFNLocalClassifier(
                device=device,
                ensemble_size=8  # Balance between speed and accuracy
            )

            print(f"✅ TabPFN Local initialized")
            print(f"   Device: {device.upper()}")
            if GPU_AVAILABLE:
                print(f"   GPU: {torch.cuda.get_device_name(0)}")
                print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    def test_synthetic(self, n_samples=1000, n_features=20, n_classes=2):
        """Test on synthetic classification data"""
        print(f"\n{'='*60}")
        print(f"TEST: Synthetic Data ({n_samples} samples, {n_features} features)")
        print(f"{'='*60}")

        # Generate data
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=int(n_features * 0.7),
            n_redundant=int(n_features * 0.2),
            n_classes=n_classes,
            random_state=42
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        return self._run_test(X_train, X_test, y_train, y_test, "Synthetic")

    def test_real_dataset(self, dataset_name='breast_cancer'):
        """Test on real sklearn datasets"""
        print(f"\n{'='*60}")
        print(f"TEST: {dataset_name.replace('_', ' ').title()} Dataset")
        print(f"{'='*60}")

        if dataset_name == 'breast_cancer':
            data = load_breast_cancer()
        elif dataset_name == 'wine':
            data = load_wine()
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )

        return self._run_test(X_train, X_test, y_train, y_test, dataset_name)

    def test_custom_csv(self, csv_path, target_column, feature_columns=None):
        """Test on custom CSV file"""
        print(f"\n{'='*60}")
        print(f"TEST: Custom CSV - {Path(csv_path).name}")
        print(f"{'='*60}")

        df = pd.read_csv(csv_path)

        if feature_columns is None:
            feature_columns = [col for col in df.columns if col != target_column]

        X = df[feature_columns].values
        y = df[target_column].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        return self._run_test(X_train, X_test, y_train, y_test, "Custom CSV")

    def _run_test(self, X_train, X_test, y_train, y_test, dataset_name):
        """Run actual test and collect metrics"""

        # Data info
        print(f"\n📊 Dataset Info:")
        print(f"   Train samples: {len(X_train)}")
        print(f"   Test samples:  {len(X_test)}")
        print(f"   Features:      {X_train.shape[1]}")
        print(f"   Classes:       {len(np.unique(y_train))}")
        print(f"   Total cells:   {X_train.shape[0] * X_train.shape[1] + X_test.shape[0] * X_test.shape[1]:,}")

        # Training
        print(f"\n🚀 Training TabPFN ({self.mode})...")
        start_time = time.time()

        self.classifier.fit(X_train, y_train)

        train_time = time.time() - start_time

        # Prediction
        print(f"🔮 Predicting...")
        start_time = time.time()

        y_pred = self.classifier.predict(X_test)
        y_proba = self.classifier.predict_proba(X_test)

        pred_time = time.time() - start_time

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n{'='*60}")
        print(f"RESULTS")
        print(f"{'='*60}")
        print(f"⏱️  Training time:   {train_time:.3f}s")
        print(f"⏱️  Prediction time: {pred_time:.3f}s")
        print(f"🎯 Accuracy:        {accuracy:.4f} ({accuracy*100:.2f}%)")

        print(f"\n📈 Classification Report:")
        print(classification_report(y_test, y_pred))

        print(f"📊 Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        return {
            'dataset': dataset_name,
            'mode': self.mode,
            'accuracy': accuracy,
            'train_time': train_time,
            'pred_time': pred_time,
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_features': X_train.shape[1],
            'predictions': y_pred,
            'probabilities': y_proba
        }


def main():
    """Run comprehensive tests"""

    print("""
╔════════════════════════════════════════════════════════════╗
║           TabPFN Testing Suite                             ║
╚════════════════════════════════════════════════════════════╝
    """)

    # Check availability
    print("🔍 Checking TabPFN availability...\n")
    print(f"   Cloud API:  {'✅ Available' if CLOUD_AVAILABLE else '❌ Not installed'}")
    print(f"   Local CPU:  {'✅ Available' if LOCAL_AVAILABLE else '❌ Not installed'}")
    print(f"   Local GPU:  {'✅ Available' if GPU_AVAILABLE else '❌ Not available'}")

    if not CLOUD_AVAILABLE and not LOCAL_AVAILABLE:
        print("\n❌ No TabPFN version available!")
        print("\n📦 Install options:")
        print("   Cloud API:  pip install tabpfn-client")
        print("   Local:      pip install tabpfn")
        return

    # Initialize tester (auto-detect best mode)
    try:
        tester = TabPFNTester(mode='auto')
    except Exception as e:
        print(f"\n❌ Failed to initialize TabPFN: {e}")
        return

    # Run tests
    results = []

    # Test 1: Small synthetic dataset (quick test)
    try:
        result = tester.test_synthetic(n_samples=500, n_features=10, n_classes=2)
        results.append(result)
    except Exception as e:
        print(f"❌ Synthetic test failed: {e}")

    # Test 2: Breast Cancer dataset
    try:
        result = tester.test_real_dataset('breast_cancer')
        results.append(result)
    except Exception as e:
        print(f"❌ Breast cancer test failed: {e}")

    # Test 3: Wine dataset (multi-class)
    try:
        result = tester.test_real_dataset('wine')
        results.append(result)
    except Exception as e:
        print(f"❌ Wine test failed: {e}")

    # Summary
    if results:
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")

        df_results = pd.DataFrame(results)
        print(df_results[['dataset', 'mode', 'accuracy', 'train_time', 'pred_time']].to_string(index=False))

        avg_accuracy = df_results['accuracy'].mean()
        print(f"\n🎯 Average Accuracy: {avg_accuracy:.4f} ({avg_accuracy*100:.2f}%)")
        print(f"⏱️  Total Time: {df_results['train_time'].sum() + df_results['pred_time'].sum():.3f}s")


if __name__ == "__main__":
    main()
