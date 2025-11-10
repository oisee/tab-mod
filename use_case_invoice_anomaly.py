#!/usr/bin/env python3
"""
📄 Use Case: Invoice Anomaly Detection for SAP/ERP

Detect suspicious invoices that may indicate:
- BEC (Business Email Compromise) attacks
- Fraudulent vendors
- Data entry errors
- Policy violations

This is a realistic example of TabPFN applied to ERP analytics.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
import os
warnings.filterwarnings('ignore')

# Import TabPFN (Cloud API preferred for ease of use)
try:
    from tabpfn_client import TabPFNClassifier
    import tabpfn_client
    TABPFN_AVAILABLE = True

    # Setup auth if available
    access_token = os.getenv('TABPFN_API_KEY')
    if access_token:
        try:
            tabpfn_client.set_access_token(access_token)
        except Exception as e:
            print(f"⚠️  TabPFN auth warning: {e}")
except ImportError:
    print("❌ TabPFN not installed. Install: pip install tabpfn-client")
    exit(1)


def generate_invoice_dataset(n_samples=5000, anomaly_rate=0.15, random_state=42):
    """
    Generate synthetic invoice data mimicking real SAP/ERP patterns

    Features:
    - amount_deviation: Invoice amount vs historical average for vendor
    - payment_term_changed: Payment terms different from usual
    - bank_account_changed: Bank account changed recently
    - first_time_vendor: New vendor (no history)
    - weekend_submission: Invoice submitted on weekend
    - urgent_keywords: Contains urgency flags ("URGENT", "IMMEDIATE")
    - amount_round: Amount is suspiciously round (e.g., exactly $10,000)
    - email_domain_mismatch: Sender email domain doesn't match vendor domain
    - approval_bypassed: Normal approval workflow was bypassed
    - duplicate_risk: Similar invoice exists in system
    - vendor_country_risk: Vendor in high-risk jurisdiction
    - amount_size: Log of invoice amount

    Target:
    - 0: Normal invoice (auto-approve)
    - 1: Suspicious (requires manual review)
    """

    np.random.seed(random_state)

    # Normal invoices (85%)
    n_normal = int(n_samples * (1 - anomaly_rate))
    normal_data = {
        'amount_deviation': np.random.normal(0, 0.3, n_normal),  # Close to historical avg
        'payment_term_changed': np.random.binomial(1, 0.05, n_normal),  # Rarely changed
        'bank_account_changed': np.random.binomial(1, 0.02, n_normal),  # Very rare
        'first_time_vendor': np.random.binomial(1, 0.10, n_normal),  # 10% new vendors
        'weekend_submission': np.random.binomial(1, 0.15, n_normal),  # Some weekend work
        'urgent_keywords': np.random.binomial(1, 0.05, n_normal),  # Rarely urgent
        'amount_round': np.random.binomial(1, 0.10, n_normal),  # Some round amounts
        'email_domain_mismatch': np.random.binomial(1, 0.03, n_normal),  # Rare mismatch
        'approval_bypassed': np.random.binomial(1, 0.02, n_normal),  # Very rare
        'duplicate_risk': np.random.beta(2, 8, n_normal),  # Low similarity scores
        'vendor_country_risk': np.random.beta(2, 5, n_normal),  # Mostly low-risk countries
        'amount_size': np.random.lognormal(8, 2, n_normal),  # Log-normal distribution
        'days_since_last_invoice': np.random.exponential(30, n_normal),  # Regular cadence
        'invoice_complexity': np.random.poisson(3, n_normal),  # Number of line items
        'requires_review': np.zeros(n_normal, dtype=int)
    }

    # Anomalous invoices (15%)
    n_anomaly = n_samples - n_normal
    anomaly_data = {
        'amount_deviation': np.random.normal(2.5, 1.5, n_anomaly),  # Much higher than usual
        'payment_term_changed': np.random.binomial(1, 0.40, n_anomaly),  # Often changed
        'bank_account_changed': np.random.binomial(1, 0.35, n_anomaly),  # Red flag!
        'first_time_vendor': np.random.binomial(1, 0.50, n_anomaly),  # Many new vendors
        'weekend_submission': np.random.binomial(1, 0.45, n_anomaly),  # Unusual timing
        'urgent_keywords': np.random.binomial(1, 0.60, n_anomaly),  # Social engineering
        'amount_round': np.random.binomial(1, 0.55, n_anomaly),  # Suspiciously round
        'email_domain_mismatch': np.random.binomial(1, 0.40, n_anomaly),  # BEC indicator
        'approval_bypassed': np.random.binomial(1, 0.30, n_anomaly),  # Circumventing controls
        'duplicate_risk': np.random.beta(5, 2, n_anomaly),  # High similarity
        'vendor_country_risk': np.random.beta(5, 2, n_anomaly),  # High-risk jurisdictions
        'amount_size': np.random.lognormal(10, 1.5, n_anomaly),  # Larger amounts
        'days_since_last_invoice': np.random.exponential(90, n_anomaly),  # Irregular
        'invoice_complexity': np.random.poisson(1, n_anomaly),  # Simple (1-2 lines)
        'requires_review': np.ones(n_anomaly, dtype=int)
    }

    # Combine and shuffle
    df_normal = pd.DataFrame(normal_data)
    df_anomaly = pd.DataFrame(anomaly_data)
    df = pd.concat([df_normal, df_anomaly], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return df


def print_dataset_summary(df):
    """Print dataset statistics"""
    print("\n" + "="*70)
    print("DATASET SUMMARY")
    print("="*70)
    print(f"\nTotal invoices: {len(df):,}")
    print(f"Normal invoices: {(df['requires_review'] == 0).sum():,} ({(df['requires_review'] == 0).mean()*100:.1f}%)")
    print(f"Suspicious invoices: {(df['requires_review'] == 1).sum():,} ({(df['requires_review'] == 1).mean()*100:.1f}%)")

    print("\n" + "-"*70)
    print("Feature Statistics (Mean):")
    print("-"*70)

    features = [col for col in df.columns if col != 'requires_review']
    comparison = pd.DataFrame({
        'Feature': features,
        'Normal': [df[df['requires_review']==0][col].mean() for col in features],
        'Suspicious': [df[df['requires_review']==1][col].mean() for col in features]
    })

    for _, row in comparison.iterrows():
        print(f"{row['Feature']:<30} Normal: {row['Normal']:>6.3f}  |  Suspicious: {row['Suspicious']:>6.3f}")


def evaluate_model(y_true, y_pred, model_name="Model"):
    """Comprehensive model evaluation"""
    print("\n" + "="*70)
    print(f"EVALUATION: {model_name}")
    print("="*70)

    # Metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"\n{'Metric':<20} {'Score':<10} {'Interpretation'}")
    print("-"*70)
    print(f"{'Accuracy':<20} {accuracy:>6.2%}    Overall correctness")
    print(f"{'Precision':<20} {precision:>6.2%}    Of flagged invoices, % truly suspicious")
    print(f"{'Recall':<20} {recall:>6.2%}    Of suspicious invoices, % caught")
    print(f"{'F1 Score':<20} {f1:>6.2%}    Harmonic mean of precision/recall")

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    print("\n" + "-"*70)
    print("Confusion Matrix:")
    print("-"*70)
    print(f"True Negatives (TN):  {tn:>5,}  ✅ Correctly approved normal invoices")
    print(f"False Positives (FP): {fp:>5,}  ⚠️  Normal invoices flagged for review")
    print(f"False Negatives (FN): {fn:>5,}  ❌ Suspicious invoices auto-approved (BAD!)")
    print(f"True Positives (TP):  {tp:>5,}  ✅ Correctly flagged suspicious invoices")

    # Business impact
    print("\n" + "-"*70)
    print("Business Impact:")
    print("-"*70)

    # Cost assumptions
    cost_manual_review = 10  # $10 per manual review
    cost_fraud = 5000  # $5,000 average fraud loss

    total_reviews = fp + tp
    cost_reviews = total_reviews * cost_manual_review
    cost_missed_fraud = fn * cost_fraud
    total_cost = cost_reviews + cost_missed_fraud

    print(f"Manual reviews required: {total_reviews:,} invoices")
    print(f"Cost of reviews: ${cost_reviews:,.2f} (@${cost_manual_review}/review)")
    print(f"Missed fraud cases: {fn:,} (CRITICAL!)")
    print(f"Estimated fraud loss: ${cost_missed_fraud:,.2f} (@${cost_fraud:,.2f}/fraud)")
    print(f"\n💰 Total Cost: ${total_cost:,.2f}")

    if fn == 0:
        print("\n🎯 Perfect fraud detection - no suspicious invoices missed!")
    elif fn <= 5:
        print(f"\n✅ Excellent - only {fn} suspicious invoices missed")
    else:
        print(f"\n⚠️  Warning - {fn} suspicious invoices would be auto-approved!")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
        'total_cost': total_cost
    }


def main():
    """Run invoice anomaly detection use case"""

    print("""
╔══════════════════════════════════════════════════════════════════╗
║   Use Case: Invoice Anomaly Detection with TabPFN               ║
║   Scenario: SAP/ERP Business Email Compromise Detection         ║
╚══════════════════════════════════════════════════════════════════╝
    """)

    # 1. Generate synthetic invoice data
    print("\n📊 Generating synthetic invoice dataset...")
    df = generate_invoice_dataset(n_samples=5000, anomaly_rate=0.15, random_state=42)
    print_dataset_summary(df)

    # 2. Prepare features and target
    print("\n🔧 Preparing train/test split...")
    X = df.drop('requires_review', axis=1)
    y = df['requires_review']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print(f"Training set: {len(X_train):,} invoices ({(y_train==1).sum():,} suspicious)")
    print(f"Test set:     {len(X_test):,} invoices ({(y_test==1).sum():,} suspicious)")

    # 3. Train TabPFN
    print("\n🚀 Training TabPFN classifier...")
    print("(No hyperparameter tuning needed - that's the point!)")

    import time
    start = time.time()

    clf = TabPFNClassifier()
    clf.fit(X_train, y_train)

    train_time = time.time() - start
    print(f"✅ Training completed in {train_time:.2f}s")

    # 4. Make predictions
    print("\n🔮 Making predictions on test set...")
    start = time.time()
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    pred_time = time.time() - start

    print(f"✅ Predictions completed in {pred_time:.2f}s")
    print(f"Total time: {train_time + pred_time:.2f}s")

    # 5. Evaluate results
    results = evaluate_model(y_test, y_pred, "TabPFN Invoice Anomaly Detector")

    # 6. Show example predictions
    print("\n" + "="*70)
    print("SAMPLE PREDICTIONS (High-Risk Invoices)")
    print("="*70)

    # Get high-risk predictions
    test_df = X_test.copy()
    test_df['true_label'] = y_test.values
    test_df['predicted_label'] = y_pred
    test_df['fraud_probability'] = y_proba[:, 1]

    high_risk = test_df[test_df['fraud_probability'] > 0.8].head(10)

    if len(high_risk) > 0:
        print(f"\nTop {len(high_risk)} invoices flagged as high-risk (>80% probability):\n")
        for idx, row in high_risk.iterrows():
            true_status = "SUSPICIOUS" if row['true_label'] == 1 else "NORMAL"
            pred_status = "FLAGGED" if row['predicted_label'] == 1 else "APPROVED"
            correct = "✅" if row['true_label'] == row['predicted_label'] else "❌"

            print(f"Invoice #{idx} {correct}")
            print(f"  Risk Score: {row['fraud_probability']:.1%}")
            print(f"  Prediction: {pred_status} | True Status: {true_status}")
            print(f"  Amount Deviation: {row['amount_deviation']:.2f}σ")
            print(f"  Bank Changed: {'Yes' if row['bank_account_changed'] else 'No'}")
            print(f"  Email Mismatch: {'Yes' if row['email_domain_mismatch'] else 'No'}")
            print(f"  Urgent Keywords: {'Yes' if row['urgent_keywords'] else 'No'}")
            print()

    # 7. Key insights
    print("="*70)
    print("KEY INSIGHTS")
    print("="*70)

    print("""
🎯 Why TabPFN Works Well for This Use Case:

1. **Small Dataset Size**: Only 5,000 invoices (TabPFN sweet spot: <10K)
   - Traditional ML would need more data for good generalization
   - TabPFN leverages pre-training on similar classification tasks

2. **Imbalanced Classes**: 85% normal, 15% suspicious
   - TabPFN handles class imbalance naturally
   - No need for SMOTE or class weights

3. **Mixed Feature Types**: Binary, continuous, counts
   - TabPFN works with heterogeneous features out-of-box
   - No feature engineering or scaling needed

4. **High Stakes**: Missing fraud is very expensive
   - High recall is critical (catch all suspicious invoices)
   - TabPFN achieves this without manual tuning

5. **Rapid Deployment**: Zero configuration
   - Production-ready in minutes, not days
   - No hyperparameter tuning = no overfitting risk

🏢 Production Deployment Recommendations:

✅ Use TabPFN for:
   - Initial prototype and proof-of-concept
   - Small to medium invoice volumes (<10K/day)
   - Rapid response to new fraud patterns
   - Explainability via SHAP (future enhancement)

⚠️  Consider Alternatives if:
   - Invoice volume >10K/day → Use XGBoost/LightGBM
   - Need online learning → Use streaming ML
   - Strict latency requirements (<100ms) → Use simpler model

💡 Next Steps for Production:
   1. Integrate with SAP BAPI/OData for real-time scoring
   2. Add human-in-the-loop feedback for continuous improvement
   3. Monitor model drift and retrain periodically
   4. A/B test against rule-based system
   5. Add SHAP values for auditor explanations
    """)

    print("\n" + "="*70)
    print(f"✅ Use case demonstration completed!")
    print("="*70)

    return results


if __name__ == "__main__":
    if not TABPFN_AVAILABLE:
        print("\n❌ TabPFN not available. Install with:")
        print("   pip install tabpfn-client")
        print("\nOptionally set API key:")
        print("   export TABPFN_API_KEY='your_token_here'")
    else:
        results = main()
