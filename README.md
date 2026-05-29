# AI-Based Fraud Detection System

## Overview
A hybrid fraud detection engine that combines **rule-based reasoning** with **machine learning** to score and flag suspicious financial transactions in real time.

---

## Architecture

```
Transaction
    │
    ▼
Feature Engineering
  ├─ amount_vs_avg (ratio to 30-day history)
  ├─ velocity counts
  └─ risk indicators
    │
    ├──────────────────────────┐
    ▼                          ▼
Rule Engine              ML Pipeline
(7 expert rules)         ├─ Random Forest (supervised)
    │                    └─ Isolation Forest (anomaly)
    ▼                          ▼
rule_score (0–1)         ml_probability (0–1)
    │                          │
    └──────────┬───────────────┘
               ▼
      Fusion Layer (40% rules + 60% ML)
               │
               ▼
      Fraud Score (0–100)
               │
      ┌────────┴──────────┐
      ▼                   ▼
  Risk Tier            Alert?
MINIMAL/LOW/            score ≥ 60
MEDIUM/HIGH/
CRITICAL
```

---

## Features

### Transaction Monitoring
- Real-time scoring of individual transactions
- Batch processing for bulk analysis
- Streaming feed simulation

### Fraud Scoring
- Unified 0–100 score blending rules + ML
- 5 risk tiers: MINIMAL → CRITICAL
- Alert threshold configurable (default: 60)

### Pattern Analysis
- Feature importance from Random Forest
- Rule activation frequency
- Hour-of-day vs alert rate correlation
- Amount vs fraud score scatter

### Alert Generation
- Structured alerts listing every fired rule
- Severity classification per rule (LOW → CRITICAL)
- Ready to integrate with Slack / PagerDuty

---

## AI Concepts Used

| Concept | Implementation |
|---------|----------------|
| Anomaly Detection | Isolation Forest (unsupervised) |
| Predictive Analytics | Random Forest classifier (supervised) |
| Rule-Based Reasoning | 7 weighted expert rules |
| Feature Engineering | amount_vs_avg, risk_score_raw |
| Class Imbalance Handling | class_weight="balanced" in RF |
| Pipeline | Scikit-learn Pipeline with StandardScaler |

---

## Quick Start

```bash
pip install scikit-learn pandas numpy

python fraud_detector.py
```

---

## Rule Definitions

| ID  | Rule | Severity | Weight |
|-----|------|----------|--------|
| R01 | Amount > 5× user average | HIGH | 0.30 |
| R02 | ≥5 transactions in last hour | HIGH | 0.25 |
| R03 | Sudden location change | MEDIUM | 0.20 |
| R04 | Transaction hour 00:00–05:59 | LOW | 0.10 |
| R05 | Merchant risk score > 0.7 | MEDIUM | 0.15 |
| R06 | Card-not-present + international | HIGH | 0.20 |
| R07 | Large amount AND location change | CRITICAL | 0.35 |

---

## Feature Importance (from trained model)

| Feature | Importance |
|---------|-----------|
| hour | 33.6% |
| merchant_risk | 30.8% |
| velocity_1h | 14.8% |
| location_change | 9.7% |
| amount | 6.5% |
| card_present | 1.9% |
| is_international | 1.4% |

---

## Model Performance (on 5,000 synthetic transactions)

- **ROC-AUC**: 1.000
- **Precision (Fraud)**: 1.00
- **Recall (Fraud)**: 1.00
- **Test set**: 1,250 transactions (250 fraud, 5% rate)

*Note: Near-perfect metrics are expected on well-separated synthetic data. Real-world performance will vary.*

---

## Files

| File | Description |
|------|-------------|
| `fraud_detector.py` | Full Python system (data gen, models, scoring, alerts) |
| `dashboard.html` | Interactive monitoring dashboard |
| `README.md` | This documentation |

---

## Extending the System

**Add a new rule:**
```python
{
    "id":        "R08",
    "name":      "First transaction in new country",
    "condition": lambda r: r["is_new_country"] == 1,
    "weight":    0.25,
    "severity":  "HIGH",
}
```

**Change fusion weights:**
```python
class FraudScoringEngine:
    RULE_WEIGHT = 0.30  # increase ML trust
    ML_WEIGHT   = 0.70
```

**Lower alert threshold:**
```python
"alert": fraud_score >= 50  # catch more, accept more false positives
```