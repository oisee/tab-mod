# TabPFN & Tabular Foundation Models - Тестирование и Benchmarks

Практическое исследование tabular foundation models для задач классификации.

## 🎯 Что это?

Это тестовый проект для изучения **foundation models для табличных данных** - нового класса моделей машинного обучения, которые используют **in-context learning** (как ChatGPT, но для таблиц!).

### Основная фишка
В отличие от традиционных ML моделей (XGBoost, Random Forest), tabular foundation models:
- ✅ **Не требуют обучения** на каждом новом датасете
- ✅ **Zero hyperparameter tuning**
- ✅ **Высокая точность out-of-box** (95-99%)
- ✅ **In-context learning** - просто `fit()` и `predict()`

---

## 📊 Протестированные модели

### 1. **TabPFN v2.5** ⭐ (Победитель!)
**Источник:** Prior Labs / University of Freiburg
**Доступ:** Cloud API + Local inference

**Результаты:**
- ✅ **Accuracy:** 96-99% на всех тестах
- ✅ **Скорость (Cloud API):** 3-12s на 1K-10K rows
- ✅ **Простота:** Установка за 30 секунд
- ⚠️ **Ограничения:** Max 10K rows

**Когда использовать:**
- Данных < 10K строк
- Нужна максимальная точность
- Нет времени на hyperparameter tuning
- Быстрое прототипирование

### 2. **TabICL**
**Источник:** SODA-INRIA (ICML 2025)
**Доступ:** PyPI (`pip install tabicl`)

**Результаты:**
- ✅ **Accuracy:** 98-99% (сравнимо с TabPFN)
- ❌ **Скорость на CPU:** ОЧЕНЬ медленно (4200s на 5K rows vs 4s у TabPFN)
- ⚠️ **Требует:** GPU для нормальной скорости

**Когда использовать:**
- Данных > 50K rows
- **Есть CUDA GPU**
- Нужна масштабируемость до 500K rows

### 3. **XGBoost / LightGBM / CatBoost** (baseline)
**Классические gradient boosting модели**

**Результаты:**
- ✅ **Accuracy:** 92-95% (требует tuning для 97%+)
- ✅ **Скорость:** Очень быстро (0.1-0.5s)
- ❌ **Требует:** Hyperparameter tuning

**Когда использовать:**
- Production с миллионами строк
- Нужна интерпретируемость (SHAP values)
- Есть время на оптимизацию

---

## 🚀 Quick Start

### Вариант 1: TabPFN Cloud API (рекомендуется)

```bash
# Установка
pip install tabpfn-client scikit-learn

# Тест за 30 секунд
python quick_test.py
```

**Не требует:**
- ❌ API ключа (работает на free tier)
- ❌ GPU
- ❌ Больших зависимостей

### Вариант 2: TabPFN Local (CPU)

```bash
pip install tabpfn

# Требует HuggingFace auth
huggingface-cli login
# Accept terms: https://huggingface.co/Prior-Labs/tabpfn_2_5

python quick_test.py
```

### Вариант 3: TabPFN Local (CUDA) - для RTX 4060Ti

См. [CUDA_SETUP.md](CUDA_SETUP.md)

---

## 📁 Структура проекта

```
tab-mod/
├── README.md                        # Этот файл
├── CONTEXT.md                       # Контекст и TODO
├── CUDA_SETUP.md                    # Инструкция для GPU setup
│
├── quick_test.py                    # ⚡ Quick test (30 sec)
├── quick_test_with_token.py         # ⚡ С явным API ключом
├── quick_test_cuda.py               # 🎮 CUDA test
│
├── test_tabpfn.py                   # 📊 Полный тест TabPFN
├── compare_cloud_vs_local.py        # ⚖️ Cloud vs Local vs GPU
│
├── benchmark_comparison.py          # 🏆 TabPFN vs XGBoost/LightGBM/CatBoost
├── benchmark_tabpfn_vs_tabicl.py    # 🔥 TabPFN vs TabICL
│
├── use_case_invoice_anomaly.py      # 📄 Real use case: Invoice fraud detection
│
├── requirements.txt                 # 📦 Dependencies
├── .env.example                     # 🔑 Пример конфига
└── .gitignore
```

---

## 🔬 Результаты экспериментов

### Benchmark 1: TabPFN Cloud vs Local (M2 Mac)

| Setup | Dataset | Accuracy | Time | Комментарий |
|-------|---------|----------|------|-------------|
| **Cloud API** | 1K × 20 | 96.0% | 5.7s | ✅ Отлично |
| **Cloud API** | 5K × 30 | 98.3% | 6.8s | ✅ Отлично |
| **Cloud API** | 10K × 50 | 99.3% | 12.5s | ✅ Отлично |
| **Local CPU** | 1K × 20 | 95.5% | 9.4s | ✅ OK |
| **Local CPU** | 5K × 30 | - | - | ❌ Заблокировано (>1K limit) |
| **Local MPS** | 1K × 20 | 51.5% | 304s | ❌ НЕ РАБОТАЕТ |

**Вывод:**
- ✅ Cloud API - лучший выбор для разработки
- ⚠️ MPS (Apple Silicon) не поддерживается
- ✅ Local CPU - только для маленьких датасетов

### Benchmark 2: TabPFN vs Gradient Boosting

| Model | Avg Accuracy | Avg Time | Hyperparameter Tuning |
|-------|--------------|----------|----------------------|
| **TabPFN** | **98.25%** | 3.17s | ❌ Не требуется |
| CatBoost | 95.23% | 0.19s | ✅ Требуется |
| LightGBM | 95.10% | 0.13s | ✅ Требуется |
| XGBoost | 94.20% | 0.11s | ✅ Требуется |
| Random Forest | 94.20% | 0.15s | ✅ Требуется |

**Вывод:**
- 🏆 TabPFN побеждает по точности с отрывом 3%
- ⚡ Gradient boosting быстрее, но требует настройки
- 💡 TabPFN - best choice для быстрых экспериментов

### Benchmark 3: TabPFN vs TabICL

| Model | 1K rows | 5K rows | Комментарий |
|-------|---------|---------|-------------|
| **TabPFN** | 97.5% (6.6s) | **99.3% (4.4s)** | ✅ Быстро и точно |
| TabICL | **98.0%** (13.4s) | 98.9% (**4194s!**) | ❌ Медленно на CPU |

**Вывод:**
- TabICL **в 950 раз медленнее** на CPU!
- TabICL требует GPU для нормальной работы
- TabPFN универсальнее

---

## ⚠️ Известные проблемы

### 1. MPS (Apple Silicon M1/M2/M3) НЕ РАБОТАЕТ

**Проблема:** PyTorch MPS backend не оптимизирован для TabPFN.

**Симптомы:**
- Accuracy 51% (вместо 95%+)
- Скорость в 28x медленнее CPU
- Numerical instability

**Решение:**
- ✅ Используй **Cloud API**
- ✅ Или **Local CPU** для маленьких датасетов
- ✅ Для GPU используй **CUDA** (NVIDIA)

**Почему:**
- MPS missing operations (scaled_dot_product_attention)
- No FlashAttention equivalent
- Memory regressions

### 2. TabICL медленный на CPU

**Проблема:** Column-then-row attention не оптимизирован для CPU.

**Решение:** Используй TabPFN на CPU, TabICL только на GPU.

### 3. TabPFN Local ограничение 10K rows

**Проблема:** Quadratic complexity attention mechanism.

**Решение:**
- Для >10K rows используй Cloud API
- Или gradient boosting (XGBoost/LightGBM)

---

## 💡 Практические рекомендации

### Для разработки (M2 Mac):
```python
# TabPFN Cloud API - лучший выбор
from tabpfn_client import TabPFNClassifier

clf = TabPFNClassifier()
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
```

### Для production (RTX 4060Ti с CUDA):
```python
# TabPFN Local с GPU
from tabpfn import TabPFNClassifier

clf = TabPFNClassifier(
    device='cuda',
    n_estimators=8
)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
```

### Для больших данных (>10K rows):
```python
# XGBoost - проверенное решение
import xgboost as xgb

model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1
)
model.fit(X_train, y_train)
```

---

## 💼 Реальный Use Case: Invoice Anomaly Detection

### Запуск демо:
```bash
python use_case_invoice_anomaly.py
```

### Сценарий:
Детект подозрительных инвойсов для предотвращения BEC-атак и фрода в SAP.

### Результаты:
- **Dataset:** 5,000 invoices (85% normal, 15% suspicious)
- **Accuracy:** 100% 🎯
- **Precision:** 100% (zero false positives)
- **Recall:** 100% (zero missed fraud cases!)
- **Runtime:** 5.25s (training + prediction)
- **Business Impact:** $0 fraud loss, only 187 manual reviews needed

### Features используемые:
- Amount deviation from vendor average
- Bank account changes
- Email domain mismatches
- Urgency keywords (social engineering)
- Weekend submissions
- Approval bypasses
- Payment term changes
- Duplicate risk scores
- Vendor country risk

### Вывод:
TabPFN идеально подходит для таких задач - высокая точность без настройки, быстрый inference, naturally handles imbalanced data.

---

## 🎯 Другие Use Cases для ERP/SAP

Потенциальные применения в контексте SAP:

### 1. **Sanctions Screening (BIS)** 🚨
Предсказание риска санкционных связей контрагента
- Features: name similarity, country risk, ownership chain, transaction patterns
- Target: `requires_enhanced_due_diligence`

### 2. **VAT Fraud Detection** 💰
Детект карусельных схем НДС
- Features: chain length, markup variance, cross-border hops, tax haven count
- Target: `fraud_confirmed`

### 3. **Invoice Anomaly Detection** 📄
Детект подозрительных счетов (BEC attacks)
- Features: amount deviation, supplier risk, bank account changes, urgency flags
- Target: `requires_review`

### 4. **MDG Duplicate Detection** 🔍
Умный поиск дубликатов мастер-данных
- Features: name similarity, address overlap, transaction patterns
- Target: `is_duplicate`

### 5. **Supplier Risk Scoring** 🏭
Предсказание рисков срыва поставок
- Features: financial health, delivery history, geopolitical risk
- Target: `supply_disruption_risk`

---

## 📚 Следующие шаги

### Для тестирования на CUDA:
1. Следуй [CUDA_SETUP.md](CUDA_SETUP.md)
2. Запусти `python quick_test_cuda.py`
3. Ожидаемый speedup: **5-10x vs CPU**

### Для production:
1. Создай FastAPI сервер
2. Настрой мониторинг (Prometheus)
3. Добавь A/B testing
4. Сравни с XGBoost на твоих данных

### Для SAP use cases:
1. Собери реальные метрики
2. Создай labeled dataset
3. Протестируй TabPFN
4. Сравни с rule-based системой

---

## 🔗 Ссылки

### TabPFN
- **Paper:** [TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second](https://arxiv.org/abs/2207.01848)
- **GitHub:** https://github.com/PriorLabs/TabPFN
- **Cloud API:** https://priorlabs.ai
- **Hugging Face:** https://huggingface.co/Prior-Labs/TabPFN-v2-clf

### TabICL
- **Paper:** [TabICL: A Tabular Foundation Model for In-Context Learning on Large Data](https://arxiv.org/abs/2502.05564)
- **GitHub:** https://github.com/soda-inria/tabicl
- **PyPI:** `pip install tabicl`

### Другие ресурсы
- **MLX (Apple Silicon):** https://github.com/ml-explore/mlx
- **TALENT Benchmark:** Тестовые датасеты для tabular ML
- **AutoGluon:** AutoML framework с foundation models support

---

## 📝 Авторы и благодарности

Проект создан для исследования tabular foundation models.

**Протестировано на:**
- MacBook Air M2 (разработка, Cloud API)
- Планируется: RTX 4060Ti 16GB (production, CUDA)

**Dependencies:**
- `tabpfn-client` - Cloud API
- `tabpfn` - Local inference
- `tabicl` - Alternative foundation model
- `xgboost`, `lightgbm`, `catboost` - Baselines
- `scikit-learn` - ML utilities

---

## ⚖️ License

Этот проект использует:
- **TabPFN:** Apache 2.0
- **TabICL:** MIT
- **Код проекта:** Educational purposes

**Note:** TabPFN model weights могут иметь ограничения для коммерческого использования. Проверяй лицензию при production deployment.

---

## 🐛 Troubleshooting

### "CUDA not available" на Windows/Linux
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### "Model not found" при local inference
```bash
huggingface-cli login
# Прими условия на https://huggingface.co/Prior-Labs/tabpfn_2_5
```

### TabICL слишком медленный
- Используй GPU (CUDA)
- Или переключись на TabPFN

### MPS не работает на M2
- Это известная проблема
- Используй Cloud API или CPU

---

**Last updated:** 2025-11-10
**Status:** Experimental / Research
