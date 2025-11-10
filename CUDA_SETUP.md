# TabPFN на CUDA (RTX 4060Ti)

## 🎮 Подготовка

### 1. Установи CUDA Toolkit

Проверь версию CUDA:
```bash
nvidia-smi
```

Установи PyTorch с CUDA 11.8 (или 12.1):
```bash
# CUDA 11.8 (рекомендуется)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Или CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Проверь GPU доступность

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"}')"
```

Ожидаемый output:
```
CUDA available: True
GPU: NVIDIA GeForce RTX 4060 Ti
```

### 3. Установи TabPFN

```bash
pip install tabpfn
```

### 4. HuggingFace Auth

```bash
huggingface-cli login
# Введи токен
```

Зайди на https://huggingface.co/Prior-Labs/tabpfn_2_5 и прими условия.

---

## 🧪 Запуск тестов

### Quick Test (30 сек):

```bash
python quick_test_cuda.py
```

### Full Benchmark (Cloud vs Local CUDA):

```bash
TABPFN_API_KEY="твой_ключ" python compare_cloud_vs_local.py
```

### Benchmark против других моделей:

```bash
TABPFN_API_KEY="твой_ключ" python benchmark_comparison_cuda.py
```

---

## 📊 Ожидаемые результаты

На RTX 4060Ti (16GB VRAM):

| Dataset Size | Cloud API | Local CUDA | Speedup |
|--------------|-----------|------------|---------|
| 1K × 20 | ~5s | **~1s** | 5x |
| 5K × 30 | ~7s | **~1.5s** | 5x |
| 10K × 50 | ~12s | **~2s** | 6x |
| 50K × 100 | ~60s | **~10s** | 6x |

**Accuracy:** 95-99% на всех размерах

**VRAM usage:**
- Small datasets (<5K): ~2GB
- Medium (5-20K): ~4GB
- Large (20-50K): ~8GB

Твоя карта (16GB) - **идеальна** для TabPFN! 🎉

---

## 🔧 Troubleshooting

### Out of Memory (OOM)

Уменьши `n_estimators`:
```python
clf = TabPFNClassifier(device='cuda', n_estimators=4)  # default: 8
```

### Медленнее чем ожидалось

Проверь что CUDA действительно используется:
```python
import torch
print(torch.cuda.is_available())
print(torch.version.cuda)
```

### Model не скачивается

```bash
# Установи токен через переменную окружения
export HF_TOKEN="твой_huggingface_token"
python compare_cloud_vs_local.py
```

---

## 💡 Production Setup

Для production используй **Local CUDA**:
- ✅ Полная приватность данных
- ✅ Offline работа
- ✅ 5-10x быстрее Cloud API
- ✅ No rate limits
- ✅ Batch processing

```python
from tabpfn import TabPFNClassifier
import torch

# Проверка
assert torch.cuda.is_available(), "CUDA not available!"

# Создание классификатора
clf = TabPFNClassifier(
    device='cuda',
    n_estimators=8,  # Можно увеличить до 16 для лучшей точности
)

# Использование
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)
```

---

## 📚 Далее

После успешного теста на CUDA:
1. Создай FastAPI сервер для production
2. Протестируй на реальных SAP данных
3. Сравни с XGBoost/LightGBM на больших датасетах
4. Настрой мониторинг VRAM/GPU usage
