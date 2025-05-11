# Group 10 – Predictive Maintenance Project Plan

**Course:** Machine Learning for Predictive Maintenance (DT8059)  
**Institution:** Halmstad University  
**Semester:** Spring 2025  

---

## 📄 Abstract

This project explores the development of machine learning models for predictive maintenance using the SCANIA Component X dataset. The goal is to classify degradation states of truck components based on time-to-event labels derived from sensor data. We implement sequential models and evaluate them using cost-sensitive metrics.

---

## 👥 Team Members

| Name              | Email                        |
|-------------------|------------------------------|
| Abdelhakim Mraihi | hakimmraihi1@gmail.com       |
| Valeriu Dimidov   | valdim25@student.hh.se       |

---

## 📦 Dataset

We use the **SCANIA Component X Dataset** introduced at the Industrial Challenge of IDA 2024. It contains:
- **Operational sensor readings** (time series)
- **Vehicle specifications** (categorical features)
- **Repair records** (used to compute time-to-failure)

Each truck is represented by a unique `vehicle_id` and is observed over time.

---

## 🧠 Problem Formulation

The predictive maintenance task is a **multiclass classification problem**. Each class corresponds to how close the component is to failure, defined by the Time-To-Event (TTE):

| Class | TTE Interval (steps before failure)  |
|-------|---------------------------------------|
| 0     | More than 48                         |
| 1     | 24 to 48                              |
| 2     | 12 to 24                              |
| 3     | 6 to 12                               |
| 4     | Within 6                              |

Due to imbalance, classes 1–3 were merged into a single **“Degrading”** class, reducing the task to 3 classes:
- 0 → Healthy  
- 1 → Degrading  
- 2 → Near failure

---

## 🔍 Candidate Methodologies

### 1. GRU-Based Sequence Modeling

- Inputs: last 10 time steps of sensor data per vehicle + specs  
- Architecture: GRU → Fully Connected Layer → Softmax  
- Advantage: Learns time-series degradation patterns

### 2. LSTM-Based Time Series Classification *(alternative)*

- Uses LSTM instead of GRU for sequence learning  
- Retains all temporal ordering without aggregation  
- Future work comparison

---

## 🧪 Experimental Setup

- **Environment:** Python 3.11, PyTorch, Google Colab  
- **Data Splits:** Official train/validation split  
- **Upsampling:** `resample()` used to balance minority classes  
- **Class Weights:** `compute_class_weight()` for loss balancing  
- **Loss Function:** Focal Loss with γ = 2.0  

### Hyperparameters

- Sequence length: 10  
- Hidden dimension: 128  
- Optimizer: Adam (lr = 0.001)  
- Batch size: 64  
- Epochs: 10  

---

## 📊 Evaluation

### 📈 Metrics

- Accuracy  
- Confusion Matrix  
- Precision / Recall / F1  
- Cost-Sensitive Evaluation (custom metric)

### 💸 Cost Matrix

| Actual \ Pred | 0   | 1   | 2   |
|---------------|-----|-----|-----|
| 0             | 0   | 9   | 10  |
| 1             | 300 | 0   | 8   |
| 2             | 500 | 300 | 0   |

### 🧮 Cost Computation

```python
def compute_cost(y_true, y_pred, cost_matrix):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return np.sum(cm * cost_matrix)
