# 🧠 Autism Spectrum Disorder (ASD) Prediction using Machine Learning

A supervised machine learning project designed to predict Autism Spectrum Disorder (ASD) using behavioral and screening data. This project demonstrates end-to-end ML workflow including data preprocessing, imbalance handling, model training, hyperparameter tuning, and evaluation.

---

## 🚀 Project Highlights

* Built an end-to-end classification pipeline for healthcare prediction
* Handled class imbalance using **SMOTE**
* Applied feature encoding and preprocessing techniques
* Trained and compared multiple ML models
* Performed hyperparameter tuning using **RandomizedSearchCV**
* Evaluated models using standard classification metrics
* Serialized final model for deployment readiness

---

## 🛠️ Tech Stack

**Languages & Libraries**

* Python
* NumPy
* Pandas
* Scikit-learn
* XGBoost
* Imbalanced-learn (SMOTE)
* Matplotlib & Seaborn
* Pickle

---

## 📊 Machine Learning Approach

### Data Preprocessing

* Cleaned and inspected structured healthcare dataset
* Encoded categorical features using `LabelEncoder`
* Balanced dataset using **SMOTE** to improve model fairness and performance

### Models Implemented

* Decision Tree Classifier
* Random Forest Classifier
* XGBoost Classifier

### Hyperparameter Optimization

* Used `RandomizedSearchCV` to improve model performance and generalization

### Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

---

## 📈 Key Outcomes

* Successfully handled imbalanced classification problem
* Improved predictive performance through tuning
* Built a deployable model artifact (`model.pkl`)
* Demonstrated understanding of healthcare ML pipeline

---

## 🧪 How to Run

```bash
git clone https://github.com/your-username/autism-prediction-ml.git
cd autism-prediction-ml
pip install -r requirements.txt
jupyter notebook
```

Run the notebook:

```
Autism_Preidiction_using_machine_Learning.ipynb
```

---

## 💡 Future Improvements

* Add cross-validation comparison dashboard
* Integrate SHAP for model interpretability
* Deploy using FastAPI or Streamlit
* Convert notebook into modular production-ready scripts

---

## 🎯 Why This Project Matters

Early autism detection can significantly improve intervention outcomes. This project demonstrates the application of machine learning in healthcare prediction problems while showcasing practical skills in:

* Data preprocessing
* Imbalanced classification handling
* Model evaluation
* Optimization
* Deployment preparation

