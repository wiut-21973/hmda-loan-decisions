import time

import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from utils import build_preprocessor, load_bundle, load_data

st.set_page_config(page_title="Model Training", page_icon="⚙️", layout="wide")
st.title("3. Train a model")
st.markdown("Choose an algorithm and its hyperparameters, then train it on the training set and evaluate it on "
            "the validation set. The split (70/15/15, stratified, `random_state=42`) and the preprocessing are "
            "the same as in the notebook. A smaller training sample makes training faster.")

data = load_data()
bundle = load_bundle()
features = bundle["features"]

# ---------------- settings
st.sidebar.header("Settings")
algorithm = st.sidebar.selectbox("Algorithm", ["Logistic Regression", "Decision Tree", "Random Forest",
                                               "XGBoost", "KNN", "Naive Bayes"])
sample_size = st.sidebar.slider("Training sample size", 5_000, 72_000, 30_000, step=5_000)

if algorithm == "Logistic Regression":
    c = st.sidebar.select_slider("C (inverse regularisation)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
    balanced = st.sidebar.checkbox("class_weight = balanced", value=True)
    model = LogisticRegression(C=c, max_iter=1000, class_weight="balanced" if balanced else None)
elif algorithm == "Decision Tree":
    depth = st.sidebar.slider("max_depth", 2, 30, 8)
    leaf = st.sidebar.slider("min_samples_leaf", 1, 200, 20)
    balanced = st.sidebar.checkbox("class_weight = balanced", value=True)
    model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf,
                                   class_weight="balanced" if balanced else None, random_state=42)
elif algorithm == "Random Forest":
    trees = st.sidebar.slider("n_estimators", 50, 400, 150, step=50)
    depth = st.sidebar.slider("max_depth", 2, 40, 20)
    leaf = st.sidebar.slider("min_samples_leaf", 1, 50, 5)
    balanced = st.sidebar.checkbox("class_weight = balanced", value=True)
    model = RandomForestClassifier(n_estimators=trees, max_depth=depth, min_samples_leaf=leaf,
                                   class_weight="balanced" if balanced else None, n_jobs=-1, random_state=42)
elif algorithm == "XGBoost":
    trees = st.sidebar.slider("n_estimators", 50, 600, 300, step=50)
    depth = st.sidebar.slider("max_depth", 2, 10, 5)
    lr = st.sidebar.select_slider("learning_rate", [0.01, 0.05, 0.1, 0.2, 0.3], value=0.1)
    balanced = st.sidebar.checkbox("scale_pos_weight (imbalance)", value=True)
    model = XGBClassifier(n_estimators=trees, max_depth=depth, learning_rate=lr, subsample=0.8,
                          colsample_bytree=0.8, eval_metric="auc", random_state=42, n_jobs=-1)
elif algorithm == "KNN":
    k = st.sidebar.slider("n_neighbors (k)", 1, 151, 51, step=2)
    weights = st.sidebar.radio("weights", ["uniform", "distance"])
    model = KNeighborsClassifier(n_neighbors=k, weights=weights)
    balanced = False
else:
    smoothing = st.sidebar.select_slider("var_smoothing", [1e-9, 1e-6, 1e-3, 1e-1], value=1e-9)
    model = GaussianNB(var_smoothing=smoothing)
    balanced = False

threshold = st.sidebar.slider("Decision threshold", 0.05, 0.95, 0.5, step=0.01)

# ---------------- same split as the notebook
X = data[features]
y = data["denied"]
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.15 / 0.85,
                                                  stratify=y_temp, random_state=42)
if sample_size < len(X_train):
    X_train, _, y_train, _ = train_test_split(X_train, y_train, train_size=sample_size,
                                              stratify=y_train, random_state=42)
X_train, X_val = X_train.copy(), X_val.copy()
for col, (low, high) in bundle["caps"].items():
    X_train[col] = X_train[col].clip(low, high)
    X_val[col] = X_val[col].clip(low, high)

if algorithm == "XGBoost" and balanced:
    model.set_params(scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum())

if st.button("Train model", type="primary"):
    pipe = Pipeline([("prep", build_preprocessor(bundle["numeric_features"], bundle["binary_features"],
                                                 bundle["categorical_features"])),
                     ("model", model)])
    with st.spinner("Training..."):
        start = time.time()
        pipe.fit(X_train, y_train)
        seconds = time.time() - start
        prob_train = pipe.predict_proba(X_train)[:, 1]
        prob = pipe.predict_proba(X_val)[:, 1]
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()

    st.success(f"{algorithm} trained on {len(X_train):,} applications in {seconds:.1f} seconds.")
    c = st.columns(6)
    c[0].metric("Validation ROC-AUC", f"{roc_auc_score(y_val, prob):.3f}")
    c[1].metric("Train ROC-AUC", f"{roc_auc_score(y_train, prob_train):.3f}",
                help="Much higher than validation = overfitting")
    c[2].metric("Recall (TPR)", f"{recall_score(y_val, pred):.3f}")
    c[3].metric("Precision", f"{precision_score(y_val, pred, zero_division=0):.3f}")
    c[4].metric("F1", f"{f1_score(y_val, pred):.3f}")
    c[5].metric("Specificity (TNR)", f"{tn / (tn + fp):.3f}")
    st.caption(f"Accuracy {accuracy_score(y_val, pred):.3f} (always predicting 'approved' would give "
               f"{1 - y_val.mean():.3f}).")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_val, pred), display_labels=["Approved", "Denied"]).plot(
        ax=axes[0], cmap="Blues", values_format=",")
    axes[0].set_title(f"Confusion matrix (threshold {threshold})")
    RocCurveDisplay.from_predictions(y_val, prob, ax=axes[1], name=algorithm)
    axes[1].plot([0, 1], [0, 1], "--", color="grey")
    axes[1].set_title("ROC curve (validation set)")
    st.pyplot(fig)
else:
    st.info("Set the hyperparameters in the sidebar and press **Train model**.")
