import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)

from utils import load_bundle, load_results

st.set_page_config(page_title="Model Evaluation", page_icon="📊", layout="wide")
st.title("4. Model evaluation dashboard")

tuning, validation, test, predictions = load_results()
bundle = load_bundle()
models = [m for m in test.index if m in predictions.columns]

st.markdown(f"Four algorithms were tuned with 5-fold stratified cross-validation (ROC-AUC) on the training set, "
            f"compared on the validation set, and evaluated **once** on the test set "
            f"({len(predictions):,} applications). Final model: **{bundle['model_name']}**.")

# ---------------- headline metrics of the final model
final = test.loc[bundle["model_name"]]
c = st.columns(5)
c[0].metric("ROC-AUC", f"{final['ROC-AUC']:.3f}")
c[1].metric("Recall (TPR)", f"{final['recall (TPR)']:.3f}")
c[2].metric("Precision", f"{final['precision']:.3f}")
c[3].metric("F1", f"{final['F1']:.3f}")
c[4].metric("Specificity (TNR)", f"{final['specificity (TNR)']:.3f}")

tab1, tab2, tab3, tab4 = st.tabs(["Model comparison", "ROC and PR curves", "Threshold explorer", "Fairness check"])

# ---------------- comparison
with tab1:
    st.subheader("Test set results (threshold chosen on the validation set)")
    st.dataframe(test.style.format(precision=3).highlight_max(axis=0, color="#c8e6c9",
                                                              subset=test.columns.drop("threshold")))
    metric_options = ["ROC-AUC", "PR-AUC", "F1", "G-mean", "recall (TPR)", "precision", "specificity (TNR)",
                      "accuracy"]
    metric = st.selectbox("Metric to compare", [m for m in metric_options if m in test.columns])
    st.bar_chart(test[metric].sort_values(), horizontal=True)
    with st.expander("Hyperparameter tuning results (cross-validation on the training set)"):
        st.dataframe(tuning)
    with st.expander("Validation set results"):
        st.dataframe(validation.style.format(precision=3))

# ---------------- ROC
with tab2:
    chosen = st.multiselect("Models", models, default=models)
    y_all = predictions["denied"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for name in chosen:
        fpr, tpr, _ = roc_curve(y_all, predictions[name])
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_all, predictions[name]):.3f})")
        prec, rec, _ = precision_recall_curve(y_all, predictions[name])
        axes[1].plot(rec, prec, label=f"{name} (PR-AUC {average_precision_score(y_all, predictions[name]):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", label="Random")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate (recall)")
    axes[0].set_title("ROC curves")
    axes[0].legend(loc="lower right")
    axes[1].axhline(y_all.mean(), linestyle="--", color="grey", label=f"No skill ({y_all.mean():.3f})")
    axes[1].set_xlabel("Recall (share of denied applications found)")
    axes[1].set_ylabel("Precision (share of flags that are correct)")
    axes[1].set_title("Precision-recall curves")
    axes[1].legend(loc="upper right")
    st.pyplot(fig)
    st.caption("The precision-recall curve focuses on the minority class (denied), which is the class this tool "
               "is built to find; a model with no skill would score the share of denied applications (~0.15).")

# ---------------- threshold
with tab3:
    left, right = st.columns([1, 2])
    name = left.selectbox("Model", models, index=models.index(bundle["model_name"]))
    default_t = float(test.loc[name, "threshold"])
    t = left.slider("Decision threshold", 0.05, 0.95, default_t, step=0.01,
                    help="Applications with a predicted probability of denial above the threshold are flagged.")
    y_true = predictions["denied"]
    pred = (predictions[name] >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    left.metric("Recall", f"{recall:.3f}")
    left.metric("Precision", f"{precision:.3f}")
    left.metric("F1", f"{f1:.3f}")
    left.metric("Flagged applications", f"{pred.mean() * 100:.1f}%")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_true, pred), display_labels=["Approved", "Denied"]).plot(
        ax=ax, cmap="Blues", values_format=",")
    ax.set_title(f"{name}, threshold {t:.2f}")
    right.pyplot(fig)
    right.markdown(f"- **False negatives ({fn:,})**: denied applications not flagged.\n"
                   f"- **False positives ({fp:,})**: approved applications flagged for an extra check.\n\n"
                   "A lower threshold catches more denials (recall up) but flags more good applicants "
                   "(precision down).")

# ---------------- fairness
with tab4:
    st.markdown("Race and sex were **not** model inputs. The table shows, for the chosen model and threshold, "
                "how often each group is flagged and how often **approved** applicants are wrongly flagged "
                "(false positive rate).")
    group_col = st.radio("Group by", ["derived_race", "derived_sex"], horizontal=True)
    rows = []
    for g, part in predictions.groupby(group_col):
        if len(part) < 100:
            continue
        p = (part[name] >= t).astype(int)
        cm = confusion_matrix(part["denied"], p, labels=[0, 1]).ravel()
        g_tn, g_fp, g_fn, g_tp = cm
        rows.append({"group": g, "applications": len(part), "actual denied %": part["denied"].mean() * 100,
                     "flagged %": p.mean() * 100,
                     "recall %": g_tp / (g_tp + g_fn) * 100 if g_tp + g_fn else np.nan,
                     "false positive rate %": g_fp / (g_fp + g_tn) * 100 if g_fp + g_tn else np.nan})
    st.dataframe(pd.DataFrame(rows).set_index("group").round(1))
    st.caption(f"Model: {name}, threshold {t:.2f}. Groups with fewer than 100 test applications are hidden.")
