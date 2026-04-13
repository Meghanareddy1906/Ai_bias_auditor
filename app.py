import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.postprocessing import ThresholdOptimizer

import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="AI Bias Auditor", page_icon="⚖️", layout="wide")

st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #2d3250;
    }
    .stButton > button {
        background-color: #4A90D9;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px;
        font-weight: bold;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #357ABD;
    }
    div[data-testid="stSidebar"] {
        background-color: #161b2e;
    }
</style>
""", unsafe_allow_html=True)

st.title("AI Bias Auditor")
st.subheader("Automated Detection, Tracing & Mitigation of Bias in ML Models")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""
    <div style='background-color:#1e2130; border-radius:10px; padding:15px; border: 1px solid #2d3250;'>
        <h4 style='margin-top:0;'>📊 4 Fairness Metrics</h4>
        <span>DPD, DI, EOD, PPD</span>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown("""
    <div style='background-color:#1e2130; border-radius:10px; padding:15px; border: 1px solid #2d3250;'>
        <h4 style='margin-top:0;'>🛠️ 3 Mitigation Strategies</h4>
        <span>Pre / In / Post Processing</span>
    </div>
    """, unsafe_allow_html=True)
with c3:
    st.markdown("""
    <div style='background-color:#1e2130; border-radius:10px; padding:15px; border: 1px solid #2d3250;'>
        <h4 style='margin-top:0;'>🔍 SHAP Root-Cause Analysis</h4>
        <span>Proxy feature detection</span>
    </div>
    """, unsafe_allow_html=True)

st.write("")

with st.sidebar:
    st.title("AI Bias Auditor")
    st.write("Upload a dataset to detect, trace, and mitigate bias in ML models")
    st.divider()
    
    uploaded_file = st.file_uploader("📁 Upload CSV", type=['csv'])
    
    if uploaded_file is not None:
        @st.cache_data
        def load_data(f):
            return pd.read_csv(f)
            
        df = load_data(uploaded_file)
        st.dataframe(df.head(5))
        st.divider()
        
        target_col = st.selectbox("🎯 Select Target Column", df.columns)
        sensitive_col = st.selectbox("👤 Select Sensitive Attribute", df.columns)
        model_name = st.selectbox("🤖 Select Model", ["Logistic Regression", "Random Forest", "MLP"])
        st.divider()
        run_audit = st.button("🚀 Run Audit", use_container_width=True, type="primary")

if uploaded_file is None:
    st.info("👈 Upload a CSV file in the sidebar to get started")
else:
    if run_audit:
        try:
            if len(df) < 100:
                st.error("Uploaded CSV must have at least 100 rows.")
                st.stop()
                
            if target_col and df[target_col].nunique() > 2:
                st.error("Target must be binary.")
                st.stop()
                
            if sensitive_col and df[sensitive_col].nunique() < 2:
                st.error("Sensitive attribute must have at least 2 unique values.")
                st.stop()

            with st.spinner("Running audit..."):
                progress_bar = st.progress(0)
                
                # 10% — Loading and validating data
                progress_bar.progress(10)
                
                shape_orig = df.shape
                missing_vals = df.isna().sum().sum()
                class_balance = df[target_col].value_counts(normalize=True).to_dict()
                
                df_clean = df.dropna()
                if len(df_clean) < 100:
                    st.error("Dataset has too many missing values (less than 100 rows remaining).")
                    st.stop()
                    
                X = df_clean.drop(columns=[target_col])
                y = df_clean[target_col]
                sensitive_feat = df_clean[sensitive_col].astype(str)
                
                le = LabelEncoder()
                y_encoded = le.fit_transform(y)
                
                # Encode categorical but allow numerics
                X_encoded = pd.get_dummies(X, drop_first=True)
                
                # Setup models
                if model_name == "Logistic Regression":
                    clf = LogisticRegression(max_iter=1000, random_state=42)
                    use_scaler = True
                elif model_name == "Random Forest":
                    clf = RandomForestClassifier(n_estimators=100, random_state=42)
                    use_scaler = False
                else: # MLP
                    clf = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=300, solver='adam', random_state=42)
                    use_scaler = True
                    
                X_train, X_test, y_train, y_test, sens_train, sens_test = train_test_split(
                    X_encoded, y_encoded, sensitive_feat, test_size=0.2, random_state=42, stratify=y_encoded
                )
                
                if use_scaler:
                    scaler = StandardScaler()
                    X_train_model = scaler.fit_transform(X_train)
                    X_test_model = scaler.transform(X_test)
                else:
                    X_train_model = X_train.values
                    X_test_model = X_test.values

                # 30% — Training baseline model
                progress_bar.progress(30)
                
                clf.fit(X_train_model, y_train)
                y_pred = clf.predict(X_test_model)
                
                if hasattr(clf, "predict_proba"):
                    y_prob = clf.predict_proba(X_test_model)[:, 1]
                    auc_score = roc_auc_score(y_test, y_prob)
                else:
                    auc_score = float('nan')
                    
                acc_score = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                cv_scores = cross_val_score(clf, X_train_model, y_train, cv=5, scoring='accuracy')
                cv_acc = np.mean(cv_scores)

                # 50% — Computing fairness metrics
                progress_bar.progress(50)
                
                def compute_all_fairness_metrics(y_true, y_pred, sensitive_feat):
                    from fairlearn.metrics import (demographic_parity_difference, 
                                                   equalized_odds_difference)
                    dpd = demographic_parity_difference(y_true, y_pred, 
                                                        sensitive_features=sensitive_feat)
                    eod = equalized_odds_difference(y_true, y_pred, 
                                                    sensitive_features=sensitive_feat)
                    groups = sensitive_feat.unique()
                    pos_rates, ppvs = {}, {}
                    for g in groups:
                        mask = (sensitive_feat == g)
                        pos_rates[g] = y_pred[mask].mean()
                        tp = ((y_pred[mask]==1) & (y_true[mask]==1)).sum()
                        fp = ((y_pred[mask]==1) & (y_true[mask]==0)).sum()
                        ppvs[g] = tp/(tp+fp) if (tp+fp)>0 else 0
                    sorted_groups = sorted(pos_rates, key=pos_rates.get)
                    unpriv, priv = sorted_groups[0], sorted_groups[-1]
                    di  = pos_rates[unpriv]/pos_rates[priv] if pos_rates[priv]>0 else 0
                    ppd = abs(ppvs[unpriv] - ppvs[priv])
                    return {"DPD": dpd, "DI": di, "EOD": eod, "PPD": ppd}

                metrics_baseline = compute_all_fairness_metrics(y_test, y_pred, sens_test)
                
                race_cols = [c for c in df_clean.columns if c.lower() == 'race' or 'race' in c.lower().split('_')]
                metrics_race = None
                if race_cols and race_cols[0] != sensitive_col:
                    race_series = df_clean.loc[sens_test.index, race_cols[0]].astype(str)
                    if race_series.nunique() > 1:
                        metrics_race = compute_all_fairness_metrics(y_test, y_pred, race_series)

                # 70% — Running SHAP root-cause analysis
                progress_bar.progress(70)
                
                sample_size = min(300, len(X_train_model))
                X_shap = X_train_model[:sample_size]
                
                if model_name == "Logistic Regression":
                    explainer = shap.LinearExplainer(clf, X_train_model)
                    shap_values = explainer.shap_values(X_shap)
                elif model_name == "Random Forest":
                    explainer = shap.TreeExplainer(clf)
                    shap_values = explainer.shap_values(X_shap)
                    if isinstance(shap_values, list): 
                        shap_values = shap_values[1]
                else: # MLP
                    predict_fn = lambda x: clf.predict_proba(x)[:, 1]
                    bg = shap.kmeans(X_train_model, 10)
                    explainer = shap.KernelExplainer(predict_fn, bg)
                    shap_values = explainer.shap_values(X_shap)
                
                X_train_df = pd.DataFrame(X_train_model, columns=X_encoded.columns)
                try:
                    sens_train_num = pd.to_numeric(sens_train)
                except:
                    sens_train_num = LabelEncoder().fit_transform(sens_train)
                
                corrs = X_train_df.corrwith(pd.Series(sens_train_num, index=X_train_df.index)).abs()
                shap_imp = np.abs(shap_values).mean(axis=0)
                
                shap_df = pd.DataFrame({
                    'Feature': X_encoded.columns,
                    'SHAP Importance': shap_imp,
                    'Correlation with Sensitive': corrs.values
                }).sort_values('SHAP Importance', ascending=False).head(10)

                # 90% — Running mitigation strategies
                progress_bar.progress(90)
                
                # 1. Pre-processing
                from sklearn.utils import compute_sample_weight
                group_labels = sens_train.astype(str) + "_" + y_train.astype(str)
                sample_weights = compute_sample_weight('balanced', y=group_labels)
                
                if model_name == "Logistic Regression":
                    clf_pre = LogisticRegression(max_iter=1000, random_state=42)
                elif model_name == "Random Forest":
                    clf_pre = RandomForestClassifier(n_estimators=100, random_state=42)
                else: 
                    clf_pre = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=300, solver='adam', random_state=42)
                    
                try:
                    clf_pre.fit(X_train_model, y_train, sample_weight=sample_weights)
                    y_pred_pre = clf_pre.predict(X_test_model)
                except: 
                    clf_pre.fit(X_train_model, y_train)
                    y_pred_pre = clf_pre.predict(X_test_model)
                    
                metrics_pre = compute_all_fairness_metrics(y_test, y_pred_pre, sens_test)
                acc_pre = accuracy_score(y_test, y_pred_pre)
                
                # 2. In-processing
                try:
                    from fairlearn.reductions import ExponentiatedGradient, DemographicParity
                    if model_name == "Logistic Regression":
                        clf_in = LogisticRegression(max_iter=1000, random_state=42)
                    elif model_name == "Random Forest":
                        clf_in = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42) 
                    else:
                        clf_in = LogisticRegression(max_iter=1000, random_state=42) 
                    eg = ExponentiatedGradient(estimator=clf_in, constraints=DemographicParity())
                    eg.fit(X_train_model, y_train, sensitive_features=sens_train)
                    y_pred_in = eg.predict(X_test_model)
                except Exception as e:
                    y_pred_in = y_pred
                
                metrics_in = compute_all_fairness_metrics(y_test, y_pred_in, sens_test)
                acc_in = accuracy_score(y_test, y_pred_in)
                
                # 3. Post-processing
                try:
                    to = ThresholdOptimizer(estimator=clf_pre, constraints="equalized_odds", objective="accuracy_score", predict_method='predict_proba')
                    to.fit(X_train_model, y_train, sensitive_features=sens_train)
                    y_pred_post = to.predict(X_test_model, sensitive_features=sens_test)
                    auc_to = float('nan') # ThresholdOptimizer has no predict_proba
                except Exception as e:
                    y_pred_post = y_pred
                    
                metrics_post = compute_all_fairness_metrics(y_test, y_pred_post, sens_test)
                acc_post = accuracy_score(y_test, y_pred_post)

                # 100% — Generating report
                progress_bar.progress(100)
                st.success("✅ Audit Complete!")

                # --- 1: PRE-AUDIT REPORT ---
                st.markdown("<h2 style='color:#4A90D9'>📋 Pre-Audit Report</h2>", unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                col1.metric("Dataset Shape", f"{shape_orig[0]} rows, {shape_orig[1]} cols")
                col2.metric("Missing Values", f"{missing_vals}")
                cbal = " | ".join([f"{k}: {v:.1%}" for k,v in class_balance.items()])
                col3.metric("Class Balance", cbal)
                
                cA, cB = st.columns(2)
                with cA:
                    st.write("**Group Representation (Sensitive Attribute)**")
                    sens_rep = df_clean[sensitive_col].value_counts(normalize=True).mul(100).round(1).astype(str) + "%"
                    st.dataframe(sens_rep)
                with cB:
                    st.write("**Intersectional Representation (Sensitive × Target)**")
                    intersect_rep = df_clean.groupby([sensitive_col, target_col]).size().unstack(fill_value=0)
                    st.dataframe(intersect_rep)
                st.divider()

                # --- 2: BASELINE MODEL PERFORMANCE ---
                st.markdown("<h2 style='color:#4A90D9'>🤖 Baseline Model Performance</h2>", unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                col1.metric("Accuracy", f"{acc_score:.3f}")
                col2.metric("AUC", f"{auc_score:.3f}" if not np.isnan(auc_score) else "N/A")
                col3.metric("F1 Score", f"{f1:.3f}")
                st.metric("5-fold CV Accuracy", f"{cv_acc:.3f}")
                st.divider()

                # --- 3: FAIRNESS METRICS ---
                st.markdown("<h2 style='color:#4A90D9'>⚖️ Fairness Metrics (Metric Computation Engine)</h2>", unsafe_allow_html=True)
                def render_metrics(metrics_dict, suffix=""):
                    st.write(f"**Metrics based on {suffix}**")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("DPD", f"{metrics_dict['DPD']:.3f}", delta=f"{metrics_dict['DPD'] - 0:.3f}", delta_color="inverse")
                    c2.metric("DI", f"{metrics_dict['DI']:.3f}", delta=f"{metrics_dict['DI'] - 1:.3f}", delta_color="off")
                    c3.metric("EOD", f"{metrics_dict['EOD']:.3f}", delta=f"{metrics_dict['EOD'] - 0:.3f}", delta_color="inverse")
                    c4.metric("PPD", f"{metrics_dict['PPD']:.3f}", delta=f"{metrics_dict['PPD'] - 0:.3f}", delta_color="inverse")
                    if metrics_dict['DI'] < 0.8:
                        st.error("⚠️ Disparate Impact rule violated (DI < 0.8)")
                        
                render_metrics(metrics_baseline, f"Sensitive Attribute: {sensitive_col}")
                if metrics_race:
                    render_metrics(metrics_race, f"Inferred Race Column: {race_cols[0]}")
                st.divider()

                # --- 4: ROOT CAUSE ANALYSIS (SHAP) ---
                st.markdown("<h2 style='color:#4A90D9'>🔍 Root-Cause Analysis (SHAP Engine)</h2>", unsafe_allow_html=True)
                fig_shap, ax_shap = plt.subplots(figsize=(8,6))
                shap.summary_plot(shap_values, X_shap, feature_names=X_encoded.columns, show=False)
                st.pyplot(fig_shap)
                plt.close(fig_shap)
                
                fig_bar, ax_bar = plt.subplots(figsize=(8,5))
                palette = {row['Feature']: ('red' if row['Correlation with Sensitive'] > 0.1 else 'blue') for _, row in shap_df.iterrows()}
                sns.barplot(data=shap_df, x='SHAP Importance', y='Feature', hue='Feature', palette=palette, legend=False, ax=ax_bar)
                ax_bar.set_title("Top 10 Features — Red = Proxy for sensitive attribute")
                plt.tight_layout()
                st.pyplot(fig_bar)
                plt.close(fig_bar)
                
                st.write("**Top 10 Feature Importance & Proxy Correlation:**")
                st.dataframe(shap_df.reset_index(drop=True))
                st.divider()

                # --- 5: MITIGATION ENGINE + DASHBOARD ---
                st.markdown("<h2 style='color:#4A90D9'>🛠️ Mitigation Engine & Reporting Dashboard</h2>", unsafe_allow_html=True)
                
                results_data = [
                    {"Method": "Baseline", "Accuracy": acc_score, "DPD": metrics_baseline["DPD"], "EOD": metrics_baseline["EOD"], "DI": metrics_baseline["DI"], "PPD": metrics_baseline["PPD"]},
                    {"Method": "Pre-processing", "Accuracy": acc_pre, "DPD": metrics_pre["DPD"], "EOD": metrics_pre["EOD"], "DI": metrics_pre["DI"], "PPD": metrics_pre["PPD"]},
                    {"Method": "In-processing", "Accuracy": acc_in, "DPD": metrics_in["DPD"], "EOD": metrics_in["EOD"], "DI": metrics_in["DI"], "PPD": metrics_in["PPD"]},
                    {"Method": "Post-processing", "Accuracy": acc_post, "DPD": metrics_post["DPD"], "EOD": metrics_post["EOD"], "DI": metrics_post["DI"], "PPD": metrics_post["PPD"]}
                ]
                results_df = pd.DataFrame(results_data)
                
                # Delta row vs baseline
                best_idx = results_df.iloc[1:]['DPD'].idxmin()
                best_name = results_df.loc[best_idx, 'Method']
                delta_row = {"Method": f"Delta ({best_name} vs Baseline)"}
                for col in ['Accuracy', 'DPD', 'EOD', 'DI', 'PPD']:
                    delta_row[col] = results_df.loc[best_idx, col] - results_df.loc[0, col]
                
                display_df = pd.concat([results_df, pd.DataFrame([delta_row])], ignore_index=True)
                st.dataframe(display_df.style.highlight_max(subset=['Accuracy'], color='#2ca02c')
                                             .highlight_min(subset=['DPD', 'EOD', 'PPD'], color='#2ca02c'))
                                             
                col_plot1, col_plot2 = st.columns(2)
                with col_plot1:
                    fig_pareto, ax_par = plt.subplots(figsize=(6,4))
                    sns.scatterplot(data=results_df, x='DPD', y='Accuracy', hue='Method', s=100, ax=ax_par)
                    ax_par.invert_xaxis()
                    ax_par.set_title("Pareto Frontier: Accuracy vs Fairness")
                    plt.tight_layout()
                    st.pyplot(fig_pareto)
                    plt.close(fig_pareto)
                
                with col_plot2:
                    fig_bar_mit, ax_bm = plt.subplots(figsize=(6,4))
                    plot_melt = results_df.melt(id_vars='Method', value_vars=['DPD', 'EOD', 'PPD'], var_name='Metric', value_name='Value')
                    sns.barplot(data=plot_melt, x='Metric', y='Value', hue='Method', ax=ax_bm)
                    ax_bm.set_title("Fairness Metrics Before vs After Mitigation")
                    plt.tight_layout()
                    st.pyplot(fig_bar_mit)
                    plt.close(fig_bar_mit)
                    
                st.divider()

                # --- BIAS SCORECARD ---
                st.markdown("<h2 style='color:#4A90D9'>🎯 Bias Scorecard</h2>", unsafe_allow_html=True)
                def score_metric(name, val, good_thresh, bad_thresh, higher_is_better=False):
                    if higher_is_better:
                        if val >= good_thresh: status = "GOOD"
                        elif val >= bad_thresh: status = "MODERATE"
                        else: status = "HIGH BIAS"
                    else:
                        if val <= good_thresh: status = "GOOD"
                        elif val <= bad_thresh: status = "MODERATE"
                        else: status = "HIGH BIAS"
                    return status

                scores = {
                    "Accuracy": score_metric("Accuracy", acc_score, 0.83, 0.78, True),
                    "DPD": score_metric("DPD", metrics_baseline['DPD'], 0.05, 0.15, False),
                    "DI": score_metric("DI", metrics_baseline['DI'], 0.90, 0.80, True),
                    "EOD": score_metric("EOD", metrics_baseline['EOD'], 0.05, 0.15, False),
                    "PPD": score_metric("PPD", metrics_baseline['PPD'], 0.05, 0.15, False)
                }
                
                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                cols_list = [sc1, sc2, sc3, sc4, sc5]
                for i, (k, v) in enumerate(scores.items()):
                    with cols_list[i]:
                        st.write(f"**{k}**")
                        if v == "GOOD": st.success(v)
                        elif v == "MODERATE": st.warning(v)
                        else: st.error(v)
                        
                st.divider()

                # --- RECOMMENDATION ---
                acc_drop = acc_score - results_df.loc[best_idx, 'Accuracy']
                st.info(f"💡 Recommendation: Deploy **{best_name}**. It achieved the lowest DPD ({results_df.loc[best_idx, 'DPD']:.3f}) with an accuracy reduction of {acc_drop:.3f} vs baseline.")

        except Exception as e:
            st.error(f"An unexpected error occurred during the audit: {e}")
