import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import mean_squared_error, r2_score


st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

RAW_TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"


@st.cache_resource
def load_artifact():
    base_dir = Path(__file__).resolve().parent
    path = base_dir / "models" / "car_price_model.pkl"
    
    if path.exists():
        with open(path,'rb') as f:
            return pickle.load(f)
        
    raise FileNotFoundError("Could not find 'car_price_model.pickle' in 'models/' directory.")
    

def business_metric(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return np.mean((np.abs(y_pred - y_true) / y_true) <= 0.1)



def preprocess_raw_df(
    df_raw: pd.DataFrame,
    remove_duplicates: bool = True,
    fill_medians_for_eda: bool = False
) -> tuple[pd.DataFrame, pd.Series | None, dict]:
    """
    Preprocesses raw dataset:
      1. Optional deduplication by feature columns (excluding selling_price) + index reset.
      2. Separate selling_price.
      3. Drop 'torque' and 'name'.
      4. Extract numeric values from 'mileage', 'engine', 'max_power' via regex -> float.
      5. Coerce 'year', 'km_driven', 'seats' to numeric and round 'engine' & 'seats'.
      6. If fill_medians_for_eda=True (on the train dataset for EDA/Visualizations): compute medians
         on this dataset, fill missing numeric values.
         For inference (fill_medians_for_eda=False), missing values remain as NaN so the
         saved Pipeline's SimpleImputer handles them.
    """
    df = df_raw.copy()
    stats = {"rows_initial": len(df), "duplicates_removed": 0}

    # 1. Remove duplicates by feature description & reindex
    if remove_duplicates:
        dedup_cols = [c for c in df.columns if c != "selling_price"]
        n_before = len(df)
        df = df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
        stats["duplicates_removed"] = n_before - len(df)
    else:
        df = df.reset_index(drop=True)

    # 2. Extract target
    y_actual = None
    if "selling_price" in df.columns:
        y_actual = pd.to_numeric(df["selling_price"], errors="coerce")
        df = df.drop(columns=["selling_price"])

    # 3. Drop certian text columns
    df = df.drop(columns=["torque", "name"], errors="ignore")

    # 4. Clean mileage, engine, max_power with regex
    for col in ["mileage", "engine", "max_power"]:
        if col in df.columns:
            df[col] = df[col].astype('string').str.extract(r"(\d*\.?\d+)", expand=False).astype(float)

    # Ensure year, km_driven, and seats are numeric
    for col in ["year", "km_driven", "seats"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["engine", "seats"]:
        if col in df.columns:
            df[col] = df[col].round() # since these columns must be int

    # 5. Calculate medians on the train dataset  and impute for EDA
    if fill_medians_for_eda:
        impute_cols = [
            c for c in ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
            if c in df.columns
        ]
        eda_medians = df[impute_cols].median()
        df[impute_cols] = df[impute_cols].fillna(eda_medians)

        for col in ["engine", "seats"]:
            if col in df.columns:
                df[col] = df[col].astype(int)

    stats["rows_final"] = len(df)
    return df, y_actual, stats


@st.cache_data
def load_eda_data() -> tuple[pd.DataFrame, dict]:
    raw_df = pd.read_csv(RAW_TRAIN_URL)
    # For EDA (train dataset): deduplicate + compute medians on it & impute + cast int
    X_clean, y_clean, stats = preprocess_raw_df(
        raw_df,
        remove_duplicates=True,
        fill_medians_for_eda=True
    )
    eda_df = X_clean.copy()
    eda_df["selling_price"] = y_clean
    return eda_df, stats


try:
    artifact = load_artifact()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
    

pipeline = artifact["pipeline"]
num_cols = artifact["num_cols"]
cat_cols = artifact["cat_cols"]
categories = artifact["categories"]


st.title("🚗 Car Selling Price Prediction App")
st.markdown("Interactive machine learning app powered by **Ridge Regression** with automated raw-data preprocessing.")


tab_eda, tab_predict, tab_weights = st.tabs([
    "📊 EDA & Visualizations",
    "🔮 Price Prediction",
    "⚖️ Model Weights"
])

# Tab 1: EDA & Visualizations

with tab_eda:
    st.subheader("Exploratory Data Analysis")
    eda_df, eda_stats = load_eda_data()

    m1, m2, m3 = st.columns(3)
    m1.metric("Raw Train Rows", f"{eda_stats['rows_initial']:,}")
    m2.metric("Feature Duplicates Removed", f"{eda_stats['duplicates_removed']:,}")
    m3.metric("Final Rows Number", f"{eda_stats['rows_final']:,}")

    with st.expander("Preview Cleaned Training Data & Summary Statistics"):
        st.dataframe(eda_df.head(20), use_container_width=True)
        st.dataframe(eda_df.describe().T.round(2), use_container_width=True)

    st.markdown("---")
    st.markdown("#### 1. Pairwise Distribution of Two Selected Numeric Features")
    
    pair_cols = ["year", "selling_price", "km_driven", "mileage", "engine", "max_power", "seats"]

    col_sel1, col_sel2, col_opt1, col_opt2 = st.columns([2, 2, 1, 1])
    with col_sel1:
        x_var = st.selectbox("X-axis variable:", pair_cols, index=pair_cols.index("max_power"))
    with col_sel2:
        y_var = st.selectbox("Y-axis variable:", pair_cols, index=pair_cols.index("selling_price"))
    with col_opt1:
        log_x = st.checkbox("log1p(X)", value=False)
    with col_opt2:
        log_y = st.checkbox("log1p(Y)", value=False)
    
    
    plot_data = pd.DataFrame({
        "x": np.log1p(eda_df[x_var]) if log_x else eda_df[x_var],
        "y": np.log1p(eda_df[y_var]) if log_y else eda_df[y_var],
    })
    x_label = f"log1p({x_var})" if log_x else x_var
    y_label = f"log1p({y_var})" if log_y else y_var

    pearson_r = plot_data["x"].corr(plot_data["y"], method="pearson")
    spearman_r = plot_data["x"].corr(plot_data["y"], method="spearman")

    col_plot, col_stats = st.columns([3, 1])
    with col_stats:
        st.metric("Pearson r", f"{pearson_r:.3f}")
        st.metric("Spearman ρ", f"{spearman_r:.3f}")
        add_reg = st.checkbox("Show linear trendline", value=False, disabled=(x_var == y_var))
        
    
    with col_plot:
        if x_var == y_var:
            fig_uni, ax_uni = plt.subplots(figsize=(8, 4.8))
            sns.histplot(plot_data["x"], kde=True, bins=40, color="steelblue", ax=ax_uni)
            ax_uni.axvline(plot_data["x"].mean(), color="red", linestyle="--", label=f"Mean: {plot_data['x'].mean():,.2f}")
            ax_uni.axvline(plot_data["x"].median(), color="green", linestyle="-", label=f"Median: {plot_data['x'].median():,.2f}")
            ax_uni.set_title(f"Univariate Distribution of {x_label}")
            ax_uni.set_xlabel(x_label)
            ax_uni.legend()
            ax_uni.grid(axis="y", linestyle="--", alpha=0.4)
            st.pyplot(fig_uni)
            plt.close(fig_uni)
        else:
            kind = "reg" if add_reg else "scatter"
            joint_kws = (
                {"scatter_kws": {"alpha": 0.35, "s": 16}, "line_kws": {"color": "crimson", "linewidth": 2}}
                if add_reg
                else {"alpha": 0.35, "s": 18, "edgecolor": "none"}
            )
            g_pair = sns.jointplot(
                data=plot_data,
                x="x",
                y="y",
                kind=kind,
                height=5.5,
                color="steelblue",
                joint_kws=joint_kws,
                marginal_kws={"bins": 35}
            )
            g_pair.set_axis_labels(x_label, y_label, fontsize=11)
            g_pair.fig.suptitle(f"Pairwise Distribution: {x_label} vs {y_label}", y=1.02, fontsize=13)
            st.pyplot(g_pair.fig)
            plt.close(g_pair.fig)

    st.markdown("---")
    col_left, col_right = st.columns(2)
    
    
    with col_left:
        st.markdown("#### 2. Categorical Features vs Selling Price")
        selected_cat = st.selectbox("Select categorical feature:", cat_cols)
        order = (
            eda_df.groupby(selected_cat)["selling_price"]
            .median()
            .sort_values(ascending=False)
            .index
        )
        fig_box, ax_box = plt.subplots(figsize=(7, 4.5))
        sns.boxplot(
            data=eda_df,
            x=selected_cat,
            y="selling_price",
            order=order,
            color="skyblue",
            ax=ax_box
        )
        ax_box.set_yscale("log")
        ax_box.set_title(f"selling_price (log scale) by {selected_cat}")
        ax_box.tick_params(axis="x", rotation=20)
        ax_box.grid(axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig_box)
        plt.close(fig_box)
        
    
    with col_right:
        st.markdown("#### 3. Pearson Correlation Heatmap")
        corr = eda_df.corr(numeric_only=True)
        fig_corr, ax_corr = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            linewidths=0.5,
            ax=ax_corr
        )
        ax_corr.set_title("Numeric Feature Correlations (Train)")
        st.pyplot(fig_corr)
        plt.close(fig_corr)
    
    
# Tab 2: Prediction


with tab_predict:
    st.subheader("Predict Car Selling Price")
    input_mode = st.radio(
        "Choose input method:",
        ["📝 Single Car Input Form", "📁 Upload Raw CSV File"],
        horizontal=True
    )
    
    # Manual Input Mode
    
    if input_mode == "📝 Single Car Input Form":
        # Safe default values as medians
        default_vals = {
            col: eda_df[col].median() for col in num_cols
        }
        
        with st.form("single_car_form"):
            st.markdown("Enter car specifications:")
            c1, c2 = st.columns(2)

            with c1:
                year = st.number_input(
                    "Year of Manufacture",
                    min_value=1980,
                    max_value=2026,
                    value=int(default_vals["year"]),
                    step=1
                )
                km_driven = st.number_input(
                    "Kilometers Driven",
                    min_value=0,
                    max_value=5_000_000,
                    value=int(default_vals["km_driven"]),
                    step=1000
                )
                mileage = st.number_input(
                    "Mileage (kmpl or km/kg)",
                    min_value=0.0,
                    max_value=60.0,
                    value=float(round(default_vals["mileage"], 2)),
                    step=0.5
                )
                engine = st.number_input(
                    "Engine Displacement (CC)",
                    min_value=500,
                    max_value=6000,
                    value=int(default_vals["engine"]),
                    step=50
                )
                max_power = st.number_input(
                    "Max Power (bhp)",
                    min_value=20.0,
                    max_value=600.0,
                    value=float(round(default_vals["max_power"], 1)),
                    step=5.0
                )

            with c2:
                fuel = st.selectbox("Fuel Type", categories["fuel"])
                seller_type = st.selectbox("Seller Type", categories["seller_type"])
                transmission = st.selectbox("Transmission", categories["transmission"])
                owner = st.selectbox("Owner History", categories["owner"])
                seats = st.selectbox(
                    "Number of Seats",
                    categories["seats"],
                    index=categories["seats"].index(5) if 5 in categories["seats"] else 0
                )

            submitted = st.form_submit_button("Predict Price", type="primary")
            
        if submitted:
            single_df = pd.DataFrame([{
                "year": int(year),
                "km_driven": int(km_driven),
                "fuel": fuel, 
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": float(mileage),
                "engine": int(engine),
                "max_power": float(max_power),
                "seats": int(seats)
            }])

            pred_price = float(pipeline.predict(single_df)[0])

            st.markdown("---")
            if pred_price <= 0:
                st.warning(
                    f"Raw linear model prediction is **{pred_price:,.0f}** (≤ 0). "
                )
            else:
                st.success(f"### Estimated Selling Price: **{pred_price:,.0f}**")
    
    # CSV Upload Mode         
    else:
        st.markdown(
            "Upload an **original raw CSV file**. "
            "The app cleans regex units (`mileage`, `engine`, `max_power`), drops `torque` & `name`, "
            "optionally removes feature duplicates, and passes the data directly into the saved `Pipeline` "
            "(which handles missing-value imputation, scaling, OHE, and Ridge prediction)."
        )

        remove_dups_upload = st.checkbox(
            "Remove duplicate rows by feature values (keep first & reset index)",
            value=True
        )
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
        
        if uploaded_file is not None:
            raw_upload = pd.read_csv(uploaded_file)
            st.write(f"Uploaded file shape: `{raw_upload.shape[0]}` rows × `{raw_upload.shape[1]}` columns")
        
        
            X_proc, y_actual, proc_stats = preprocess_raw_df(
                raw_upload,
                remove_duplicates=remove_dups_upload,
                fill_medians_for_eda=False
            )

            n_missing_cells = int(X_proc.isna().sum().sum())
            preds = pipeline.predict(X_proc)
            
            st.info(
                f"Preprocessing complete: {proc_stats['rows_initial']} raw rows → "
                f"{proc_stats['duplicates_removed']} duplicates removed → "
                f"{proc_stats['rows_final']} rows predicted "
                f"({n_missing_cells} missing cells imputed internally by the pipeline)."
            )

            result_df = X_proc.copy()
            result_df["predicted_price"] = np.round(preds, 2)
        
            if y_actual is not None and not y_actual.isna().any():
                result_df["actual_price"] = y_actual.values
                result_df["abs_error"] = np.abs(result_df["predicted_price"] - result_df["actual_price"])
                result_df["rel_error_%"] = (result_df["abs_error"] / result_df["actual_price"] * 100).round(2)

                r2_up = r2_score(y_actual, preds)
                mse_up = mean_squared_error(y_actual, preds)
                biz_up = business_metric(y_actual, preds)

                st.markdown("#### Evaluation on Uploaded File")
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("R²", f"{r2_up:.4f}")
                e2.metric("MSE", f"{mse_up:,.0f}")
                e3.metric("RMSE", f"{np.sqrt(mse_up):,.0f}")
                e4.metric("Business Metric (±10%)", f"{biz_up * 100:.2f}%")

            st.markdown("#### Predictions Preview")
            st.dataframe(result_df.head(50), use_container_width=True)

            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Predictions CSV",
                data=csv_bytes,
                file_name="car_price_predictions.csv",
                mime="text/csv"
            )
        
        
# Tab 3:  Model weights visualization

with tab_weights:
    st.subheader("Ridge Regression Coefficients")
    
    preprocessor = pipeline.named_steps["preproc"]
    ridge_model = pipeline.named_steps["ridge"]

    feature_names = preprocessor.get_feature_names_out()
    coefs = ridge_model.coef_

    weights_df = pd.DataFrame({
        "feature": feature_names,
        "weight": coefs,
        "abs_weight": np.abs(coefs)
    }).sort_values(by="abs_weight", ascending=False).reset_index(drop=True)
    
    c_top, c_sign = st.columns([2, 1])
    with c_top:
        top_n = st.slider(
            "Number of top features to display:",
            min_value=5,
            max_value=len(weights_df),
            value=len(weights_df)
        )
    with c_sign:
        sort_mode = st.radio("Sort order:", ["By |weight|", "By signed value"], horizontal=True)
        
    plot_df = weights_df.head(top_n).copy()
    if sort_mode == "By signed value":
        plot_df = plot_df.sort_values(by="weight", ascending=True)
    else:
        plot_df = plot_df.sort_values(by="abs_weight", ascending=True)
        
    fig_w, ax_w = plt.subplots(figsize=(10, max(5, len(plot_df) * 0.35)))
    colors = ["#2ca02c" if w >= 0 else "#d62728" for w in plot_df["weight"]]
    ax_w.barh(plot_df["feature"], plot_df["weight"], color=colors, alpha=0.85)
    ax_w.axvline(0, color="black", linewidth=0.9, linestyle="--")
    ax_w.set_title(f"Ridge Regression Weights (Intercept = {ridge_model.intercept_:,.0f})")
    ax_w.set_xlabel("Coefficient Value")
    ax_w.grid(axis="x", linestyle="--", alpha=0.4)
    st.pyplot(fig_w)
    plt.close(fig_w)

    st.markdown("#### Full Coefficient Table")
    st.dataframe(weights_df.round(2), use_container_width=True)

