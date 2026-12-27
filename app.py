"""Customer Churn Intelligence - Streamlit interface. Run: streamlit run app.py"""
import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from churn import engine, transactions

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📉", layout="wide")
COLOURS = {"Dangerous": "#d64545", "Watch": "#e8a33d", "Safe": "#3f9d6b"}
UPLOAD_TYPES = [*engine.DATA_TYPES, "gz", "zip"]
PREVIEW = 1000  # rows sent to the browser; downloads always contain everything


def load(upload, slot="table"):
    """Parse each upload once and keep a single copy per user."""
    try:
        saved = st.session_state.get(slot)
        if saved is None or saved[0] != upload.file_id:
            st.session_state.pop(slot, None)  # free the old table first
            data = upload.getvalue()
            with st.spinner("Reading file..."):
                saved = (upload.file_id, engine.load_table(data, upload.name),
                         hashlib.sha256(data).hexdigest())
            st.session_state[slot] = saved
        return saved[1], saved[2]
    except Exception as exc:
        st.error(f"Could not read this file: {exc}")
        return None, None


st.title("📉 Customer Churn Intelligence")
st.caption("Upload customer history, train a model, and see who is safe and who is at risk.")

with st.sidebar:
    st.header("1. Customer history")
    mode = st.radio("What does your file contain?",
                    ["One row per customer", "Purchases or activity (many rows per customer)"])
    is_log = mode.startswith("Purchases")
    upload = st.file_uploader("CSV, Excel, JSON, Parquet, ZIP or GZ", type=UPLOAD_TYPES)
    st.caption("No churn column needed: customers who stop being active count as churned."
               if is_log else "Needs past customers with a column saying who left.")

if upload is None:
    st.info("Upload a file in the sidebar to begin.")
    st.stop()
df, file_id = load(upload)
if df is None:
    st.stop()
if len(df) == 0 or len(df.columns) < 2:
    st.error("The file needs at least one row and two columns.")
    st.stop()
current = None
if is_log:
    cols = list(df.columns)
    with st.sidebar:
        st.header("2. Match your columns")
        id_col = st.selectbox("Customer ID column", cols, index=None)
        date_col = st.selectbox("Date column", cols, index=None)
        amount_col = st.selectbox("Amount column (optional)", cols, index=None)
        days = st.number_input("Churned after this many days of no activity", 7, 730, 90)
    if not id_col or not date_col:
        st.info("Choose the customer ID and date columns in the sidebar.")
        st.stop()
    try:
        df, current = transactions.build(df, id_col, date_col, amount_col, int(days))
    except Exception as exc:
        st.error(str(exc))
        st.stop()
    file_id = f"{file_id}|{id_col}|{date_col}|{amount_col}|{days}"
if st.session_state.get("file_id") != file_id:  # new data: forget the old model
    for k in list(st.session_state):
        if k in ("model", "limits", "prob") or k.startswith(("ex_", "ms_")):
            del st.session_state[k]
    st.session_state["file_id"] = file_id

data_tab, train_tab, risk_tab, new_tab = st.tabs(
    ["📋 Data & features", "⚙️ Train", "🚦 Risk dashboard", "🆕 Score new customers"])

with data_tab:
    a, b, c, d = st.columns(4)
    a.metric("Customers (rows)", f"{len(df):,}")
    b.metric("Columns", len(df.columns))
    c.metric("Missing cells", f"{df.isna().mean().mean():.1%}")
    d.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    st.subheader("Feature information")
    st.dataframe(engine.profile(df), hide_index=True)
    st.subheader(f"Data preview (first {min(len(df), PREVIEW):,} rows)")
    st.dataframe(df.head(PREVIEW), hide_index=True)

with train_tab:
    candidates = [c for c in df.columns if 2 <= df[c].nunique() <= 10]
    if not candidates:
        st.warning("No column looks like a churn outcome. Add a column saying who left, or, if "
                   "you have purchase or activity records, choose that option in the sidebar.")
    else:
        guess = engine.guess_target(df)
        target = st.selectbox("Which column says the customer churned?", candidates,
                              index=candidates.index(guess) if guess else None,
                              placeholder="Choose the churn column")
        if target is not None:
            values = list(df[target].dropna().unique())
            left = st.multiselect("Which values mean the customer LEFT?", values,
                                  default=[engine.guess_positive(df[target])], key=f"left_{target}")
            if not left or len(left) == len(values):
                st.info("Select at least one value for 'left', and leave at least one for 'stayed'.")
            flag = df[target].isin(left).map({True: "Yes", False: "No"}).where(df[target].notna())
            data = df.assign(**{target: flag})
            positive = "Yes"
            y = engine.make_labels(data[target], positive)
            st.write(f"Churn rate in this file: **{pd.Series(y).mean():.1%}**")

            key = f"ex_{target}_{left}"
            if key not in st.session_state:
                st.session_state[key] = engine.suggest_exclusions(data, target, y)
            suggested = st.session_state[key]
            exclude = st.multiselect("Columns NOT used for prediction",
                                     [c for c in df.columns if c != target],
                                     default=list(suggested), key=f"ms_{key}")
            if suggested:
                with st.expander("Why were these columns excluded?"):
                    st.dataframe(pd.DataFrame(suggested.items(), columns=["Column", "Reason"]),
                                 hide_index=True)
            st.caption("Also exclude anything you would only know after a customer has left.")

            if st.button("Train model", type="primary"):
                bar = st.progress(0.0, "Starting...")
                try:
                    st.session_state["model"] = engine.train(
                        data, target, positive, exclude, progress=bar.progress)
                    st.session_state["left"] = left
                    st.session_state.pop("prob", None)
                    bar.progress(1.0, "Done. Open the Risk dashboard tab.")
                except Exception as exc:
                    bar.empty()
                    st.error(f"Training failed: {exc}")

bundle = st.session_state.get("model")

with risk_tab:
    if bundle is None:
        st.info("Train a model first (Train tab).")
    else:
        m = bundle["metrics"]
        st.subheader(f"Best model: {bundle['best_model']}")
        cols = st.columns(5)
        for col, name in zip(cols, ["ROC AUC", "Accuracy", "Precision", "Recall", "F1"]):
            col.metric(name, f"{m[name]:.3f}")
        st.caption(f"Measured on {bundle['n_test']:,} customers the model never saw. Predicting "
                   f"'nobody churns' would score {m['Baseline accuracy (predict no churn)']:.3f} accuracy.")
        if m["ROC AUC"] > 0.97:
            st.warning("This score is unusually high. Check for a column that reveals the answer.")
        elif m["ROC AUC"] < 0.65:
            st.warning("Weak model: these columns say little about churn. Treat results with caution.")

        t = int(round(bundle["threshold"] * 100))
        watch, danger = st.slider("Risk limits (%): Watch from / Dangerous from", 1, 99,
                                  (max(t // 2, 1), max(t, 2)))
        if "prob" not in st.session_state:  # predict once, not on every click
            st.session_state["prob"] = engine.predict(bundle, df)
        prob = st.session_state["prob"]
        bands = engine.risk_bands(prob, watch / 100, danger / 100)
        counts = pd.Series(bands).value_counts()
        for col, band in zip(st.columns(3), engine.BANDS):
            n = int(counts.get(band, 0))
            col.metric(band, f"{n:,}", f"{n / len(df):.1%} of customers", delta_color="off")
        chart = pd.DataFrame({"Band": list(engine.BANDS),
                              "Customers": [int(counts.get(b, 0)) for b in engine.BANDS]})
        chart["Colour"] = chart["Band"].map(COLOURS)
        st.bar_chart(chart, x="Band", y="Customers", color="Colour")

        left, right = st.columns(2)
        with left:
            st.subheader("What drives churn")
            st.bar_chart(bundle["importance"].head(15), x="Feature", y="Importance", horizontal=True)
        with right:
            st.subheader("Model comparison")
            st.dataframe(bundle["leaderboard"], hide_index=True)
            st.subheader("Test results")
            st.dataframe(pd.DataFrame(bundle["confusion"], index=["Actually stayed", "Actually left"],
                                      columns=["Predicted stay", "Predicted leave"]))

        st.subheader("Customers by risk")
        band = st.radio("Show", ["All", *engine.BANDS], horizontal=True)
        order = np.argsort(-prob, kind="stable")
        if band != "All":
            order = order[bands[order] == band]

        def table(positions):
            """Build only the rows that are needed."""
            out = df.iloc[positions].rename(columns={bundle["target"]: "Actual outcome"})
            out.insert(0, "Risk Band", bands[positions])
            out.insert(0, "Churn Probability", prob[positions].round(4))
            return out

        shown = table(order[:PREVIEW])
        if len(shown):
            if st.toggle("Explain why (first 200 shown)"):
                reasons = engine.explain(bundle, df.loc[shown.index[:200]])
                shown = shown.head(200).copy()
                shown.insert(2, "Main risk drivers", reasons["Main risk drivers"])
            st.dataframe(shown, hide_index=True)
        else:
            st.write("No customers in this band.")
        st.download_button("Download full list (CSV)", lambda: engine.to_safe_csv(table(order)),
                           f"churn_{band.lower()}.csv", "text/csv")
        st.session_state["limits"] = (watch / 100, danger / 100)

with new_tab:
    if bundle is None:
        st.info("Train a model first (Train tab).")
    else:
        if current is None:
            st.write("Upload current customers with the same columns. No churn column is needed.")
        if current is not None:
            st.caption("Using each customer's activity up to the latest date in your file.")
            new, new_df = True, current
        else:
            new = st.file_uploader("New customers", type=UPLOAD_TYPES, key="new_file")
            new_df = load(new, "new_table")[0] if new is not None else None
        if new is not None:
            if new_df is not None:
                missing = [c for c in bundle["features"] if c not in new_df.columns]
                if missing:
                    st.warning("Missing columns (treated as unknown): " + ", ".join(missing))
                try:
                    result = engine.score(bundle, new_df, *st.session_state["limits"])
                    st.write(result["Risk Band"].value_counts())
                    st.dataframe(result.head(PREVIEW), hide_index=True)
                    st.download_button("Download predictions (CSV)", lambda: engine.to_safe_csv(result),
                                       "churn_predictions.csv", "text/csv")
                except Exception as exc:
                    st.error(str(exc))
