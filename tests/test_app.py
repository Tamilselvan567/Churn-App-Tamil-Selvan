import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from churn import engine  # noqa: E402


def make(n=1500, seed=0):
    r = np.random.default_rng(seed)
    tenure = r.integers(1, 72, n)
    charges = r.uniform(20, 120, n).round(2)
    contract = r.choice(["Monthly", "Yearly"], n)
    z = -1 - 0.05 * tenure + 0.03 * charges + 1.2 * (contract == "Monthly")
    churn = np.where(r.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No")
    df = pd.DataFrame({
        "Customer ID": [f"C{i:05d}" for i in range(n)], "Tenure": tenure, "Charges": charges,
        "Contract": contract, "Joined": pd.date_range("2020-01-01", periods=n, freq="D").strftime("%d/%m/%Y"),
        "Total Charges": [f"{v:,.2f}" if i % 50 else " " for i, v in enumerate(tenure * charges)],
        "Customer Status": np.where(churn == "Yes", "Churned", "Stayed"), "Churn": churn})
    return engine.load_table(df.to_csv(index=False).encode(), "x.csv")


@pytest.fixture(scope="module")
def trained():
    df = make()
    y = engine.make_labels(df["Churn"], "Yes")
    drop = engine.suggest_exclusions(df, "Churn", y)
    return df, drop, engine.train(df, "Churn", "Yes", list(drop))


def test_detection(trained):
    df, drop, _ = trained
    assert engine.guess_target(df) == "Churn"
    assert engine.guess_positive(df["Churn"]) == "Yes"
    assert {"Customer ID", "Customer Status"} <= set(drop)
    assert not {"Tenure", "Charges", "Contract"} & set(drop)
    assert pd.api.types.is_numeric_dtype(df["Total Charges"])


def test_train_and_score(trained):
    df, _, b = trained
    assert b["metrics"]["ROC AUC"] > 0.7
    out = engine.score(b, df, 0.2, 0.5, chunk=100)
    assert len(out) == len(df) and set(out["Risk Band"]) <= set(engine.BANDS)
    assert len(engine.explain(b, df.head(5))) == 5


def test_messy_new_data(trained):
    _, _, b = trained
    new = pd.DataFrame({"Tenure": ["5", "abc", None], "Charges": [99, None, 30],
                        "Contract": ["Weekly", None, "Yearly"], "Joined": ["bad", None, "01/02/2024"]})
    assert len(engine.score(b, new, 0.2, 0.5)) == 3


def test_bad_inputs(trained):
    df, _, b = trained
    with pytest.raises(ValueError):
        engine.score(b, pd.DataFrame({"zzz": [1]}), 0.2, 0.5)
    with pytest.raises(ValueError):
        engine.train(df.head(30), "Churn", "Yes")
    with pytest.raises(ValueError):
        engine.load_table(b"", "a.csv")


def test_formula_safety():
    assert b"'=1+1" in engine.to_safe_csv(pd.DataFrame({"a": ["=1+1"]}))


def test_ui_end_to_end(tmp_path):
    """Drives the real app: upload, train, dashboard."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    uploader = at.file_uploader[0]
    uploader.upload("x.csv", make(600).to_csv(index=False).encode(), "text/csv").run()
    assert not at.exception and not at.error
    next(x for x in at.button if x.label == "Train model").click().run()
    assert not at.exception and not at.error
    assert any(m.label == "Dangerous" for m in at.metric)
    at.toggle[0].set_value(True).run()
    assert not at.exception
    at.file_uploader(key="new_file").upload("n.csv", make(50, 3).to_csv(index=False).encode(), "text/csv").run()
    assert not at.exception and not at.error


def make_log(customers=600, seed=1):
    r = np.random.default_rng(seed)
    rows = []
    for c in range(customers):
        stop = 540 if c % 3 else int(r.integers(100, 500))
        day = int(r.integers(0, 60))
        while day < stop:
            rows.append((f"C{c}", pd.Timestamp("2025-01-01") + pd.Timedelta(days=day), float(r.uniform(5, 90))))
            day += int(r.integers(5, 45))
    return pd.DataFrame(rows, columns=["cust", "when", "spend"])


def test_transaction_log():
    from churn import transactions
    history, current = transactions.build(make_log(), "cust", "when", "spend", 90)
    b = engine.train(history, "Churn", "Yes", ["Customer"])
    assert b["metrics"]["ROC AUC"] > 0.6
    assert len(engine.score(b, current, 0.2, 0.5)) == len(current)
    with pytest.raises(ValueError):
        transactions.build(make_log().head(3), "cust", "when", None, 365)


def test_archives_and_us_dates():
    import gzip, io, zipfile
    raw = b"a,b\n1,x\n2,y\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("d.csv", raw)
    assert len(engine.load_table(buf.getvalue(), "d.zip")) == 2
    assert len(engine.load_table(gzip.compress(raw), "d.csv.gz")) == 2
    d = engine._parse_dates(pd.Series(["01/02/2025", "01/25/2025"]))
    assert list(d.dt.month) == [1, 1]


def test_ui_multi_value_status():
    from streamlit.testing.v1 import AppTest
    df = make(600).drop(columns=["Customer Status"])
    df["Churn"] = np.where(df["Churn"] == "Yes", "Cancelled", np.where(df.index % 2 == 0, "Active", "Paused"))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=300)
    at.run()
    at.file_uploader[0].upload("x.csv", df.to_csv(index=False).encode(), "text/csv").run()
    next(x for x in at.button if x.label == "Train model").click().run()
    assert not at.exception and not at.error
    assert any(m.label == "Dangerous" for m in at.metric)


def test_ui_transaction_mode():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=300)
    at.run()
    at.radio[0].set_value("Purchases or activity (many rows per customer)").run()
    at.file_uploader[0].upload("t.csv", make_log().to_csv(index=False).encode(), "text/csv").run()
    at.sidebar.selectbox[0].select("cust").run()
    at.sidebar.selectbox[1].select("when").run()
    at.sidebar.selectbox[2].select("spend").run()
    next(x for x in at.button if x.label == "Train model").click().run()
    assert not at.exception and not at.error
    assert any(m.label == "Dangerous" for m in at.metric)
