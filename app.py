"""Streamlit app for the Bank Marketing Term Deposit Predictor."""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Term Deposit Predictor", page_icon="🏦")


@st.cache_resource
def load_model():
    """Load the saved pipeline (preprocessing + random forest)."""
    return joblib.load("models/model.joblib")


@st.cache_data
def load_data():
    """Load the dataset used for training."""
    return pd.read_csv("bank.csv")


try:
    model = load_model()
    df = load_data()
except Exception:
    st.error("Could not load the files. Keep bank.csv next to app.py and "
             "model.joblib inside the models folder.")
    st.stop()


def options(column):
    """All categories found in a text column."""
    return sorted(df[column].unique())


def yes_probability(row):
    """Probability that one customer subscribes."""
    return model.predict_proba(row)[0, 1]


st.title("Term Deposit Predictor")
st.write("Estimate whether a customer will open a term deposit, "
         "so the bank knows whom to call first.")

predict_tab, data_tab, performance_tab, about_tab = st.tabs(
    ["Predict", "Data insights", "Model performance", "About"])

with predict_tab:
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age", 18, 100, 40)
        job = st.selectbox("Job", options("job"))
        marital = st.selectbox("Marital status", options("marital"))
        education = st.selectbox("Education", options("education"))
        default = st.selectbox("Has credit in default?", options("default"))
        balance = st.number_input("Account balance", -10000, 100000, 550)
        housing = st.selectbox("Has a housing loan?", options("housing"))
    with right:
        loan = st.selectbox("Has a personal loan?", options("loan"))
        contact = st.selectbox("Contact type", options("contact"))
        month = st.selectbox("Month of call", [
            "jan", "feb", "mar", "apr", "may", "jun",
            "jul", "aug", "sep", "oct", "nov", "dec"])
        day = st.number_input("Day of month", 1, 31, 15)
        campaign = st.number_input("Contacts in this campaign", 1, 100, 1)
        contacted_before = st.checkbox("Contacted in an earlier campaign")

    # Customers never contacted before have fixed values in the dataset
    pdays, previous, poutcome = -1, 0, "unknown"
    if contacted_before:
        pdays = st.number_input("Days since that contact", 1, 900, 180)
        previous = st.number_input("Number of earlier contacts", 1, 60, 1)
        poutcome = st.selectbox("Earlier outcome", options("poutcome"))

    if st.button("Predict", type="primary"):
        customer = pd.DataFrame([{
            "age": age, "job": job, "marital": marital,
            "education": education, "default": default, "balance": balance,
            "housing": housing, "loan": loan, "contact": contact, "day": day,
            "month": month, "campaign": campaign, "pdays": pdays,
            "previous": previous, "poutcome": poutcome,
        }])
        probability = yes_probability(customer)

        st.metric("Chance of subscribing", f"{probability:.0%}")
        if probability >= 0.5:
            st.success("Likely to subscribe. Call this customer first.")
        else:
            st.info("Less likely to subscribe. Call after the likely ones.")

        # Swap one value at a time for a typical value and see what changes
        st.subheader("Why this prediction?")
        effects = {}
        for column in ["contact", "month", "housing", "loan",
                       "balance", "poutcome"]:
            typical = customer.copy()
            if df[column].dtype.kind in "if":
                typical[column] = df[column].median()
            else:
                typical[column] = df[column].mode()[0]
            effects[column] = probability - yes_probability(typical)

        st.bar_chart(pd.Series(effects, name="Effect on probability"),
                     horizontal=True)
        st.caption("Above zero: this customer's value raises the chance "
                   "compared with the most common value. Below zero: it "
                   "lowers it. This is not proof of cause.")

with data_tab:
    st.write(f"{len(df):,} records. Share of customers who said yes:")
    for column in ["poutcome", "job", "month"]:
        st.subheader(f"By {column}")
        rate = df["deposit"].eq("yes").groupby(df[column]).mean()
        st.bar_chart(rate.rename("Share of yes"), horizontal=True)

with performance_tab:
    st.subheader("Cross-validation on training data")
    st.table(pd.DataFrame(
        {"Accuracy": [0.703, 0.637, 0.720, 0.733],
         "Precision": [0.737, 0.616, 0.733, 0.780],
         "Recall": [0.580, 0.618, 0.642, 0.609],
         "F1": [0.649, 0.617, 0.685, 0.684],
         "ROC-AUC": [0.762, 0.636, 0.777, 0.787]},
        index=["Logistic regression", "Decision tree",
               "Random forest", "Gradient boosting"]))
    st.subheader("Tuned random forest on test data")
    st.write("Accuracy 0.72, precision 0.75, recall 0.63, F1 0.68, "
             "ROC-AUC 0.78")
    st.table(pd.DataFrame([[953, 222], [394, 664]],
                          index=["Actual no", "Actual yes"],
                          columns=["Predicted no", "Predicted yes"]))

with about_tab:
    st.write("The model is a tuned random forest trained on bank.csv. Call "
             "duration is left out because it is only known after a call.")
    st.write("Limitations: it misses many subscribers when the contact type "
             "is unknown, and in May and July.")
