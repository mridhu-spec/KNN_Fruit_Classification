import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

st.set_page_config(page_title="Fruit Classification | KNN", page_icon="🍎", layout="wide")

st.title("🍎 Fruit Classification Using KNN")
st.write("Predict whether a fruit is an **Apple** or an **Orange** using its weight and size.")
st.caption("Model settings follow the notebook: 80/20 train-test split, random_state=42, stratify=y, StandardScaler, and KNN with 3 neighbours.")

st.sidebar.header("1. Upload dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload fruit_classification_100_records.csv",
    type=["csv"]
)

st.sidebar.info(
    "CSV must contain these columns: Weight_g, Size_cm, Fruit. "
    "Fruit values should be Apple or Orange."
)

if uploaded_file is None:
    st.info("Upload your fruit CSV file in the left sidebar to train the model.")
    st.subheader("Expected dataset format")
    st.dataframe(
        pd.DataFrame({
            "Weight_g": [130, 168, 121],
            "Size_cm": [6.58, 6.84, 6.05],
            "Fruit": ["Orange", "Apple", "Orange"]
        }),
        use_container_width=True
    )
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

required_columns = ["Weight_g", "Size_cm", "Fruit"]
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    st.error("Missing required column(s): " + ", ".join(missing_columns))
    st.write("Your CSV must contain: Weight_g, Size_cm, Fruit")
    st.stop()

df = df[required_columns].copy()
df["Weight_g"] = pd.to_numeric(df["Weight_g"], errors="coerce")
df["Size_cm"] = pd.to_numeric(df["Size_cm"], errors="coerce")
df["Fruit"] = df["Fruit"].astype("string").str.strip().str.title()
df = df.dropna(subset=required_columns)
df = df[df["Fruit"].isin(["Apple", "Orange"])]

if len(df) < 10:
    st.error("Please upload at least 10 valid records for training and testing.")
    st.stop()

if df["Fruit"].nunique() != 2 or df["Fruit"].value_counts().min() < 2:
    st.error("The dataset must contain at least two records each for Apple and Orange.")
    st.stop()

st.success(f"Dataset loaded successfully — {len(df)} valid records.")
with st.expander("View dataset", expanded=False):
    st.dataframe(df, use_container_width=True)

X = df[["Weight_g", "Size_cm"]]
y = df["Fruit"]

try:
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError as exc:
    st.error(f"Could not split the dataset: {exc}")
    st.stop()

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(x_train)
X_test_scaled = scaler.transform(x_test)

knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train_scaled, y_train)
y_pred = knn_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)

st.header("2. Model evaluation")
metric1, metric2, metric3 = st.columns(3)
metric1.metric("Model accuracy", f"{accuracy * 100:.2f}%")
metric2.metric("Training records", len(x_train))
metric3.metric("Testing records", len(x_test))

left, right = st.columns(2)
with left:
    st.subheader("Confusion matrix")
    labels = ["Apple", "Orange"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels).plot(
        ax=ax, colorbar=False
    )
    ax.set_title("Actual vs Predicted Fruit")
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Classification report")
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)

st.subheader("Test predictions")
results_df = pd.DataFrame({
    "Actual Fruit": y_test.reset_index(drop=True),
    "Predicted Fruit": pd.Series(y_pred)
})
st.dataframe(results_df.head(10), use_container_width=True)

st.header("3. Predict a new fruit")
st.write("Enter the fruit's weight and size. The trained KNN model will predict its category.")

col1, col2 = st.columns(2)
with col1:
    weight = st.number_input(
        "Weight (grams)", min_value=1.0, max_value=1000.0,
        value=150.0, step=1.0
    )
with col2:
    size = st.number_input(
        "Size (cm)", min_value=0.1, max_value=30.0,
        value=6.5, step=0.1
    )

if st.button("Predict fruit", type="primary"):
    new_fruit = pd.DataFrame([[weight, size]], columns=["Weight_g", "Size_cm"])
    new_fruit_scaled = scaler.transform(new_fruit)
    prediction = knn_model.predict(new_fruit_scaled)[0]
    st.success(f"Prediction: **{prediction}**")
    if hasattr(knn_model, "predict_proba"):
        probabilities = knn_model.predict_proba(new_fruit_scaled)[0]
        st.write("Model class probabilities:")
        st.bar_chart(pd.DataFrame({
            "Probability": probabilities
        }, index=knn_model.classes_))

st.caption("Built with Streamlit, Pandas, Matplotlib, and Scikit-learn.")
