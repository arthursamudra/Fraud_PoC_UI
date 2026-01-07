
import streamlit as st
import pandas as pd
from sklearn.utils import resample
import time
from crew import run_specific_task

# Constants
MODEL_PATH = "ai_fraud_model.pkl"
AI_OUTPUT_PATH = "ai_fraud_results.csv"
RULES_OUTPUT_PATH = "rules_fraud_results.csv"



# Streamlit Config
st.set_page_config(page_title="Fraud Detection System", layout="wide")

# Sidebar Navigation
menu = st.sidebar.selectbox("Navigation", ["Home", "Train Model", "Detect Fraud", "Compare AI vs Rules", 
                                           "Refine AI Training Data"])

# Home Page
if menu == "Home":
    st.title("🚀 Fraud Detection System")
    st.markdown("""
        Welcome to the **Fraud Detection System**! Here's what you can do:
        - **Train Model**: Train the AI model using a labeled dataset.
        - **Detect Fraud**: Detect fraudulent transactions using both AI and rules-based methods.
    """)

# Train Model Page
elif menu == "Train Model":
    st.title("Train AI Model")
    uploaded_labeled_file = st.file_uploader("Upload Labeled Dataset (for training AI)", type=["csv"])

    if uploaded_labeled_file:
        with st.spinner("Training AI Model in Initial Mode..."):
            # Save uploaded file locally
            labeled_data_path = "uploaded_labeled_data.csv"
            with open(labeled_data_path, "wb") as f:
                f.write(uploaded_labeled_file.getbuffer())

            # Train model in initial mode
            run_specific_task("train_ai_task", {
                "data_path": labeled_data_path,
                "model_path": MODEL_PATH,
                "initial_training_mode": True
            })
            st.success("🎉 AI Model trained successfully in Initial Mode!")

elif menu == "Detect Fraud":
    st.title("Detect Fraud in Transactions")
    uploaded_transaction_file = st.file_uploader("Upload Transaction Dataset", type=["csv"])

    if uploaded_transaction_file:
        # Load transactions
        transaction_data_path = "uploaded_transactions.csv"
        with open(transaction_data_path, "wb") as f:
            f.write(uploaded_transaction_file.getbuffer())
        transactions = pd.read_csv(transaction_data_path)

        # Display placeholder for live updates
        st.markdown("### Live Fraud Detection")
        live_table = st.empty()  # Empty container for the live table

        # Buttons to trigger detection
        ai_button = st.button("Run AI Fraud Detection 🚨")
        rules_button = st.button("Run Rules-Based Detection 📜")

        if ai_button:
            with st.spinner("Running AI Fraud Detection..."):
                run_specific_task("detect_ai_fraud_task", {
                    "transaction_data_path": transaction_data_path,
                    "model_path": MODEL_PATH,
                    "ai_output_path": AI_OUTPUT_PATH,
                })

                # Load AI results
                ai_results = pd.read_csv(AI_OUTPUT_PATH)
                ai_results["FraudLabel"] = ai_results["FraudPrediction"].apply(
                    lambda x: "❌ Fraud" if x == 1 else "✅ Legitimate"
                )

                # Process transactions one by one
                for i, row in ai_results.iterrows():
                    transactions.loc[transactions["TransactionID"] == row["TransactionID"], "FraudLabel"] = row["FraudLabel"]
                    transactions.loc[transactions["TransactionID"] == row["TransactionID"], "FraudProbability"] = row["FraudProbability"]
                    time.sleep(0.5)  # Simulate delay for dynamic visualization
                    live_table.write(transactions)

                st.success("AI Fraud Detection completed!")

        if rules_button:
            with st.spinner("Running Rules-Based Fraud Detection..."):
                run_specific_task("detect_rules_fraud_task", {
                    "transaction_data_path": transaction_data_path,
                    "rules_output_path": RULES_OUTPUT_PATH,
                })

                # Load Rules-based results
                rules_results = pd.read_csv(RULES_OUTPUT_PATH)
                rules_results["FraudLabel"] = rules_results["FraudPrediction"].apply(
                    lambda x: "❌ Fraud" if x == 1 else "✅ Legitimate"
                )

                # Process transactions one by one
                for i, row in rules_results.iterrows():
                    transactions.loc[transactions["TransactionID"] == row["TransactionID"], "FraudLabel"] = row["FraudLabel"]
                    #transactions.loc[transactions["TransactionID"] == row["TransactionID"], "FraudReason"] = row["FraudReason"]
                    time.sleep(0.5)  # Simulate delay for dynamic visualization
                    live_table.write(transactions)

                st.success("Rules-Based Fraud Detection completed!")

elif menu=="Compare AI vs Rules":
    st.title("✨ Compare AI vs Rules-Based Fraud Detection")

    # Ensure AI Model Exists
    try:
        with open(MODEL_PATH, "rb") as f:
            st.success("✅ AI model loaded successfully!")
    except FileNotFoundError:
        st.error("🚨 AI model not found! Please train the model first in the 'Train Model' section.")
        st.stop()

    # File Uploads
    uploaded_transaction_file = st.file_uploader("Upload Transaction Dataset", type=["csv"])
    labeled_file = st.file_uploader("Upload Labeled Dataset (for comparison)", type=["csv"])

    if uploaded_transaction_file and labeled_file:
        # Save Uploaded Files Locally
        transaction_data_path = "uploaded_transactions.csv"
        labeled_data_path = "uploaded_labeled_data.csv"

        with open(transaction_data_path, "wb") as f:
            f.write(uploaded_transaction_file.getbuffer())
        with open(labeled_data_path, "wb") as f:
            f.write(labeled_file.getbuffer())

        # Load Datasets
        transactions = pd.read_csv(transaction_data_path)
        labeled_data = pd.read_csv(labeled_data_path)

        # Ensure Required Columns Exist
        required_columns = {"TransactionID", "FraudLabel", "Comment"}
        if not required_columns.issubset(labeled_data.columns):
            st.error(f"🚨 Labeled dataset must contain the following columns: {required_columns}.")
            st.stop()

        # Run AI and Rules-Based Detection
        run_specific_task("detect_ai_fraud_task", {
            "transaction_data_path": transaction_data_path,
            "model_path": MODEL_PATH,
            "ai_output_path": AI_OUTPUT_PATH,
        })
        run_specific_task("detect_rules_fraud_task", {
            "transaction_data_path": transaction_data_path,
            "rules_output_path": RULES_OUTPUT_PATH,
        })

        # Load Results
        ai_results = pd.read_csv(AI_OUTPUT_PATH)
        rule_results = pd.read_csv(RULES_OUTPUT_PATH)

        # Merge with Labeled Data
        ai_results = ai_results.merge(
            labeled_data[["TransactionID", "FraudLabel", "Comment"]],
            on="TransactionID",
            how="left"
        )
        rule_results = rule_results.merge(
            labeled_data[["TransactionID", "FraudLabel", "Comment"]],
            on="TransactionID",
            how="left"
        )

        # Create Comparison Table
        comparison_table = ai_results.merge(
            rule_results,
            on="TransactionID",
            suffixes=("_AI", "_Rule")
        )

        # Rename Columns for Clarity
        comparison_table.rename(columns={
            "FraudLabel_AI": "FraudLabel",  # Ground truth label
            "Comment_AI": "FraudComment",  # Ground truth reason
            "FraudPrediction_AI": "AI_Prediction",
            "FraudProbability": "AI_Probability",
            "FraudPrediction_Rule": "Rule_Prediction",
            "FraudReason": "Rule_FraudReason"
        }, inplace=True)

        # Identify Discrepancies (Mismatches between AI and Ground Truth)
        comparison_table["Discrepancy"] = comparison_table.apply(
            lambda row: "Yes" if row["AI_Prediction"] != row["FraudLabel"] else "No",
            axis=1
        )

        # Save Discrepancies for Retraining
        discrepancies = comparison_table[comparison_table["Discrepancy"] == "Yes"]
        discrepancy_path = "data/discrepancy.csv"
        discrepancies.to_csv(discrepancy_path, index=False)

        st.success(f"🔍 Discrepancies identified and saved to `{discrepancy_path}` for AI retraining.")

        # Elegant Comparison Table
        st.subheader("🔍 Transaction-Level Comparison")
        st.dataframe(comparison_table.style.apply(
            lambda x: ['background-color: #ffcccc' if x.Discrepancy == "Yes" else '' for i in x.index],
            axis=1
        ))

        # 📊 **Metrics Calculation**
        from sklearn.metrics import accuracy_score, precision_score, recall_score

        ai_accuracy = accuracy_score(comparison_table["FraudLabel"], comparison_table["AI_Prediction"])
        ai_precision = precision_score(comparison_table["FraudLabel"], comparison_table["AI_Prediction"], zero_division=1)
        ai_recall = recall_score(comparison_table["FraudLabel"], comparison_table["AI_Prediction"], zero_division=1)

        rule_accuracy = accuracy_score(comparison_table["FraudLabel"], comparison_table["Rule_Prediction"])
        rule_precision = precision_score(comparison_table["FraudLabel"], comparison_table["Rule_Prediction"], zero_division=1)
        rule_recall = recall_score(comparison_table["FraudLabel"], comparison_table["Rule_Prediction"], zero_division=1)

        # Display Metrics in **Streamlit Cards**
        st.subheader("📊 Model Metrics")
        cols = st.columns(2)
        with cols[0]:
            st.markdown("### **AI Model Performance**")
            st.metric(label="Accuracy", value=f"{ai_accuracy:.2%}")
            st.metric(label="Precision", value=f"{ai_precision:.2%}")
            st.metric(label="Recall", value=f"{ai_recall:.2%}")
        with cols[1]:
            st.markdown("### **Rules-Based Performance**")
            st.metric(label="Accuracy", value=f"{rule_accuracy:.2%}")
            st.metric(label="Precision", value=f"{rule_precision:.2%}")
            st.metric(label="Recall", value=f"{rule_recall:.2%}")

        # 📌 **Observations Section**
        st.subheader("📝 Observations")
        st.markdown("""
        - **AI Model**:
            - Detects subtle fraud patterns better.
            - Handles evolving fraud and velocity fraud effectively.
            - Initially **underperforms**, but improves after retraining.
        - **Rules-Based Model**:
            - Quick and simple for known fraud patterns.
            - **Fails to detect evolving or velocity frauds**.
        """)

        # 🔁 **Retraining Trigger**
        retrain_trigger = ai_precision < 0.80 or ai_recall < 0.80
        if retrain_trigger:
            st.warning("⚠️ AI performance is below acceptable thresholds. Retraining recommended!")
            retrain_button = st.button("Retrain AI Model")

            if retrain_button:
                with st.spinner("Retraining AI Model..."):
                    run_specific_task("enhance_labeled_dataset_task", {
                        "discrepancy_path": discrepancy_path,
                        "labeled_data_path": "datasets/labeled_data.csv",
                        "enhanced_data_path": "datasets/enhanced_labeled_data.csv"
                    })
                    run_specific_task("train_ai_task", {
                        "data_path": "datasets/enhanced_labeled_data.csv",
                        "model_path": MODEL_PATH
                    })
                    st.success("🎉 AI Model retrained successfully! Please re-run the comparison.")

        else:
            st.success("✅ AI performance is within acceptable thresholds.")


elif menu == "Refine AI Training Data":
    st.title("🚀 AI Inspector: Improve Fraud Detection")

    # Upload Discrepancy File
    discrepancy_file = st.file_uploader("Upload Discrepancy Data", type=["csv"])
    labeled_file = st.file_uploader("Upload Original Labeled Dataset", type=["csv"])

    if discrepancy_file and labeled_file:
        discrepancy_path = "uploaded_discrepancy.csv"
        labeled_data_path = "uploaded_labeled_data.csv"
        improved_data_path = "improved_labeled_data.csv"

        with open(discrepancy_path, "wb") as f:
            f.write(discrepancy_file.getbuffer())
        with open(labeled_data_path, "wb") as f:
            f.write(labeled_file.getbuffer())

        # Trigger AI Inspector Agent
        with st.spinner("🧐 AI Inspector analyzing and refining labeled dataset..."):
        
            run_specific_task("refine_labeled_data_task", {
                    "discrepancy_path": discrepancy_path,
                    "labeled_data_path": labeled_data_path,
                    "output_path":improved_data_path
                })

        st.success(f"🎯 AI Inspector has generated a new labeled dataset: `{improved_data_path}`")
    
