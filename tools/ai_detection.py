from crewai_tools import tool
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib


@tool
def train_or_retrain_ai_model_tool(
    data_path: str,
    model_path: str,
    initial_training_mode: bool = False
) -> str:
    """
    Train or retrain the AI model using the provided data.
    If initial_training_mode is True, intentionally reduce model performance.

    Parameters:
    - data_path: Path to the dataset (CSV), either initial labeled data or retraining data.
    - model_path: Path to save the trained or retrained AI model.
    - retraining: Flag indicating whether this is retraining or initial training.
    - initial_training_mode: Flag to simulate lower initial precision for PoC.
    """
    # Load data
    data = pd.read_csv(data_path)

    # Define features
    features = [
        "Amount", "TransactionDelta", "AmountChange",
        "SuspiciousMerchant", "HighValueFlag", "RollingTransactionMean",
        "TransactionCountWindow"
    ]

    # Add fraud-specific features
    data["TransactionTime"] = pd.to_datetime(data["TransactionTime"])
    data["TransactionDelta"] = data.groupby("UserID")["TransactionTime"].diff().dt.total_seconds().fillna(9999)
    data["AmountChange"] = data.groupby("UserID")["Amount"].diff().fillna(0)
    data["SuspiciousMerchant"] = data["Merchant"].str.contains("Fake", case=False, na=False).astype(int)
    data["HighValueFlag"] = (data["Amount"] > 5000).astype(int)
    data["RollingTransactionMean"] = data.groupby("UserID")["Amount"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    data["TransactionCountWindow"] = data.groupby("UserID")["TransactionID"].transform(lambda x: x.rolling(3, min_periods=1).count())

    # Prepare training data
    X_train = data[features]
    y_train = data["FraudLabel"]

     # Validate class distribution
    class_distribution = y_train.value_counts()
    print("[DEBUG] Class distribution:", class_distribution.to_dict())

    if len(class_distribution) < 2:
        raise ValueError("Training data must contain at least two classes (e.g., fraud and non-fraud).")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

   
    # Use a fully configured model for retraining
    model = RandomForestClassifier(
        random_state=42,
        n_estimators=100,  # Full trees
        class_weight="balanced"
    )

    # Train model
    model.fit(X_train_scaled, y_train)

    # Save model and scaler
    joblib.dump({"model": model, "scaler": scaler, "features": features}, model_path)

    if initial_training_mode:
        return f"Initial AI model (with reduced precision) trained and saved to {model_path}."
    else:
        return f"AI model retrained with improved data and saved to {model_path}."


# @tool
# def train_ai_model_tool(labeled_data_path: str, model_path: str) -> str:
#     """
#     Train an AI model using labeled data and save it to a file.

#     Parameters:
#     - labeled_data_path: Path to the labeled dataset (CSV).
#     - model_path: Path to save the trained AI model.
#     """
#     # Load labeled data
#     labeled_data = pd.read_csv(labeled_data_path)

#     # Define features
#     features = [
#         "Amount", "TransactionDelta", "AmountChange", 
#         "SuspiciousMerchant", "HighValueFlag", "RollingTransactionMean", 
#         "TransactionCountWindow"
#     ]

#     # Add fraud-specific features
#     labeled_data["SuspiciousMerchant"] = labeled_data["Merchant"].str.contains("Fake", case=False, na=False).astype(int)
#     labeled_data["HighValueFlag"] = (labeled_data["Amount"] > 5000).astype(int)
#     labeled_data["RollingTransactionMean"] = labeled_data.groupby("UserID")["Amount"].transform(lambda x: x.rolling(3, min_periods=1).mean())
#     labeled_data["TransactionCountWindow"] = labeled_data.groupby("UserID")["TransactionID"].transform(lambda x: x.rolling(3, min_periods=1).count())

#     # Prepare training data
#     X_train = labeled_data[features]
#     y_train = labeled_data["FraudLabel"]

#     # Train model
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     model = RandomForestClassifier(random_state=42)
#     model.fit(X_train_scaled, y_train)

#     # Save model and scaler
#     joblib.dump({"model": model, "scaler": scaler, "features": features}, model_path)

#     return f"Model trained and saved to {model_path}."

@tool
def ai_fraud_detection_tool(transaction_data_path: str, model_path: str, ai_output_path: str) -> str:
    """
    Detect fraud in transaction data using a pre-trained AI model.
    """
    # Load pre-trained model
    model_data = joblib.load(model_path)
    model = model_data["model"]
    scaler = model_data["scaler"]
    features = model_data["features"]

    # Load transaction data
    transaction_data = pd.read_csv(transaction_data_path)
    transaction_data["TransactionTime"] = pd.to_datetime(transaction_data["TransactionTime"], errors="coerce")
    transaction_data["TransactionDelta"] = transaction_data.groupby("UserID")["TransactionTime"].diff().dt.total_seconds().fillna(9999)
    transaction_data["AmountChange"] = transaction_data.groupby("UserID")["Amount"].diff().fillna(0)
    transaction_data["SuspiciousMerchant"] = transaction_data["Merchant"].str.contains("Fake", case=False, na=False).astype(int)
    transaction_data["HighValueFlag"] = (transaction_data["Amount"] > 5000).astype(int)
    transaction_data["RollingTransactionMean"] = transaction_data.groupby("UserID")["Amount"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    transaction_data["TransactionCountWindow"] = transaction_data.groupby("UserID")["TransactionID"].transform(lambda x: x.rolling(3, min_periods=1).count())

    # Prepare features
    X_test = transaction_data[features]
    X_test_scaled = scaler.transform(X_test)

    # Predict fraud
    transaction_data["FraudPrediction"] = model.predict(X_test)

    # Handle predict_proba safely
    if model.n_classes_ == 2:  # Ensure two classes exist
        transaction_data["FraudProbability"] = model.predict_proba(X_test_scaled)[:, 1]
    else:
        transaction_data["FraudProbability"] = model.predict_proba(X_test_scaled)[:, 0]  # Handle single-class output

    # Save results
    transaction_data.to_csv(ai_output_path, index=False)
    return f"AI Fraud detection results saved to {ai_output_path}."