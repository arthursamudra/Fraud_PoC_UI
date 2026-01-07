from crewai_tools import tool
import pandas as pd

@tool
def rule_based_detection_tool(transaction_data_path: str, rules_output_path: str) -> str:
    """
    Detect fraud in transactions using enhanced rule-based logic.

    Parameters:
    - transaction_data_path: Path to the transaction dataset (CSV).
    - rules_output_path: Path to save the results with fraud predictions.
    """
    # Load transaction data
    transaction_data = pd.read_csv(transaction_data_path)

    # Initialize FraudPrediction and FraudReason
    transaction_data["FraudPrediction"] = 0  # Default to legitimate
    transaction_data["FraudReason"] = ""  # Default to no reason

    # Rule 1: High-Value Transactions
    high_value_mask = transaction_data["Amount"] > 5000
    transaction_data.loc[high_value_mask, "FraudPrediction"] = 1
    transaction_data.loc[high_value_mask, "FraudReason"] = "High-Value Transaction"

    # Rule 2: Suspicious Merchants
    suspicious_merchant_mask = transaction_data["Merchant"].str.contains("Fake", case=False, na=False)
    transaction_data.loc[suspicious_merchant_mask, "FraudPrediction"] = 1
    transaction_data.loc[suspicious_merchant_mask, "FraudReason"] = "Suspicious Merchant"

    # Rule 3: Velocity Fraud (Rapid consecutive transactions)
    # Ensure TransactionTime is in datetime format
    transaction_data["TransactionTime"] = pd.to_datetime(transaction_data["TransactionTime"], errors="coerce")

    # Calculate the time difference in seconds for each user
    transaction_data["TransactionDelta"] = (
        transaction_data.groupby("UserID")["TransactionTime"]
        .diff()
        .dt.total_seconds()
        .fillna(9999)  # Fill NaN for the first transaction with a large value
    )
    velocity_fraud_mask = (transaction_data["TransactionDelta"] < 60) & (transaction_data["Amount"] < 100)
    transaction_data.loc[velocity_fraud_mask, "FraudPrediction"] = 1
    transaction_data.loc[velocity_fraud_mask, "FraudReason"] = "Velocity Fraud"

    # Rule 4: Evolving Fraud (Failed transactions followed by a successful one)
    transaction_data["PreviousStatus"] = transaction_data["Status"].shift(1).fillna("")
    evolving_fraud_mask = (transaction_data["PreviousStatus"] == "Failed") & (transaction_data["Status"] == "Completed")
    transaction_data.loc[evolving_fraud_mask, "FraudPrediction"] = 1
    transaction_data.loc[evolving_fraud_mask, "FraudReason"] = "Evolving Fraud"

    # Save results
    transaction_data.to_csv(rules_output_path, index=False)

    return f"Rule-based detection results saved to {rules_output_path}."
