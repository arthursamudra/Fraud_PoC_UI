import pandas as pd
from langchain.chat_models import ChatOpenAI
from crewai_tools import tool
from io import StringIO
from typing import Tuple, List, Dict

import os
from dotenv import load_dotenv

load_dotenv()  # Load .env

# Debug: ensure key is loaded
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not loaded!")

# Define LLM Tool
llm = ChatOpenAI(model_name="gpt-4", temperature=0.7)

@tool
def improve_labeled_dataset_tool(discrepancy_path: str, labeled_data_path: str, output_path: str):
    """
    Enhances the original labeled dataset by:
    1. Analyzing discrepancies between AI and rule-based results.
    2. Generating new synthetic transactions based on those discrepancies using LLM.
    3. Ensuring newly generated TransactionIDs do not overlap with existing ones.

    Returns:
        output_path: path to the saved enhanced dataset
        new_rows_dict: list of new synthetic transactions as dictionaries (for UI display)
    """ 

    labeled_df = pd.read_csv(labeled_data_path)
    discrepancy_df = pd.read_csv(discrepancy_path)

    existing_ids = set(labeled_df["TransactionID"].astype(str).unique())
    sample_existing_ids = list(existing_ids)[:10]

    num_new_transactions = len(discrepancy_df) * 5

    prompt = f"""
    You are a fraud data augmentation expert assisting in improving an AI fraud detection model.

    ---

    You are provided two datasets:
    1. 📄 Original labeled dataset — shows real transaction samples with `FraudLabel` = 1 (fraud) or 0 (legitimate).
    2. ⚠️ Discrepancy dataset — these are real transactions the AI **misclassified**, indicating where the model struggles.

    ---

    📄 Sample original data:
    {labeled_df.head(5).to_csv(index=False)}

    ⚠️ Sample discrepancy cases:
    {discrepancy_df.head(10).to_csv(index=False)}

    ---

    🎯 Your task:
    Generate **{num_new_transactions} new synthetic transactions** designed to help the AI improve performance.

    Focus especially on **reverse-engineering the AI’s past mistakes**:
    - Identify the patterns in discrepancy examples that confused the AI.
    - Create new examples that help the AI learn to distinguish fraud from legitimate in **those tricky contexts**.

    ✅ Ensure:
    - Use a mix of transaction amounts (small, medium, high-value)
    - Include both obvious and **subtle fraud** (e.g., time anomalies, suspicious merchants, repeated UserIDs)
    - Include **edge-case legitimate transactions** that the AI may wrongly flag
    - Keep similar fraud ratio as original data (around 70% fraud)
    - Use new TransactionIDs not in this list: {sample_existing_ids}
    - Match the column headers of the original dataset
    - Use `FraudLabel` values as: `1` for fraud, `0` for legitimate

    ⚠️ Output:
    - Return strictly valid CSV only (no markdown or explanation)
    - Must include column headers
    """

    
    response = llm.invoke(prompt).content

    try:
        new_data_df = pd.read_csv(StringIO(response))

        # Remove duplicates by TransactionID if they slipped in
        new_data_df = new_data_df[~new_data_df["TransactionID"].astype(str).isin(existing_ids)]
        print(f"[✅] {len(new_data_df)} clean, unique synthetic rows after filtering.")

    except Exception as e:
        print(f"[❌] Failed to parse AI-generated data: {e}")
        new_data_df = pd.DataFrame()

    improved_df = pd.concat([labeled_df, new_data_df], ignore_index=True)
    improved_df.to_csv(output_path, index=False)

    return output_path, new_data_df.to_dict(orient="records")