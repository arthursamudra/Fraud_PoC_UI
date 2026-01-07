
import streamlit as st
import streamlit.components.v1 as components
import folium
from streamlit_folium import folium_static
from folium.plugins import HeatMap
from geopy.geocoders import Nominatim
import pandas as pd
from sklearn.utils import resample
import time
from crew import run_specific_task

# Constants
MODEL_PATH = "ai_fraud_model.pkl"
AI_OUTPUT_PATH = "ai_fraud_results.csv"
RULES_OUTPUT_PATH = "rules_fraud_results.csv"

# Initialize geolocator
geolocator = Nominatim(user_agent="fraud_heatmap")

def get_lat_lon(location):
    """ Convert city/country names into latitude & longitude. """
    try:
        loc = geolocator.geocode(location)
        if loc:
            return loc.latitude, loc.longitude
    except:
        return None, None
    return None, None

# Custom CSS to Fix Text Visibility & Improve UI
st.markdown(
    """
    <style>
        /* Background color */
        body {
            background-color: #121212;
            font-family: 'Arial', sans-serif;
        }

        /* Glossy Header */
        .header {
            background: linear-gradient(135deg, #232526, #414345);
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.5);
            text-align: center;
            font-size: 28px;
            font-weight: bold;
            color: #00d4ff;
            letter-spacing: 1px;
            margin-bottom: 20px;
        }

        /* Elegant Card Styling */
        .card {
            background: rgba(255, 255, 255, 0.15);
            border-radius: 12px;
            padding: 25px;
            box-shadow: 0px 4px 15px rgba(0, 212, 255, 0.3);
            margin-bottom: 20px;
            transition: transform 0.2s, box-shadow 0.2s;
        }

        .card:hover {
            transform: scale(1.02);
            box-shadow: 0px 6px 25px rgba(0, 212, 255, 0.4);
        }

        /* Ensuring text is visible */
        .card-content {
            color: #222222; /* Changed to Dark Gray for visibility */
            font-size: 18px;
            line-height: 1.6;
            padding: 10px;
        }

        /* Navigation Sidebar */
        .sidebar .stSelectbox label {
            color: white;
            font-size: 16px;
        }

        /* Stylish Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #00d4ff, #0072ff);
            border: none;
            color: white;
            padding: 12px 22px;
            font-size: 16px;
            border-radius: 8px;
            transition: background 0.3s, transform 0.2s;
        }

        .stButton > button:hover {
            background: linear-gradient(135deg, #0072ff, #00d4ff);
            transform: scale(1.05);
        }

    </style>
    """,
    unsafe_allow_html=True
)

# Sidebar Navigation
menu = st.sidebar.selectbox(
    "Navigation",
    ["Home", "Train Model", "Detect Fraud", "Compare AI vs Rules", "Refine AI Training Data"]
)

# Home Page
if menu == "Home":
    st.markdown('<div class="header">Fraud Detection System</div>', unsafe_allow_html=True)

    # Card 1 - Introduction
    st.markdown(
        """
        <div class="card">
            <div class="card-content">
                <p><b>Welcome to the Fraud Detection System</b> – your <b>AI-powered</b> solution to safeguard financial transactions.  
                Fraud is a growing issue in the digital world, and our system provides <b>AI-based</b> and <b>rules-based</b> methods  
                to detect fraudulent activities efficiently.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Card 2 - Features
    st.markdown(
        """
        <div class="card">
            <div class="card-content">
                <h3>What You Can Do</h3>
                <ul>
                    <li><b>Train AI Model:</b> Upload a labeled dataset to train the fraud detection AI.</li>
                    <li><b>Detect Fraud:</b> Analyze transactions using both <b>AI</b> and <b>rules-based</b> detection methods.</li>
                    <li><b>Compare AI vs. Rules:</b> Evaluate AI predictions against traditional rule-based approaches.</li>
                    <li><b>Refine AI Training Data:</b> Improve fraud detection accuracy by refining and enhancing datasets.</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Card 3 - How It Works
    st.markdown(
        """
        <div class="card">
            <div class="card-content">
                <h3>How Fraud Detection Works</h3>
                <ul>
                    <li><b>AI-Based Detection:</b> Uses machine learning models to detect hidden fraud patterns.</li>
                    <li><b>Rules-Based Detection:</b> Applies predefined fraud detection rules.</li>
                    <li><b>Hybrid Approach:</b> Combining both AI and rules leads to higher fraud detection accuracy.</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Train Model Page
elif menu == "Train Model":
    # Custom CSS for a Clean UI
    st.markdown(
        """
        <style>
            /* General Page Styling */
            body {
                background-color: #121212;
                font-family: 'Arial', sans-serif;
            }

            /* Glossy Header */
            .header {
                background: linear-gradient(135deg, #232526, #414345);
                padding: 20px;
                border-radius: 12px;
                box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.5);
                text-align: center;
                font-size: 28px;
                font-weight: bold;
                color: #00d4ff;
                letter-spacing: 1px;
                margin-bottom: 30px;
            }

            /* Training Log Terminal */
            .terminal {
                background: black;
                color: lime;
                font-family: 'Courier New', monospace;
                padding: 15px;
                border-radius: 8px;
                height: 200px;
                overflow-y: auto;
                box-shadow: 0px 4px 10px rgba(0, 255, 0, 0.3);
            }

        </style>
        """,
        unsafe_allow_html=True
    )

    # Page Header
    st.markdown('<div class="header">Train AI Model</div>', unsafe_allow_html=True)

    # Upload Section (Without a Card)
    st.markdown("### 📂 Upload Labeled Dataset (CSV)")
    uploaded_labeled_file = st.file_uploader("", type=["csv"], label_visibility="collapsed")

    # AI Training Process
    if uploaded_labeled_file:
        st.markdown("### ⏳ Training Progress")
        progress_bar = st.progress(0)

        # Simulated Training Process
        log_output = []
        terminal_placeholder = st.empty()

        for i in range(1, 101, 20):
            time.sleep(1)  # Simulate Training
            progress_bar.progress(i / 100)  # Update Progress Bar

            # Simulate AI training logs
            log_output.append(f"[INFO] Processing step {i}% complete...")
            terminal_placeholder.markdown(f'<div class="terminal">{"<br>".join(log_output)}</div>', unsafe_allow_html=True)

        # Final Step: Training Completion
        time.sleep(1)
        progress_bar.progress(1.0)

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

        st.success("AI Model trained successfully in Initial Mode!")

elif menu == "Detect Fraud":
  # Custom CSS to Ensure the Table is Fully Visible
    st.markdown(
        """
        <style>
            /* Glossy Header */
            .header {
                background: linear-gradient(135deg, #1e1e1e, #3a3a3a);
                padding: 25px;
                border-radius: 12px;
                box-shadow: 0px 6px 15px rgba(0, 0, 0, 0.6);
                text-align: center;
                font-size: 32px;
                font-weight: bold;
                color: #00d4ff;
                letter-spacing: 1px;
                margin-bottom: 40px;
            }

            /* Stylish Buttons */
            .stButton > button {
                background: linear-gradient(135deg, #00d4ff, #0072ff);
                border: none;
                color: white;
                padding: 14px 24px;
                font-size: 16px;
                border-radius: 10px;
                transition: all 0.3s ease-in-out;
                margin-top: 15px;
                font-weight: bold;
            }

            .stButton > button:hover {
                background: linear-gradient(135deg, #0072ff, #00d4ff);
                transform: scale(1.08);
                box-shadow: 0px 5px 15px rgba(0, 212, 255, 0.4);
            }

            /* Make Table Fit Within Screen */
            .block-container {
                max-width: 900px !important; /* Prevents overflow */
            }

        </style>
        """,
        unsafe_allow_html=True
    )

    # Page Header
    st.markdown('<div class="header">Detect Fraud in Transactions</div>', unsafe_allow_html=True)

    # Upload Section
    st.markdown("### 📂 Upload Transaction Dataset")
    uploaded_transaction_file = st.file_uploader("", type=["csv"], label_visibility="collapsed")

    if uploaded_transaction_file:
        # Load transactions
        transaction_data_path = "uploaded_transactions.csv"
        with open(transaction_data_path, "wb") as f:
            f.write(uploaded_transaction_file.getbuffer())
        transactions = pd.read_csv(transaction_data_path)

        # Ensure FraudLabel column exists for live updates
        if "FraudLabel" not in transactions.columns:
            transactions["FraudLabel"] = "🔄 Processing..."
        if "FraudProbability" not in transactions.columns:
            transactions["FraudProbability"] = "🔄"

        # Move FraudLabel and FraudProbability to the front for visibility
        ordered_columns = ["FraudLabel", "FraudProbability"] + [col for col in transactions.columns if col not in ["FraudLabel", "FraudProbability"]]
        transactions = transactions[ordered_columns]

        # Display Live Updates Section
        st.markdown("### 🔍 Live Fraud Detection")
        live_table = st.empty()  # Empty container for real-time updates

        # Buttons to trigger detection
        col1, col2 = st.columns(2)
        with col1:
            ai_button = st.button("Run AI Fraud Detection")
        with col2:
            rules_button = st.button("Run Rules-Based Detection")

        # AI Fraud Detection
        if ai_button:
            with st.spinner("Running AI Fraud Detection... Please wait."):
                run_specific_task("detect_ai_fraud_task", {
                    "transaction_data_path": transaction_data_path,
                    "model_path": MODEL_PATH,
                    "ai_output_path": AI_OUTPUT_PATH,
                })

                # Load AI results
                ai_results = pd.read_csv(AI_OUTPUT_PATH)
                ai_results["FraudLabel"] = ai_results["FraudPrediction"].apply(
                    lambda x: "Fraud" if x == 1 else "Legitimate"
                )

                # Process transactions dynamically (One row at a time)
                for i, row in ai_results.iterrows():
                    transaction_id = row["TransactionID"]

                    # Update FraudLabel and FraudProbability dynamically
                    transactions.loc[transactions["TransactionID"] == transaction_id, ["FraudLabel", "FraudProbability"]] = (
                        row["FraudLabel"], row["FraudProbability"]
                    )

                    # Render updated transactions (No extra tables created!)
                    live_table.dataframe(transactions, width=900)  # Keeps it within view

                    # Short delay for real-time effect
                    time.sleep(0.3)

                st.success("✅ AI Fraud Detection completed!")

        # Rules-Based Detection
        if rules_button:
            with st.spinner("Running Rules-Based Fraud Detection... Please wait."):
                run_specific_task("detect_rules_fraud_task", {
                    "transaction_data_path": transaction_data_path,
                    "rules_output_path": RULES_OUTPUT_PATH,
                })

                # Load Rules-based results
                rules_results = pd.read_csv(RULES_OUTPUT_PATH)
                rules_results["FraudLabel"] = rules_results["FraudPrediction"].apply(
                    lambda x: "Fraud" if x == 1 else "Legitimate"
                )

                # Process transactions dynamically (One row at a time)
                for i, row in rules_results.iterrows():
                    transaction_id = row["TransactionID"]

                    # Update FraudLabel dynamically
                    transactions.loc[transactions["TransactionID"] == transaction_id, "FraudLabel"] = row["FraudLabel"]

                    # Render updated transactions (No extra tables created!)
                    live_table.dataframe(transactions, width=900)  # Keeps it within view

                    # Short delay for real-time effect
                    time.sleep(0.3)

                st.success("✅ Rules-Based Fraud Detection completed!")
    
elif menu == "Compare AI vs Rules":
    st.markdown('<div class="header">✨ Compare AI vs Rules-Based Fraud Detection</div>', unsafe_allow_html=True)

    # Ensure AI Model Exists
    try:
        with open(MODEL_PATH, "rb") as f:
            st.success("✅ AI model loaded successfully!")
    except FileNotFoundError:
        st.error("AI model not found! Please train the model first in the 'Train Model' section.")
        st.stop()

    # File Uploads
    uploaded_transaction_file = st.file_uploader("📂 Upload Transaction Dataset", type=["csv"])
    labeled_file = st.file_uploader("📂 Upload Labeled Dataset (for comparison)", type=["csv"])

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
        required_columns = {"TransactionID", "FraudLabel", "Comment", "Location"}
        if not required_columns.issubset(labeled_data.columns):
            st.error(f"Labeled dataset must contain the following columns: {required_columns}.")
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

        # Load AI & Rule-Based Results
        ai_results = pd.read_csv(AI_OUTPUT_PATH)
        rule_results = pd.read_csv(RULES_OUTPUT_PATH)

        # Merge with Labeled Data
        ai_results = ai_results.merge(
            labeled_data[["TransactionID", "FraudLabel", "Comment", "Location"]],
            on="TransactionID",
            how="left"
        )
        rule_results = rule_results.merge(
            labeled_data[["TransactionID", "FraudLabel", "Comment", "Location"]],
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
            "FraudLabel_AI": "FraudLabel",
            "Comment_AI": "FraudComment",
            "FraudPrediction_AI": "AI_Prediction",
            "FraudProbability": "AI_Probability",
            "FraudPrediction_Rule": "Rule_Prediction",
            "FraudReason": "Rule_FraudReason"
        }, inplace=True)

        # Extract "Location" from correct column names
        if "Location_x_AI" in comparison_table.columns and "Location_y_AI" in comparison_table.columns:
            comparison_table["Location"] = comparison_table["Location_x_AI"].combine_first(comparison_table["Location_y_AI"])

        # If AI's Location is missing, fallback to Rules-based Location
        elif "Location_x_Rule" in comparison_table.columns and "Location_y_Rule" in comparison_table.columns:
            comparison_table["Location"] = comparison_table["Location_x_Rule"].combine_first(comparison_table["Location_y_Rule"])

        # Drop unnecessary duplicate columns
        comparison_table.drop(columns=[
            "Location_x_AI", "Location_y_AI", "Location_x_Rule", "Location_y_Rule"
        ], errors="ignore", inplace=True)

        # Final check: Ensure "Location" exists
        if "Location" not in comparison_table.columns:
            st.error("The 'Location' column is missing after merging. Please check your dataset!")
            st.write("Available Columns:", comparison_table.columns.tolist())
            st.stop()

        
        # 🔥 **Heatmap of Fraudulent Transactions**
        st.markdown("🌍 **Fraud Detection Heatmap**")
        
        # Filter only fraudulent transactions
        fraud_locations = comparison_table[comparison_table["FraudLabel"] == 1]["Location"].dropna().unique()

        # Convert locations to latitude & longitude
        location_coords = [get_lat_lon(loc) for loc in fraud_locations]
        valid_coords = [coord for coord in location_coords if coord != (None, None)]


        if valid_coords:
            # Create base map centered at global view
            m = folium.Map(location=[20, 0], zoom_start=2)

            # Add fraud heatmap layer
            HeatMap(valid_coords, radius=15).add_to(m)

            # Display map
            folium_static(m)
        else:
            st.warning("⚠️ No valid locations available for heatmap.")

        # **AI vs Rules-Based Table**
        st.markdown("🔍 **AI vs Rules-Based Transaction Comparison**")

        # Highlight discrepancies
        comparison_table["Discrepancy"] = comparison_table.apply(
            lambda row: "Yes" if row["AI_Prediction"] != row["FraudLabel"] else "No",
            axis=1
        )

        # Display table
        st.dataframe(comparison_table.style.apply(
            lambda x: ['background-color: #ffcccc' if x.Discrepancy == "Yes" else '' for i in x.index],
            axis=1
        ))

         # Save Discrepancies for Retraining
        discrepancies = comparison_table[comparison_table["Discrepancy"] == "Yes"]
        discrepancy_path = "data/discrepancy.csv"
        discrepancies.to_csv(discrepancy_path, index=False)

        st.success(f"🔍 Discrepancies identified and saved to `{discrepancy_path}` for AI retraining.")


        # 📊 **Metrics Calculation**
        from sklearn.metrics import accuracy_score, precision_score, recall_score

        ai_accuracy = accuracy_score(comparison_table["FraudLabel"], comparison_table["AI_Prediction"])
        ai_precision = precision_score(comparison_table["FraudLabel"], comparison_table["AI_Prediction"], zero_division=1)
        ai_recall = recall_score(comparison_table["FraudLabel"], comparison_table["AI_Prediction"], zero_division=1)

        rule_accuracy = accuracy_score(comparison_table["FraudLabel"], comparison_table["Rule_Prediction"])
        rule_precision = precision_score(comparison_table["FraudLabel"], comparison_table["Rule_Prediction"], zero_division=1)
        rule_recall = recall_score(comparison_table["FraudLabel"], comparison_table["Rule_Prediction"], zero_division=1)

        # Display Metrics
        st.subheader("📊 Model Performance Comparison")

        # Custom CSS for stylish cards
        st.markdown(
            """
            <style>
                .metric-container {
                    display: flex;
                    justify-content: space-between;
                    gap: 20px;
                }

                .metric-card {
                    background: white;
                    padding: 20px;
                    border-radius: 12px;
                    box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1);
                    text-align: center;
                    width: 48%;
                }

                .metric-title {
                    font-size: 18px;
                    font-weight: bold;
                    color: #333;
                }

                .metric-value {
                    font-size: 24px;
                    font-weight: bold;
                    color: #0072ff;
                    margin-top: 5px;
                }

                .metric-label {
                    font-size: 14px;
                    color: #666;
                    margin-top: -5px;
                }
            </style>
            """,
            unsafe_allow_html=True
        )

        # Use Streamlit columns for proper layout
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">🤖 AI Model Performance</div>
                    <div class="metric-value">{ai_accuracy:.2%}</div>
                    <div class="metric-label">Accuracy</div>
                    <div class="metric-value">{ai_precision:.2%}</div>
                    <div class="metric-label">Precision</div>
                    <div class="metric-value">{ai_recall:.2%}</div>
                    <div class="metric-label">Recall</div>
                </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">📜 Rules-Based Performance</div>
                    <div class="metric-value">{rule_accuracy:.2%}</div>
                    <div class="metric-label">Accuracy</div>
                    <div class="metric-value">{rule_precision:.2%}</div>
                    <div class="metric-label">Precision</div>
                    <div class="metric-value">{rule_recall:.2%}</div>
                    <div class="metric-label">Recall</div>
                </div>
            """, unsafe_allow_html=True)


        # Observations Section
        st.subheader("📝 **Observations**")
        st.markdown("""
        - **AI Model**:
            - Learns evolving fraud trends.
            - Can improve over time with retraining.
        - **Rules-Based Model**:
            - Good for fixed patterns but fails against novel fraud.
        """)

        # Trigger Retraining if AI Performance is Low
        if ai_precision < 0.80 or ai_recall < 0.80:
            st.warning("⚠️ AI performance is below optimal. Retraining recommended!")
            retrain_button = st.button("Retrain AI Model")

            if retrain_button:
                with st.spinner("Retraining AI Model..."):
                    run_specific_task("train_ai_task", {
                        "data_path": "datasets/enhanced_labeled_data.csv",
                        "model_path": MODEL_PATH
                    })
                    st.success("AI Model retrained successfully! Re-run the comparison.")

elif menu == "Refine AI Training Data":
    st.markdown('<div class="header">🧠 Enhance AI Training Data</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        discrepancy_file = st.file_uploader("Upload Discrepancy CSV", type=["csv"])
    with col2:
        labeled_file = st.file_uploader("Upload Original Labeled Data", type=["csv"])

    if discrepancy_file and labeled_file:
        discrepancy_path = "uploaded_discrepancy.csv"
        labeled_path = "uploaded_labeled.csv"
        output_path = "enhanced_dataset.csv"

        with open(discrepancy_path, "wb") as f:
            f.write(discrepancy_file.getbuffer())
        with open(labeled_path, "wb") as f:
            f.write(labeled_file.getbuffer())

        # Run enhanced dataset generation
        with st.spinner("🧠 AI is generating improved training data..."):
            enhanced_path, new_rows = run_specific_task("refine_labeled_data_task", {
                "discrepancy_path": discrepancy_path,
                "labeled_data_path": labeled_path,
                "output_path": output_path
            })

        enhanced_df = pd.read_csv(enhanced_path)

        # 🧾 Summary
        st.markdown("### ✅ Summary")
        st.markdown(f"""
            - Original Dataset Size: **{pd.read_csv(labeled_path).shape[0]}**
            - New Synthetic Transactions Added: **{len(new_rows)}**
            - Final Enhanced Dataset Size: **{enhanced_df.shape[0]}**
        """)

        st.markdown("### 🆕 Sample of New Synthetic Transactions")
        st.dataframe(pd.DataFrame(new_rows).head(10))

        st.markdown("### 📥 Download Enhanced Dataset")
        st.download_button(
            "📥 Download CSV",
            data=enhanced_df.to_csv(index=False),
            file_name="enhanced_labeled_data.csv",
            mime="text/csv"
        )