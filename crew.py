import yaml
import pandas as pd

from crewai import Agent, Task, Crew, Process
from tools.ai_detection import train_or_retrain_ai_model_tool, ai_fraud_detection_tool
from tools.rule_based import rule_based_detection_tool
from tools.improve_labeled_dataset import improve_labeled_dataset_tool

# Load OpenAI API Key from Environment Variable
import os
os.environ["OPENAI_API_KEY"] = ""




# Load YAML configuration files
def load_yaml(file_path):
    with open(file_path, "r") as file:
        return yaml.safe_load(file)


# Load YAML configurations
agents_config = load_yaml("config/agents.yaml")
tasks_config = load_yaml("config/tasks.yaml")

# Define Inspector Agent
inspector = Agent(
    role="AI Inspector",
    goal="Refine fraud detection by learning from AI discrepancies.",
    backstory="An expert AI-powered fraud analyst that extracts fraud patterns.",
    tools=[improve_labeled_dataset_tool]
)


# Initialize agents
ai_agent = Agent(
    role=agents_config["ai_agent"]["role"],
    goal=agents_config["ai_agent"]["goal"],
    backstory=agents_config["ai_agent"]["backstory"],
    tools=[train_or_retrain_ai_model_tool, ai_fraud_detection_tool],
)

rules_agent = Agent(
    role=agents_config["rules_agent"]["role"],
    goal=agents_config["rules_agent"]["goal"],
    backstory=agents_config["rules_agent"]["backstory"],
    tools=[rule_based_detection_tool],
)

# Initialize tasks
train_ai_task = Task(
    description=tasks_config["train_ai_task"]["description"],
    expected_output=tasks_config["train_ai_task"]["expected_output"],
    agent=ai_agent,
)

detect_ai_fraud_task = Task(
    description=tasks_config["detect_ai_fraud_task"]["description"],
    expected_output=tasks_config["detect_ai_fraud_task"]["expected_output"],
    agent=ai_agent,
)

detect_rules_fraud_task = Task(
    description=tasks_config["detect_rules_fraud_task"]["description"],
    expected_output=tasks_config["detect_rules_fraud_task"]["expected_output"],
    agent=rules_agent,
)

# Define Task
refine_labeled_data_task = Task(
    description="Analyze AI's mistakes and generate a refined labeled dataset for better fraud detection.",
    expected_output="A refined labeled dataset with improved fraud patterns.",
    tools=[improve_labeled_dataset_tool],
    agent=inspector,
)

# Crew initialization
fraud_detection_crew = Crew(
    agents=[ai_agent, rules_agent],
    tasks=[train_ai_task, detect_ai_fraud_task, detect_rules_fraud_task],
    process=Process.sequential,
)


def run_specific_task(task_name: str, inputs: dict):
    """
    Execute a specific task by directly invoking its associated tool.

    Parameters:
    - task_name: The name of the task to execute (e.g., "train_ai_task").
    - inputs: A dictionary of inputs required by the tool.

    Example:
        run_specific_task("train_ai_task", {"labeled_data_path": "data.csv", "model_path": "model.pkl"})
    """
    task_mapping = {
        "train_ai_task": train_or_retrain_ai_model_tool,
        "detect_ai_fraud_task": ai_fraud_detection_tool,
        "detect_rules_fraud_task": rule_based_detection_tool,
        "refine_labeled_data_task": improve_labeled_dataset_tool
    }

    if task_name not in task_mapping:
        raise ValueError(f"Invalid task name: {task_name}. Available tasks: {list(task_mapping.keys())}")

    # Get the specific tool associated with the task
    tool_function = task_mapping[task_name]

    # Invoke the tool with the provided inputs
    print(f"[DEBUG] Executing task: {task_name} with inputs: {inputs}")
    result = tool_function.run(**inputs)
    print(f"[DEBUG] Task {task_name} completed. Result: {result}")

    return result