import os
import sys
from pathlib import Path
# Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from langsmith import Client
from dotenv import load_dotenv

from email_assistant.eval.email_dataset import examples_triage
from email_assistant.email_assistant import email_assistant


from rich.console import Console
console = Console()
# Initialize LangSmith client
load_dotenv(dotenv_path="./../.env")
client = Client()


# Dataset name
dataset_name = "E-mail Triage Evaluation"

# Create dataset if it doesn't exist
if not client.has_dataset(dataset_name=dataset_name):
    dataset = client.create_dataset(
        dataset_name, 
        description="Dataset for email triage evaluation"
    )
    
    client.create_examples(
        dataset_id=dataset.id,
        examples=examples_triage
    )

def target_email_assistant(inputs: dict) -> dict:
    """Process an email through the workflow-based email assistant."""
    response = email_assistant.invoke({"email_input": inputs["email_input"]})
    console.print(f"response: {response}")
    console.print(f"response.update['classification_decision']: {response['classification_decision']}")
    return {"classification_decision": response['classification_decision']}

def classification_evaluator(outputs: dict, reference_outputs: dict) -> bool:
    """Check if the answer exactly matches the expected answer."""
    console.print(f"outputs: {outputs}")
    console.print(f"reference_outputs: {reference_outputs}")
    return outputs["classification_decision"].lower() == reference_outputs["classification"].lower()

# Set to true if you want to kick off evaluation
run_expt = False
if run_expt:
    experiment_results_workflow = client.evaluate(
        # Run agent 
        target_email_assistant,
        # Dataset name   
        data=dataset_name,
        # Evaluator
        evaluators=[classification_evaluator],
        # Name of the experiment
        experiment_prefix="E-mail assistant workflow", 
        # Number of concurrent evaluations
        max_concurrency=2, 
    )