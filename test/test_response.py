import os
import sys
from pathlib import Path
# Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))


from pydantic import BaseModel, Field
import pytest
from langsmith import testing as t
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=env_path)


from email_assistant.eval.email_dataset import email_inputs, response_criteria_list, email_names, triage_outputs_list, expected_tool_calls
from email_assistant.email_assistant import email_assistant
from email_assistant.eval.prompts import RESPONSE_CRITERIA_SYSTEM_PROMPT
from email_assistant.utils import format_messages_string

criteria_eval_llm = init_chat_model(
    "google_genai:gemini-2.0-flash-lite",
    temperature=0.0
) 

def create_response_test_cases():
    """Create test cases for parametrized criteria evaluation with LangSmith.
    Only includes emails that require a response (triage_output == "respond").
    These are more relevant / interesting for testing tool calling / response quality. 
    """
    
    # Create tuples of (email_input, email_name, criteria) for parametrization
    # Only include emails that require a response (triage_output == "respond")
    test_cases = []
    for i, (email_input, email_name, criteria, triage_output, expected_calls) in enumerate(zip(
        email_inputs, email_names, response_criteria_list, triage_outputs_list, expected_tool_calls
    )):
        if triage_output == "respond":
            # No need to include triage_output since we're filtering for "respond" only
            # Each test case is (email_input, email_name, criteria, expected_calls)
            test_cases.append((email_input, email_name, criteria, expected_calls))
    
    print(f"Created {len(test_cases)} test cases for emails requiring responses")
    return test_cases


# Reference output key
@pytest.mark.langsmith(output_keys=["criteria"])
# Variable names and a list of tuples with the test cases
# Each test case is (email_input, email_name, criteria, expected_calls)
@pytest.mark.parametrize("email_input,email_name,criteria,expected_calls",create_response_test_cases())
def test_response_criteria_evaluation(email_input, email_name, criteria, expected_calls):
    class CriteriaGrade(BaseModel):
        """Score the response against specific criteria."""
        grade: bool = Field(description="Does the response meet the provided criteria?")
        justification: str = Field(description="The justification for the grade and score, including specific examples from the response.")
        
    criteria_eval_structured_llm = criteria_eval_llm.with_structured_output(CriteriaGrade)    
    
    response = email_assistant.invoke({"email_input": email_input})    
    # Evaluate against criteria
    all_messages_str = format_messages_string(response['messages'])
    
    eval_result = criteria_eval_structured_llm.invoke([
        {"role": "system",
            "content": RESPONSE_CRITERIA_SYSTEM_PROMPT},
        {"role": "user",
            "content": f"""\n\n Response criteria: {criteria} \n\n Assistant's response: \n\n {all_messages_str} \n\n Evaluate whether the assistant's response meets the criteria and provide justification for your evaluation."""}
    ])
    
     # Log feedback response
    t.log_outputs({
        "justification": eval_result.justification,
        "response": all_messages_str,
    })
    # Pass feedback key
    assert eval_result.grade