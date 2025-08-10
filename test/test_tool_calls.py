
import os
import sys
from pathlib import Path
# Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
import uuid
import importlib
import pytest
from langsmith import testing as t



from email_assistant.email_assistant import email_assistant
from email_assistant.utils import extract_tool_calls, format_messages_string
from email_assistant.eval.prompts import RESPONSE_CRITERIA_SYSTEM_PROMPT
from email_assistant.eval.email_dataset import email_inputs, expected_tool_calls

from dotenv import load_dotenv

load_dotenv(dotenv_path="./../.env")



# Reference output key
@pytest.mark.langsmith(output_keys=["expected_calls"])
@pytest.mark.parametrize(
        "email_input, expected_calls",
        [   # Pick some examples with e-mail reply expected
            (email_inputs[0],expected_tool_calls[0]),
            (email_inputs[3],expected_tool_calls[3]),
            (email_inputs[1],expected_tool_calls[1]),
            (email_inputs[5],expected_tool_calls[5]),
            (email_inputs[6],expected_tool_calls[6]),
            (email_inputs[7],expected_tool_calls[7]),
            (email_inputs[8],expected_tool_calls[8]),
            (email_inputs[9],expected_tool_calls[9]),
            (email_inputs[10],expected_tool_calls[10]),
            (email_inputs[11],expected_tool_calls[11]),
        ],
    )
def test_email_dataset_tool_calls(email_input, expected_calls):
    """Test if email processing contains expected tool calls."""
    
    # Run the email assistant
    result = email_assistant.invoke({"email_input": email_input})
    
    # Extract the tool calls from the messages list
    extracted_tool_calls = extract_tool_calls(result["messages"])
    
    # Check if all expected tool calls are in the extracted ones
    missing_calls = [call for call in expected_calls if call.lower() not in extracted_tool_calls]
    
    # Log minimal inputs for LangSmith
    t.log_outputs({
            "missing_Calls": missing_calls, 
            "extracted_tool_calls": expected_tool_calls,
            "response": format_messages_string(result["messages"]), 
        })
    
    # Test passes if no expected calls are missing
    assert len(missing_calls) == 0
    
    