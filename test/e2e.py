import os
import sys
from pathlib import Path
# Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from rich.console import Console
# from langchain.globals import set_debug

# set_debug(True)
from email_assistant.eval.email_dataset import email_inputs, response_criteria_list
from email_assistant.email_assistant import email_assistant
from email_assistant.eval.prompts import RESPONSE_CRITERIA_SYSTEM_PROMPT
from email_assistant.utils import format_messages_string


env_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=env_path)
console = Console()



class CriteriaGrade(BaseModel):
    """Score the response against specific criteria."""
    justification: str = Field(description="The justification for the grade and score, including specific examples from the response.")
    grade: bool = Field(description="Does the response meet the provided criteria?")
    
# Create a global LLM for evaluation to avoid recreating it for each test
criteria_eval_llm = init_chat_model(
    "google_genai:gemini-2.0-flash-lite",
    temperature=0.0
) 
criteria_eval_structured_llm = criteria_eval_llm.with_structured_output(CriteriaGrade)

email_input = email_inputs[0]
# console.print("Email Input:", email_input)
success_criteria = response_criteria_list[0]
# console.print("Success Criteria:", success_criteria)

response = email_assistant.invoke({"email_input": email_input})

all_messages_str = format_messages_string(response['messages'])

eval_result = criteria_eval_structured_llm.invoke([
        {"role": "system",
            "content": RESPONSE_CRITERIA_SYSTEM_PROMPT},
        {"role": "user",
            "content": f"""\n\n Response criteria: {success_criteria} \n\n Assistant's response: \n\n {all_messages_str} \n\n Evaluate whether the assistant's response meets the criteria and provide justification for your evaluation."""}
    ])

console.print("Evalution result: ",eval_result)