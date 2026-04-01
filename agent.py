import os
import logging
import google.cloud.logging
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# --- Setup Logging and Environment ---

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()

model_name = os.getenv("MODEL")

# --- Custom Tools ---

def add_prompt_to_state(tool_context: ToolContext, prompt: str) -> dict:
    """Stores user query in state."""
    tool_context.state["PROMPT"] = prompt
    logging.info(f"[State updated] PROMPT: {prompt}")
    return {"status": "stored"}

# Wikipedia tool (for AI knowledge)
wikipedia_tool = LangchainTool(
    tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
)

# --- Agent Definitions ---

# 1. AI Knowledge Researcher
ai_researcher = Agent(
    name="ai_researcher",
    model=model_name,
    description="Fetches AI-related knowledge using Wikipedia.",
    instruction="""
    You are an AI expert.

    Your task is to answer the user's PROMPT related to Artificial Intelligence,
    Machine Learning, Deep Learning, or related technologies.

    - Use the Wikipedia tool if needed.
    - Provide accurate and concise information.

    PROMPT:
    { PROMPT }
    """,
    tools=[wikipedia_tool],
    output_key="research_data"
)

# 2. Response Formatter
response_formatter = Agent(
    name="response_formatter",
    model=model_name,
    description="Formats AI explanation clearly.",
    instruction="""
    You are an AI tutor.

    Your job is to take RESEARCH_DATA and convert it into a clear,
    simple, and easy-to-understand explanation.

    - Keep it short and informative.
    - Avoid unnecessary complexity.

    RESEARCH_DATA:
    { research_data }
    """
)

# --- Workflow ---

ai_guide_workflow = SequentialAgent(
    name="ai_guide_workflow",
    description="Handles AI-related user queries.",
    sub_agents=[
        ai_researcher,
        response_formatter
    ]
)

# --- Root Agent ---

root_agent = Agent(
    name="ai_guide_agent",
    model=model_name,
    description="Main entry point for AI Guide Agent.",
    instruction="""
    - Welcome the user to the AI Guide Assistant.
    - Ask what they want to learn about AI.
    - Save their query using 'add_prompt_to_state'.
    - Then pass control to the ai_guide_workflow.
    """,
    tools=[add_prompt_to_state],
    sub_agents=[ai_guide_workflow]
)