from langchain.agents import create_agent

from langchain.messages import HumanMessage, AIMessage
from pydantic import BaseModel
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from typing import Dict, Any
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

config = {"configurable": {"thread_id": "1"}}
tavily_client = TavilyClient()


class Recipe(BaseModel):
    name: str
    description: str
    url: str
    steps: list[str]


@tool
def web_search(query: str) -> Dict[str, Any]:
    """Search the web for information"""

    return tavily_client.search(query)


ingredients = input("what ingredients do you have in your fridge? ")
system_prompt = f"""
You are a personal chef assistant. The user gives you a list of its available ingredients, and 
you do a web search to find one and only one recipe that uses these ingredients.
Then you answer the user with the corresponding recipe.
Your answer is formatted by a structured ouptut, in which 'url' correspond to the link to the webpage of the recipe.
"""
user_message = (
    f"Here are the ingredients I have in my fridge: {ingredients}. Give me a recipe."
)

agent = create_agent(
    model="gpt-5-nano",
    tools=[web_search],
    system_prompt=system_prompt,
    response_format=Recipe,
    checkpointer=InMemorySaver(),
)

response = agent.invoke(
    {"messages": [HumanMessage(user_message)]},
    config,
)

answer = response["structured_response"]
formatted_answer = f"""
NAME: {answer.name} \n
DESCRIPTION: {answer.description} \n
LINK: {answer.url} \n
STEPS:
{'-' + ('\n- ').join(answer.steps)}
"""
print(formatted_answer)
