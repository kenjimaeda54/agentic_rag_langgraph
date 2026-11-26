import os

from typing import Literal
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter
from pydantic import Field, BaseModel, SecretStr

load_dotenv()

APIKEY_OPENROUTER = os.environ.get("OPEN_ROUTER_API_KEY","")


class RouterQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["websearch", "vectorstore"] = Field(
        description="Given a user question choose to route it to web search or a vectorstore.",
    )

llm = ChatOpenRouter(
     api_key=SecretStr(APIKEY_OPENROUTER),
     model="z-ai/glm-5.3-flash"
)

system =  """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks.
Use the vectorstore for questions on these topics. For all else, use web-search."""

structed_llm = llm.with_structured_output(RouterQuery)

router_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",system),
        ("human", "{question}")
    ]
)

question_router = router_prompt | structed_llm