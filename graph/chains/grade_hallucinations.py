import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel, Field, SecretStr

load_dotenv()

APIKEY_OPENROUTER = os.environ.get("OPEN_ROUTER_API_KEY","")


class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""

    binary_score: str = Field(
        description="Answer is grounded in the facts 'yes' or 'no'"
    )


llm = ChatOpenRouter(
    api_key=SecretStr(APIKEY_OPENROUTER),
    model="z-ai/glm-5.3-flash"
)

structed_output = llm.with_structured_output(GradeHallucinations)

system_message = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n 
     Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""

template_prompt = ChatPromptTemplate(
    [
        ("system", system_message),
        ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
    ]
)

hallucinations_grader = template_prompt | structed_output