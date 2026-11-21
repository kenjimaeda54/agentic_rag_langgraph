import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel, Field, SecretStr

load_dotenv()


APIKEY_OPENROUTER = os.environ.get("OPEN_ROUTER_API_KEY","")



class GradeAnswer(BaseModel):
    """Binary score   present in generation answer."""

    binary_score: bool = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )


llm = ChatOpenRouter(
    api_key=SecretStr(APIKEY_OPENROUTER),
    model="z-ai/glm-5.3-flash"
)


structured_output = llm.with_structured_output(GradeAnswer)

system_message = """You are a grader assessing whether an answer addresses / resolves a question \n 
     Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""

template_prompt = ChatPromptTemplate(
    [
        ("system", system_message),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),

    ]
)

answer_grader = template_prompt | structured_output


