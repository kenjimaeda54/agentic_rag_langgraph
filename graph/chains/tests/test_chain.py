from sympy import pprint

from graph.chains.generation import generation_chain
from graph.chains.grade_answer import GradeAnswer, answer_grader
from graph.chains.grade_hallucinations import hallucinations_grader, GradeHallucinations
from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader
from graph.chains.router_query import question_router, RouterQuery
from ingestion import retriever


def test_retriever_document_yes():
     question = "agent memory"
     docs = retriever.invoke(question)
     doc_txt = docs[1].page_content

     binary_code: GradeDocuments = retrieval_grader.invoke(
         {"question": question, "document": doc_txt}
     )

     assert  binary_code.binary_score == "yes"


def test_retriever_document_no():
     question = "banana"
     docs = retriever.invoke(question)
     doc_txt = docs[1].page_content

     binary_code: GradeDocuments = retrieval_grader.invoke(
          {"question": question, "document": doc_txt}
     )

     assert binary_code.binary_score == "no"


def test_generation_prompt():
     question = "agent memory"
     docs = retriever.invoke(question)
     generation = generation_chain.invoke({"context": docs, "question": question})
     pprint(generation)


def test_hallucination_grader_answer_yes():
     question = "agent memory"
     docs = retriever.invoke(question)
     doc_txt = docs[1].page_content
     generation = generation_chain.invoke({"context": docs, "question": question})

     binary_code: GradeHallucinations = hallucinations_grader.invoke(
          {"generation": generation, "documents": doc_txt}
     )


     assert binary_code.binary_score

def test_hallucination_grader_answer_no():
     question = "pizza"
     docs = retriever.invoke(question)
     doc_txt = docs[1].page_content
     generation = generation_chain.invoke({"context": docs, "question": question})

     binary_code: GradeHallucinations = hallucinations_grader.invoke(
          {"generation": generation, "documents": doc_txt}
     )
     assert not binary_code.binary_score

def test_answer_grader_answer_yes():
     question = "agent memory"
     docs = retriever.invoke(question)
     doc_txt = docs[1].page_content
     generation = generation_chain.invoke({"context": doc_txt, "question": question})

     binary_code: GradeAnswer = answer_grader.invoke(
          {"generation": generation, "question": question}
     )


     assert binary_code.binary_score

def test_answer_grader_answer_no():
     question = "pizza"
     docs = retriever.invoke(question)
     doc_txt = docs[1].page_content
     generation = generation_chain.invoke({"context": doc_txt, "question": question})

     binary_code: GradeAnswer = answer_grader.invoke(
          {"generation": generation, "question": question}
     )
     assert not binary_code.binary_score

def test_route_query_vectorstore():
     question = "agent memory"
     router_query: RouterQuery = question_router.invoke({"question": question})

     assert router_query.datasource == "vectorstore"

def test_route_query_web_search():
     question = "what is pizza"
     router_query: RouterQuery = question_router.invoke({"question": question})

     assert router_query.datasource == "websearch"
