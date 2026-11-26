from langgraph.constants import END
from langgraph.graph import StateGraph

from graph.chains.grade_answer import answer_grader
from graph.chains.grade_hallucinations import hallucinations_grader
from graph.chains.router_query import question_router
from graph.consts import WEB_SEARCH, GENERATE, RETRIEVE, GRADE_DOCUMENTS, VECTOR_STORE
from graph.nodes import web_search, retrieve, grade_documents, generate
from graph.state import GraphState


def should_continue(state: GraphState) -> str:
    is_web_search = state["web_search"]

    if is_web_search:
        return WEB_SEARCH
    else:
        return GENERATE

def router_entry_point(state: GraphState) -> str:
    question = state["question"]
    router_query = question_router.invoke({"question": question})

    if router_query.datasource == WEB_SEARCH:
        return WEB_SEARCH
    else:
        return  RETRIEVE



def grade_generation_grounded_in_documents_and_question(state:GraphState) -> str:
    question = state["question"]
    generation = state["generation"]
    documents = state["documents"]
    score = hallucinations_grader.invoke({"generation": generation, "documents": documents})

    #abaixo e o operador := que e chamado de walrus operator, ele permite que a variavel
    # seja atribuida e avaliada na mesma expressao.
    #poderia usasr esse valor para atribuir a uma variavel e depois fazer a condicional, mas o walrus
    # operator permite fazer isso em uma unica linha.
    # if hallucination_grade := score.binary_score:
    #      answer_score = answer_grader.invoke({"generation": generation, "question": question})
    #
    #      if answer_score.binary_score == "no":
    #          return WEB_SEARCH
    #      else:
    #          return "NOT Useful"
    #
    # else:
    #     return "NOT Useful"

    if not score.binary_score:
        return "not supported"

    answer_score = answer_grader.invoke({"generation": generation, "question": question})

    if not answer_score.binary_score:
        return "not useful"
    return "useful"




workflow = StateGraph(GraphState)

workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(WEB_SEARCH, web_search)
workflow.add_node(GENERATE, generate)

workflow.set_conditional_entry_point(
    router_entry_point,
    path_map= {
        WEB_SEARCH: WEB_SEARCH,
        RETRIEVE: RETRIEVE
    }
)

workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(
    GRADE_DOCUMENTS,
    should_continue,
    path_map= {
        WEB_SEARCH: WEB_SEARCH,
        GENERATE: GENERATE
    }
)
workflow.add_conditional_edges(
    GENERATE,
    grade_generation_grounded_in_documents_and_question,
    path_map={
        "not supported": GENERATE,
        "not useful": WEB_SEARCH,
        "useful": END
    }
)
workflow.add_edge(WEB_SEARCH, GENERATE)
workflow.add_edge(GENERATE, END)

app = workflow.compile()
app.get_graph().draw_mermaid_png(output_file_path="graph.png")
