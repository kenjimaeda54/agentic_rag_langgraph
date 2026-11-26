# CRAG com roteamento adaptativo (LangGraph)

Projeto de estudo de **Corrective RAG (CRAG)** (Yan et al., 2024) com um **roteador inicial** que escolhe a fonte da pergunta (web ou vectorstore) antes da recuperação. O pipeline não confia cegamente nos documentos recuperados — ele **avalia** a relevância de cada documento e, se necessário, **corrige** a recuperação fazendo busca na web. O roteamento de entrada é inspirado no Adaptive RAG (Jeong et al., 2024); o núcleo corretivo continua sendo CRAG.

## RAG simples vs CRAG com roteamento (resumo rápido)

| | RAG simples | CRAG (este projeto) |
|---|---|---|
| Roteamento inicial | — (sempre recupera) | **Roteador (`RouterQuery`)** decide `websearch` vs. `vectorstore` antes de tudo |
| Recuperação | Recupera documentos | Recupera documentos (quando roteado para `vectorstore`) |
| Avaliação | — (confia cegamente no retriever) | **Grada cada documento** (`grade_documents` + `GradeDocuments`) |
| Correção | — | Se algo for rejeitado, **busca na web** (Tavily) antes de gerar |
| Geração | Joga tudo no prompt | Usa só os documentos relevantes (+ resultados da web, se houver) |
| Verificação da resposta | — | **Grada a geração**: alucinação (`grade_hallucinations`) e se resolve a pergunta (`grade_answer`) |

> O paper original do CRAG tem ainda um terceiro estágio ("knowledge refinement", que reescreve/limpa os resultados da web) que este projeto **não** implementa — o anexo dos resultados da web no nó `web_search` já cobre o básico.

## RAG, CRAG, Self-RAG e Adaptive RAG — qual a diferença?

Todos atacam o mesmo problema — RAG "ingênuo" recupera documentos ruins e gera respostas sem checagem — mas resolvem de formas diferentes:

| | RAG simples | CRAG + roteamento (este projeto) | Self-RAG (Asai et al., 2024) | Adaptive RAG (Jeong et al., 2024) |
|---|---|---|---|---|
| Quando recupera | Sempre, toda pergunta | **Roteador inicial** decide `websearch` vs. `vectorstore`; se vectorstore, recupera sempre | O **próprio LLM decide** via token `[Retrieve]`/`[No Retrieve]` | Um **roteador inicial** classifica a pergunta: sem busca, busca única ou busca iterativa |
| Quem avalia os documentos | Ninguém | **Graders externos** (chains separadas) | O próprio LLM emite `[Relevant]`/`[Irrelevant]` no output | Graders externos (na versão com LangGraph) |
| Quem avalia a resposta | Ninguém | **Graders externos**: alucinação + answer grader | O próprio LLM emite `[Supported]`/`[Useful]` enquanto gera | Graders de hallucination/answer (mesma mecânica do CRAG) |
| Correção quando algo falha | — | O **grafo desvia**: web search (Tavily), retry de geração | O modelo regenera e escolhe o melhor segmento pontuado pelos próprios tokens | Conforme a rota: retry com web search, decompor a pergunta, etc. |
| Requisito no modelo | Qualquer LLM | Qualquer LLM | Fine-tuning para emitir os critic tokens (emulação via prompt é aproximação) | Qualquer LLM |

**A fronteira que mais confunde — CRAG vs Self-RAG:**

- No **CRAG**, a inteligência da decisão mora **fora do LLM**: funções Python (`should_continue`, `grade_generation_grounded_in_documents_and_question`) chamam chains de grader e o grafo roteia conforme os scores. Vários modelos/graders plugáveis.
- No **Self-RAG**, o julgamento vem **dentro da própria geração** — o modelo emite os tokens de crítica no texto e o parser apenas os lê para rotear. Uma chamada a menos, mas exige fine-tuning para ser confiável (o que tutoriais fazem é emular os tokens via prompt).

**Adaptive RAG**, por sua vez, é ortogonal aos dois: o foco dele é **decidir o esforço de recuperação antes de começar** — perguntas simples passam sem busca, médias usam retrieval normal, difíceis entram em loop iterativo. Os graders pós-recuperação são emprestados do CRAG/Self-RAG.

> 🚪 **Roteamento neste projeto**: o `RouterQuery` implementa um roteamento *simples* (duas vias: websearch ou vectorstore), análogo ao roteador do Adaptive RAG, mas sem as três categorias de esforço (sem busca / busca única / busca iterativa). Ele decide apenas a **fonte** inicial; depois disso, o pipeline segue como CRAG. É por isso que o projeto se chama "CRAG com roteamento adaptativo" — o núcleo é CRAG, a entrada é inspirada no Adaptive RAG.

> 📌 **Nota do curso**: este módulo foi apresentado como "Self-RAG", mas o código implementado é tecnicamente **CRAG** — graders externos + correção pelo grafo, exatamente como no paper do CRAG. A diferença para Self-RAG canônico está na tabela acima (quem avalia: chains externas vs. o próprio modelo).

> 🔭 **Evolução planejada**: o roteamento adaptativo de entrada já está implementado; falta levar o Adaptive RAG mais longe (roteamento por complexidade da pergunta, com busca multi-passo/query rewrite) e adicionar uma emulação de Self-RAG (o próprio LLM emitindo os julgamentos em uma única geração) para comparar as estratégias na prática.

## Visão geral do grafo

![Grafo do projeto](graph/graph.png)

> O ponto de entrada é condicional: o `__start__` ramifica para `retrieve` (vectorstore) ou `websearch` conforme o `RouterQuery`. As arestas tracejadas sem label do `__start__` correspondem a essas duas rotas.

## Estrutura do projeto

```
├── main.py                     # entrypoint: invoca o grafo com uma pergunta
├── ingestion.py                # carrega URLs, divide em chunks e indexa no Chroma
├── graph/
│   ├── graph.py                # monta o StateGraph (nós + arestas + condicionais)
│   ├── state.py                # GraphState (TypedDict com o estado compartilhado)
│   ├── consts.py               # constantes com os nomes dos nós
│   ├── nodes/                  # nós do grafo (uma função por arquivo)
│   │   ├── retrieve.py
│   │   ├── grade_documents.py
│   │   ├── web_search.py
│   │   └── generate.py
│   └── chains/                 # chains LLM (prompt | llm | parser)
│       ├── router_query.py           # roteador inicial: websearch vs. vectorstore
│       ├── retrieval_grader.py
│       ├── grade_hallucinations.py   # a geração está fundamentada nos docs?
│       ├── grade_answer.py           # a geração resolve a pergunta?
│       ├── generation.py
│       └── tests/test_chain.py
└── .chroma_db/                 # banco vetorial persistido (Chroma)
```

## Como funciona, passo a passo

### 1. Ingestão (`ingestion.py`) — preparar a base de conhecimento

Antes de rodar o grafo, os documentos precisam estar no banco vetorial:

1. **Carrega** 3 artigos do blog da Lilian Weng com `WebBaseLoader`.
2. **Divide** em chunks com `RecursiveCharacterTextSplitter.from_tiktoken_encoder` (`chunk_size=200` tokens, sem overlap).
3. **Indexa** no Chroma com embeddings locais `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`), persistindo em `./.chroma_db`.

> ⚠️ O bloco `Chroma.from_documents(...)` está comentado no código. Para (re)criar a base, descomente e rode `ingestion.py` uma vez. O `Chroma(...)` logo abaixo apenas **abre** a coleção existente — ele não insere nada.

### 2. Estado do grafo (`graph/state.py`)

```python
class GraphState(TypedDict):
    question: str            # pergunta do usuário
    generation: str          # resposta do LLM
    web_search: bool         # flag: precisa buscar na web?
    documents: list[Document]
```

Todo nó recebe o estado e devolve só as chaves que quer atualizar — o LangGraph faz o merge.

### 3. Roteador inicial (`graph/chains/router_query.py`) — escolha da fonte

Antes de qualquer recuperação, o grafo pergunta ao LLM qual fonte usar: **vectorstore** (a base local, sobre agents / prompt engineering / adversarial attacks) ou **websearch** (qualquer outro assunto). A saída é estruturada — `RouterQuery.datasource` é um `Literal["websearch", "vectorstore"]`.

```python
class RouterQuery(BaseModel):
    datasource: Literal["websearch", "vectorstore"]

question_router = router_prompt | llm.with_structured_output(RouterQuery)
```

Em `graph/graph.py`, essa decisão é o **ponto de entrada condicional**:

```python
def router_entry_point(state: GraphState) -> str:
    router_query = question_router.invoke({"question": state["question"]})
    if router_query.datasource == WEB_SEARCH:
        return WEB_SEARCH
    return RETRIEVE

workflow.set_conditional_entry_point(
    router_entry_point,
    path_map={WEB_SEARCH: WEB_SEARCH, RETRIEVE: RETRIEVE}
)
```

> ⚠️ Quando o roteador escolhe `websearch`, a pergunta vai direto para a web — sem passar por `retrieve` nem `grade_documents`. Por isso o nó `web_search` lê `state.get("documents", [])`: nesse caminho a chave `documents` ainda não existe no estado. A constante `VECTOR_STORE` existe em `consts.py`, mas quem rotula o nó no `path_map` é `RETRIEVE`.

### 4. Nó `retrieve` (`graph/nodes/retrieve.py`)

Pega `question` do estado e consulta o retriever do Chroma:

```python
docs = retriever.invoke(question)
```

Retorna `{"question": ..., "documents": docs}`.

### 5. Nó `grade_documents` (`graph/nodes/grade_documents.py`) — o "corretivo" do CRAG

**Este nó decide o caminho do grafo: consultar a web ou usar só o que já temos de documentos.** Ele garante que a geração final só use documentos realmente relevantes — os irrelevantes são descartados e, se algo foi descartado, a busca na web é acionada para complementar.

Aqui está a diferença de um RAG simples:

- Para **cada documento** recuperado, chama a chain `retrieval_grader` (LLM com saída estruturada via `with_structured_output(GradeDocuments)`), que responde um score binário `yes`/`no`.
- Documentos com `yes` vão para `filtered_docs`.
- Se **qualquer** documento for rejeitado, levanta a flag `web_search = True`.

```python
score = retrieval_grader.invoke({"document": document.page_content, "question": question})
```

### 6. Aresta condicional (`graph/graph.py`)

```python
workflow.add_conditional_edges(
    GRADE_DOCUMENTS,
    should_continue,
    path_map={WEB_SEARCH: WEB_SEARCH, GENERATE: GENERATE}
)
```

- `web_search == True` → vai para o nó `web_search` (correção).
- `web_search == False` → vai direto para `generate`.

### 7. Nó `web_search` (`graph/nodes/web_search.py`)

Busca na web com **Tavily** (`max_results=3`), junta os conteúdos dos resultados e os converte em um `Document` — porque o `GraphState` espera `list[Document]`. Esse documento da web é **anexado** à lista de documentos existente:

```python
documents = state.get("documents", [])
...
return {"question": question, "documents": documents}
```

> ⚠️ O `.get("documents", [])` é necessário porque, quando o roteador inicial escolhe `websearch`, o grafo chega aqui sem ter passado pelo `retrieve` — a chave `documents` ainda não existe no estado.

### 8. Nó `generate` (`graph/nodes/generate.py`)

Chama a `generation_chain` com a pergunta e todos os documentos sobreviventes:

```python
generation = generation_chain.invoke({"question": question, "context": documents})
```

### 9. Verificação da geração — a segunda metade do CRAG (`graph/graph.py`)

Depois de gerar, o grafo **não termina direto**: uma aresta condicional avalia a resposta em duas etapas:

```python
def grade_generation_grounded_in_documents_and_question(state: GraphState) -> str:
    score = hallucinations_grader.invoke({"generation": generation, "documents": documents})
    if not score.binary_score:
        return "not supported"

    answer_score = answer_grader.invoke({"generation": generation, "question": question})
    if not answer_score.binary_score:
        return "not useful"
    return "useful"

workflow.add_conditional_edges(
    GENERATE,
    grade_generation_grounded_in_documents_and_question,
    path_map={
        "not supported": GENERATE,   # alucinou → tenta gerar de novo
        "not useful": WEB_SEARCH,    # não responde a pergunta → busca na web
        "useful": END,               # resposta boa → fim
    }
)
```

1. **`hallucinations_grader`** (`grade_hallucinations.py`): a geração está fundamentada nos documentos? Se não → `not supported` → volta para `generate`.
2. **`answer_grader`** (`grade_answer.py`): a geração resolve a pergunta do usuário? Se não → `not useful` → vai para `web_search` (e volta a gerar com material novo). Se sim → `useful` → `__end__`.

> ⚠️ Detalhe de implementação: `GradeHallucinations.binary_score` é `str` ("yes"/"no") e `GradeAnswer.binary_score` é `bool` — por isso um usa `if not score.binary_score:` direto e o outro compara sem string. Idealmente os dois teriam o mesmo tipo.

> Também há um `add_edge(WEB_SEARCH, GENERATE)` logo depois: após buscar na web, o fluxo sempre passa pelo `generate` novamente — é isso que fecha os loops de correção.

### 10. Chains LLM (`graph/chains/`)

- **`router_query.py`** — roteador inicial: `llm.with_structured_output(RouterQuery)` devolve `{"datasource": "websearch"|"vectorstore"}`.
- **`retrieval_grader.py`** — prompt de grader + `llm.with_structured_output(GradeDocuments)` para forçar a resposta `{"binary_score": "yes"|"no"}`.
- **`grade_hallucinations.py`** — avalia se a geração é fundamentada nos documentos recuperados; saída estruturada `GradeHallucinations` (`binary_score: str`, "yes"/"no").
- **`grade_answer.py`** — avalia se a geração endereça a pergunta do usuário; saída estruturada `GradeAnswer` (`binary_score: bool`).
- **`generation.py`** — prompt clássico de RAG ("Use the following pieces of retrieved context...") com `StrOutputParser`.

Todas usam o modelo `z-ai/glm-5.3-flash` via `langchain-openrouter`.

### 11. Entrypoint (`main.py`)

```python
app = workflow.compile()
print(app.invoke({"question": "What is agent memory?"}))
```

## Como usar

### 1. Instalar dependências

```bash
uv sync
```

### 2. Configurar as variáveis de ambiente

Crie um arquivo `.env` na raiz:

```
OPEN_ROUTER_API_KEY=sua-chave-do-openrouter
TAVILY_API_KEY=sua-chave-do-tavily
```

A Tavily é usada quando o roteador inicial escolhe `websearch` **ou** quando o grader rejeita algum documento; a OpenRouter, em todas as chains.

### 3. Fazer a ingestão (uma vez)

Descomente o bloco `Chroma.from_documents(...)` em `ingestion.py` e rode:

```bash
uv run ingestion.py
```

Depois comente novamente (ou crie um `if __name__ == "__main__":` para o bloco), para não reindexar a cada import.

### 4. Rodar o grafo

```bash
uv run main.py
```

Saída esperada (quando o roteador escolhe o vectorstore — para "what is pizza" ele escolhe `websearch` e o estado chega à geração sem `documents` do Chroma):

```python
{'question': 'What is agent memory?', 'generation': '...', 'web_search': False, 'documents': [...]}
```

### 5. `__all__` no `graph/nodes/__init__.py`

```python
from graph.nodes.grade_documents import grade_documents
from graph.nodes.web_search import web_search
from graph.nodes.retrieve import retrieve
from graph.nodes.generate import generate

__all__ = ["grade_documents", "web_search", "retrieve", "generate"]
```

O `__init__.py` re-exporta os nós para que `graph/graph.py` possa fazer `from graph.nodes import web_search, retrieve, ...` sem importar cada subarquivo. O `__all__` é a **lista explícita do que o pacote expõe** quando alguém faz `from graph.nodes import *`:

- Controla o que entra no namespace e documenta a "API pública" do pacote.
- Serve de trava contra bugs de colisão de nome: se o módulo `retrieve.py` importa o retriever do Chroma (`from ingestion import retriever`), o `__all__` garante que só a função `retrieve` seja considerada pública — e o import do `retriever` (errado) não passe despercebido.
- É só uma convenção/lista: se você importar `retriever` diretamente (`from graph.nodes.retrieve import retriever`), ele continua acessível — o `__all__` não esconde nada.

## Notas de aprendizado

- **`documents` vs `context`**: o estado do grafo usa `documents` (lista de `Document`s); o prompt da generation chain usa o placeholder `{context}`. A regra é única: a chave do dict no `.invoke()` precisa bater com o nome da variável entre `{}` no template. O nó é quem faz a ponte entre os dois nomes.
- **Grader no singular**: `retrieval_grader` avalia um documento por vez (`{document}`), por isso o nó `grade_documents` faz um loop.
- **`from_tiktoken_encoder`**: o splitter mede os chunks em tokens (via tiktoken), não em caracteres.
- **Três pontos de decisão, papéis distintos**: o `set_conditional_entry_point` (`router_entry_point`) escolhe a *fonte inicial* (web ou vectorstore); a condicional de `grade_documents` decide a *fonte de correção* (web ou docs); a de `generate` decide o *destino* da resposta (fim, retry ou web). O roteador inicial e o `grade_documents` são decisões diferentes: um acontece antes de qualquer recuperação e não olha documentos; o outro avalia docs já recuperados.
- **Cuidado com `add_edge` redundante**: existe um `add_edge(GENERATE, END)` junto com a conditional edge de `generate`. A edge incondicional cria uma seta sem label para `__end__` que duplica o caminho `useful` no mermaid — pode ser removida sem mudar o comportamento (a condicional já cobre o fim).
- O PNG do grafo (`graph.png`, na raiz) é gerado por `app.get_graph().draw_mermaid_png(...)`. Obs.: o renderizador embutido do LangGraph pode esconder o label `useful` (fica colado sob o nó `generate`); para conferir as arestas com labels, use o output de `app.get_graph().draw_mermaid()` direto no mermaid.live.
