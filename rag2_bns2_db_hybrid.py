from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_cohere import CohereEmbeddings, CohereRerank
import joblib
from dotenv import load_dotenv
load_dotenv()

embeddings = CohereEmbeddings(model="embed-multilingual-v3.0")

db = FAISS.load_local("bns_faiss_db", embeddings=embeddings,
                      allow_dangerous_deserialization=True)
llm = ChatGroq(model="openai/gpt-oss-120b")

retrive = db.as_retriever(search_type="mmr", search_kwargs={"k": 10, "fetch_k": 20})

bm_retriver = joblib.load("bm25.pkl")      # relative path, Windows path nahi
bm_retriver.k = 10

Ensemble_retri = EnsembleRetriever(retrievers=[bm_retriver, retrive], weights=[.5, .5])

prompt = PromptTemplate(
    template='''You are a RAG Assistant answer the following query from the given context only
query = {query}
context = {context}
Instruction:
If context is not sufficient to answer the query simply say, Information not found
''',
    input_variables=["query", "context"],
)
chain = prompt | llm
cohere_rerank = CohereRerank(model="rerank-v3.5", top_n=10)

def rag(query):
    chunks = Ensemble_retri.invoke(query)
    top_10 = cohere_rerank.compress_documents(documents=chunks, query=query)
    context = "\n\n".join(c.page_content for c in top_10)
    resp = chain.invoke({"query": query, "context": context})
    return {"answer": resp.content}
