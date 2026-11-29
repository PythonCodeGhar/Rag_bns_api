from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader , DirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever 
from langchain_classic.retrievers import EnsembleRetriever
import joblib
from langchain_cohere import CohereRerank
from langsmith import Client
from dotenv import load_dotenv
load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

db= FAISS.load_local("bns_faiss_db" , embeddings=embeddings , allow_dangerous_deserialization=True)
llm = ChatGroq(model="openai/gpt-oss-120b")

retrive = db.as_retriever(search_type = 'mmr' , search_kwargs = {'k':10 , 'fetch_k':20})

bm_retriver = joblib.load(r"D:\ai_agentic\genai\bm25.pkl")
bm_retriver.k = 10

Ensemble_retri = EnsembleRetriever(retrievers= [bm_retriver, retrive] , weights=[.5,.5])
prompt = PromptTemplate (  template = '''You are a RAG Assistant answer the following query from the given context only
query = {query}
    context  = {context}
    Instruction:
    If context is not sufficient to answer the query simply say,Information not found
       '''   
    ,input_variables=['query' , 'context'] )
chain = prompt|llm

def rag(query):
    cohere_rerank = CohereRerank(model = "rerank-v5.0-fast" , top_n=10)
    #query = input["question"]
   
    
    chunks = Ensemble_retri.invoke(query)
    top_10 = cohere_rerank.compress_documents(documents=chunks , query=query)

    context = "\n\n".join(chunk.page_content for chunk in top_10)

    
    resp = chain.invoke({"query":query , "context":context })
    return {'answer':resp.content}
#     return {'rag_context':context , 'rag_output':resp.content}

# def Context_recall(example , run):
#     reference_context = example.outputs['reference_context']
#     retrived_context = run.outputs['rag_context']
#     prompt=f''' you are eveluating context recall 
#     Reference Context : {reference_context}
#     retrieved context:{retrived_context}
#     compare retrieved context against reference context and give a score
#     1=almost informtion is retrived
#     0.5=some information is retrived
#     0=required information is not retrived
#     return only numeric value
#     '''
#     score=llm.invoke(prompt)
#     return{'key':'context_recall' , 'score':float(score.content.strip())}

# def context_relevence(example , run):
#     question = example.inputs['question']
#     retrived_context = run.outputs['rag_context']

#     prompt = f'''you are eveluating context relevence
#      question:{question}
#     retrived context = {retrived_context}
#     compare retrived context against question
#     1=almost informtion is retrived
#     0.5=some information is retrived
#     0=required information is not retrived
#          return only numeric value
#        '''
#     score = llm.invoke(prompt)
#     return{'key':'context_relevence' , 'score':float(score.content.strip())}

# def context_precision(example, run):
#     question = example.inputs['question']
#     reference_context = example.outputs['reference_context']
#     retrived_context = run.outputs['rag_context'] 

#     prompt = f'''you are eveluation context precesion
#     Question:{question}
#     reference context :{reference_context}
#     retrived context : {retrived_context}
#     compare retrived context against question
#     1=almost informtion is retrived
#     0.5=some information is retrived
#     0=required information is not retrived
#          return only numeric value
#      '''
#     score = llm.invoke(prompt)
#     return{'key':'context_precesion' , 'score':float(score.content.strip())}


# def faithfulness(run,example):
#     rag_output = run.outputs['rag_output']
#     retrived_context = run.outputs['rag_context']

#     prompt = f'''
#                 Your are eveluating whether a rag answer is supported by its retrived answer 
#             rag_output :{rag_output}
#             retrived context : {retrived_context}
#         give a score:
#     1=answer is completetly supported by the context 
#     0.5= partilly supported  
#     0= not supported
#          return only numeric value
#             '''
#     score = llm.invoke(prompt).content.strip()
#     return{'key':'faithfulness' , 'score':float(score)}

# # def correctness(example, run):
# #     question = example.inputs['question']
# #     rag_answer = run.outputs['rag_output']
# #     reference_answer = example.outputs['expected_output']
# #     prompt = f'''you are eveluating correctness of the RAG answer 
# #      Question:{question}
# #     gernerated answer:{rag_answer}
# # reference answer :{reference_answer}
# # compare the generated answer with the reference answer ,
# # give me socre :
# # 1= correctness
# # 0.5 = partially correct 
# # 0 = incorrect
# #  return only number 
# # '''
# #     score = llm.invoke(prompt).content.strip()
# #     return {'key':'correctness' , 'score':float(score)}

# def concieness(example, run):
#     question = example.inputs['question']
#     rag__answer = run.outputs['rag_output']

#     prompt = f'''You are evaluating the conciseness of a RAG answer.

# Question:
# {question}

# Answer:
# {rag__answer}

# Evaluate whether the answer is concise, focused, and directly answers
# the question without unnecessary information, repetition, or verbosity.

# Scoring criteria:

# 1 = Very concise, focused, and contains only relevant information.
# 0.5 = Somewhat verbose but still relevant and useful.
# 0 = Unnecessarily verbose, repetitive, or contains substantial irrelevant information.

# Return ONLY ONE NUMBER:
# 1
# 0.5
# or
# 0 '''
#     score = llm.invoke(prompt).content.strip()
#     return {'key':'concieness' , 'score':float(score)}



# clint = Client()
# result  = clint.evaluate(rag , data="bns_golden_dataset_9_rows" , evaluators=[Context_recall , context_relevence , context_precision , faithfulness , concieness])
# print(result)


