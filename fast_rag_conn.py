from fastapi import FastAPI
from rag2_bns2_db_hybrid import rag

api = FastAPI()

@api.get("/rag")

def bot(query:str):
    return rag(query)

