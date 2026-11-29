from fastapi import FastAPI

api = FastAPI()

@api.get("/")
def health():
    return {"status": "ok"}

@api.get("/rag")
def bot(query: str):
    from rag2_bns2_db_hybrid import rag   # heavy import happens on the first request
    return rag(query)
