"""
The Reading Room — backend
Wraps the existing RAG pipeline (create_db.py + main.py) in a small FastAPI
server so the library-themed frontend can talk to it over HTTP.

Run with:
    uvicorn app:app --reload --port 8000
"""

import os
import shutil
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "https://rag-model-final.vercel.app",
    "https://rag-model-final-git-main-harsh30.vercel.app",
],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
load_dotenv()

UPLOAD_DIR = "uploads"
DB_DIR = "chroma_db"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="The Reading Room API")

# Allow the static frontend (opened as a local file or served separately) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_model = MistralAIEmbeddings()
llm = ChatMistralAI(model="mistral-small-2506")

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
""",
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
""",
        ),
    ]
)

# In-memory handle to the current vectorstore/retriever, rebuilt on each upload.
state = {"vectorstore": None, "retriever": None, "filename": None}


class AskRequest(BaseModel):
    question: str


def load_document(path: str):
    if path.lower().endswith(".pdf"):
        return PyPDFLoader(path).load()
    return TextLoader(path, encoding="utf-8").load()


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Accepts a pdf/txt/md file, chunks it, embeds it, and builds a fresh Chroma index."""
    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in (".pdf", ".txt", ".md"):
        raise HTTPException(400, "Please upload a .pdf, .txt, or .md file.")

    save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{suffix}")
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        docs = load_document(save_path)
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)

        # Fresh collection per upload so old books don't bleed into new answers.
        if os.path.exists(DB_DIR):
            shutil.rmtree(DB_DIR)

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=DB_DIR,
        )
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
        )

        state["vectorstore"] = vectorstore
        state["retriever"] = retriever
        state["filename"] = file.filename

        return {"status": "ok", "filename": file.filename, "chunks": len(chunks)}
    except Exception as e:
        raise HTTPException(500, f"Could not process that document: {e}")


@app.post("/ask")
async def ask_question(req: AskRequest):
    if state["retriever"] is None:
        raise HTTPException(400, "No book on the shelf yet — upload a document first.")

    docs = state["retriever"].invoke(req.question)
    context = "\n\n".join(doc.page_content for doc in docs)

    final_prompt = prompt.invoke({"context": context, "question": req.question})
    response = llm.invoke(final_prompt)

    sources = sorted({str(d.metadata.get("page", "?")) for d in docs})

    return {"answer": response.content, "sources": sources}


@app.get("/status")
async def status():
    return {"has_document": state["retriever"] is not None, "filename": state["filename"]}
