from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document

docs= [
    Document(page_content="AI will overtake the world in few year",metadata={"source":"AI_content"}),
    Document(page_content="pandas is used for data analysics in python",metadata={"source":"DS_book"}),
    Document(page_content="Neural networks are used in deep learning",metadata={"source":"Deep_learningbook"})
]
embedding_model=MistralAIEmbeddings(
 )
vectorstore=Chroma.from_documents(
    documents = docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)



retriever=vectorstore.as_retriever()
docs = retriever.invoke("explain deep learning",k=1)
print(docs)