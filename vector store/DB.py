from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document

docs= [
    Document(page_content="AI will overtake the world in few year",metadata={"source":"AI_content"}),
    Document(page_content="pandas is used for data analysis in python",metadata={"source":"DS_book"}),
    Document(page_content="Neural networks are used in deep learning",metadata={"source":"Deep_learningbook"})
]
embedding_model=MistralAIEmbeddings(
 )
vectorstore=Chroma.from_documents(
    documents = docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)

result= vectorstore.similarity_search("how can we analyse data",k=1)

for r in result:
    print(r.page_content)
   

retriever=vectorstore.as_retriever()
docs = retriever.invoke("explain deep learning",k=1)
for d in docs:
    print(d.page_content)