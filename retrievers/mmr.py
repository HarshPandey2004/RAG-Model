from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


docs= [
    Document(page_content="AI will overtake the world in few year"),
    Document(page_content="pandas is used for data analysis in python"),
    Document(page_content="Neural networks are used in deep learning"), 
    Document(page_content="UI/UX is used for front end developing and creating video games")
]

embedding = HuggingFaceEmbeddings()

vector_store= Chroma.from_documents(docs, embedding)

similarity_retriever=vector_store.as_retriever(
        search_type="similarity",
        search_kwarks={"k":3}
)

#print("\n================== similarity search==================\n")

mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k":1}
)


print("\n================== mmr results==================\n")

mmr_docs = mmr_retriever.invoke("what is ui/ux?")

for doc in mmr_docs:
  print(doc.page_content)
