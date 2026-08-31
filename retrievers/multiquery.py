from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma     
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv


load_dotenv()

docs= [
    Document(page_content="AI will overtake the world in few year"),
    Document(page_content="pandas is used for data analysis in python"),
    Document(page_content="Neural networks are used in deep learning"), 
    Document(page_content="UI/UX is used for front end developing and creating video games")
]

embeddings = HuggingFaceEmbeddings()

vector_store = Chroma.from_documents(docs,embeddings)

retrievers= vector_store.as_retriever()

llm = ChatMistralAI(model="mistral-small-2506")


multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=retrievers,
        llm=llm
)

query = "what is ui/ux used for?"

docs= multi_query_retriever.invoke(query)

print("Retrieved Documents")


for doc in docs:
    print(doc.page_content)