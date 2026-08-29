from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

data = PyPDFLoader("document loader/context.pdf")

docs = data.load()
splitter = RecursiveCharacterTextSplitter(
    chunk_size= 300,
    chunk_overlap=2
)

chunks= splitter.split_documents(docs)
print(len(chunks))

