from langchain_community.retrievers import ArxivRetriever

#1.creaete retriever
retriever = ArxivRetriever(
    load_max_docs=2, #no. of papers to retrieve
    load_all_available_meta=True
)

#2. query arixv
docs = retriever.invoke("large language models")