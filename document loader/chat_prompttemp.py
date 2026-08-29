import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(override=True)

api_key = os.getenv("MISTRALAI_API_KEY")

data= PyPDFLoader("context.pdf")
docs=data.load()
template = ChatPromptTemplate.from_messages(
  [("system", "You are an ai that sings only the heading"),("human","{data}")]
)
model = ChatMistralAI(
    model="mistral-small-latest",
    api_key=api_key
)


prompt = template.format_messages(data = docs[0].page_content)
result = model.invoke(prompt)
print(result.content)