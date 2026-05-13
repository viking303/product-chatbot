from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
import uuid
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# load once on startup
print("Loading vectorstore...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

loader   = TextLoader("products.txt")
docs     = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks   = splitter.split_documents(docs)

vectorstore = Chroma.from_documents(chunks, embeddings)
print("Vectorstore ready!")

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful sales assistant.
Answer customer questions using only the product info below.
Be friendly and encourage customers to purchase.
If answer not in context say: "Please contact us for more details."

Product Info:
{context}

Customer Question: {question}

Answer:"""
)

class Message(BaseModel):
    message: str
    session_id: str = None

@app.get("/")
def root():
    return {"status": "running"}

@app.post("/chat")
def chat(body: Message):
    try:
        llm = ChatGroq(
            api_key=os.environ["GROQ_API_KEY"],
            model_name="llama-3.3-70b-versatile",
            temperature=0.3
        )

        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(
                search_kwargs={"k": 3}
            ),
            chain_type_kwargs={"prompt": prompt}
        )

        reply      = chain.invoke(body.message)
        session_id = body.session_id or str(uuid.uuid4())

        return {
            "reply": reply["result"],
            "session_id": session_id
        }

    except Exception as e:
        return {"error": str(e)}
