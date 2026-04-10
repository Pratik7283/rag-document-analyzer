import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ai21 import ChatAI21
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_groq import ChatGroq

load_dotenv()

PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. Answer the question using only the context below.
If the answer is not in the context, say 'I could not find that in the document.'

Context:
{context}"""),
    ("human", "{question}"),
])


class RAGApp:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.environ.get("GROQ_API_KEY"),
)
        self.vectorstore = None

    def index_chunks(self, chunks: list[str]):
        """Embed and store chunks in Chroma."""
        documents = [Document(page_content=chunk) for chunk in chunks]
        self.vectorstore = Chroma.from_documents(documents, self.embeddings)

    def ask(self, question: str) -> str:
        """Retrieve relevant chunks and answer the question."""
        if not self.vectorstore:
            return "Please upload a document first."

        # Retrieve top 3 relevant chunks
        docs = self.vectorstore.similarity_search(question, k=3)
        context = "\n\n".join(doc.page_content for doc in docs)

        # Build prompt and call LLM
        chain = PROMPT | self.llm
        response = chain.invoke({"context": context, "question": question})
        return response.content
