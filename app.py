import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Page Setup
st.set_page_config(page_title="Study Buddy RAG", page_icon="📚")
st.title("📚 Study Buddy — Local PDF Q&A Chatbot")

# 2. Sidebar for Model Selection & PDF Upload
with st.sidebar:
    st.header("Setup")
    model_name = st.selectbox(
        "Choose Ollama Model",
        ["llama3.2", "qwen2.5", "mistral", "llama3"]
    )
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
    process_btn = st.button("Process PDF")

# 3. Load Local Embedding Model (Cached so it loads only once)
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Ingest, Chunk, and Store in ChromaDB
def build_vectorstore(pdf_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_file.read())
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        # Split into 1000-character chunks with 200-character overlap
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = splitter.split_documents(docs)

        # Store embeddings locally in ChromaDB
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=get_embeddings(),
            persist_directory="./chroma_db"
        )
        return vectorstore, len(chunks)
    finally:
        os.remove(tmp_path)

if process_btn:
    if not uploaded_file:
        st.sidebar.warning("Please upload a PDF first.")
    else:
        with st.sidebar.status("Indexing your PDF..."):
            vs, chunk_count = build_vectorstore(uploaded_file)
            st.session_state.vectorstore = vs
        st.sidebar.success(f"Ready! Indexed {chunk_count} chunks.")

# 5. Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question about your PDF..."):
    if "vectorstore" not in st.session_state:
        st.error("Please upload and process a PDF in the sidebar first.")
        st.stop()

    # Show user question
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve top 4 matching chunks
    retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
    retrieved_docs = retriever.invoke(prompt)
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])

    # Grounded prompt (temperature=0 prevents hallucinations)
    rag_prompt = ChatPromptTemplate.from_template(
        """You are a helpful Study Buddy. Answer the question using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in your uploaded PDF."

Context:
{context}

Question: {question}"""
    )

    llm = ChatOllama(model=model_name, temperature=0)
    chain = rag_prompt | llm | StrOutputParser()

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = chain.invoke({"context": context_text, "question": prompt})
        st.markdown(answer)

        # Display page citations
        pages = sorted({doc.metadata.get("page", 0) + 1 for doc in retrieved_docs})
        st.caption(f"📖 Sources: Page(s) {', '.join(map(str, pages))}")

    st.session_state.messages.append({"role": "assistant", "content": answer})