# 📚 Study Buddy — Local PDF Q&A Chatbot (RAG)

Local PDF Q&amp;A chatbot powered by RAG using LangChain, ChromaDB, HuggingFace embeddings, Ollama, and Streamlit.

**Study Buddy** is a 100% local **Retrieval-Augmented Generation (RAG)** web application that lets you upload any PDF document (such as study notes, textbooks, or reports) and ask questions about it in plain English. 

Unlike standard chatbots that rely on general internet knowledge—or cloud AI tools that require paid API keys and upload your private files to external servers—this application runs **completely offline on your local machine** and answers strictly from your uploaded PDF with exact page-number citations.

<img width="1287" height="900" alt="image" src="https://github.com/user-attachments/assets/ca840129-c884-4a3a-83ac-7913b93f64a8" />

---

## 🎯 Key Features
- **100% Local & Private:** Powered by local open-source LLMs via Ollama and local HuggingFace embeddings—zero API keys, zero subscription costs, and complete data privacy.
- **Anti-Hallucination Guardrails:** Configured with `temperature=0` and a strict grounding prompt so the AI refuses to guess when an answer isn't present in your PDF.
- **Exact Page Citations:** Automatically tracks metadata from the PDF and displays the exact page numbers used to generate each answer.
- **Multi-Model Support:** Switch seamlessly between local models (`llama3.2`, `qwen2.5`, `mistral`, `llama3`) right from the sidebar.

---

## 🧰 Tools, Libraries & Software Used (And Why)

| Tool / Library | Role in This Project | Why It Was Chosen |
| :--- | :--- | :--- |
| **Python 3.13** | Core programming language | Standard ecosystem for AI, NLP, and data workflows. |
| **VS Code** | Code editor & terminal | Used to organize the project structure, manage virtual environments, and run local servers. |
| **Streamlit** | Frontend web interface | Turns Python scripts into an interactive chat UI with file uploaders and session state in minutes. |
| **LangChain** | RAG pipeline orchestration | Connects the PDF loader, text splitter, vector database, prompt template, and LLM into one clean workflow. |
| **PyPDF (`PyPDFLoader`)** | PDF text extraction | Reads uploaded PDF files page by page while preserving page numbers in metadata. |
| **RecursiveCharacterTextSplitter** | Document chunking | Splits long PDFs into 1,000-character chunks with a 200-character overlap so context isn't cut off mid-sentence. |
| **HuggingFace (`all-MiniLM-L6-v2`)** | Local embedding model | Converts text chunks and user questions into numerical vectors locally without needing an API key. |
| **ChromaDB** | Local vector database | Stores text embeddings on disk (`./chroma_db`) and performs fast semantic similarity search. |
| **Ollama (`llama3.2`)** | Local LLM runtime | Runs open-source large language models directly on your laptop to generate human-like answers offline. |
| **Git & GitHub** | Version control & hosting | Tracks code changes cleanly (excluding `venv/` and local DB files via `.gitignore`). |

---

## ⚙️ How It Works: Step-by-Step Architecture

Here is what happens behind the scenes from the moment you upload a PDF to the moment you get an answer:

### Phase 1: Document Ingestion & Indexing (When you click "Process PDF")
1. **PDF Upload & Loading:** Streamlit receives your uploaded PDF, saves it temporarily, and passes it to `PyPDFLoader`, which extracts text page by page along with page numbers.
2. **Text Chunking:** Because LLMs have context limits and search works better on focused passages, `RecursiveCharacterTextSplitter` breaks the document into **1,000-character chunks** with a **200-character overlap** to preserve context across boundaries.
3. **Vector Embeddings:** Each text chunk is passed through the local `all-MiniLM-L6-v2` model (`HuggingFaceEmbeddings`), converting sentences into dense mathematical vectors that capture semantic meaning.
4. **Vector Storage:** Those vectors and their original text/page metadata are stored locally in **ChromaDB**.

### Phase 2: Retrieval & Grounded Generation (When you ask a question)
5. **Query Embedding & Semantic Search:** When you type a question, ChromaDB converts your question into a vector and retrieves the **top 4 most relevant chunks (`k=4`)** from your PDF.
6. **Grounded Prompting:** LangChain injects those 4 chunks as `{context}` alongside your `{question}` into a strict prompt template instructing the model to answer *only* using the provided context.
7. **Local LLM Response & Citations:** **Ollama (`llama3.2`)** generates the final answer at `temperature=0` (deterministic, no guessing), and Streamlit displays the response along with the sorted source page numbers.

---

## 🚀 Step-by-Step Setup & Installation Guide

### Prerequisites
- **Python 3.10+** installed on your system
- **Ollama** installed ([Download Ollama](https://ollama.com/)) with at least one model pulled:
  ```bash
  ollama pull llama3.2
  ```

### Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/vijayabharti0310-stack/RAG---Study-Buddy-.git](https://github.com/vijayabharti0310-stack/RAG---Study-Buddy-.git)
   cd RAG---Study-Buddy-
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv

   # On Windows (PowerShell):
   venv\Scripts\activate

   # On macOS / Linux:
   source venv/bin/activate
   ```

3. **Install required Python libraries**
   ```bash
   pip install -r requirements.txt
   ```

4. **Start the Streamlit application**
   ```bash
   streamlit run app.py
   ```

5. **Use the Chatbot**
   - Open `http://localhost:8501` in your browser.
   - Select your Ollama model in the left sidebar, upload any PDF, and click **Process PDF**.
   - Once indexing finishes, type your questions in the chat box at the bottom!

---

## 📁 Project Structure
```text
├── app.py              # Main Streamlit + LangChain RAG application
├── requirements.txt    # Python dependencies
├── .gitignore          # Excludes venv/, chroma_db/, and cache files
├── LICENSE             # MIT License
└── README.md           # Project documentation
