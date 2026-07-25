# STSW Agentic RAG Safety Assistant

An intelligent Agentic RAG compliance assistant powered by LangGraph, FastAPI, and Streamlit, designed to navigate, evaluate, and answer queries regarding the STSW Safety Manual using parent-child vector retrieval.

## 🌟 Features

- **Agentic ReAct Loop**: Uses LangGraph to evaluate if retrieved context is sufficient, self-correcting and rewriting queries if necessary.
- **Parent-Child Retrieval Strategy**: Instead of vectorizing raw text, the system uses an LLM to generate dense summaries of each document chunk. These summaries are vectorized for highly accurate search, while the original full-text "parent" document is preserved and returned for context generation.
- **Persistent Memory**: Maintains chat history using a local JSON file so the agent remembers the context of the conversation.
- **Citation System**: Automatically references the exact page numbers from the safety manual when providing an answer.
- **Clean UI**: A sleek, Streamlit-based web interface for easy interaction.

## 🏗️ Architecture

1. **Ingestion (`src/ingestion.py`)**: 
   - Parses the STSW Safety Manual PDF.
   - Summarizes chunks using a fast Grok LLM.
   - Stores summaries in **ChromaDB** (child) and raw text in **Pickle files** (parent).
2. **Retrieval (`src/engine.py` & `src/tools.py`)**:
   - Agent interprets user intent.
   - Vector search matches summaries, pulls parent text, and agent generates a response.
3. **API (`src/api.py`)**: FastAPI server providing endpoints for chat and history management.
4. **Frontend (`app.py`)**: Streamlit application for the end-user.

## 🚀 Setup & Installation

### Prerequisites
- Python 3.9+
- A valid Grok / XAI API Key

### 1. Clone the repository
```bash
git clone https://github.com/Naami-droid/stsw-agentic-rag.git
cd stsw-agentic-rag
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the root directory and add your API keys:
```env
XAI_API_KEY=your_xai_api_key_here
```
*(Any other required environment variables go here as well).*

### 4. Run the Ingestion Pipeline (One-time Setup)
If you haven't populated the database yet, run the ingestion script. You will need to place your `2023-STSW-Safety-Manual.pdf` in the `data/sops/` folder.
```bash
python src/ingestion.py
```

### 5. Start the Application

You need two terminal windows to run the frontend and backend simultaneously.

**Terminal 1: FastAPI Backend**
```bash
fastapi run src/api.py --port 8000
```

**Terminal 2: Streamlit Frontend**
```bash
streamlit run app.py
```

Now, navigate to `http://localhost:8501` in your browser to interact with the Safety Assistant!

## 📜 License
[MIT License](LICENSE)
