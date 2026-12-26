# LangChain Tutorials & RAG Projects

A collection of hands-on Jupyter notebooks and small apps covering core LangChain workflows — from data ingestion and text splitting to embeddings, vector stores, LCEL chains, LangServe APIs, and conversational RAG with chat history.

## Repository Structure

| Folder | Description |
| --- | --- |
| `1.1-openai/` | OpenAI getting started notebook and a simple RAG app (`1.1.1-GettingStarted.ipynb`, `1.1.2-Simpleapp.ipynb`) |
| `1.2-ollama/` | Ollama notebook and a Streamlit demo app using `gemma:2b` (`app.py`) |
| `3.2-DataIngestion/` | Document loaders (text, PDF, web, ArXiv, Wikipedia) with sample files (`speech.txt`, `attention.pdf`, `records.xml`) |
| `3.3-Data Trnasformer/` | Text splitters (`RecursiveCharacterTextSplitter`, `CharacterTextSplitter`, `HTMLHeaderTextSplitter`, `RecursiveJsonSplitter`) |
| `4-Embeddings/` | Embeddings with OpenAI, Ollama, and HuggingFace (`all-MiniLM-L6-v2`) |
| `5-VectorStore/` | Vector stores with FAISS and Chroma |
| `6-NewOne/` | Duplicate starter copies of the `1.1-openai/` and `1.2-ollama/` examples |
| `7-GroqChatbot/` | LCEL translation app with Groq (`openai/gpt-oss-120b`), FastAPI + LangServe (`serve.py`), and a Streamlit client (`client.py`) |
| `8-ChatBotWithHistory/` | Stateful chatbots (`1-chatbots.ipynb`), vector retrievers (`vectorretriever.ipynb`), and conversational Q&A RAG (`conversationqa.ipynb`) |
| `9-Langchain_Updated/` | LangChain v1 notebooks updated for Groq & Gemini (`1-langchainintro.ipynb`–`6-middleware.ipynb`: agents, model integration, tools, messages, structured output, summarization & HITL middleware) |
| `10-Langraph/` | Agentic LangGraph crash course (`1-BasicChatbot/`, `2-HumanAssistance/`, `3-Debugging/` with LangGraph Studio config, `4-Multimodal/` CLIP + FAISS + Groq vision RAG, and `Agents/` multi-agent workflows) |

## Setup

### 1. Create and activate a virtual environment

Python 3.11 is recommended for compatibility with the LangChain and vector store dependencies:

```bash
python -m venv venv311
# Windows (PowerShell)
.\venv311\Scripts\Activate.ps1
# macOS / Linux
source venv311/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For the FastAPI/LangServe app under `7-GroqChatbot/`:

```bash
pip install -r 7-GroqChatbot/requirements.txt
```

For Google Gemini, Tavily web search, and local LangGraph Studio (`langgraph dev`):

```bash
pip install langchain-google-genai langchain-tavily "langgraph-cli[inmem]"
```

### 3. Configure environment variables

Create a `.env` file in the project root (ignored by `.gitignore`) with the keys needed for the notebooks/apps you run:

```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
HF_TOKEN=your_huggingface_token
OPENAI_API_KEY=your_openai_api_key
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=your_project_name
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=TestProject
```

> Do not commit `.env` or print API keys in notebook outputs.

## Running the Apps

### Ollama + Streamlit demo
```bash
streamlit run 1.2-ollama/app.py
```

### Groq + FastAPI / LangServe translation API
Start the server:
```bash
python 7-GroqChatbot/serve.py
```
The API exposes `/chain` on `http://127.0.0.1:8000`. In a second terminal, launch the Streamlit client:
```bash
streamlit run 7-GroqChatbot/client.py
```

### LangGraph Studio (local dev server)
Run from `10-Langraph/Agentic-LanggraphCrash-course-main/3-Debugging` (where `langgraph.json` lives):
```powershell
cd 10-Langraph\Agentic-LanggraphCrash-course-main\3-Debugging
langgraph dev
```
If `venv311\Scripts` is not on your `PATH`, invoke `langgraph.exe` directly:
```cmd
C:\Users\deysu\OneDrive\Desktop\GenAi\Langchain\venv311\Scripts\langgraph.exe dev
```

## Notes on LangChain & LangGraph Versions

- Verified on `venv311` (Python `3.11.18`) with `langchain 1.7.0`, `langchain-core 1.9.5`, `langchain-groq 1.2.1`, `langchain-google-genai 4.6.1`, `langchain-huggingface 1.3.0`, `langchain-chroma 1.2.0`, `langchain-classic 1.1.0`, `langchain-tavily 0.2.18`, `langgraph 1.3.4`, `langgraph-cli 0.5.2`, and `transformers 5.27.1`.
- `8-ChatBotWithHistory/conversationqa.ipynb` uses `langchain_classic.chains` (replacing the removed `langchain.chains` module in LangChain 1.x) and `langchain_core.chat_history.InMemoryChatMessageHistory`.
- `9-Langchain_Updated/` and `10-Langraph/` use Groq models (`groq:openai/gpt-oss-120b` for text, tools, and agents; `groq:qwen/qwen3.8-27b` for multimodal/vision in `4-Multimodal/1-multimodalopenai.ipynb`).
- `4-Multimodal/1-multimodalopenai.ipynb` handles `transformers 5.x` returning `BaseModelOutputWithPooling` from `CLIPModel.get_text_features()` / `get_image_features()` via `.pooler_output`, caps vision inputs at 3 images per request (Groq limit), and uses `import pymupdf as fitz`.
- `Agents/multiaiagent.ipynb` uses `langchain_tavily.TavilySearch`, `langchain.agents.create_agent`, wires the `execute_tools` node between `researcher` and `writer`, and passes `{"messages": [...]}` to `MessagesState` graphs.
- Some earlier notebooks still reference legacy imports such as `langchain.chains`, `langchain_community.embeddings.OllamaEmbeddings`, or `langchain_community.vectorstores.Chroma`.
- Generated local vector databases (`chroma_db/`, `faiss_index/`), LangGraph dev state (`.langgraph_api/`), and virtual environments (`venv/`, `venv311/`) are excluded via `.gitignore`.
