# 📅 EventChatbot — College Event Finder Bot

A conversational chatbot that helps users discover college festivals and technical events in India. It combines **Retrieval-Augmented Generation (RAG)** with **Google Gemini** to answer natural language queries about upcoming events.

---

## ✨ Features

- 🔍 **Semantic search** over a CSV dataset of college events using FAISS vector store
- 📆 **Date-aware querying** — supports natural language like *"today"*, *"tomorrow"*, *"next week"*, *"next month"*
- 🧠 **NLP preprocessing** with spaCy — extracts named entities and keywords to improve retrieval quality
- 💬 **Conversational UI** built with Streamlit, retaining full chat history per session
- 🤖 **Gemini 2.5 Flash** as the LLM backend, accessed via the OpenAI-compatible API
- 📚 **LangChain + FAISS** for document chunking, embedding, and similarity search
- 🏫 **60+ college events** across cities like Chennai, Erode, Vellore, and more

---

## 🏗️ Architecture

```
User Query
    │
    ▼
NLP Preprocessing (spaCy)
    │   Extract entities & keywords
    ▼
Date Range Parser (dateparser)
    │   Match "today", "next week", specific dates
    ▼
Retrieval (FAISS + HuggingFace Embeddings)
    │   Semantic similarity search over Festivals.csv
    ▼
Context Assembly
    │   Top-k matching event records
    ▼
Gemini 2.5 Flash (via OpenAI-compatible API)
    │   Generates a grounded, conversational answer
    ▼
Streamlit Chat UI
```

---

## 📁 Project Structure

```
EventChatbot-master/
├── newbot.py           # Main application (Streamlit + RAG pipeline)
├── Festivals.csv       # Dataset of college festivals and tech events
├── requirements.txt    # Python dependencies
├── .env                # Environment variables (API key)
└── scrap.ipynb         # Jupyter notebook (data scraping/exploration)
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- A [Google AI Studio](https://aistudio.google.com/) account with a Gemini API key

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/akash-nest/EventChatbot.git
   cd EventChatbot
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download required NLP models**
   ```bash
   python -m spacy download en_core_web_sm
   python -c "import nltk; nltk.download('stopwords')"
   ```

4. **Set up your API key**

   Edit the `.env` file and replace the placeholder with your actual Gemini API key:
   ```
   GEMINI_API_KEY=your_actual_api_key_here
   ```

5. **Run the app**
   ```bash
   streamlit run newbot.py
   ```

   The app will open in your browser at `http://localhost:8501`.

---

## 💬 Example Queries

| Query | What it does |
|---|---|
| `"Show me hackathons in Chennai"` | Semantic search for hackathons filtered by city |
| `"Any events today?"` | Date filter for today's events |
| `"What's happening next week?"` | Date range filter for the next 7 days |
| `"Technical fest in Vellore"` | Keyword + entity-based retrieval |
| `"Workshops on robotics"` | Semantic search over event types |

---

## 📊 Dataset

`Festivals.csv` contains college events with the following fields:

| Column | Description |
|---|---|
| `Start Date` | Event date (e.g., `08 Aug 2025`) |
| `Fest Name` | Name of the festival or event |
| `Fest Type` | Category (Hackathon, Technical, Workshop, etc.) |
| `College Name` | Hosting institution |
| `City` | Location |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| UI | [Streamlit](https://streamlit.io/) |
| LLM | Google Gemini 2.5 Flash (via OpenAI-compatible API) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | FAISS (via `faiss-cpu`) |
| RAG Framework | LangChain Community |
| NLP | spaCy (`en_core_web_sm`), NLTK stopwords |
| Date Parsing | `dateparser` |
| Data | pandas |

---

## ⚙️ Configuration

All configuration is in `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

The Gemini API is accessed through Google's OpenAI-compatible endpoint:
```
https://generativelanguage.googleapis.com/v1beta/openai/
```

---

## 📝 Notes

- The vector store is built and cached on first run — subsequent runs load it from cache.
- The CSV dataset (`Festivals.csv`) can be replaced or extended with more events; just keep the same column structure.
- `scrap.ipynb` contains the scraping logic used to collect the event data.

---

## 📄 License

This project is open source. Feel free to use and extend it.
