from xmlrpc import client
import spacy
from nltk.corpus import stopwords
import nltk
import pandas as pd
import streamlit as st
from datetime import datetime, timedelta
import dateparser
from openai import OpenAI
from langchain_community.document_loaders import CSVLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

import os
from dotenv import load_dotenv
import spacy
from nltk.corpus import stopwords
nltk.download('stopwords')

# Load spaCy model
nlp_model = spacy.load("en_core_web_sm")
stop_words = set(stopwords.words('english'))

# ---- NLP Preprocessing ----
def preprocess_query_with_nlp(query):
 
    doc = nlp_model(query)
    
    entities = [ent.text for ent in doc.ents]
    

    keywords = [token.text for token in doc 
                if not token.is_stop and not token.is_punct and token.text.lower() not in stop_words]
    
  
    enhanced_query = " ".join(set(entities + keywords))
    return enhanced_query.strip()

def ask_with_rag(query):
    query = preprocess_query_with_nlp(query)
    
    retrieved_info = retrieve_events(query)

    if retrieved_info:
        context = "\n".join(retrieved_info)
        prompt = f"""
        You are Event Finder Bot.
        Use the following event data to answer the query. 
        If no relevant event is found in this list, say so.

        Event data:
        {context}

        User query: {query}
        """
    else:
        prompt = query

    response = client.chat.completions.create(
        model="gemini-2.5-flash",
        reasoning_effort="low",
        messages=[
            {"role": "system", "content": "You are a helpful Event Finder Bot."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content


# ---- Config ----
CSV_FILE = "Festivals.csv"   # Your CSV file
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# ---- Load CSV ----
@st.cache_data
def load_csv(file_path):
    df = pd.read_csv(file_path)
    if "Start Date" in df.columns:
        df["Start Date"] = pd.to_datetime(df["Start Date"], errors="coerce")
    return df

events_df = load_csv(CSV_FILE)

# ---- Build Vector Store ----
@st.cache_resource
def build_vector_store(file_path):
    loader = CSVLoader(file_path)
    documents = loader.load()
    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(split_docs, embeddings)
    return vector_store 

vector_store = build_vector_store(CSV_FILE)

# ---- NLP Preprocessing ----
def preprocess_query_with_nlp(query):
    """
    Extracts relevant keywords, entities, and dates from the query for better retrieval.
    """
    doc = nlp_model(query)
    
    # Named entities (dates, locations, orgs, etc.)
    entities = [ent.text for ent in doc.ents]
    
    # Keywords (no stopwords/punctuation)
    keywords = [
        token.text for token in doc 
        if not token.is_stop and not token.is_punct and token.text.lower() not in stop_words
    ]
    
    # Merge entities + keywords
    enhanced_query = " ".join(set(entities + keywords))
    return enhanced_query.strip() if enhanced_query else query

# ---- Parse Dates from Query ----
def parse_date_range(query):
    today = datetime.now().date()
    q_lower = query.lower()

    if "today" in q_lower:
        return today, today
    if "tomorrow" in q_lower:
        return today + timedelta(days=1), today + timedelta(days=1)
    if "next week" in q_lower:
        start = today + timedelta(days=(7 - today.weekday()))
        end = start + timedelta(days=6)
        return start, end
    if "next month" in q_lower:
        start = (today.replace(day=1) + timedelta(days=32)).replace(day=1)
        end = (start + timedelta(days=32)).replace(day=1) - timedelta(days=1)
        return start, end

    parsed_date = dateparser.parse(query)
    if parsed_date:
        return parsed_date.date(), parsed_date.date()

    return None, None

# ---- Retrieve Events ----
def retrieve_events(query):
    start_date, end_date = parse_date_range(query)

    if start_date and end_date and "Start Date" in events_df.columns:
        date_filtered = events_df[
            (events_df["Start Date"].dt.date >= start_date) & 
            (events_df["Start Date"].dt.date <= end_date)
        ]
        if not date_filtered.empty:
            return [
                f"{row['Start Date'].date()} — {row['Fest Name']} ({row['Fest Type']}) at {row['College Name']}, {row['City']}"
                for _, row in date_filtered.iterrows()
            ]

    # Fallback: Semantic search
    results = vector_store.similarity_search(query, k=3)
    return [doc.page_content for doc in results]

# ---- Ask Gemini with Context ----
def ask_with_rag(query):
    # 🔹 Preprocess query with NLP before retrieval
    query = preprocess_query_with_nlp(query)
    
    retrieved_info = retrieve_events(query)

    if retrieved_info:
        context = "\n".join(retrieved_info)
        prompt = f"""
        You are Event Finder Bot.
        Use the following event data to answer the query. 
        If no relevant event is found in this list, say so.

        Event data:
        {context}

        User query: {query}
        """
    else:
        prompt = query

    response = client.chat.completions.create(
        model="gemini-2.5-flash",
        reasoning_effort="low",
        messages=[
            {"role": "system", "content": "You are a helpful Event Finder Bot."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content

# ---- Streamlit UI ----
st.set_page_config(page_title="Event Finder Bot", page_icon="📅")
st.title("📅 College event guided chatbot")

if "history" not in st.session_state:
    st.session_state.history = []

# Show chat history
for role, text in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)

# Input box
if prompt := st.chat_input("Ask about events..."):
    st.session_state.history.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    reply = ask_with_rag(prompt)
    st.session_state.history.append(("assistant", reply))
    with st.chat_message("assistant"):
        st.markdown(reply)