import streamlit as st

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import pandas as pd
from langchain_groq import ChatGroq

from dotenv import load_dotenv
import os

# Load .env
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Groq Model
GROQ_MODEL = "openai/gpt-oss-120b"

# Check API Key
if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found in .env file")
    st.stop()

st.header(" E-commerce Product Recommendation Chatbot")

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader(
        "Upload a E-Commerce Product file and start asking questions",
        type="csv"
    )

def extract_text(f):
    file_ext = f.name.split(".")[-1].lower()
    file_ext = "csv"
    df = pd.read_csv(f)
    return df.to_string(index=False)

if file:
    text = extract_text(file)
    
    # Split Text
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n"],
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len
    )

    chunks = text_splitter.split_text(text)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Vector Store
    vector_store = FAISS.from_texts(chunks, embeddings)

    # User Question
    user_question = st.text_input("Type your question here")

    if user_question:

        # Similarity Search
        match = vector_store.similarity_search(user_question)

        # Changed
        llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name=GROQ_MODEL,
            temperature=0.1
        )

        # QA Chain
        chain = load_qa_chain(
            llm,
            chain_type="stuff"
        )

        # Response
        response = chain.invoke(
            {
                "input_documents": match,
                "question": user_question
            }
        )
        answer = response.get("output_text", "")
        if answer:
            st.write(answer)
        else:
            st.warning("The model returned an empty answer.")