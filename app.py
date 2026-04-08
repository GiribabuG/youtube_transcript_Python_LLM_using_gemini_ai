import os
import streamlit as st
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
# New imports for the modern chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from pytube import YouTube
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled, 
    NoTranscriptFound,
    VideoUnavailable,                                                                                                                                                                                                                                            CouldNotRetrieveTranscript
)
from dotenv import load_dotenv

# Load Environment Variables
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

def get_youtube_transcript(url):
    try:
        video_id = YouTube(url).video_id
        ytt_api = YouTubeTranscriptApi() 
        transcript_data = ytt_api.fetch(video_id)
        text = " ".join([item['text'] if isinstance(item, dict) else item.text for item in transcript_data])
        return text
    except Exception as e:
        st.error(f"Error getting transcript: {e}")
    return ""

def save_transcript_to_file(text, filename="transcript.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(text)

# --- Streamlit UI ---
st.set_page_config(page_title="AI-Powered Tutor", layout="centered")
st.title("📺 AI-Powered YouTube Tutor")
st.write("Ask questions from any YouTube lecture using Google Gemini.")

video_url = st.text_input("Enter YouTube Video URL")

if st.button("Process Video"):
    if video_url:
        with st.spinner("Extracting transcript..."):
            transcript_text = get_youtube_transcript(video_url)
        
        if transcript_text:
            save_transcript_to_file(transcript_text)

            loader = TextLoader("transcript.txt", encoding="utf-8")
            documents = loader.load()

            splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            docs = splitter.split_documents(documents)

            with st.spinner("Building AI context..."):
                # 1. Embeddings & Vectorstore
                embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
                vectorstore = FAISS.from_documents(docs, embeddings)
                retriever = vectorstore.as_retriever()
                
                # 2. Define the Gemini LLM
                llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.7)

                # 3. Create a Prompt Template
                template = """Answer the question based only on the following context:
                {context}

                Question: {question}
                """
                prompt = ChatPromptTemplate.from_template(template)

                # 4. Build the modern LCEL Chain
                def format_docs(docs):
                    return "\n\n".join(doc.page_content for doc in docs)

                rag_chain = (
                    {"context": retriever | format_docs, "question": RunnablePassthrough()}
                    | prompt
                    | llm
                    | StrOutputParser()
                )

                st.session_state.qa_chain = rag_chain
                st.success("Success! Ask your questions below.")

# --- Question Section ---
if "qa_chain" in st.session_state:
    user_question = st.text_input("What would you like to know about this video?")
    if user_question:
        with st.spinner("Gemini is thinking..."):
            # Use .invoke() instead of .run()
            answer = st.session_state.qa_chain.invoke(user_question)
            st.markdown("### Answer")
            st.write(answer)