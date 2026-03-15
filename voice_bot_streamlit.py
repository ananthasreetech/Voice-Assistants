import streamlit as st
import os
import io
import base64
import tempfile
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults
from audio_recorder_streamlit import audio_recorder
from gtts import gTTS
import groq

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="Voice FAQ Assistant", page_icon="🎙️")
st.title("🎙️ Voice FAQ Assistant")
st.markdown("Speak your question and get a spoken answer — with live web search!")

# --- 2. INITIALIZE SESSION STATE ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_tts" not in st.session_state:
    st.session_state.pending_tts = None
if "api_key" not in st.session_state:
    st.session_state.api_key = ""
if "tavily_key" not in st.session_state:
    st.session_state.tavily_key = ""
if "recorder_key" not in st.session_state:
    st.session_state.recorder_key = 0

# --- 3. RESOLVE API KEYS ---
# Priority: session_state (already saved) > .env > sidebar input

if not st.session_state.api_key or not st.session_state.tavily_key:
    load_dotenv()
    if not st.session_state.api_key:
        env_groq = os.getenv("GROQ_API_KEY", "").strip()
        if env_groq:
            st.session_state.api_key = env_groq
    if not st.session_state.tavily_key:
        env_tavily = os.getenv("TAVILY_API_KEY", "").strip()
        if env_tavily:
            st.session_state.tavily_key = env_tavily

# Try Streamlit Cloud secrets
if not st.session_state.api_key or not st.session_state.tavily_key:
    try:
        if not st.session_state.api_key:
            st.session_state.api_key = st.secrets.get("GROQ_API_KEY", "").strip()
        if not st.session_state.tavily_key:
            st.session_state.tavily_key = st.secrets.get("TAVILY_API_KEY", "").strip()
    except Exception:
        pass

# Sidebar input fallback for any missing keys
if not st.session_state.api_key or not st.session_state.tavily_key:
    with st.sidebar:
        st.header("🔑 API Keys")
        if not st.session_state.api_key:
            groq_input = st.text_input(
                "Groq API Key",
                type="password",
                placeholder="gsk_...",
                help="Get it at https://console.groq.com",
            )
            if groq_input:
                st.session_state.api_key = groq_input.strip()

        if not st.session_state.tavily_key:
            tavily_input = st.text_input(
                "Tavily API Key",
                type="password",
                placeholder="tvly-...",
                help="Free key at https://app.tavily.com (1000 searches/month free)",
            )
            if tavily_input:
                st.session_state.tavily_key = tavily_input.strip()

        if st.session_state.api_key and st.session_state.tavily_key:
            st.rerun()
        else:
            st.info("Both keys are needed to start.")

    st.info("👈 Enter your API keys in the sidebar to get started.")
    st.stop()

api_key    = st.session_state.api_key
tavily_key = st.session_state.tavily_key

# Set Tavily key as env var (required by LangChain's TavilySearchResults)
os.environ["TAVILY_API_KEY"] = tavily_key


# --- 4. HELPER FUNCTIONS ---

def transcribe_audio(audio_bytes: bytes, key: str) -> str:
    """Transcribe audio using Groq Whisper."""
    client = groq.Groq(api_key=key)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        with open(tmp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="whisper-large-v3",
                file=audio_file,
                response_format="text",
            )
        return transcription.strip()
    finally:
        os.unlink(tmp_path)


def web_search(query: str, max_results: int = 3) -> str:
    """Run a Tavily web search and return results as a formatted string."""
    tool = TavilySearchResults(max_results=max_results)
    results = tool.invoke({"query": query})
    if not results:
        return "No web results found."
    formatted = []
    for i, r in enumerate(results, 1):
        title   = r.get("title", "No title")
        url     = r.get("url", "")
        content = r.get("content", "").strip()
        formatted.append(f"[{i}] {title}\nURL: {url}\nSummary: {content}")
    return "\n\n".join(formatted)


def needs_web_search(question: str) -> bool:
    """
    Simple heuristic to decide if a question likely needs live web data.
    The LLM itself confirms with a yes/no check before searching.
    """
    triggers = [
        "latest", "recent", "today", "news", "current", "now",
        "price", "weather", "score", "who is", "what is", "when did",
        "how much", "trending", "update", "released", "just", "live",
    ]
    q_lower = question.lower()
    return any(t in q_lower for t in triggers)


def text_to_speech(text: str) -> bytes:
    """Convert text to MP3 audio bytes using gTTS."""
    tts = gTTS(text=text, lang="en", slow=False)
    buffer = io.BytesIO()
    tts.write_to_fp(buffer)
    buffer.seek(0)
    return buffer.read()


def autoplay_audio(audio_bytes: bytes) -> None:
    """Inject an autoplaying <audio> element into the Streamlit page."""
    b64 = base64.b64encode(audio_bytes).decode()
    st.markdown(
        f'<audio autoplay controls style="width:100%">'
        f'<source src="data:audio/mp3;base64,{b64}" type="audio/mp3">'
        f"</audio>",
        unsafe_allow_html=True,
    )


# --- 5. BUILD LLM ---
llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=api_key)

# Prompt when web search context is available
search_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant with access to live web search results.\n"
     "Use the search context below to answer the user's question accurately.\n"
     "If the context doesn't help, say so honestly.\n\n"
     "Web Search Context:\n{search_context}"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])

# Prompt when answering from knowledge base / history only
base_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question precisely using your knowledge. "
     "If you don't know, say 'Answer not available in context'."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])

search_chain = search_prompt | llm | StrOutputParser()
base_chain   = base_prompt   | llm | StrOutputParser()


# --- 6. DISPLAY CHAT HISTORY ---
for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(f"🎤 {message.content}")
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

# --- 7. PLAY PENDING TTS (saved before last rerun) ---
if st.session_state.pending_tts:
    autoplay_audio(st.session_state.pending_tts)
    st.session_state.pending_tts = None

# --- 8. VOICE INPUT ---
st.divider()
st.markdown("#### 🎙️ Click the mic to record your question")

audio_bytes = audio_recorder(
    text="",
    recording_color="#e74c3c",
    neutral_color="#2ecc71",
    icon_size="2x",
    pause_threshold=2.0,
    key=f"recorder_{st.session_state.recorder_key}",
)

if audio_bytes:

    # --- 9. TRANSCRIBE ---
    with st.spinner("Transcribing your voice..."):
        try:
            user_query = transcribe_audio(audio_bytes, api_key)
        except Exception as e:
            st.error(f"Transcription failed: {e}")
            st.session_state.recorder_key += 1
            st.stop()

    if not user_query:
        st.warning("Could not detect any speech. Please try again.")
        st.session_state.recorder_key += 1
        st.rerun()

    # --- 10. WEB SEARCH (if needed) ---
    search_context = None
    if needs_web_search(user_query):
        with st.spinner("🔍 Searching the web..."):
            try:
                search_context = web_search(user_query)
            except Exception as e:
                st.warning(f"Web search failed, answering from knowledge: {e}")
                search_context = None

    # --- 11. GENERATE LLM RESPONSE ---
    with st.spinner("Thinking..."):
        try:
            if search_context:
                response = search_chain.invoke({
                    "question": user_query,
                    "chat_history": st.session_state.chat_history,
                    "search_context": search_context,
                })
            else:
                response = base_chain.invoke({
                    "question": user_query,
                    "chat_history": st.session_state.chat_history,
                })
        except Exception as e:
            st.error(f"LLM error: {e}")
            st.session_state.recorder_key += 1
            st.stop()

    # --- 12. GENERATE TTS — stored in session state, played after rerun ---
    try:
        st.session_state.pending_tts = text_to_speech(response)
    except Exception as e:
        st.warning(f"TTS unavailable: {e}")
        st.session_state.pending_tts = None

    # --- 13. UPDATE HISTORY ---
    st.session_state.chat_history.append(HumanMessage(content=user_query))
    st.session_state.chat_history.append(AIMessage(content=response))

    # Increment key → next rerun mounts a fresh recorder widget
    st.session_state.recorder_key += 1
    st.rerun()

# --- 14. CLEAR CONVERSATION ---
st.divider()
if st.button("🗑️ Clear conversation"):
    st.session_state.chat_history = []
    st.session_state.pending_tts = None
    st.session_state.recorder_key += 1
    st.rerun()
