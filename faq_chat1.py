import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="FAQ Assistant", page_icon="💬")
st.title("💬 FAQ Assistant")
st.markdown("Ask Questions based on our knowledge base")

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# --- 2. INITIALIZE SESSION STATE ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []              

# --- 3. MAIN LOGIC ---
if api_key:
    # Initialize LLM and Chain inside the block to ensure they exist
    llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=api_key)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question precisely. If you don't know, say 'Answer not available in context'."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()

    # --- 4. DISPLAY CHAT HISTORY ---
    for message in st.session_state.chat_history:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)

    # --- 5. USER INPUT ---
    # Note: Indentation must be exactly at this level
    if user_query := st.chat_input("Type your message here..."):
        # Show user message
        with st.chat_message("user"):
            st.markdown(user_query)
             
        # Generate AI response
        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                response = chain.invoke({
                    "question": user_query,
                    "chat_history": st.session_state.chat_history
                })
                st.markdown(response)
        
        # Update history
        st.session_state.chat_history.append(HumanMessage(content=user_query))
        st.session_state.chat_history.append(AIMessage(content=response))

else:
    # This error only shows if the API key is actually missing from .env
    st.error("GROQ_API_KEY missing! Please check your .env file.")