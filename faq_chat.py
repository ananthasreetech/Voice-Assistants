from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
import streamlit as st

# --- PAGE CONFIG ---
st.set_page_config(page_title="FAQ Assistant", page_icon="💬")
st.title("💬 FAQ Assistant")
st.markdown("Ask Questions based on our knowledge base")

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
# my_key = os.getenv("GROQ_API_KEY")

# GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# llm calling
# llm= ChatGroq(model = "llama-3.3-70b-versatile")

# --- INITIALIZE SESSION STATE ---
# This list stores the conversation history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []              

# --- LOGIC BLOCK ---
if api_key:
    llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=api_key)
    
    # Updated Prompt: Now includes a Placeholder for history
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question precisely. If you don't know, say 'Answer not available in context'."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])

# define chain
chain = prompt | llm | StrOutputParser()

# --- DISPLAY CHAT HISTORY ---
# Loop through the history and render previous messages
for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)


# --- USER INPUT ---
    if user_query := st.chat_input("Type your message here..."):
        # 1. Show user message immediately
        with st.chat_message("user"):
            st.markdown(user_query)
             
        # 2. Generate AI response
        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                # Pass the history list to the chain
                response = chain.invoke({
                    "question": user_query,
                    "chat_history": st.session_state.chat_history
                })
                st.markdown(response)
        
        # 3. Update history (Add both AFTER the call to keep the logic clean)
        st.session_state.chat_history.append(HumanMessage(content=user_query))
        st.session_state.chat_history.append(AIMessage(content=response))
    else:
        st.error("GROQ_API_KEY missing!")





