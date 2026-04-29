import streamlit as st
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=100
)

chat_model = ChatHuggingFace(llm=llm)

st.title("Funny AI Chatbot")
st.write("Type **0** to exit the convo")

if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content="you are a funny ai agent")
    ]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "chat_active" not in st.session_state:
    st.session_state.chat_active = True

for role, msg in st.session_state.chat_history:
    with st.chat_message(role):
        st.write(msg)

if st.session_state.chat_active:
    prompt = st.chat_input("Type your message")

    if prompt:
        if prompt == "0":
            st.session_state.chat_active = False
            st.success("Goodbye!")
        else:
            st.session_state.messages.append(HumanMessage(content=prompt))

            with st.chat_message("user"):
                st.write(prompt)

            response = chat_model.invoke(st.session_state.messages)

            st.session_state.messages.append(
                AIMessage(content=response.content)
            )

            st.session_state.chat_history.append(("user", prompt))
            st.session_state.chat_history.append(("assistant", response.content))

            with st.chat_message("assistant"):
                st.write(response.content)