import threading

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

st.set_page_config(page_title="Yamta", page_icon="⚔️")
st.title("Yamta")
st.caption("Your personal AI — free online, no API keys")

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # small and fast on CPU
SYSTEM_PROMPT = "You are Yamta, a helpful and clever personal assistant. Keep answers concise."


@st.cache_resource(show_spinner="Loading Yamta (first time only)...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,  # float32 is fastest on CPU
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tokenizer, model


tokenizer, model = load_model()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("Message Yamta..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        # keep only recent history so replies stay fast
        history = [{"role": "system", "content": SYSTEM_PROMPT}] + st.session_state.messages[-6:]
        text = tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt")

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

        def run():
            with torch.no_grad():
                model.generate(**kwargs)

        threading.Thread(target=run, daemon=True).start()
        response = st.write_stream(streamer)

    st.session_state.messages.append({"role": "assistant", "content": response})
