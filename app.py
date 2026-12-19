import time

import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Yamta", page_icon="⚔️")
st.title("Yamta")
st.caption("Your personal AI")

SYSTEM_PROMPT = "You are Yamta, a helpful and clever personal assistant."
MODEL = st.secrets.get("GEMINI_MODEL", "gemini-2.5-flash")

keys = list(st.secrets.get("GEMINI_API_KEYS", []))
if not keys and st.secrets.get("GEMINI_API_KEY"):
    keys = [st.secrets["GEMINI_API_KEY"]]
keys = [k for k in keys if k]
if not keys:
    st.error(
        "Missing API keys. In Streamlit: Manage app → Settings → Secrets, add:\n\n"
        'GEMINI_API_KEYS = ["key1", "key2", "key3"]'
    )
    st.stop()


@st.cache_resource
def get_client(key):
    return genai.Client(api_key=key)


@st.cache_resource
def key_state():
    return {"i": 0}  # index of the key currently in use, shared by all visitors


def is_quota_error(e):
    err = str(e)
    return "429" in err or "RESOURCE_EXHAUSTED" in err


def is_temp_error(e):
    err = str(e)
    return "503" in err or "UNAVAILABLE" in err or "overloaded" in err.lower()


def current_client():
    return get_client(keys[key_state()["i"] % len(keys)])


def next_key():
    key_state()["i"] = (key_state()["i"] + 1) % len(keys)

with st.sidebar:
    st.header("Options")
    use_search = st.toggle("🔎 Web search", value=True)
    use_proof = st.toggle("✅ Proofread & fact-check", value=False,
                          help="Runs a second pass that checks the answer against its sources. Uses 2 requests per message.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for title, uri in sources:
                st.markdown(f"- [{title or uri}]({uri})")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        show_sources(msg.get("sources"))


def to_contents(history):
    return [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in history
    ]


def friendly_error(e):
    err = str(e)
    if "429" in err or "RESOURCE_EXHAUSTED" in err:
        return ("⏳ Google says the free quota is used up for this key/model "
                "(or is 0). Details: " + err[:300])
    return f"⚠️ Something went wrong: {err[:200]}"


def retry(fn):
    """Run fn(client). Switch key when a quota is hit; retry on temporary overload."""
    quota_hits, temp_hits = 0, 0
    while True:
        try:
            return fn(current_client())
        except Exception as e:
            if is_quota_error(e) and quota_hits < len(keys) - 1:
                quota_hits += 1
                next_key()
                continue
            if is_temp_error(e) and temp_hits < 2:
                temp_hits += 1
                time.sleep(2 * temp_hits)
                continue
            raise


def extract_sources(response):
    seen, out = set(), []
    try:
        for c in response.candidates[0].grounding_metadata.grounding_chunks or []:
            if c.web and c.web.uri not in seen:
                seen.add(c.web.uri)
                out.append((c.web.title, c.web.uri))
    except Exception:
        pass
    return out


def draft_answer(history, search):
    def run(with_search):
        tools = [types.Tool(google_search=types.GoogleSearch())] if with_search else None
        config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, tools=tools)
        resp = retry(lambda c: c.models.generate_content(
            model=MODEL, contents=to_contents(history), config=config))
        return resp.text or "", extract_sources(resp)

    if search:
        try:
            return run(True)
        except Exception as e:
            if not is_quota_error(e):
                raise
            st.toast("Search quota hit, answering without web search.")
    return run(False)


def stream_proofread(question, draft, sources):
    src = "\n".join(f"- {t}: {u}" for t, u in sources) or "(none)"
    prompt = (
        "You are a careful proofreader and fact-checker.\n"
        f"User question:\n{question}\n\nDraft answer:\n{draft}\n\nSources used:\n{src}\n\n"
        "Rewrite the draft as the final answer: fix spelling, grammar and clarity, "
        "correct anything inconsistent with the sources or obviously wrong, and clearly "
        "mark any claim you cannot verify as unverified. Return only the final answer."
    )
    quota_hits, temp_hits = 0, 0
    while True:
        started = False
        try:
            for chunk in current_client().models.generate_content_stream(
                model=MODEL, contents=prompt
            ):
                if chunk.text:
                    started = True
                    yield chunk.text
            return
        except Exception as e:
            if not started:
                if is_quota_error(e) and quota_hits < len(keys) - 1:
                    quota_hits += 1
                    next_key()
                    continue
                if is_temp_error(e) and temp_hits < 2:
                    temp_hits += 1
                    time.sleep(2 * temp_hits)
                    continue
            yield "\n\n" + friendly_error(e)
            return


if prompt := st.chat_input("Message Yamta..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        sources = []
        try:
            with st.spinner("Searching the web..." if use_search else "Thinking..."):
                draft, sources = draft_answer(st.session_state.messages[-20:], use_search)
            if use_proof and draft:
                response = st.write_stream(stream_proofread(prompt, draft, sources))
            else:
                response = draft
                st.write(response)
        except Exception as e:
            response = friendly_error(e)
            st.write(response)
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": response, "sources": sources}
    )
