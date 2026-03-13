#!/usr/bin/env python3
"""
Psychology RAG Chatbot
======================
Dual-mode RAG chatbot for psychology questions:
- API mode (recommended): strong hosted LLMs
- Local mode: fully local inference

Author: Vaishnav Koka
Date: 13 March 2026
"""

import json
import os
from pathlib import Path

import faiss
import gradio as gr
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from textblob import TextBlob
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False


# ============================================================================
# CONFIGURATION
# ============================================================================

DATASET_PATH = Path("Psychology-10K.json")
CACHE_DIR = Path(".rag_cache")
CACHE_DIR.mkdir(exist_ok=True)

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "350"))
TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", "5"))
MAX_PROMPT_CHARS = int(os.getenv("MAX_PROMPT_CHARS", "6500"))

# Choose mode: api, local, or auto
LLM_MODE = os.getenv("LLM_MODE", "auto").lower()

# API mode (OpenAI-compatible API)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
API_MODEL_NAME = os.getenv("API_MODEL_NAME", "gpt-4.1")

# Local mode
LOCAL_MODEL_NAME = os.getenv("LOCAL_MODEL_NAME", "google/flan-t5-xl")
LOCAL_MAX_NEW_TOKENS = int(os.getenv("LOCAL_MAX_NEW_TOKENS", "220"))

# App
SERVER_PORT = int(os.getenv("SERVER_PORT", "7860"))

print("Initializing Psychology RAG Chatbot...")
print("=" * 70)
print(f"LLM mode: {LLM_MODE}")
print(f"Powerful API model: {API_MODEL_NAME}")


# ============================================================================
# DATA PREP
# ============================================================================

def load_dataset(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def to_documents(records):
    docs = []
    for item in records:
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        output_text = item.get("output", "")

        question = f"{instruction} {input_text}".strip()
        answer = output_text.strip()
        docs.append(f"Question: {question}\nAnswer: {answer}")
    return docs


def chunk_documents(documents, chunk_size=350):
    chunks_local = []
    for doc in documents:
        words = doc.split()
        for i in range(0, len(words), chunk_size):
            chunks_local.append(" ".join(words[i:i + chunk_size]))
    return chunks_local


print("\nStep 1: Loading dataset...")
data = load_dataset(DATASET_PATH)
print(f"Loaded {len(data):,} records")

print("\nStep 2: Preparing documents...")
documents = to_documents(data)
chunks = chunk_documents(documents, CHUNK_SIZE)
print(f"Documents: {len(documents):,}")
print(f"Chunks: {len(chunks):,}")


# ============================================================================
# EMBEDDINGS + FAISS (with cache)
# ============================================================================

print("\nStep 3: Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

emb_path = CACHE_DIR / "embeddings.npy"
idx_path = CACHE_DIR / "faiss.index"
meta_path = CACHE_DIR / "meta.json"


def cache_valid(expected_chunk_count, expected_model):
    if not (emb_path.exists() and idx_path.exists() and meta_path.exists()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        meta.get("chunk_count") == expected_chunk_count
        and meta.get("embedding_model") == expected_model
        and meta.get("chunk_size") == CHUNK_SIZE
    )


if cache_valid(len(chunks), EMBEDDING_MODEL_NAME):
    print("\nStep 4: Loading embeddings/index from cache...")
    embeddings = np.load(emb_path)
    index = faiss.read_index(str(idx_path))
else:
    print("\nStep 4: Encoding chunks...")
    embeddings = embedding_model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings.astype("float32"))

    np.save(emb_path, embeddings)
    faiss.write_index(index, str(idx_path))
    meta_path.write_text(
        json.dumps(
            {
                "chunk_count": len(chunks),
                "embedding_model": EMBEDDING_MODEL_NAME,
                "chunk_size": CHUNK_SIZE,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

print(f"FAISS vectors: {index.ntotal:,}")


# ============================================================================
# LLM SETUP
# ============================================================================

print("\nStep 5: Initializing LLM...")

api_client = None
tokenizer = None
model = None
device = "cuda" if torch.cuda.is_available() else "cpu"
active_mode = None
requested_mode = LLM_MODE


def init_api_client():
    if not OPENAI_AVAILABLE:
        raise ImportError("openai package not installed. Run: pip install openai")
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is missing. Set it in your shell or .env file. "
            "Example: export OPENAI_API_KEY='your-key'"
        )
    return OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)


def init_local_model():
    local_tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_NAME)
    local_model = AutoModelForSeq2SeqLM.from_pretrained(
        LOCAL_MODEL_NAME,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    return local_tokenizer, local_model


def switch_mode(target_mode):
    """Switch runtime mode while keeping automatic fallback behavior."""
    global api_client, tokenizer, model, active_mode, requested_mode
    requested_mode = target_mode

    if target_mode == "api":
        api_client = init_api_client()
        active_mode = "api"
        return f"Active mode: {active_mode} (API model: {API_MODEL_NAME})"

    if target_mode == "local":
        if tokenizer is None or model is None:
            tokenizer, model = init_local_model()
        active_mode = "local"
        return f"Active mode: {active_mode} (Local model: {LOCAL_MODEL_NAME})"

    try:
        api_client = init_api_client()
        active_mode = "api"
        return f"Active mode: {active_mode} (API model: {API_MODEL_NAME})"
    except Exception as e:
        if tokenizer is None or model is None:
            tokenizer, model = init_local_model()
        active_mode = "local"
        return f"Active mode: {active_mode} (auto fallback, reason: {e})"


if LLM_MODE == "api":
    api_client = init_api_client()
    active_mode = "api"
    print(f"API model ready: {API_MODEL_NAME} ({OPENAI_BASE_URL})")
elif LLM_MODE == "local":
    tokenizer, model = init_local_model()
    active_mode = "local"
    print(f"Local model ready: {LOCAL_MODEL_NAME} on {device}")
else:
    try:
        api_client = init_api_client()
        active_mode = "api"
        print(f"API model ready: {API_MODEL_NAME} ({OPENAI_BASE_URL})")
    except Exception as e:
        print(f"API init failed, falling back to local model. Reason: {e}")
        tokenizer, model = init_local_model()
        active_mode = "local"
        print(f"Local model ready: {LOCAL_MODEL_NAME} on {device}")


# ============================================================================
# RAG FUNCTIONS
# ============================================================================

def correct_spelling(text):
    try:
        return str(TextBlob(text).correct())
    except Exception:
        return text


def retrieve_documents(query, k=TOP_K_RETRIEVE):
    query_embedding = embedding_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding.astype("float32"), k)
    retrieved_chunks = [chunks[idx] for idx in indices[0]]
    return retrieved_chunks, distances[0]


def build_prompt(question, docs):
    context = "\n\n---\n\n".join(docs[:4])
    context = context[:MAX_PROMPT_CHARS]
    return (
        "You are a professional psychology counselor assistant. "
        "Provide empathetic, practical, and safe guidance. "
        "Do not provide harmful advice. "
        "If signs of crisis are present, advise immediate professional help.\n\n"
        f"Context:\n{context}\n\n"
        f"User question: {question}\n\n"
        "Answer:"
    )


def generate_with_api(prompt):
    response = api_client.chat.completions.create(
        model=API_MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are an empathetic mental health assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.5,
        max_tokens=320,
    )
    content = response.choices[0].message.content
    return (content or "").strip()


def generate_with_local(prompt):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=LOCAL_MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


def rag_chatbot(user_query):
    global tokenizer, model, active_mode
    corrected_query = correct_spelling(user_query)
    retrieved_docs, _ = retrieve_documents(corrected_query)
    prompt = build_prompt(corrected_query, retrieved_docs)

    if active_mode == "api":
        try:
            return generate_with_api(prompt)
        except Exception as api_error:
            # Runtime fallback protects chat flow if API rate-limits or key expires.
            print(f"API request failed, switching to local mode. Reason: {api_error}")
            if tokenizer is None or model is None:
                tokenizer, model = init_local_model()
            active_mode = "local"
            return generate_with_local(prompt)

    return generate_with_local(prompt)


# ============================================================================
# GRADIO UI
# ============================================================================

print("\nStep 6: Building Gradio interface...")


def chat_interface(message, history):
    history = history or []

    if not message.strip():
        return "", history

    try:
        bot_response = rag_chatbot(message)
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": bot_response})
        return "", history
    except Exception as e:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": f"Sorry, I encountered an error: {e}"})
        return "", history


def set_runtime_mode(mode_value):
    """UI handler to change mode without restarting the app."""
    try:
        status = switch_mode(mode_value)
        return f"{status} | Requested mode: {requested_mode}"
    except Exception as e:
        return f"Mode switch failed: {e}"


with gr.Blocks() as demo:
    gr.Markdown(
        """
# Psychology RAG Chatbot

Dual-mode setup:
- API mode: stronger hosted LLMs
- Local mode: no API dependency

Note: This is an AI assistant and not a replacement for professional care.
        """
    )

    gr.Markdown(f"Default requested mode: {LLM_MODE} | API model: {API_MODEL_NAME} | Local model: {LOCAL_MODEL_NAME}")

    with gr.Row():
        mode_selector = gr.Dropdown(
            choices=["auto", "api", "local"],
            value=requested_mode,
            label="Runtime Mode",
            interactive=True,
        )
        apply_mode_btn = gr.Button("Apply Mode", variant="secondary")

    mode_status = gr.Textbox(
        label="Mode Status",
        value=f"Active mode: {active_mode} | Requested mode: {requested_mode}",
        interactive=False,
    )

    with gr.Row():
        with gr.Column(scale=4):
            chatbot = gr.Chatbot(label="Chat History", height=500, show_label=True)

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask a psychology or mental health question...",
                    label="Your Question",
                    lines=2,
                    scale=4,
                )
                submit_btn = gr.Button("Send", scale=1, variant="primary")

            with gr.Row():
                clear_btn = gr.Button("Clear Chat")

        with gr.Column(scale=1):
            gr.Markdown(
                """
### Example Questions
- I'm feeling anxious lately
- How can I improve my sleep?
- Dealing with work stress
- I feel overwhelmed every day
                """
            )

    msg.submit(chat_interface, [msg, chatbot], [msg, chatbot])
    submit_btn.click(chat_interface, [msg, chatbot], [msg, chatbot])
    clear_btn.click(lambda: ("", []), None, [msg, chatbot], queue=False)
    apply_mode_btn.click(set_runtime_mode, [mode_selector], [mode_status])

    gr.Markdown(
        """
---
Disclaimer: This chatbot is for informational purposes only.
If you are in crisis, contact local emergency services or a licensed professional immediately.
        """
    )

print("Gradio interface ready")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Psychology RAG Chatbot is ready")
    print("=" * 70)
    print(f"\nLaunching on http://localhost:{SERVER_PORT}")

    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=SERVER_PORT,
        show_error=True,
        theme=gr.themes.Soft(),
    )
