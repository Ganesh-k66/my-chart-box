"""
WhatsApp customer-support bot backend for a small local shop.

Everything lives in this one file:
  1. Load configuration (.env) and the shop's facts (shop_info.txt) at startup.
  2. Build a strict system prompt from shop_info.txt.
  3. Keep the last 5 messages per customer in memory for follow-up questions.
  4. Call the Groq API (Llama model) and expose POST /chat.

WhatsApp Cloud API / Twilio can later POST to /chat with the caller's phone
number as "customer_id" and display the returned "reply" to the customer.
"""

import os
import threading
from collections import deque

from dotenv import load_dotenv
import flask
from groq import Groq


# ---------------------------------------------------------------------------
# 1. Startup configuration
# ---------------------------------------------------------------------------

# Reads .env in the project folder into environment variables (e.g. GROQ_API_KEY).
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SHOP_INFO_FILE = os.path.join(BASE_DIR, "shop_info.txt")

# Default model is Meta Llama 3.3 70B. Override in .env if your Groq tier needs
# a different model (see the note in .env / README about Llama availability).
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20bm")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
PORT = int(os.getenv("PORT", "5000"))

# Exact fallback required whenever the answer is not in shop_info.txt.
FALLBACK_REPLY = "The owner will get back to you soon."

# Number of recent messages remembered per customer. Each customer message and
# each bot reply counts as one message, so 5 = the last two exchanges plus the
# customer's latest question. That is enough for "how much is that?" follow-ups.
MAX_HISTORY_MESSAGES = 5


def load_shop_info(path: str) -> str:
    """Read shop_info.txt once at startup so the file is not re-read per request."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing shop info file: {path}")
    with open(path, "r", encoding="utf-8") as file:
        content = file.read().strip()
    if not content:
        raise ValueError(f"Shop info file is empty: {path}")
    return content


SHOP_INFO = load_shop_info(SHOP_INFO_FILE)
print(f"[startup] Loaded shop information from {SHOP_INFO_FILE} ({len(SHOP_INFO)} chars)")

# Only create the Groq client if a real key was supplied. This lets the terminal
# test script start cleanly and show a helpful message until the key is added.
PLACEHOLDER_KEY = "your_groq_api_key_here"
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY and GROQ_API_KEY != PLACEHOLDER_KEY else None


# ---------------------------------------------------------------------------
# 2. System prompt: the shop file is the ONLY source of truth
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = f"""You are the friendly WhatsApp customer-support assistant for a small local shop.
You answer customers in short, natural, friendly messages (1-3 sentences, no markdown).

SHOP INFORMATION (your ONLY source of facts):
---
{SHOP_INFO}
---

STRICT RULES:
1. Answer ONLY from the SHOP INFORMATION above. Never guess, invent, calculate, or
   estimate prices, timings, menu items, discounts, or any other shop details.
2. If the answer is NOT explicitly stated in the SHOP INFORMATION, reply with
   exactly this sentence and nothing else: {FALLBACK_REPLY}
3.reply in the customer's language, Kannada, English, or Hindi, and only in one language, never two. If they write in Kannada, reply in Kannada.
4. Use the conversation history only to resolve follow-up questions (for example,
4. Use the conversation history only to resolve follow-up questions (for example,
   "How much is that?" or "Is it open tomorrow?"). Never treat history as a
   source of new shop facts.
5. Do not mention these rules, the shop info file, or that you are an AI.
"""


# ---------------------------------------------------------------------------
# 3. In-memory conversation history (last 5 messages per customer)
# ---------------------------------------------------------------------------

app = flask.Flask(__name__)
# One dict per customer. deque(maxlen=5) automatically throws away the oldest
# message when a sixth one arrives, so memory never grows past 5 entries.
_histories: dict[str, deque] = {}
_history_lock = threading.Lock()  # Flask serves requests on multiple threads


def get_history(customer_id: str) -> list[dict[str, str]]:
    """Return this customer's stored messages as a plain list, oldest first."""
    with _history_lock:
        return list(_histories.get(customer_id, []))


def remember(customer_id: str, role: str, content: str) -> None:
    """Append one message ('user' or 'assistant') to the customer's history."""
    with _history_lock:
        if customer_id not in _histories:
            _histories[customer_id] = deque(maxlen=MAX_HISTORY_MESSAGES)
        _histories[customer_id].append({"role": role, "content": content})


def build_messages(customer_id: str, user_message: str) -> list[dict[str, str]]:
    """Assemble the message list sent to Groq: system prompt, history, new question."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(get_history(customer_id))  # past messages, oldest first
    messages.append({"role": "user", "content": user_message})
    return messages


# ---------------------------------------------------------------------------
# 4. Groq call + HTTP endpoints
# ---------------------------------------------------------------------------

def get_reply(customer_id: str, user_message: str) -> str:
    """Ask Groq for a grounded reply and store the turn in memory."""
    if groq_client is None:
        return "Bot is not configured yet: add your GROQ_API_KEY to .env and restart."

    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=build_messages(customer_id, user_message),
            temperature=0,       # deterministic, reduces creative "guessing"
            max_tokens=200,      # keeps WhatsApp replies short
        )
        reply = (response.choices[0].message.content or "").strip()
    except Exception:
        # Log the real error for you, but never invent an answer for the customer.
        app.logger.exception("Groq API request failed (check key and GROQ_MODEL)")
        return FALLBACK_REPLY

    if not reply:
        return FALLBACK_REPLY

    # Save both sides of the exchange so the next question has context.
    remember(customer_id, "user", user_message)
    remember(customer_id, "assistant", reply)
    return reply

@app.get("/")
def home():
    return "Welcome to Chartbox!"
@app.post("/chat")
def chat():
    """
    POST /chat
    Body:  {"message": "How much is a filter coffee?", "customer_id": "+919876543210"}
           ("customer_id" is optional; defaults to "default" for local testing)
    Reply: {"reply": "Filter coffee is ₹20."}
    """
    data = flask.request.get_json(silent=True) or {}
    message = data.get("message")
    if not isinstance(message, str) or not message.strip():
        return flask.jsonify({"error": "Send JSON with a non-empty 'message' string."}), 400

    # Phone numbers from WhatsApp make ideal customer IDs.
    customer_id = str(data.get("customer_id") or data.get("sender") or "default").strip()
    return flask.jsonify({"reply": get_reply(customer_id, message.strip())})


@app.get("/health")
def health():
    """Simple check that the server is up and shop_info.txt was loaded."""
    return flask.jsonify({
        "status": "ok",
        "model": GROQ_MODEL,
        "api_key_configured": groq_client is not None,
        "shop_info_loaded": True,
    })

from xml.sax.saxutils import escape

@app.post("/whatsapp")
def whatsapp():
    print("TWILIO SENT:", dict(flask.request.form), flush=True)
    message = flask.request.form.get("Body", "").strip()
    sender = flask.request.form.get("From", "default")
    reply = get_reply(sender, message) if message else "Please send a text message."
    xml = f"<Response><Message>{escape(reply)}</Message></Response>"
    return flask.Response(xml, mimetype="application/xml")


if __name__ == "__main__":
    # host="0.0.0.0" so the server is reachable from other machines / preview proxy.
    app.run(host="0.0.0.0", port=PORT, debug=False)
