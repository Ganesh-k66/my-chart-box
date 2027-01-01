"""
Terminal test client for the WhatsApp bot.

Lets you chat with the bot in your terminal before connecting WhatsApp.
It talks to the running Flask server (app.py) over HTTP, exactly the way
WhatsApp would, so what you see here is what customers will get.

Usage:
  1. Start the server in one terminal:   python app.py
  2. Run this script in another:         python chat_terminal.py
  3. Type messages. Type 'new' to start a fresh customer, 'quit' to exit.
"""

import os
import sys
import uuid

import requests
from dotenv import load_dotenv

# Read PORT from .env so this script finds the same server app.py started.
load_dotenv()
PORT = os.getenv("PORT", "5000")
CHAT_URL = f"http://127.0.0.1:{PORT}/chat"

# Each run gets its own customer ID, so its conversation memory is separate.
# Type 'new' inside the chat to get a fresh ID and clear that memory.
def new_customer_id() -> str:
    return "terminal-" + uuid.uuid4().hex[:8]


def send(customer_id: str, message: str) -> str:
    """POST one message to /chat and return the bot's reply text."""
    try:
        response = requests.post(
            CHAT_URL,
            json={"message": message, "customer_id": customer_id},
            timeout=30,  # Groq usually answers in a few seconds
        )
        response.raise_for_status()
        return response.json().get("reply", "(no reply field in response)")
    except requests.ConnectionError:
        return "(Cannot reach the server. Is app.py running?)"
    except requests.RequestException as exc:
        return f"(Request failed: {exc})"


def main() -> None:
    customer_id = new_customer_id()
    print("Shop bot terminal test. Type 'new' for a new customer, 'quit' to exit.")
    print(f"Customer ID: {customer_id}\n")

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not message:
            continue
        if message.lower() in ("quit", "exit"):
            break
        if message.lower() == "new":
            customer_id = new_customer_id()
            print(f"--- New customer started: {customer_id} ---")
            continue

        print(f"Bot: {send(customer_id, message)}\n")

    print("Goodbye!")


if __name__ == "__main__":
    sys.exit(main())
