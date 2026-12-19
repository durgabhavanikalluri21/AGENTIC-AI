"""
chatbot.py - A complete LangChain chatbot in one file.

Features
- Works with OpenAI or Anthropic (switch via .env, no code changes)
- Conversation memory per session (RunnableWithMessageHistory)
- Streaming responses in the terminal
- Automatic history trimming so long chats don't blow up the context
- Commands: /clear, /system <text>, /help, /exit
- Reusable ChatBot class you can import into the rest of your project

Install
    pip install langchain langchain-core langchain-openai langchain-anthropic python-dotenv

.env file (same folder)
    LLM_PROVIDER=openai            # or: anthropic
    LLM_MODEL=gpt-4o-mini          # or: claude-sonnet-4-5
    OPENAI_API_KEY=sk-...          # if using openai
    ANTHROPIC_API_KEY=sk-ant-...   # if using anthropic

Run
    python chatbot.py

Use inside your project
    from chatbot import ChatBot
    bot = ChatBot(system_prompt="You are a support agent for ACME.")
    print(bot.ask("Hello!", session_id="user-42"))
"""

import os
import sys
from typing import Dict, Iterator

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()
DEFAULT_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
DEFAULT_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
DEFAULT_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))  

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise assistant. "
    "If you don't know something, say so instead of guessing."
)

class ChatBot:
    def __init__(
        self,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        provider: str = DEFAULT_PROVIDER,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_history: int = MAX_HISTORY_MESSAGES,
    ):
        self.system_prompt = system_prompt
        self.max_history = max_history
        self._store: Dict[str, InMemoryChatMessageHistory] = {}

        self.llm = init_chat_model(model, model_provider=provider, temperature=temperature)
        self.chain = self._build_chain()
    def _build_chain(self) -> RunnableWithMessageHistory:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "{system_prompt}"),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{input}"),
            ]
        )
        chain = prompt | self.llm | StrOutputParser()
        return RunnableWithMessageHistory(
            chain,
            self._get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

    def _get_history(self, session_id: str) -> BaseChatMessageHistory:
        if session_id not in self._store:
            self._store[session_id] = InMemoryChatMessageHistory()
        return self._store[session_id]

    def _trim(self, session_id: str) -> None:
        history = self._get_history(session_id)
        if len(history.messages) > self.max_history:
            history.messages = history.messages[-self.max_history:]

    def _config(self, session_id: str) -> dict:
        return {"configurable": {"session_id": session_id}}
    def ask(self, text: str, session_id: str = "default") -> str:
        """Send a message and get the full reply."""
        reply = self.chain.invoke(
            {"input": text, "system_prompt": self.system_prompt},
            config=self._config(session_id),
        )
        self._trim(session_id)
        return reply

    def stream(self, text: str, session_id: str = "default") -> Iterator[str]:
        """Send a message and yield the reply token by token."""
        for chunk in self.chain.stream(
            {"input": text, "system_prompt": self.system_prompt},
            config=self._config(session_id),
        ):
            yield chunk
        self._trim(session_id)

    def clear(self, session_id: str = "default") -> None:
        """Forget a session's conversation."""
        self._store.pop(session_id, None)

    def set_system_prompt(self, prompt: str) -> None:
        self.system_prompt = prompt

HELP = """Commands:
  /clear            reset the conversation
  /system <text>    change the system prompt
  /help             show this help
  /exit             quit
"""


def main() -> None:
    try:
        bot = ChatBot()
    except Exception as e:  # missing API key, bad model name, etc.
        print(f"Could not start chatbot: {e}")
        print("Check your .env file (provider, model, API key).")
        sys.exit(1)

    print(f"Chatbot ready ({DEFAULT_PROVIDER}:{DEFAULT_MODEL}). Type /help for commands.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        if user_input == "/exit":
            print("Bye!")
            break
        if user_input == "/help":
            print(HELP)
            continue
        if user_input == "/clear":
            bot.clear()
            print("Conversation cleared.\n")
            continue
        if user_input.startswith("/system "):
            bot.set_system_prompt(user_input[len("/system "):].strip())
            print("System prompt updated.\n")
            continue

        print("Bot: ", end="", flush=True)
        try:
            for token in bot.stream(user_input):
                print(token, end="", flush=True)
        except Exception as e:
            print(f"\n[Error] {e}")
        print("\n")


if __name__ == "__main__":
    main()
