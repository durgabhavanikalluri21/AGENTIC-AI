# LangChain Chatbot

Single-file chatbot with memory and streaming. Works with OpenAI or Anthropic.

## Setup
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add your API key
3. `python chatbot.py`

## Commands
`/clear`, `/system <text>`, `/help`, `/exit`

## Use in your own code
```python
from chatbot import ChatBot

bot = ChatBot(system_prompt="You are a support agent.")
print(bot.ask("Hello!", session_id="user-42"))
```
