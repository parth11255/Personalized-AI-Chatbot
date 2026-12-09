🤖 Personalized RAG Chatbot

Chat with your PDFs, and with a bot that actually remembers you.

A Streamlit chatbot built on the Gemini API and ChromaDB. Upload a PDF, ask questions, and get answers grounded in the document, with the source shown. It also keeps chat history between sessions and remembers a few facts about you.

✨ What it does
1. Answers from your PDF: questions are answered from the document's own text, not the model's imagination.
2. Admits when it doesn't know: if the answer isn't in the document, it says so instead of making something up.
3.Remembers conversations: chat history is saved in JSON and reloads next time.
4. Remembers you: say "my name is…" or "I work at…" and it can answer back instantly.
5. Doesn't repeat work: the same PDF is never re-embedded (SHA-256 file hashing).

How it works:

<img width="851" height="317" alt="image" src="https://github.com/user-attachments/assets/f21be1c8-3d2e-4e65-8a72-620356f4bfd1" />

Demo link: https://personalized-ai-chatbot.streamlit.app/


