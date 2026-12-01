# Gemini Chatbot V11 -> End-to-End RAG with PDF Retrieval, ChromaDB and Gemini

from google import genai
import os
import streamlit as st
import json
import chromadb
import hashlib
#from sentence_transformers import SentenceTransformer

from PyPDF2 import PdfReader
from dotenv import load_dotenv

load_dotenv()

st.title("My Chatbot")

if "active_document" not in st.session_state:
    st.session_state.active_document = None

if "processed_file_hash" not in st.session_state:
    st.session_state.processed_file_hash = None

#st.write("Your Query: ")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

#embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

chroma_client = chromadb.PersistentClient(
    path="./chroma_db_gemini"
)

# Create collection if it does not exist
# Retrieve existing collection if it exists
collection = chroma_client.get_or_create_collection(
    name="pdf_chunks_gemini"
)


def load_profile():
    try:
        with open("profile.json", "r") as file:
            return json.load(file)
    except FileNotFoundError:
        return {}


def save_profile(profile):

    with open("profile.json", "w") as file:

        json.dump(
            profile,
            file,
            indent=4
        )


def load_memory():

    try:
        with open("memory.json", "r") as file:
            return json.load(file)
    except FileNotFoundError:
        return []


def save_memory(chat_history):

    with open("memory.json", "w") as file:

        json.dump(
            chat_history,
            file,
            indent=4
        )


def extract_profile(user_input, profile):

    if "my name is " in user_input.lower():

        name = user_input.split("is")[1].strip()

        profile["name"] = name

    if "i work at " in user_input.lower():

        company = user_input.split("at")[1].strip()

        profile["company"] = company

    if "i live in " in user_input.lower():

        location = user_input.split("in")[1].strip()

        profile["location"] = location

    if "my role is" in user_input.lower():

        role = user_input.split("is")[1].strip()

        profile["role"] = role

    save_profile(profile)


# ----------------------
# GET PROFILE RESPONSE
# ----------------------

def get_profile_response(user_input, profile):

    lower_input = user_input.lower()

    if "what is my name" in lower_input:

        if "name" in profile:
            return f"Your name is {profile['name']}"

    if "where do i work" in lower_input:

        if "company" in profile:
            return f"You work at {profile['company']}"

    if "where do i live" in lower_input:

        if "location" in profile:
            return f"You live in {profile['location']}"

    if "what is my role" in lower_input:

        if "role" in profile:
            return f"Your role is {profile['role']}"

    return None


# ----------------
# UPLOADING A PDF
# ----------------

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)


# --------------------
# Implement chunking
# --------------------

def create_chunks(text, chunk_size=1000, chunk_overlap=200):

    chunks = []

    step = chunk_size - chunk_overlap

    for i in range(0, len(text), step):

        chunk = text[i:i + chunk_size]

        chunks.append(chunk)

    return chunks
        
        
def create_embeddings(chunks):

    embeddings = []

    for chunk in chunks:

        result = client.models.embed_content(
            model="gemini-embedding-2",
            contents=chunk
        )

        embedding = result.embeddings[0].values
        embeddings.append(embedding)

    return embeddings


def store_in_chromadb(
    chunks,
    embeddings,
    file_name,
    file_hash
):

    ids = []

    metadatas = []

    for i in range(len(chunks)):

        chunk_id = (
            f"{file_hash}_chunk_{i}"
        )

        ids.append(
            chunk_id
        )

        metadatas.append(
            {
                "source": file_name,
                "chunk_number": i
            }
        )

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )


def retrieve_chunks(user_input, active_document):
    # create embedding from user input

    # convert user question into embedding
    result = client.models.embed_content(
        model="gemini-embedding-2",
        contents=user_input
    )

    query_embedding = result.embeddings[0].values

    # search chroma db for top 3 closest chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        where={
            "source": active_document
        }
    )

    # return only the actual chunk texts
    return (
        results["documents"][0],
        results["metadatas"][0]
    )


# ----------------
# LOAD PROFILE
# ----------------

profile = load_profile()


# ----------------
# LOAD MEMORY
# ----------------

chat_history = load_memory()


# -------------------------
# Extracting the text from uploaded file
# -------------------------

if uploaded_file:

    st.session_state.active_document = uploaded_file.name

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()[:12]

    # if new generated hash is same as earlier file hash,
    # then we do not use this loop
    # this prevents rechunking, reembedding of the same file
    # when user runs different prompt.

    if st.session_state.processed_file_hash != file_hash:

        uploaded_file.seek(0)

        reader = PdfReader(uploaded_file)
        # pdf reader is the function that reads the uploaded file

        pdf_text = ""

        for page in reader.pages:

            text = page.extract_text()

            if text:
                pdf_text += text + "\n"

        st.write("Extracted PDF Text")
        st.write(pdf_text[:1000])

        st.success("PDF uploaded, text extracted successfully")

        # -------------------------
        # CALLING IMPLEMENTED CHUNKS (create_chunks function)
        # -------------------------

        chunks = create_chunks(pdf_text)

        st.write(
            f"Total chunks created: {len(chunks)}"
        )

        embeddings = create_embeddings(chunks)

        st.write(f"Total Embeddings created: {len(embeddings)}")

        if embeddings:

            st.write(embeddings[0][:10])

            if len(embeddings) == len(chunks):

                st.success("The length of chunks and embeddings are same")

                store_in_chromadb(
                    chunks=chunks,
                    embeddings=embeddings,
                    file_name=uploaded_file.name,
                    file_hash=file_hash
                )

                # Marking this PDF as processed
                st.session_state.processed_file_hash = file_hash

                st.success("Chunks and embeddings stored in chromadb")

                st.write(f"Total records in chromadb: {collection.count()}")

            else:

                st.error(
                    "Chunk and embedding size does not match"
                )

    else:

        st.info(
            "This pdf is already processed and ready for questions"
        )


# -------------------------
# DISPLAY CHAT HISTORY
# -------------------------

for message in chat_history:

    if message.startswith("User:"):

        user_message = message.removeprefix("User: ")

        with st.chat_message("user"):
            st.write(user_message)

    elif message.startswith("Bot:"):

        bot_message = message.removeprefix("Bot: ")

        with st.chat_message("assistant"):
            st.write(bot_message)


# -------------------------
# EXTRACT USER PROFILE
# -------------------------

user_input = st.chat_input("Enter your message:")

if user_input:

    # DISPLAY USER MESSAGE
    with st.chat_message("user"):
        st.write(user_input)

    profile_response = get_profile_response(
        user_input,
        profile
    )

    if profile_response:

        with st.chat_message("assistant"):
            st.write(profile_response)

        chat_history.append(
            f"User: {user_input}"
        )

        chat_history.append(
            f"Bot: {profile_response}"
        )

        save_memory(chat_history)

    else:

        # --------------------
        # PROFILE EXTRACTION
        # --------------------

        extract_profile(
            user_input,
            profile
        )

        chat_history.append(
            f"User: {user_input}"
        )

        # --------------------------------------
        # Converting user question into embedding
        # --------------------------------------

        if st.session_state.active_document:

            relevant_chunks, relevant_metadata = retrieve_chunks(
                user_input,
                st.session_state.active_document
            )

            context = "\n\n".join(
                relevant_chunks,
            )

            # ----------------
            # CHAT MEMORY
            # ----------------

            prompt = f""" Use the following document context to answer user's question.

If the answer is not available in the context, say: "I couldn't find the information in the document."

Context:{context}

Question: {user_input}

"""

            #Question: {user_input} here original question from user is passed not the embedding.

        else:

            prompt = "\n".join(
                chat_history
            )

        try:

            response = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt
            )

            bot_reply = response.text

            chat_history.append(
                f"Bot: {bot_reply}"
            )

            save_memory(chat_history)

            with st.chat_message("assistant"):
                st.write(bot_reply)

            if st.session_state.active_document:

                st.caption(
                    f"Source: {st.session_state.active_document}"
                )

        except Exception as e:

            st.write(f"Error: {e}")