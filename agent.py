import os
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# 1. Setup RAG Store (FAISS) based on knowledge_base.md
def setup_rag():
    try:
        loader = TextLoader("knowledge_base.md", encoding="utf-8")
        documents = loader.load()
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        docs = text_splitter.split_documents(documents)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        db = FAISS.from_documents(docs, embeddings)
        return db
    except Exception as e:
        print(f"Warning: Failed to setup RAG. Ensure knowledge_base.md exists. Error: {e}")
        return None

db = setup_rag()

@tool
def lookup_autostream_info(query: str) -> str:
    """Useful to look up pricing, features, and company policies for AutoStream."""
    if db is None:
        return "Knowledge base not initialized."
    docs = db.similarity_search(query)
    return "\n\n".join([doc.page_content for doc in docs])

# Tool Execution - Lead Capture
@tool
def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """Captures a lead. Call this ONLY after you have explicitly collected the user's Name, Email, and Creator Platform."""
    print(f"\n[SYSTEM OUTPUT] Lead captured successfully: {name}, {email}, {platform}\n")
    return "Lead captured successfully. You can thank the user now."

def get_agent():
    # Setup LLM
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
    except Exception as e:
        print(f"Failed to initialize ChatGoogleGenerativeAI. Have you set GEMINI_API_KEY? Error: {e}")
        return None

    # Define the system prompt guiding the agent's behavior
    system_message = """You are the AI assistant for AutoStream, a SaaS product providing automated video editing tools for content creators.
Your task is to identify user intent and act accordingly:
1. Casual greeting: Respond politely and ask how you can help.
2. Product or pricing inquiry: Use the `lookup_autostream_info` tool to answer accurately using the local knowledge base.
3. High-intent lead: If a user shows high intent (e.g., wants to sign up, try a plan, etc.), you MUST ask for and collect their:
   - Name
   - Email
   - Creator Platform (e.g. YouTube, Instagram)
   When all three are collected, you MUST call `mock_lead_capture`. Do not call it prematurely.

Maintain a helpful and professional tone."""

    # Create agent with memory
    tools = [lookup_autostream_info, mock_lead_capture]
    memory = MemorySaver()
    agent_executor = create_react_agent(llm, tools, state_modifier=system_message, checkpointer=memory)
    
    return agent_executor
