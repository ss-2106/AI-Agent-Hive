# Social-to-Lead Agentic Workflow (AutoStream AI Agent)

This project contains a conversational AI agent for "AutoStream", fulfilling the ServiceHive Machine Learning Intern assignment requirements.

## How to Run Locally

1. **Install Prerequisites:** Ensure you have Python 3.9+ installed.
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Set your API Key:** Create a `.env` file in the root directory and add your Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
4. **Run the Agent:**
   ```bash
   python app.py
   ```
5. **Interact:** You can now chat with the bot in your terminal. Ask it about pricing, or pretend you want to sign up!

## Architecture Explanation

This project uses **LangGraph** to build the agent workflow, paired with **LangChain** for RAG capabilities and tool management.

**Why LangGraph?** 
LangGraph provides a robust, explicitly defined state-machine framework for orchestrating LLM actions. It allows us to seamlessly pass a shared `State` (conversation history) between nodes and easily implement a ReAct pattern (Reasoning and Acting). It shines in scenarios requiring reliable tool execution (like our `mock_lead_capture` requirement) because it handles deterministic tool calling securely. It is much easier to extend with complex edge-cases compared to standard zero-shot generic agents.

**State Management:** 
State is managed using LangGraph's native `MemorySaver` checkpointer. By persisting the graph state across a specific `thread_id` (a unique session ID), the agent automatically retains conversation history (memory) across 5-6+ turns. This contextual memory allows the agent to iteratively ask for Name, Email, and Platform, remembering previously collected variables before finally firing the lead capture tool.

## WhatsApp Deployment Integration

**Explain how you would integrate this agent with WhatsApp using Webhooks:**

To integrate this agent with WhatsApp via the Meta WhatsApp Business API:
1. **Webhook Endpoint:** Deploy a backend server (e.g., using FastAPI or Flask) and expose a `POST /webhook` endpoint.
2. **Payload Reception:** When a user messages the WhatsApp number, Meta triggers the webhook with a JSON payload containing the incoming message text and the user's `phone_number`.
3. **State Syncing:** We use the user's `phone_number` as the LangGraph `thread_id`. This ties the conversation state directly to the user's phone number, maintaining memory accurately per user.
4. **Agent Invocation:** We pass the text payload to our `agent_executor.invoke({"messages": [...]}, config={"configurable": {"thread_id": phone_number}})`.
5. **WhatsApp Reply:** The agent generates its final response (or executes a tool and replies). We then use the Meta Cloud API (`POST /v1.0/messages`) to send the generated response text back to the user's WhatsApp device. 
