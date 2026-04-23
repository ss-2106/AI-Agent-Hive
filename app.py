import os
import sys
from dotenv import load_dotenv
from agent import get_agent

# Load environment variables (e.g. GEMINI_API_KEY)
load_dotenv()

def main():
    print("="*50)
    print(" Welcome to AutoStream AI Agent CLI! ")
    print(" (Type 'exit' or 'quit' to close) ")
    print("="*50)
    
    if not os.getenv("GEMINI_API_KEY"):
        print("\n[WARNING] GEMINI_API_KEY is not set. Please set it in your environment or a .env file.\n")
        
    # Initialize the agent
    agent_executor = get_agent()
    if agent_executor is None:
        print("Failed to initialize agent. Exiting.")
        sys.exit(1)
        
    # We configure a consistent thread_id for the memory saver to retain context
    config = {"configurable": {"thread_id": "session_1"}}
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
                
            if not user_input.strip():
                continue
            
            # Invoke agent and get the final state
            result = agent_executor.invoke({"messages": [("user", user_input)]}, config=config)
            
            # The final message is the last AI message
            final_message = result["messages"][-1]
            print(f"AutoStream Agent: {final_message.content}")
                
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
