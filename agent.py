import logging
from dotenv import load_dotenv
from langchain.agents import create_agent
from config import GEMINI_MODEL
from tools import predict_store_demand, analyze_economic_impact, detect_sales_anomalies

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("production_agent")

load_dotenv()

all_tools = [predict_store_demand, analyze_economic_impact, detect_sales_anomalies]

logger.info("Initializing autonomous LangChain agent...")
agent_executor = create_agent(model=GEMINI_MODEL, tools=all_tools)
logger.info("Agent is ready for execution.")

def query_platform(user_prompt: str):
    logger.info(f"Received prompt: '{user_prompt}'")
    try:
        response = agent_executor.invoke({
            "messages": [{"role": "user", "content": user_prompt}]
        })
        return response
    except Exception as e:
        logger.error(f"Critical error during agent execution: {str(e)}")
        return {"error": str(e)}

if __name__ == "__main__":
    # Sample query for testing
    sample_query = "Check if Store 1 has any recent sales anomalies and tell me what the sales will look like for the next 2 weeks."
    res = query_platform(sample_query)
    
    print("\n--- AGENT EXECUTION RESULT ---")
    for msg in res.get("messages", []):
        if msg.content:
            print(f"\n[{msg.type.upper()}]: {msg.content}")
