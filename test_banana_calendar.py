#!/usr/bin/env python3
import os
from agisdk import REAL
from banana_agent import BananaAgentArgs

# Set API keys
# Set your API keys as environment variables
# os.environ["GOOGLE_API_KEY"] = "your-gemini-api-key-here"
# os.environ["OPENAI_API_KEY"] = "your-openai-api-key-here"

print("🍌 Starting Banana Agent test on calendar task...")
print("This will test our smart routing agent on a calendar task (should use OpenAI O3).")

# Create banana agent arguments
agent_args = BananaAgentArgs(
    # Model routing configuration
    use_gemini_for=["dashdish", "udriver", "omnizon", "staynb", "networkin"],
    use_openai_for=["gocalendar", "opendining", "gomail", "zilloft", "topwork", "flyunified", "marrisuite"],
    
    # Gemini settings
    gemini_model="gemini-2.5-pro",
    gemini_api_key=os.environ["GOOGLE_API_KEY"],
    
    # OpenAI settings
    openai_model="o3",
    openai_api_key=os.environ["OPENAI_API_KEY"],
    thinking_budget=2000,
    
    # Common settings
    chat_mode=False,
    demo_mode="off",
    use_html=False,
    use_axtree=True,
    use_screenshot=True,
    system_message_handling="separate"
)

# Create harness with banana agent for a GoCalendar task (should use OpenAI)
harness = REAL.harness(
    agentargs=agent_args,
    task_name="webclones.gocalendar-1",  # This should route to OpenAI O3
    headless=False,
    max_steps=25,
    use_axtree=True,
    use_screenshot=True
)

result = harness.run()
print("Test completed!")
print(f"Results: {result}")
