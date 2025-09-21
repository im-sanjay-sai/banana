#!/usr/bin/env python3
import os
import openai
import google.generativeai as genai
from banana_agent import BananaAgentArgs

# Set API keys
# Set your API keys as environment variables
# os.environ["GOOGLE_API_KEY"] = "your-gemini-api-key-here"
# os.environ["OPENAI_API_KEY"] = "your-openai-api-key-here"

print("🍌 Testing Banana Agent connections...")

# Test Gemini connection first
try:
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel('gemini-2.5-pro')
    response = model.generate_content("Hello, can you respond with 'Gemini is working'?")
    print(f"✅ Gemini test response: {response.text}")
    
except Exception as e:
    print(f"❌ Gemini connection failed: {e}")
    exit(1)

# Test OpenAI connection
try:
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    
    # Test with a simple completion
    # O3 model only supports default temperature (1), not custom values
    response = client.chat.completions.create(
        model="o3",
        messages=[
            {"role": "user", "content": "Hello, can you respond with 'OpenAI O3 is working'?"}
        ],
        max_completion_tokens=50
    )
    
    print(f"✅ OpenAI O3 test response: {response.choices[0].message.content}")
    
except Exception as e:
    print(f"❌ OpenAI connection failed: {e}")
    exit(1)

# Test banana agent creation
try:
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
    
    agent = agent_args.make_agent()
    print("✅ Banana Agent created successfully!")
    print(f"Agent will use Gemini for: {agent_args.use_gemini_for}")
    print(f"Agent will use OpenAI for: {agent_args.use_openai_for}")
    
    # Test model routing
    agent.set_task_name("webclones.dashdish-1")
    print(f"✅ DashDish task routes to: {agent.current_model_type.upper()} ({agent.current_model})")
    
    agent.set_task_name("webclones.gocalendar-1")
    print(f"✅ GoCalendar task routes to: {agent.current_model_type.upper()} ({agent.current_model})")
    
    print("\n🎉 Banana Agent is ready to use!")
    print("You can now run:")
    print("- python test_banana_single.py (single task test)")
    print("- python test_banana_calendar.py (calendar task test)")
    print("- python test_banana_all_tasks.py (all task types)")
    
except Exception as e:
    print(f"❌ Banana Agent creation failed: {e}")
    exit(1)
