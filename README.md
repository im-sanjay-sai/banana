# 🍌 Banana Agent - Smart AI Model Routing

A intelligent routing agent that automatically chooses between Gemini 2.5 Pro and OpenAI O3 based on task type for optimal performance in web automation tasks.

## 🎯 Features

- **Smart Model Routing**: Automatically selects the best AI model for each task type
- **Dual API Support**: Seamlessly integrates both Gemini and OpenAI APIs
- **Enhanced UI Understanding**: Improved prompts for better web interface interaction
- **Comprehensive Testing**: Full test suite for all task types
- **Real-time Logging**: Shows which model is being used for each task

## 🤖 Model Routing Strategy

### Gemini 2.5 Pro (High-Performing Tasks)
- **DashDish** (54.55% success rate) - Food delivery tasks
- **Udriver** (63.64% success rate) - Ride-sharing tasks  
- **Omnizon** (60% success rate) - E-commerce tasks
- **Staynb** (33.33% success rate) - Accommodation booking
- **NetworkIn** (50% success rate) - Professional networking
- **GoMail** (50% success rate) - Email management
- **GoCalendar** (30% success rate) - Calendar management
- **FlyUnified** (14.29% success rate) - Flight booking

### OpenAI O3 (Complex UI Tasks)
- **OpenDining** (30% success rate) - Restaurant booking
- **Zilloft** (30% success rate) - Real estate browsing
- **TopWork** (11.11% success rate) - Freelance job search
- **Marrisuite** (0% success rate) - Hotel management

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install agisdk openai google-generativeai
```

### 2. Set API Keys

Set your API keys as environment variables:

```bash
export GOOGLE_API_KEY="your-gemini-api-key-here"
export OPENAI_API_KEY="your-openai-api-key-here"
```

Or add them to your test files:

```python
import os
os.environ["GOOGLE_API_KEY"] = "your-gemini-api-key-here"
os.environ["OPENAI_API_KEY"] = "your-openai-api-key-here"
```

### 3. Test the Agent

```bash
# Test connections
python test_banana_connection.py

# Test single task (DashDish -> Gemini)
python test_banana_single.py

# Test calendar task (GoCalendar -> OpenAI O3)
python test_banana_calendar.py

# Test all task types with smart routing
python test_banana_all_tasks.py
```

## 📁 File Structure

```
banana_agent.py              # Main agent implementation
test_banana_connection.py    # Connection testing
test_banana_single.py        # Single task testing
test_banana_calendar.py      # Calendar task testing
test_banana_all_tasks.py     # Comprehensive testing
README.md                    # This file
```

## 🔧 Configuration

### Customizing Model Routing

You can customize which models are used for which tasks:

```python
from banana_agent import BananaAgentArgs

agent_args = BananaAgentArgs(
# Customize routing
use_gemini_for=["dashdish", "udriver", "omnizon", "gomail", "gocalendar"],
use_openai_for=["opendining", "zilloft", "topwork"],
    
    # Model settings
    gemini_model="gemini-2.5-pro",
    openai_model="o3",
    thinking_budget=2000,
    
    # Common settings
    chat_mode=False,
    use_axtree=True,
    use_screenshot=True
)
```

### Advanced Configuration

```python
# Custom model routing based on performance data
agent_args = BananaAgentArgs(
    use_gemini_for=["dashdish", "udriver", "omnizon", "staynb", "networkin", "gomail", "gocalendar", "flyunified"],
    use_openai_for=["opendining", "zilloft", "topwork", "marrisuite"],
    
    # Model-specific settings
    gemini_model="gemini-2.5-pro",
    openai_model="o3",
    thinking_budget=2000,
    
    # UI observation settings
    use_html=False,
    use_axtree=True,
    use_screenshot=True,
    system_message_handling="separate"
)
```

## 📊 Performance

The Banana Agent intelligently routes tasks based on historical performance data:

- **Gemini 2.5 Pro**: Excels at e-commerce, delivery, and networking tasks
- **OpenAI O3**: Better at complex UI interactions like calendar management and form filling

## 🛠️ Usage with AGI SDK

```python
from agisdk import REAL
from banana_agent import BananaAgentArgs

# Create agent
agent_args = BananaAgentArgs()

# Create harness
harness = REAL.harness(
    agentargs=agent_args,
    task_type="dashdish",  # Will automatically use Gemini
    headless=False,
    max_steps=25,
    num_workers=8
)

# Run tasks
result = harness.run()
```

## 🔍 Logging

The agent provides detailed logging:

```
🍌 Banana Agent using GEMINI: gemini-2.5-pro
🍌 Banana Agent using OPENAI: o3
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Built on top of the AGI SDK framework
- Integrates Google's Gemini and OpenAI's O3 models
- Inspired by the need for intelligent model routing in web automation tasks

---

**🍌 Banana Agent - Because sometimes you need the right tool for the job!**
