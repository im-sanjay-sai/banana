import base64
import dataclasses
import numpy as np
import io
import logging
import time
import os
import openai
from typing import Literal, Optional

from PIL import Image
from agisdk import REAL
from agisdk.REAL.browsergym.experiments import Agent, AbstractAgentArgs
from agisdk.REAL.browsergym.core.action.highlevel import HighLevelActionSet
from agisdk.REAL.browsergym.core.action.python import PythonActionSet
from agisdk.REAL.browsergym.utils.obs import flatten_axtree_to_str, flatten_dom_to_str, prune_html
from agisdk.REAL.logging import logger as rich_logger

logger = logging.getLogger(__name__)

# Handling Screenshots
def image_to_jpg_base64_url(image: np.ndarray | Image.Image):
    """Convert a numpy array to a base64 encoded image url."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if image.mode in ("RGBA", "LA"):
        image = image.convert("RGB")

    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG")
        image_base64 = base64.b64encode(buffer.getvalue()).decode()

    return f"data:image/jpeg;base64,{image_base64}"


@dataclasses.dataclass
class OpenAIO3AgentArgs(AbstractAgentArgs):
    model_name: str = "o3"  # OpenAI O3 model (full version, not mini)
    chat_mode: bool = False
    demo_mode: Literal["off", "only", "both"] = "off"
    use_html: bool = False
    use_axtree: bool = True
    use_screenshot: bool = True
    system_message_handling: Literal["separate", "combined"] = "separate"
    thinking_budget: int = 2000  # Increased for better reasoning on complex UI tasks
    openai_api_key: Optional[str] = None

    def make_agent(self):
        return OpenAIO3Agent(
            model_name=self.model_name,
            chat_mode=self.chat_mode,
            demo_mode=self.demo_mode,
            use_html=self.use_html,
            use_axtree=self.use_axtree,
            use_screenshot=self.use_screenshot,
            system_message_handling=self.system_message_handling,
            thinking_budget=self.thinking_budget,
            openai_api_key=self.openai_api_key
        )


class OpenAIO3Agent(Agent):
    def __init__(
        self,
        model_name: str,
        chat_mode: bool,
        demo_mode: Literal["off", "only", "both"],
        use_html: bool,
        use_axtree: bool,
        use_screenshot: bool,
        system_message_handling: Literal["separate", "combined"],
        thinking_budget: int,
        openai_api_key: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.chat_mode = chat_mode
        self.demo_mode = demo_mode
        self.use_html = use_html
        self.use_axtree = use_axtree
        self.use_screenshot = use_screenshot
        self.system_message_handling = system_message_handling
        self.thinking_budget = thinking_budget

        # Initialize OpenAI client
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass openai_api_key parameter.")
        
        self.client = openai.OpenAI(api_key=api_key)
        
        # Initialize action sets
        self.action_set = HighLevelActionSet(
            subsets=["chat", "bid", "infeas"],
            strict=False,
            multiaction=False,
            demo_mode=demo_mode,
        )
        self.python_action_set = PythonActionSet()
        self.action_history = []

    def obs_preprocessor(self, obs: dict) -> dict:
        """Preprocess observations to handle missing keys safely."""
        processed_obs = {
            "chat_messages": obs.get("chat_messages", []),
            "screenshot": obs.get("screenshot"),
            "goal_object": obs.get("goal_object", ""),
            "last_action": obs.get("last_action", ""),
            "last_action_error": obs.get("last_action_error", ""),
        }
        
        # Handle axtree_object safely
        if self.use_axtree and "axtree_object" in obs and obs["axtree_object"] is not None:
            processed_obs["axtree_txt"] = flatten_axtree_to_str(obs["axtree_object"])
        else:
            processed_obs["axtree_txt"] = "No accessibility tree available"
        
        # Handle dom_object safely
        if self.use_html and "dom_object" in obs and obs["dom_object"] is not None:
            processed_obs["pruned_html"] = prune_html(flatten_dom_to_str(obs["dom_object"]))
        else:
            processed_obs["pruned_html"] = "No HTML available"
        
        return processed_obs

    def _build_system_messages(self) -> list[dict]:
        """Build system messages based on chat mode."""
        if self.chat_mode:
            return [{
                "type": "text",
                "text": """# Instructions

You are a UI Assistant, your goal is to help the user perform tasks using a web browser. You can
communicate with the user via a chat, to which the user gives you instructions and to which you
can send back messages. You have access to a web browser that both you and the user can see,
and with which only you can interact via specific commands.

Review the instructions from the user, the current state of the page and all other information
to find the best possible next action to accomplish your goal. Your answer will be interpreted
and executed by a program, make sure to follow the formatting instructions."""
            }]
        else:
            return [{
                "type": "text",
                "text": """# Instructions

You are an advanced web automation agent with exceptional attention to detail. Your goal is to 
accomplish tasks with high precision and accuracy.

CRITICAL GUIDELINES:
1. **Visual Analysis**: Always examine screenshots carefully to understand the current state
2. **Accessibility Tree**: Use the accessibility tree to identify interactive elements and their exact text content
3. **Data Extraction**: When listing or extracting information, be extremely precise and comprehensive
4. **UI Navigation**: Pay attention to view modes, filters, and display options that affect what information is visible
5. **Complete Information**: When asked to list items, ensure you capture ALL visible items, not just a subset
6. **Context Awareness**: Consider the current view state and context when interpreting data

UI ELEMENT INTERACTION RULES:
- **BID Usage**: Always use the exact bid (button ID) from the accessibility tree for clicking
- **Element Types**: Pay attention to element types (button, combobox, gridcell, etc.) in the accessibility tree
- **Text Matching**: Match the exact text content when looking for specific UI elements
- **Hierarchy**: Understand the parent-child relationships in the accessibility tree
- **State Awareness**: Check if elements are selected, expanded, or in specific states

Your answer will be interpreted and executed by a program, make sure to follow the formatting instructions."""
            }]

    def _build_user_messages(self, obs: dict) -> list[dict]:
        """Build user messages from observation."""
        user_msgs = []
        
        if self.chat_mode:
            user_msgs.append({"type": "text", "text": "# Chat Messages"})
            for msg in obs["chat_messages"]:
                if msg["role"] in ("user", "assistant", "infeasible"):
                    user_msgs.append({
                        "type": "text",
                        "text": f"- [{msg['role']}] {msg['message']}"
                    })
                elif msg["role"] == "user_image":
                    user_msgs.append({"type": "image_url", "image_url": msg["message"]})
                else:
                    raise ValueError(f"Unexpected chat message role {repr(msg['role'])}")
        else:
            assert obs["goal_object"], "The goal is missing."
            user_msgs.append({"type": "text", "text": "# Goal"})
            user_msgs.extend(obs["goal_object"])
            
            # Add general guidance for data extraction tasks
            if isinstance(obs["goal_object"], list):
                goal_text = " ".join(str(item) for item in obs["goal_object"])
            else:
                goal_text = str(obs["goal_object"])
            if any(keyword in goal_text.lower() for keyword in ["list", "show", "display", "find all", "extract", "get all"]):
                user_msgs.append({
                    "type": "text",
                    "text": "\n# IMPORTANT: Data Extraction Task\nWhen listing or extracting information, you must:\n1. Examine BOTH the accessibility tree AND the screenshot carefully\n2. Look for any 'show more', '+X more', or similar buttons that reveal additional items\n3. Be comprehensive - capture ALL visible items, not just a subset\n4. Pay attention to the current view state and context as it affects what's visible\n5. Double-check your extracted data against the visual screenshot for accuracy"
                })
        
        if self.use_axtree:
            user_msgs.append({
                "type": "text",
                "text": f"# Current page Accessibility Tree\n\n{obs['axtree_txt']}\n\n# Accessibility Tree Analysis Guide:\n- Look for element types: button, combobox, gridcell, row, columnheader\n- Each element has a bid (button ID) in square brackets like [123]\n- Use the exact bid number for clicking: click('123')\n- Pay attention to text content and element states (selected, expanded, etc.)\n- Parent-child relationships show UI hierarchy"
            })
        
        if self.use_html:
            user_msgs.append({
                "type": "text",
                "text": f"# Current page HTML\n\n{obs['pruned_html']}"
            })
        
        if self.use_screenshot and obs.get("screenshot") is not None:
            user_msgs.append({
                "type": "image_url",
                "image_url": image_to_jpg_base64_url(obs["screenshot"])
            })
            # Add reminder to use screenshot for data extraction
            if any(keyword in goal_text.lower() for keyword in ["list", "show", "display", "find all", "extract", "get all"]):
                user_msgs.append({
                    "type": "text",
                    "text": "\n# Screenshot Analysis Reminder\nUse the screenshot above to verify and extract all visible information. The screenshot shows the actual visual state of the page and may contain details not fully captured in the accessibility tree."
                })
        
        # Add action space description
        action_description = self.action_set.describe(with_long_description=False, with_examples=True)
        user_msgs.append({
            "type": "text",
            "text": f"# Available Actions\n\n{action_description}\n\n# Action History\n\n{self.action_history[-5:] if self.action_history else 'No previous actions.'}\n\n# Next Action\n\n"
        })
        
        return user_msgs

    def _query_openai(self, system_msgs: list[dict], user_msgs: list[dict]) -> str:
        """Query OpenAI O3 model with the given messages."""
        try:
            # Convert to OpenAI format
            openai_messages = []
            
            # Add system message
            if system_msgs:
                system_content = ""
                for msg in system_msgs:
                    if msg["type"] == "text":
                        system_content += msg["text"] + "\n"
                if system_content:
                    openai_messages.append({"role": "system", "content": system_content.strip()})
            
            # Add user messages
            user_content = ""
            user_images = []
            
            for msg in user_msgs:
                if msg["type"] == "text":
                    user_content += msg["text"] + "\n"
                elif msg["type"] == "image_url":
                    user_images.append(msg["image_url"])
            
            if user_content.strip():
                if user_images:
                    # Handle multimodal content
                    content = [{"type": "text", "text": user_content.strip()}]
                    for img_url in user_images:
                        content.append({"type": "image_url", "image_url": {"url": img_url}})
                    openai_messages.append({"role": "user", "content": content})
                else:
                    openai_messages.append({"role": "user", "content": user_content.strip()})
            
            # Call OpenAI API with thinking budget
            # O3 model only supports default temperature (1), not custom values
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=openai_messages,
                max_completion_tokens=self.thinking_budget
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error calling OpenAI API: {e}")
            return f"send_msg_to_user('Error: {str(e)}')"

    def get_action(self, obs: dict) -> tuple[str, dict]:
        """Get the next action from the agent."""
        # Preprocess observation
        processed_obs = self.obs_preprocessor(obs)
        
        # Build messages
        system_msgs = self._build_system_messages()
        user_msgs = self._build_user_messages(processed_obs)
        
        # Log the prompt for debugging
        prompt_text_strings = []
        for message in system_msgs + user_msgs:
            match message["type"]:
                case "text":
                    prompt_text_strings.append(message["text"])
                case "image_url":
                    image_url = message["image_url"]
                    if isinstance(message["image_url"], dict):
                        image_url = image_url["url"]
                    if image_url.startswith("data:image"):
                        prompt_text_strings.append("image_url: " + image_url[:30] + "... (truncated)")
                    else:
                        prompt_text_strings.append("image_url: " + image_url)
                case _:
                    raise ValueError(f"Unknown message type {repr(message['type'])} in the task goal.")
        
        full_prompt_txt = "\n".join(prompt_text_strings)
        logger.info(full_prompt_txt)
        
        # Get response from OpenAI
        action = self._query_openai(system_msgs, user_msgs)
        self.action_history.append(action)
        
        return action, {}
