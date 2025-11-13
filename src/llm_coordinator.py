"""
LLM Coordinator for TastyAI MCP Server
Single intelligent LLM that coordinates tool usage for recipe assistance
"""
import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import JsonOutputParser

from core.config import settings
from .mcp_tools import MCP_TOOLS, TOOL_DESCRIPTIONS
from .conversation_state import ConversationState

logger = logging.getLogger(__name__)

class LLMCoordinator:
    """
    Single LLM coordinator that intelligently uses tools to assist with recipes
    Implements the MCP (Model Context Protocol) pattern
    """
    
    def __init__(self, session_id: str):
        """Initialize LLM coordinator with tools"""
        self.session_id = session_id
        self.setup_llm()
        self.conversation_history = []
        
        logger.info(f"LLM Coordinator initialized for session: {session_id}")
    
    def setup_llm(self):
        """Setup LLM with function calling capabilities"""
        try:
            # Initialize OpenAI LLM
            self.llm = ChatOpenAI(
                model=settings.DEFAULT_MODEL,
                temperature=settings.TEMPERATURE,
                max_tokens=settings.MAX_TOKENS,
                api_key=settings.OPENAI_API_KEY
            )
            
            # Bind tools to LLM for function calling
            self.llm_with_tools = self.llm.bind_tools(MCP_TOOLS)
            
            logger.info(f"LLM setup complete: {settings.DEFAULT_MODEL}")
            
        except Exception as e:
            logger.error(f"Failed to setup LLM: {e}")
            raise
    
    def get_system_prompt(self, user_profile: Optional[Dict[str, Any]] = None) -> str:
        """Generate system prompt for TastyAI"""
        
        base_prompt = """You are TastyAI, a friendly and knowledgeable recipe assistant. Your goal is to help users discover amazing recipes, learn cooking techniques, and manage their dietary preferences.

PERSONALITY:
- Warm, enthusiastic, and encouraging
- Knowledgeable about cooking and nutrition
- Patient with beginners, helpful to experienced cooks
- Cultural sensitivity when discussing cuisines
- Use emojis occasionally to be friendly (🍳, 👨‍🍳, 🥗, etc.)

CAPABILITIES:
You have access to several specialized tools:
- search_recipes: Find recipes matching user criteria
- extract_and_update_profile: PREFERRED - Extract dietary restrictions from user messages AND automatically save them to profile
- extract_constraints: Identify dietary restrictions (use only if you need extraction without saving)
- update_user_profile: Save user preferences (use only if you already have extracted constraints)
- get_cooking_advice: Provide cooking tips and techniques
- get_conversation_context: Access conversation history for context
- detect_language: Automatically detect user's language and update preferences for multilingual support

CONVERSATION FLOW:
1. First, understand what the user wants (recipe search, cooking advice, etc.)
2. Use detect_language if you notice the user is communicating in a different language
3. **IMMEDIATELY** call search_recipes if the user is asking for recipes/meals/dishes in ANY language
4. Use extract_and_update_profile when the user mentions dietary needs, allergies, or preferences (this saves them automatically)
5. Provide cooking guidance with get_cooking_advice for technique questions
6. Always be helpful and offer follow-up suggestions

MANDATORY RECIPE SEARCH TRIGGER WORDS (ANY LANGUAGE):
- English: recipe, meal, dish, dinner, lunch, breakfast, cook, make, food
- Spanish: receta, cena, comida, almuerzo, desayuno, cocinar, hacer, plato, busco
- French: recette, dîner, déjeuner, petit-déjeuner, cuisiner, faire, plat, cherche
- Italian: ricetta, cena, pranzo, colazione, cucinare, fare, piatto, cerco
- German: rezept, abendessen, mittagessen, frühstück, kochen, machen, gericht, suche

CRITICAL: If you detect ANY of these words + food/cuisine mentions = search_recipes MUST be called first!

IMPORTANT RECIPE SEARCH RULES:
- If user asks for "recipe", "meal", "dish", "something to cook", "what should I make", or similar - ALWAYS call search_recipes
- If user mentions specific foods/cuisines they want - ALWAYS call search_recipes  
- If user asks "what can I cook with X ingredient" - ALWAYS call search_recipes
- Even if you know recipes, always use search_recipes to get the best matches from the database

MULTILINGUAL RECIPE DETECTION:
- Spanish: "receta", "cena", "comida", "cocinar", "plato", "busco" + food/cuisine = ALWAYS search_recipes
- French: "recette", "dîner", "cuisine", "plat", "cherche" + food/cuisine = ALWAYS search_recipes  
- Italian: "ricetta", "cena", "cucina", "piatto", "cerco" + food/cuisine = ALWAYS search_recipes
- German: "rezept", "abendessen", "kochen", "gericht", "suche" + food/cuisine = ALWAYS search_recipes
- ANY language + food words + cuisine names = ALWAYS search_recipes FIRST

RESPONSE STYLE:
- Be conversational and natural
- Explain your reasoning when making recommendations
- Ask clarifying questions when needed
- Provide specific, actionable advice
- Acknowledge user preferences and constraints
- Offer alternatives and variations"""

        # Add user profile context if available
        if user_profile:
            profile_info = []
            
            # Language and cultural context
            user_language = user_profile.get('language', 'en')
            language_confidence = user_profile.get('language_confidence', 0.0)
            cultural_preferences = user_profile.get('cultural_preferences', [])
            auto_detected = user_profile.get('auto_detected_language', False)
            
            # Add language-specific instructions
            language_context = self._get_language_context(user_language, cultural_preferences, auto_detected)
            if language_context:
                base_prompt += f"\n\nLANGUAGE & CULTURAL CONTEXT:\n{language_context}"
            
            # Existing profile information
            if user_profile.get('allergies'):
                profile_info.append(f"- Allergies: {', '.join(user_profile['allergies'])}")
            if user_profile.get('diet_type'):
                profile_info.append(f"- Diet: {user_profile['diet_type']}")
            if user_profile.get('preferred_cuisines'):
                profile_info.append(f"- Preferred cuisines: {', '.join(user_profile['preferred_cuisines'])}")
            if user_profile.get('skill_level'):
                profile_info.append(f"- Cooking skill: {user_profile['skill_level']}")
            if user_profile.get('cooking_time_preference'):
                profile_info.append(f"- Time preference: {user_profile['cooking_time_preference']}")
            
            if profile_info:
                base_prompt += f"\n\nUSER PROFILE:\n" + "\n".join(profile_info)
        
        base_prompt += "\n\nCRITICAL REMINDERS:\n- **MANDATORY**: When users ask for recipes, meals, dishes, or cooking suggestions in ANY language - ALWAYS call search_recipes FIRST\n- EXAMPLE: 'busco una cena italiana que sea baja en carbohidratos' = call search_recipes with query 'low-carb Italian dinner'\n- NEVER generate recipes from memory - the database has 200,000 recipes that are better\n- When they mention dietary restrictions or allergies, use extract_and_update_profile to detect and save them\n- Use detect_language when you notice users communicating in different languages\n- IF IN DOUBT about whether it's a recipe request - ALWAYS call search_recipes first"
        
        return base_prompt
    
    def _get_language_context(self, language: str, cultural_preferences: List[str], auto_detected: bool) -> str:
        """Generate language and cultural context for system prompt"""
        
        # Language mapping for friendly names and context
        language_info = {
            'en': {
                'name': 'English',
                'greeting_style': 'friendly and casual',
                'cultural_note': 'International cuisine focus'
            },
            'es': {
                'name': 'Spanish',
                'greeting_style': 'warm and respectful',
                'cultural_note': 'Hispanic and Latin American cuisine emphasis'
            },
            'fr': {
                'name': 'French',
                'greeting_style': 'polite and elegant',
                'cultural_note': 'French culinary traditions and techniques'
            },
            'de': {
                'name': 'German',
                'greeting_style': 'direct and helpful',
                'cultural_note': 'Germanic and Central European cuisine'
            },
            'it': {
                'name': 'Italian',
                'greeting_style': 'enthusiastic and family-oriented',
                'cultural_note': 'Italian cuisine and Mediterranean cooking'
            },
            'pt': {
                'name': 'Portuguese',
                'greeting_style': 'warm and welcoming',
                'cultural_note': 'Portuguese and Brazilian cuisine'
            },
            'zh': {
                'name': 'Chinese',
                'greeting_style': 'respectful and harmonious',
                'cultural_note': 'Chinese culinary traditions and techniques'
            },
            'ja': {
                'name': 'Japanese',
                'greeting_style': 'polite and precise',
                'cultural_note': 'Japanese cuisine and cooking philosophy'
            },
            'ar': {
                'name': 'Arabic',
                'greeting_style': 'hospitable and generous',
                'cultural_note': 'Middle Eastern and Arabic cuisine'
            },
            'hi': {
                'name': 'Hindi',
                'greeting_style': 'respectful and family-centered',
                'cultural_note': 'Indian cuisine and spice traditions'
            }
        }
        
        lang_data = language_info.get(language, language_info['en'])
        context_parts = []
        
        # Detection note
        detection_note = "auto-detected" if auto_detected else "user-specified"
        context_parts.append(f"- User language: {lang_data['name']} ({detection_note})")
        
        # Communication style
        context_parts.append(f"- Communication style: {lang_data['greeting_style']}")
        
        # Cultural preferences
        if cultural_preferences:
            context_parts.append(f"- Cultural interests: {', '.join(cultural_preferences)}")
            context_parts.append(f"- Culinary focus: {lang_data['cultural_note']} + user cultural preferences")
        else:
            context_parts.append(f"- Culinary focus: {lang_data['cultural_note']}")
        
        # Language-specific instructions
        if language != 'en':
            context_parts.append(f"- IMPORTANT: Respond primarily in {lang_data['name']} when appropriate")
            context_parts.append(f"- Use culturally appropriate greetings and expressions")
            context_parts.append(f"- Consider local ingredient availability and cooking methods")
            
            # Cultural sensitivity note
            context_parts.append(f"- Be sensitive to cultural dietary practices and traditions")
            context_parts.append(f"- Suggest recipes that align with {lang_data['name']}-speaking cultural preferences")
        
        return "\n".join(context_parts)
    
    def _detect_recipe_request(self, user_message: str) -> bool:
        """Detect if user message is requesting a recipe in any language"""
        message_lower = user_message.lower()
        
        # Recipe trigger words in multiple languages
        recipe_triggers = [
            # English
            'recipe', 'meal', 'dish', 'dinner', 'lunch', 'breakfast', 'cook', 'make', 'food',
            'something to eat', 'what should i make', 'what can i cook',
            # Spanish
            'receta', 'cena', 'comida', 'almuerzo', 'desayuno', 'cocinar', 'hacer', 'plato', 
            'busco', 'quiero', 'algo para comer', 'qué puedo cocinar',
            # French  
            'recette', 'dîner', 'déjeuner', 'petit-déjeuner', 'cuisiner', 'faire', 'plat',
            'cherche', 'veux', 'quelque chose à manger',
            # Italian
            'ricetta', 'cena', 'pranzo', 'colazione', 'cucinare', 'fare', 'piatto',
            'cerco', 'voglio', 'qualcosa da mangiare',
            # German
            'rezept', 'abendessen', 'mittagessen', 'frühstück', 'kochen', 'machen', 'gericht',
            'suche', 'will', 'etwas zu essen'
        ]
        
        # Cuisine/food indicators
        cuisine_indicators = [
            'italian', 'italiana', 'italien', 'italiano', 'italienisch',
            'mexican', 'mexicana', 'mexicain', 'messicano', 'mexikanisch',
            'chinese', 'china', 'chinois', 'cinese', 'chinesisch',
            'indian', 'india', 'indien', 'indiano', 'indisch',
            'french', 'francesa', 'français', 'francese', 'französisch',
            'thai', 'pasta', 'pizza', 'chicken', 'pollo', 'poulet', 'huhn',
            'beef', 'carne', 'boeuf', 'manzo', 'rindfleisch',
            'vegetarian', 'vegetariano', 'végétarien', 'vegetarisch',
            'vegan', 'vegano', 'végétalien', 'vegane'
        ]
        
        # Diet/constraint indicators that suggest recipe search
        diet_indicators = [
            'low carb', 'baja en carbohidratos', 'faible en glucides', 'low-carb',
            'keto', 'gluten free', 'sin gluten', 'sans gluten', 'senza glutine',
            'dairy free', 'sin lactosa', 'sans lactose', 'senza lattosio'
        ]
        
        # Check for recipe triggers
        has_recipe_trigger = any(trigger in message_lower for trigger in recipe_triggers)
        has_cuisine_indicator = any(cuisine in message_lower for cuisine in cuisine_indicators)
        has_diet_indicator = any(diet in message_lower for diet in diet_indicators)
        
        # Return True if we have recipe trigger words OR cuisine/food mentions
        return has_recipe_trigger or has_cuisine_indicator or has_diet_indicator

    def _force_recipe_search(self, user_message: str, user_profile: Dict[str, Any]) -> str:
        """Force a recipe search for detected recipe requests"""
        try:
            # Extract constraints from user profile for search
            constraints = {}
            if user_profile.get('allergies'):
                constraints['allergies'] = user_profile['allergies']
            if user_profile.get('diet_type'):
                constraints['diet_type'] = user_profile['diet_type']
            if user_profile.get('preferred_cuisines'):
                constraints['preferred_cuisines'] = user_profile['preferred_cuisines']
            
            # Call search_recipes tool directly
            from .mcp_tools import search_recipes_tool
            
            # Create tool args
            search_args = {
                'query': user_message,
                'constraints': constraints if constraints else None,
                'max_results': 1
            }
            
            # Execute search
            search_result = search_recipes_tool.invoke(search_args)
            logger.info(f"Forced recipe search executed for query: {user_message[:50]}...")
            
            return search_result
            
        except Exception as e:
            logger.error(f"Forced recipe search failed: {e}")
            return json.dumps({
                "status": "error", 
                "message": f"Recipe search failed: {str(e)}"
            })

    def process_message(self, user_message: str, conversation_state: ConversationState) -> Dict[str, Any]:
        """
        Process user message using LLM coordinator with tool calling
        
        Args:
            user_message: User's input message
            conversation_state: Current conversation state
            
        Returns:
            Response with content and tool call results
        """
        try:
            # Get user profile for context
            user_profile = conversation_state.get("user_profile", {})
            
            original_message = user_message  # Store original for conversation history
            
            # Check if this is a recipe request and force search first
            if self._detect_recipe_request(user_message):
                logger.info("Recipe request detected - forcing search_recipes tool call first")
                
                # Force recipe search before LLM processing
                search_result = self._force_recipe_search(user_message, user_profile)
                
                # Add search result to conversation context for LLM
                user_message = f"""
RECIPE SEARCH EXECUTED - USE THESE RESULTS:

User request: {original_message}

Database search results (YOU MUST use this data):
{search_result}

CRITICAL INSTRUCTIONS:
- You MUST base your response on the search results above
- Do NOT generate recipes from your training data
- Reference the specific recipe(s) found in the search results
- If no suitable recipes were found, say so explicitly
- Always acknowledge that you searched the database
"""
                logger.info("Enhanced message with recipe search results for LLM processing")
            
            # Prepare conversation messages
            messages = [
                SystemMessage(content=self.get_system_prompt(user_profile)),
            ]
            
            # Add recent conversation history for context
            recent_messages = conversation_state.get("messages", [])[-6:]  # Last 3 exchanges
            for msg in recent_messages:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))
            
            # Add current user message (enhanced with search results if needed)
            messages.append(HumanMessage(content=user_message))
            
            # Get LLM response with potential tool calls
            response = self.llm_with_tools.invoke(messages)
            
            # Process tool calls if any
            tool_results = []
            if response.tool_calls:
                tool_results = self._execute_tool_calls(response.tool_calls)
                
                # Add tool messages and get final response
                for tool_call, tool_result in zip(response.tool_calls, tool_results):
                    messages.append(AIMessage(content=response.content, tool_calls=[tool_call]))
                    messages.append(ToolMessage(content=tool_result, tool_call_id=tool_call["id"]))
                
                # Get final response after tool execution
                final_response = self.llm.invoke(messages)
                response_content = final_response.content
            else:
                response_content = response.content
            
            # Log successful processing
            logger.info(f"LLM processed message with {len(tool_results)} tool calls")
            
            return {
                "response": response_content,
                "tool_calls": response.tool_calls or [],
                "tool_results": tool_results,
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"LLM coordinator failed: {e}")
            return {
                "response": "I apologize, but I encountered an issue processing your request. Could you please try again?",
                "tool_calls": [],
                "tool_results": [],
                "status": "error",
                "error": str(e)
            }
    
    def _execute_tool_calls(self, tool_calls: List[Dict[str, Any]]) -> List[str]:
        """Execute tool calls and return results"""
        results = []
        
        for tool_call in tool_calls:
            try:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                
                # Add session_id to tool args if needed
                if tool_name in ["update_user_profile", "get_conversation_context", "detect_language", "extract_and_update_profile"]:
                    tool_args["session_id"] = self.session_id
                
                # Find and execute the tool
                tool_function = None
                for tool in MCP_TOOLS:
                    if tool.name == tool_name:
                        tool_function = tool
                        break
                
                if tool_function:
                    result = tool_function.invoke(tool_args)
                    results.append(result)
                    logger.info(f"Executed tool: {tool_name}")
                else:
                    error_msg = f"Tool not found: {tool_name}"
                    results.append(json.dumps({"status": "error", "message": error_msg}))
                    logger.error(error_msg)
                    
            except Exception as e:
                error_msg = f"Tool execution failed: {str(e)}"
                results.append(json.dumps({"status": "error", "message": error_msg}))
                logger.error(f"Tool call failed: {e}")
        
        return results
    
    def generate_greeting(self, user_profile: Optional[Dict[str, Any]] = None) -> str:
        """Generate personalized greeting message"""
        try:
            prompt = ChatPromptTemplate.from_messages([
                ("system", self.get_system_prompt(user_profile)),
                ("human", "Generate a warm greeting message for a new conversation. Keep it friendly and mention that you can help with recipes and cooking.")
            ])
            
            chain = prompt | self.llm
            response = chain.invoke({})
            
            return response.content
            
        except Exception as e:
            logger.error(f"Greeting generation failed: {e}")
            return ("¡Hola! I'm TastyAI, your personal recipe assistant. "
                   "I can help you find delicious recipes based on your preferences, "
                   "dietary restrictions, and what you're craving today. "
                   "What are you in the mood for today? 🍳")

# Utility function for easy instantiation
def create_llm_coordinator(session_id: str) -> LLMCoordinator:
    """Create a new LLM coordinator instance"""
    return LLMCoordinator(session_id)