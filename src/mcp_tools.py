"""
MCP Tools for TastyAI
Convert existing components into LangChain tools for the MCP server pattern
"""
import json
import os
from typing import Dict, List, Any, Optional
from langchain_core.tools import tool
from pydantic import BaseModel, Field
import openai
from openai import OpenAI

# Import our existing components
from .constraint_detector import ConstraintDetector
from .state_manager import ConversationStateManager
from database.vector_db import TastyAIVectorDB
from core.config import settings
import logging

# Translation support
try:
    from deep_translator import GoogleTranslator
    from langdetect import detect
    TRANSLATION_AVAILABLE = True
except ImportError:
    TRANSLATION_AVAILABLE = False

logger = logging.getLogger(__name__)

def translate_to_english(text: str) -> str:
    """
    Translate text to English for vector database search.
    
    Args:
        text: Input text in any language
        
    Returns:
        Text translated to English, or original text if translation fails
    """
    if not TRANSLATION_AVAILABLE:
        logger.warning("Translation libraries not available, using original text")
        return text
    
    try:
        # Detect language
        detected_lang = detect(text)
        
        # If already English, return as-is
        if detected_lang == 'en':
            return text
        
        # Translate to English
        translator = GoogleTranslator(source=detected_lang, target='en')
        translated = translator.translate(text)
        
        logger.info(f"Translated query from {detected_lang} to English: '{text}' -> '{translated}'")
        return translated
        
    except Exception as e:
        logger.warning(f"Translation failed for '{text}': {e}")
        return text

# Tool input schemas
class RecipeSearchInput(BaseModel):
    """Input schema for recipe search tool"""
    query: str = Field(description="Search query for recipes (e.g., 'chicken pasta', 'vegan dessert')")
    constraints: Optional[Dict[str, Any]] = Field(default=None, description="Dietary constraints and preferences")
    max_results: int = Field(default=1, description="Maximum number of recipes to return (fixed at 1 for best recommendation)")

class ConstraintExtractionInput(BaseModel):
    """Input schema for constraint extraction tool"""
    user_message: str = Field(description="User message to analyze for dietary constraints and preferences")

class UserProfileUpdateInput(BaseModel):
    """Input schema for user profile updates"""
    constraints: Dict[str, Any] = Field(description="Constraints dictionary to update user profile")
    session_id: str = Field(description="Session ID for the conversation")

class CookingAdviceInput(BaseModel):
    """Input schema for cooking advice"""
    question: str = Field(description="Cooking-related question or topic")
    user_profile: Optional[Dict[str, Any]] = Field(default=None, description="User's profile for personalized advice")

class LanguageDetectionInput(BaseModel):
    """Input schema for language detection and management"""
    user_message: str = Field(description="User message to analyze for language detection")
    manual_language: Optional[str] = Field(default=None, description="Manually specified language code (e.g., 'es', 'fr')")
    session_id: Optional[str] = Field(default=None, description="Session ID for updating language preference")

class ImageGenerationInput(BaseModel):
    """Input schema for recipe image generation"""
    recipe_title: str = Field(description="Title of the recipe to generate an image for")
    recipe_description: Optional[str] = Field(default=None, description="Brief description of the recipe/dish")
    cuisine_type: Optional[str] = Field(default=None, description="Type of cuisine (e.g., 'Italian', 'Asian', 'Mexican')")
    user_confirmed: bool = Field(default=False, description="Whether the user has confirmed they want to generate an image")

# Global instances (initialized when needed)
_constraint_detector = None
_vector_db = None

def get_constraint_detector() -> ConstraintDetector:
    """Get or create constraint detector instance"""
    global _constraint_detector
    if _constraint_detector is None:
        _constraint_detector = ConstraintDetector()
    return _constraint_detector

def get_vector_db() -> TastyAIVectorDB:
    """Get or create vector database instance"""
    global _vector_db
    if _vector_db is None:
        try:
            _vector_db = TastyAIVectorDB()
        except Exception as e:
            logger.error(f"Failed to initialize vector database: {e}")
            raise
    return _vector_db

@tool("search_recipes", args_schema=RecipeSearchInput)
def search_recipes_tool(query: str, constraints: Optional[Dict[str, Any]] = None, max_results: int = 1) -> str:
    """
    Search for the best recipe based on user query and dietary constraints.
    
    This tool searches the recipe database and returns the single best matching recipe
    with ingredients, instructions, and similarity score. Automatically translates
    non-English queries to English for better search accuracy.
    """
    try:
        vector_db = get_vector_db()
        
        # Translate query to English for better vector search results
        original_query = query
        translated_query = translate_to_english(query)
        
        # Enhance query with constraints if provided
        enhanced_query = translated_query
        if constraints:
            # Add constraint information to search query
            constraint_terms = []
            if constraints.get('diet_type'):
                constraint_terms.append(constraints['diet_type'])
            if constraints.get('preferred_cuisines'):
                constraint_terms.extend(constraints['preferred_cuisines'])
            if constraints.get('allergies'):
                # Add negative terms for allergies
                allergen_exclusions = [f"without {allergen}" for allergen in constraints['allergies']]
                constraint_terms.extend(allergen_exclusions)
            
            if constraint_terms:
                enhanced_query = f"{translated_query} {' '.join(constraint_terms)}"
        
        # Search recipes - get top 5 for better selection, return only the best one
        results = vector_db.search_recipes(enhanced_query, n_results=5)
        
        if not results or 'recipes' not in results or len(results['recipes']) == 0:
            return json.dumps({
                "status": "no_results",
                "message": "No recipes found matching your criteria",
                "original_query": original_query,
                "search_query": enhanced_query,
                "translated": original_query != translated_query,
                "recipe": None
            })
        
        # Get the best recipe (highest similarity score)
        best_recipe = results['recipes'][0]
        metadata = best_recipe.get('metadata', {})
        
        formatted_recipe = {
            "title": metadata.get('title', 'Unknown Recipe'),
            "similarity_score": best_recipe.get('similarity_score', 0),
            "ingredients": metadata.get('ingredients', []),
            "directions": metadata.get('directions', []),
            "cuisine": metadata.get('cuisine', 'Unknown'),
            "source": metadata.get('source', 'Unknown')
        }
        
        return json.dumps({
            "status": "success",
            "original_query": original_query,
            "search_query": enhanced_query,
            "translated": original_query != translated_query,
            "recipe": formatted_recipe
        })
        
    except Exception as e:
        logger.error(f"Recipe search failed: {e}")
        return json.dumps({
            "status": "error",
            "message": f"Image generation failed: {str(e)}",
            "fallback_used": True
        })

class ExtractAndUpdateInput(BaseModel):
    """Input schema for extracting constraints and updating profile"""
    user_message: str = Field(description="User message to analyze for dietary constraints and preferences")
    session_id: str = Field(description="Session ID for the conversation")

@tool("extract_and_update_profile", args_schema=ExtractAndUpdateInput)
def extract_and_update_profile_tool(user_message: str, session_id: str) -> str:
    """
    Extract dietary constraints from user message and automatically update their profile.
    
    This is a combined tool that both identifies constraints and saves them to the user's profile
    in one step, making the workflow more efficient.
    """
    try:
        # Extract constraints
        detector = get_constraint_detector()
        constraints = detector.extract_constraints(user_message)
        
        if not constraints:
            return json.dumps({
                "status": "no_constraints",
                "message": "No dietary constraints or preferences detected in your message",
                "constraints": {},
                "profile_updated": False
            })
        
        # Update profile with extracted constraints
        state_manager = ConversationStateManager(
            session_id=session_id,
            persistence_path=f"data/conversations/session_{session_id}.json",
            auto_save=True
        )
        
        updated_state = state_manager.update_user_profile(constraints)
        profile = updated_state["user_profile"]
        
        return json.dumps({
            "status": "success",
            "message": f"Detected and saved {len(constraints)} dietary preferences",
            "constraints": constraints,
            "profile_updated": True,
            "updated_profile": {
                "allergies": profile.get("allergies", []),
                "diet_type": profile.get("diet_type"),
                "preferred_cuisines": profile.get("preferred_cuisines", []),
                "cooking_time_preference": profile.get("cooking_time_preference"),
                "skill_level": profile.get("skill_level", "beginner")
            }
        })
        
    except Exception as e:
        logger.error(f"Extract and update profile failed: {e}")
        return json.dumps({
            "status": "error",
            "message": f"Failed to process your dietary preferences: {str(e)}",
            "profile_updated": False
        })

@tool("extract_constraints", args_schema=ConstraintExtractionInput)
def extract_constraints_tool(user_message: str) -> str:
    """
    Extract dietary constraints and food preferences from user messages.
    
    This tool analyzes user input to identify allergies, diet types,
    cuisine preferences, cooking time constraints, and other food-related preferences.
    """
    try:
        detector = get_constraint_detector()
        constraints = detector.extract_constraints(user_message)
        
        if not constraints:
            return json.dumps({
                "status": "no_constraints",
                "message": "No dietary constraints or preferences detected",
                "constraints": {}
            })
        
        return json.dumps({
            "status": "success",
            "message": f"Detected {len(constraints)} constraint categories",
            "constraints": constraints
        })
        
    except Exception as e:
        logger.error(f"Constraint extraction failed: {e}")
        return json.dumps({
            "status": "error",
            "message": f"Constraint extraction failed: {str(e)}",
            "constraints": {}
        })

@tool("update_user_profile", args_schema=UserProfileUpdateInput)
def update_user_profile_tool(constraints: Dict[str, Any], session_id: str) -> str:
    """
    Update user profile with new dietary constraints and preferences.
    
    This tool persists user preferences to improve future recommendations.
    """
    try:
        # Create state manager for this session
        state_manager = ConversationStateManager(
            session_id=session_id,
            persistence_path=f"data/conversations/session_{session_id}.json",
            auto_save=True
        )
        
        # Update profile
        updated_state = state_manager.update_user_profile(constraints)
        
        # Get updated profile
        profile = updated_state["user_profile"]
        
        return json.dumps({
            "status": "success",
            "message": "User profile updated successfully",
            "updated_profile": {
                "allergies": profile.get("allergies", []),
                "diet_type": profile.get("diet_type"),
                "preferred_cuisines": profile.get("preferred_cuisines", []),
                "cooking_time_preference": profile.get("cooking_time_preference"),
                "skill_level": profile.get("skill_level", "beginner")
            }
        })
        
    except Exception as e:
        logger.error(f"Profile update failed: {e}")
        return json.dumps({
            "status": "error",
            "message": f"Profile update failed: {str(e)}"
        })

@tool("get_cooking_advice", args_schema=CookingAdviceInput)
def get_cooking_advice_tool(question: str, user_profile: Optional[Dict[str, Any]] = None) -> str:
    """
    Provide cooking advice, tips, and techniques based on user questions.
    
    This tool offers general cooking guidance, ingredient substitutions,
    and skill-appropriate advice based on user profile.
    """
    try:
        # Create advice based on question and profile
        advice_response = {
            "status": "success",
            "question": question,
            "advice": []
        }
        
        question_lower = question.lower()
        
        # General cooking advice based on keywords
        if any(word in question_lower for word in ["substitute", "replacement", "instead"]):
            advice_response["advice"].append({
                "type": "substitution",
                "tip": "Common substitutions depend on what you're replacing. I can help with specific ingredient swaps."
            })
        
        if any(word in question_lower for word in ["temperature", "heat", "cook time"]):
            advice_response["advice"].append({
                "type": "technique",
                "tip": "Cooking temperatures and times vary by method. Medium heat works for most sautéing."
            })
        
        if any(word in question_lower for word in ["spice", "season", "flavor"]):
            advice_response["advice"].append({
                "type": "seasoning",
                "tip": "Season gradually and taste as you go. Salt enhances other flavors."
            })
        
        # Profile-specific advice
        if user_profile:
            skill_level = user_profile.get("skill_level", "beginner")
            if skill_level == "beginner":
                advice_response["advice"].append({
                    "type": "skill_level",
                    "tip": "Start with simple techniques and gradually build complexity."
                })
            
            if user_profile.get("cooking_time_preference") == "quick":
                advice_response["advice"].append({
                    "type": "time_saving",
                    "tip": "Prep ingredients beforehand and use high-heat cooking methods."
                })
        
        # Default advice if no specific matches
        if not advice_response["advice"]:
            advice_response["advice"].append({
                "type": "general",
                "tip": "I'd be happy to help with your cooking question! Could you be more specific about what you'd like to know?"
            })
        
        return json.dumps(advice_response)
        
    except Exception as e:
        logger.error(f"Cooking advice failed: {e}")
        return json.dumps({
            "status": "error",
            "message": f"Cooking advice failed: {str(e)}"
        })

@tool("get_conversation_context")
def get_conversation_context_tool(session_id: str, max_messages: int = 5) -> str:
    """
    Get recent conversation context for the session.
    
    This tool retrieves conversation history to maintain context
    across interactions in the MCP server.
    """
    try:
        state_manager = ConversationStateManager(
            session_id=session_id,
            persistence_path=f"data/conversations/session_{session_id}.json",
            auto_save=False
        )
        
        context = state_manager.get_conversation_context(max_messages=max_messages)
        
        return json.dumps({
            "status": "success",
            "session_id": session_id,
            "context": context,
            "message_count": len(state_manager.current_state["messages"])
        })
        
    except Exception as e:
        logger.error(f"Context retrieval failed: {e}")
        return json.dumps({
            "status": "error",
            "message": f"Context retrieval failed: {str(e)}"
        })

@tool("detect_language", args_schema=LanguageDetectionInput)
def detect_language_tool(user_message: str, manual_language: Optional[str] = None, session_id: str = None) -> str:
    """
    Detect user's language and update their profile preferences.
    
    This tool analyzes user messages to identify their preferred language
    and updates their profile for consistent multilingual support.
    """
    try:
        # Language code mappings
        LANGUAGE_MAP = {
            'en': {'name': 'English', 'cultural_region': 'International'},
            'es': {'name': 'Spanish', 'cultural_region': 'Hispanic'},
            'fr': {'name': 'French', 'cultural_region': 'French'},
            'de': {'name': 'German', 'cultural_region': 'Germanic'},
            'it': {'name': 'Italian', 'cultural_region': 'Mediterranean'},
            'pt': {'name': 'Portuguese', 'cultural_region': 'Lusophone'},
            'zh': {'name': 'Chinese', 'cultural_region': 'East Asian'},
            'ja': {'name': 'Japanese', 'cultural_region': 'East Asian'},
            'ko': {'name': 'Korean', 'cultural_region': 'East Asian'},
            'ar': {'name': 'Arabic', 'cultural_region': 'Middle Eastern'},
            'hi': {'name': 'Hindi', 'cultural_region': 'South Asian'},
            'ru': {'name': 'Russian', 'cultural_region': 'Slavic'}
        }
        
        detected_language = "en"  # Default fallback
        confidence = 0.0
        detection_method = "default"
        
        # Use manual language if provided
        if manual_language and manual_language in LANGUAGE_MAP:
            detected_language = manual_language
            confidence = 1.0
            detection_method = "manual"
        else:
            # Auto-detect language using langdetect
            try:
                from langdetect import detect, detect_langs
                
                # Detect language with confidence
                detected_language = detect(user_message)
                
                # Get confidence scores
                lang_probs = detect_langs(user_message)
                for lang_prob in lang_probs:
                    if lang_prob.lang == detected_language:
                        confidence = lang_prob.prob
                        break
                
                detection_method = "auto_detect"
                
                # Fallback to English if not in our supported languages
                if detected_language not in LANGUAGE_MAP:
                    detected_language = "en"
                    confidence = 0.5
                    detection_method = "fallback"
                    
            except Exception as detection_error:
                logger.warning(f"Language detection failed: {detection_error}")
                # Fallback: try to detect based on common words
                spanish_indicators = ['soy', 'quiero', 'necesito', 'como', 'que', 'con', 'para', 'por', 'una', 'uno']
                french_indicators = ['je', 'suis', 'avec', 'pour', 'dans', 'sur', 'une', 'des', 'vous', 'nous']
                
                message_lower = user_message.lower()
                if any(word in message_lower for word in spanish_indicators):
                    detected_language = "es"
                    confidence = 0.7
                elif any(word in message_lower for word in french_indicators):
                    detected_language = "fr"
                    confidence = 0.7
                else:
                    detected_language = "en"
                    confidence = 0.8
                
                detection_method = "keyword_fallback"
        
        # Get language information
        language_info = LANGUAGE_MAP.get(detected_language, LANGUAGE_MAP['en'])
        
        # Update user profile if session_id provided
        profile_updated = False
        if session_id:
            try:
                state_manager = ConversationStateManager(
                    session_id=session_id,
                    persistence_path=f"data/conversations/session_{session_id}.json",
                    auto_save=True
                )
                
                # Update language preferences in profile
                language_updates = {
                    "language": detected_language,
                    "language_confidence": confidence,
                    "auto_detected_language": detection_method != "manual"
                }
                
                # Add cultural preference if confidence is high enough
                if confidence > 0.7 and language_info['cultural_region'] != 'International':
                    current_cultural = state_manager.current_state["user_profile"].get("cultural_preferences", [])
                    if language_info['cultural_region'] not in current_cultural:
                        current_cultural.append(language_info['cultural_region'])
                        language_updates["cultural_preferences"] = current_cultural
                
                state_manager.update_user_profile(language_updates)
                profile_updated = True
                
            except Exception as update_error:
                logger.error(f"Failed to update language profile: {update_error}")
        
        return json.dumps({
            "status": "success",
            "detected_language": detected_language,
            "language_name": language_info['name'],
            "cultural_region": language_info['cultural_region'],
            "confidence": round(confidence, 3),
            "detection_method": detection_method,
            "profile_updated": profile_updated,
            "message": f"Language detected as {language_info['name']} with {confidence:.1%} confidence"
        })
        
    except Exception as e:
        logger.error(f"Language detection failed: {e}")
        return json.dumps({
            "status": "error",
            "message": f"Language detection failed: {str(e)}",
            "detected_language": "en",
            "fallback_used": True
        })

@tool("generate_recipe_image", args_schema=ImageGenerationInput)
def generate_recipe_image_tool(recipe_title: str, recipe_description: Optional[str] = None, 
                              cuisine_type: Optional[str] = None, user_confirmed: bool = False) -> str:
    """
    Generate an appetizing image of a recipe using DALL-E.
    
    This tool creates a high-quality image representation of a recipe dish.
    Always asks for user confirmation before generating to manage costs.
    """
    try:
        # Check if user has confirmed image generation
        if not user_confirmed:
            return json.dumps({
                "status": "confirmation_required",
                "message": "Image generation requires OpenAI API credits. Would you like me to generate an image for this recipe?",
                "recipe_title": recipe_title,
                "estimated_cost": "~$0.04 per image",
                "action_required": "Please confirm if you want to proceed with image generation"
            })
        
        # Check for OpenAI API key
        api_key = settings.OPENAI_API_KEY
        if not api_key:
            return json.dumps({
                "status": "error",
                "message": "OpenAI API key not found. Please set OPENAI_API_KEY in .env file.",
                "recipe_title": recipe_title
            })
        
        # Initialize OpenAI client
        client = OpenAI(api_key=api_key)
        
        # Construct prompt for DALL-E
        prompt = f"A beautifully plated, appetizing photo of {recipe_title}"
        
        if recipe_description:
            prompt += f", {recipe_description}"
        
        if cuisine_type:
            prompt += f", {cuisine_type} style"
        
        prompt += ", professional food photography, well-lit, restaurant quality presentation, garnished, on a clean white plate, overhead view, isolated on plain white background, no other objects, no table, no utensils, Michelin Restaurant and MasterChef style plating, clean minimalist presentation"
        
        # Generate image using DALL-E 3
        response = client.images.generate(
            model="dall-e-3",
            prompt=prompt,
            size="1024x1024",
            quality="standard",
            n=1
        )
        
        # Extract image URL
        image_url = response.data[0].url
        
        return json.dumps({
            "status": "success",
            "message": f"Successfully generated image for {recipe_title}",
            "recipe_title": recipe_title,
            "image_url": image_url,
            "prompt_used": prompt,
            "model": "dall-e-3",
            "size": "1024x1024"
        })
        
    except Exception as e:
        logger.error(f"Image generation failed: {e}")
        return json.dumps({
            "status": "error",
            "message": f"Failed to generate image: {str(e)}",
            "recipe_title": recipe_title
        })

# List of all available tools for easy import
MCP_TOOLS = [
    search_recipes_tool,
    extract_constraints_tool,
    update_user_profile_tool,
    extract_and_update_profile_tool,
    get_cooking_advice_tool,
    get_conversation_context_tool,
    detect_language_tool,
    generate_recipe_image_tool
]

# Tool descriptions for the LLM
TOOL_DESCRIPTIONS = {
    "search_recipes": "REQUIRED for recipe requests - Search recipe database for meals, dishes, ingredients, cuisines, or cooking suggestions",
    "extract_constraints": "Identify dietary restrictions and food preferences from user messages", 
    "update_user_profile": "Save user's dietary preferences and constraints for future use",
    "extract_and_update_profile": "Extract dietary constraints from user message and automatically save them to profile",
    "get_cooking_advice": "Provide cooking tips, techniques, and general culinary guidance",
    "get_conversation_context": "Retrieve recent conversation history for context",
    "detect_language": "Detect user's language and update language preferences for multilingual support",
    "generate_recipe_image": "Generate appetizing images of recipes using DALL-E (requires user confirmation)"
}