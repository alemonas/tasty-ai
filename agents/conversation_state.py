"""
Conversation State Management for TastyAI
Defines data structures for chat-based interactions, user profiles, and conversation history
"""
from typing import TypedDict, List, Dict, Optional, Any
from datetime import datetime
from enum import Enum
import uuid

class MessageRole(Enum):
    """Enumeration for message roles in conversation"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"

class MessageState(TypedDict):
    """Structure for individual messages in conversation"""
    id: str                     # Unique message identifier
    role: str                   # MessageRole (user/assistant/system)
    content: str                # Message text content
    timestamp: datetime         # When message was created
    metadata: Dict[str, Any]    # Additional info (language, constraints, etc.)

class UserProfile(TypedDict):
    """User profile containing preferences and constraints"""
    
    # Dietary constraints and restrictions
    allergies: List[str]        # ["peanuts", "shellfish", "dairy"]
    diet_type: Optional[str]    # "vegetarian", "vegan", "keto", "paleo", None
    intolerances: List[str]     # ["lactose", "gluten", "fructose"]
    dislikes: List[str]         # ["spicy", "mushrooms", "cilantro"]
    
    # Cooking and meal preferences
    preferred_cuisines: List[str]        # ["Italian", "Mexican", "Asian"]
    cooking_time_preference: Optional[str]  # "quick", "normal", "long", None
    skill_level: str                     # "beginner", "intermediate", "expert"
    serving_size: Optional[int]          # Number of people to serve
    
    # Equipment and kitchen constraints
    available_equipment: List[str]       # ["oven", "slow_cooker", "air_fryer"]
    missing_equipment: List[str]         # ["pressure_cooker", "food_processor"]
    
    # Nutritional preferences
    calorie_preference: Optional[str]    # "low", "moderate", "high", None
    protein_preference: Optional[str]    # "high", "moderate", "low", None
    
    # Context and session data
    mentioned_recipes: List[Dict[str, Any]]  # Recipes discussed in conversation
    language: str                            # Detected/preferred language ("en", "es", "fr", etc.)
    language_confidence: float               # Confidence score of language detection (0.0-1.0)
    auto_detected_language: bool             # Whether language was auto-detected or manually set
    cultural_preferences: List[str]          # Cultural cooking preferences ["Spanish", "Mexican", "Italian"]
    session_preferences: Dict[str, Any]      # Temporary preferences for this session

class ConversationState(TypedDict):
    """Complete conversation state including history and context"""
    
    # Session identification
    session_id: str                     # Unique session identifier
    user_id: Optional[str]              # Optional user identifier for persistence
    created_at: datetime                # When conversation started
    updated_at: datetime                # Last update timestamp
    
    # Conversation data
    messages: List[MessageState]        # Complete message history
    user_profile: UserProfile          # User preferences and constraints
    
    # Current conversation context
    current_query: str                  # Latest user request
    current_topic: Optional[str]        # Current conversation topic (e.g., "breakfast", "Italian")
    search_results: List[Dict[str, Any]]  # Last recipe search results
    generated_response: str             # Last assistant response
    
    # Conversation flow tracking
    conversation_stage: str             # "greeting", "preference_gathering", "recipe_search", "refinement"
    follow_up_context: Dict[str, Any]   # Context for handling follow-up questions
    
    # Metadata
    total_messages: int                 # Count of messages in conversation
    constraint_updates: int             # How many times constraints were updated
    recipes_shown: int                  # Total recipes shown to user

class ConversationStatistics(TypedDict):
    """Statistics about the conversation for analytics"""
    session_duration: float             # Duration in minutes
    user_messages_count: int            # Number of user messages
    assistant_messages_count: int       # Number of assistant responses
    constraints_extracted: int          # Number of constraints found
    recipes_searched: int               # Number of search queries made
    successful_recommendations: int     # Number of recipes user showed interest in
    language_switches: int              # Number of times language changed

def create_empty_user_profile() -> UserProfile:
    """Create an empty user profile with default values"""
    return UserProfile(
        allergies=[],
        diet_type=None,
        intolerances=[],
        dislikes=[],
        preferred_cuisines=[],
        cooking_time_preference=None,
        skill_level="beginner",
        serving_size=None,
        available_equipment=[],
        missing_equipment=[],
        calorie_preference=None,
        protein_preference=None,
        mentioned_recipes=[],
        language="auto-detect",
        language_confidence=0.0,
        auto_detected_language=True,
        cultural_preferences=[],
        session_preferences={}
    )

def create_empty_conversation_state(session_id: Optional[str] = None) -> ConversationState:
    """Create an empty conversation state with default values"""
    if session_id is None:
        session_id = str(uuid.uuid4())
    
    now = datetime.now()
    
    return ConversationState(
        session_id=session_id,
        user_id=None,
        created_at=now,
        updated_at=now,
        messages=[],
        user_profile=create_empty_user_profile(),
        current_query="",
        current_topic=None,
        search_results=[],
        generated_response="",
        conversation_stage="greeting",
        follow_up_context={},
        total_messages=0,
        constraint_updates=0,
        recipes_shown=0
    )

def create_message(role: MessageRole, content: str, metadata: Optional[Dict[str, Any]] = None) -> MessageState:
    """Create a new message with proper structure"""
    return MessageState(
        id=str(uuid.uuid4()),
        role=role.value,
        content=content,
        timestamp=datetime.now(),
        metadata=metadata or {}
    )

# Constants for conversation management
MAX_CONVERSATION_HISTORY = 50  # Maximum messages to keep in memory
MAX_SESSION_DURATION_HOURS = 24  # Auto-expire sessions after 24 hours
SUPPORTED_LANGUAGES = ["en", "es", "fr", "de", "it", "pt", "zh", "ja", "ko"]

# Constraint categories for organization
CONSTRAINT_CATEGORIES = {
    "dietary": ["allergies", "diet_type", "intolerances"],
    "preferences": ["preferred_cuisines", "cooking_time_preference", "skill_level"],
    "nutritional": ["calorie_preference", "protein_preference"],
    "practical": ["serving_size", "available_equipment", "missing_equipment"],
    "taste": ["dislikes"]
}

# Default responses for different conversation stages
DEFAULT_RESPONSES = {
    "greeting": "Hi! I'm TastyAI, your personal recipe assistant. I can help you find delicious recipes based on your preferences. What are you in the mood for today?",
    "preference_gathering": "I'd love to learn more about your preferences to give you better recommendations. Do you have any dietary restrictions or favorite cuisines?",
    "recipe_search": "Let me search for some great recipes for you...",
    "refinement": "I can help you refine these options. What would you like to adjust?",
    "error": "I apologize, but I encountered an issue. Could you please rephrase your request?"
}