"""
TastyAI Main Application
Complete AI assistant for recipe recommendations with conversation state management
"""
import os
import sys
from pathlib import Path
import logging
from typing import Optional, Dict, Any

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from agents.state_manager import ConversationStateManager
from agents.constraint_detector import ConstraintDetector
from database.vector_db import TastyAIVectorDB
from core.config import settings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TastyAIAssistant:
    """Complete TastyAI conversational assistant"""
    
    def __init__(self, session_id: Optional[str] = None):
        """Initialize TastyAI assistant"""
        
        # Initialize components
        self.state_manager = ConversationStateManager(
            session_id=session_id,
            persistence_path=f"data/conversations/session_{session_id or 'default'}.json",
            auto_save=True
        )
        
        self.constraint_detector = ConstraintDetector()
        
        # Try to initialize vector database
        try:
            self.vector_db = TastyAIVectorDB()
            db_stats = self.vector_db.get_collection_stats()
            self.has_database = db_stats["total_recipes"] > 0
            if self.has_database:
                logger.info(f"Vector database ready with {db_stats['total_recipes']} recipes")
            else:
                logger.warning("Vector database is empty - run setup_database.py first")
                self.has_database = False
        except Exception as e:
            logger.warning(f"Vector database not available: {e}")
            self.vector_db = None
            self.has_database = False
        
        # Initialize conversation
        self._initialize_conversation()
    
    def _initialize_conversation(self):
        """Initialize conversation with greeting if new session"""
        if not self.state_manager.current_state["messages"]:
            greeting = self._get_greeting_message()
            self.state_manager.add_assistant_message(greeting)
    
    def _get_greeting_message(self) -> str:
        """Get initial greeting message"""
        base_greeting = ("¡Hola! I'm TastyAI, your personal recipe assistant. "
                        "I can help you find delicious recipes based on your preferences, "
                        "dietary restrictions, and what you're craving today.")
        
        if not self.has_database:
            base_greeting += ("\n\n⚠️  Note: Recipe database is not set up yet. "
                            "I can still learn your preferences and help with cooking advice!")
        
        base_greeting += "\n\nWhat are you in the mood for today? 🍳"
        
        return base_greeting
    
    def process_message(self, user_message: str) -> str:
        """
        Process user message and return AI assistant response
        
        Args:
            user_message: User's input message
            
        Returns:
            Assistant's response
        """
        try:
            # Add user message to conversation
            self.state_manager.add_user_message(user_message)
            
            # Extract constraints from the message
            detected_constraints = self.constraint_detector.extract_constraints(user_message)
            
            # Update user profile if constraints were found
            constraint_updates = []
            if detected_constraints:
                self.state_manager.update_user_profile(detected_constraints)
                constraint_updates = self._format_constraint_updates(detected_constraints)
            
            # Generate AI response
            response = self._generate_ai_response(user_message, detected_constraints, constraint_updates)
            
            # Add assistant response to conversation
            self.state_manager.add_assistant_message(response)
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            error_response = ("I apologize, but I encountered an issue processing your request. "
                            "Could you please try rephrasing your question?")
            self.state_manager.add_assistant_message(error_response)
            return error_response
    
    def _generate_ai_response(self, user_message: str, detected_constraints: Dict[str, Any], 
                             constraint_updates: list) -> str:
        """Generate intelligent AI response"""
        
        # Get current user profile and conversation context
        user_profile = self.state_manager.current_state["user_profile"]
        conversation_context = self.state_manager.get_conversation_context(max_messages=5)
        
        # Check if this is a recipe search request
        search_keywords = ["recipe", "cook", "make", "prepare", "food", "meal", "dinner", "lunch", "breakfast", "snack"]
        is_recipe_request = any(keyword in user_message.lower() for keyword in search_keywords)
        
        # Build response
        response_parts = []
        
        # Acknowledge new constraints
        if constraint_updates:
            response_parts.append(f"Got it! I've noted that you {', '.join(constraint_updates)}.")
        
        # Handle recipe search if database is available
        if is_recipe_request and self.has_database:
            recipes = self._search_recipes(user_message)
            if recipes:
                response_parts.append(self._format_recipe_recommendations(recipes))
            else:
                response_parts.append("I couldn't find recipes matching your exact criteria, but let me suggest some alternatives...")
        
        # Provide contextual conversation response
        elif is_recipe_request and not self.has_database:
            response_parts.append("I'd love to search for recipes for you! However, the recipe database isn't set up yet. ")
            response_parts.append(self._provide_cooking_advice(user_message, user_profile))
        
        else:
            # General conversation or preference gathering
            response_parts.append(self._provide_conversational_response(user_message, user_profile))
        
        # Add follow-up questions if appropriate
        follow_up = self._generate_follow_up_question(user_profile, user_message)
        if follow_up:
            response_parts.append(follow_up)
        
        return " ".join(response_parts)
    
    def _search_recipes(self, query: str) -> list:
        """Search for recipes using vector database"""
        try:
            # Enhance query with user constraints
            enhanced_query = self.state_manager.apply_constraints_to_search_query(query)
            
            # Search recipes
            results = self.vector_db.search_recipes(enhanced_query, n_results=3)
            
            # Update state with search results
            self.state_manager.update_search_results(results.get("recipes", []))
            
            return results.get("recipes", [])
            
        except Exception as e:
            logger.error(f"Recipe search failed: {e}")
            return []
    
    def _format_recipe_recommendations(self, recipes: list) -> str:
        """Format recipe recommendations for display"""
        if not recipes:
            return "I couldn't find any recipes matching your preferences right now."
        
        response = "Here are some great recipes I found for you:\n\n"
        
        for i, recipe in enumerate(recipes[:3], 1):
            title = recipe.get("metadata", {}).get("title", "Delicious Recipe")
            similarity = recipe.get("similarity_score", 0)
            
            # Extract some details from metadata if available
            cuisine = recipe.get("metadata", {}).get("cuisine", "")
            cooking_time = recipe.get("metadata", {}).get("cooking_time", "")
            
            response += f"{i}. **{title}**"
            
            if cuisine:
                response += f" ({cuisine} cuisine)"
            if cooking_time:
                response += f" - {cooking_time}"
            
            response += f" (Match: {similarity:.1%})\n"
        
        response += "\nWould you like more details about any of these recipes, or shall I search for something different?"
        
        return response
    
    def _provide_cooking_advice(self, query: str, user_profile: Dict[str, Any]) -> str:
        """Provide cooking advice when database isn't available"""
        
        # Extract what they're looking for
        query_lower = query.lower()
        
        advice_parts = []
        
        # Diet-specific advice
        if user_profile.get("diet_type"):
            diet = user_profile["diet_type"]
            if diet == "vegetarian":
                advice_parts.append("For vegetarian options, consider dishes with legumes, grains, and fresh vegetables.")
            elif diet == "vegan":
                advice_parts.append("For vegan meals, focus on plant-based proteins like beans, lentils, and nuts.")
            elif diet == "keto":
                advice_parts.append("For keto meals, prioritize high-fat, low-carb ingredients like avocado, cheese, and meat.")
        
        # Cuisine-specific advice
        if user_profile.get("preferred_cuisines"):
            cuisines = user_profile["preferred_cuisines"]
            if "italian" in cuisines:
                advice_parts.append("Italian cuisine offers great options with pasta, risotto, and fresh herbs.")
            elif "mexican" in cuisines:
                advice_parts.append("Mexican dishes with beans, peppers, and spices are always satisfying.")
        
        # Time-based advice
        if user_profile.get("cooking_time_preference") == "quick":
            advice_parts.append("For quick meals, try stir-fries, salads, or simple pasta dishes.")
        
        # Allergy considerations
        if user_profile.get("allergies"):
            allergies = user_profile["allergies"]
            advice_parts.append(f"I'll make sure to suggest options that avoid {', '.join(allergies)}.")
        
        if advice_parts:
            return "Based on your preferences, " + " ".join(advice_parts)
        else:
            return "I'd be happy to help you find something delicious to cook!"
    
    def _provide_conversational_response(self, message: str, user_profile: Dict[str, Any]) -> str:
        """Provide general conversational response"""
        
        message_lower = message.lower()
        
        # Greeting responses
        if any(greeting in message_lower for greeting in ["hi", "hello", "hey", "good morning", "good evening"]):
            return "Hello! Great to chat with you. What kind of culinary adventure are we planning today?"
        
        # Thank you responses
        if any(thanks in message_lower for thanks in ["thank", "thanks", "appreciate"]):
            return "You're very welcome! I'm here to help you discover amazing recipes. What else can I assist you with?"
        
        # Help requests
        if any(help_word in message_lower for help_word in ["help", "what can you do", "how do you work"]):
            return self._get_help_message()
        
        # Preference gathering
        if not user_profile.get("allergies") and not user_profile.get("diet_type"):
            return ("I'd love to learn more about your food preferences! Do you have any dietary restrictions, "
                   "allergies, or favorite types of cuisine I should know about?")
        
        # Default encouraging response
        return ("That sounds interesting! Tell me more about what you're in the mood for, "
               "and I'll help you find the perfect recipe.")
    
    def _format_constraint_updates(self, constraints: Dict[str, Any]) -> list:
        """Format constraint updates for response"""
        updates = []
        
        if "allergies" in constraints:
            allergies = constraints["allergies"]
            if len(allergies) == 1:
                updates.append(f"have an allergy to {allergies[0]}")
            else:
                updates.append(f"are allergic to {', '.join(allergies[:-1])} and {allergies[-1]}")
        
        if "diet_type" in constraints:
            updates.append(f"follow a {constraints['diet_type']} diet")
        
        if "preferred_cuisines" in constraints:
            cuisines = constraints["preferred_cuisines"]
            if len(cuisines) == 1:
                updates.append(f"enjoy {cuisines[0]} cuisine")
            else:
                updates.append(f"like {', '.join(cuisines)} cuisines")
        
        if "cooking_time_preference" in constraints:
            time_pref = constraints["cooking_time_preference"]
            updates.append(f"prefer {time_pref} cooking times")
        
        return updates
    
    def _generate_follow_up_question(self, user_profile: Dict[str, Any], last_message: str) -> str:
        """Generate appropriate follow-up questions"""
        
        # Don't ask follow-up if they just provided constraints
        recent_constraints = self.constraint_detector.extract_constraints(last_message)
        if recent_constraints:
            return ""
        
        # Ask about missing important preferences
        if not user_profile.get("allergies") and not user_profile.get("diet_type"):
            return "Do you have any dietary restrictions or allergies I should know about?"
        
        if not user_profile.get("preferred_cuisines"):
            return "What types of cuisine do you usually enjoy?"
        
        if not user_profile.get("cooking_time_preference"):
            return "Are you looking for something quick and easy, or do you have time for a more involved recipe?"
        
        return ""
    
    def _get_help_message(self) -> str:
        """Get help message explaining capabilities"""
        return ("I'm your personal recipe assistant! Here's what I can help you with:\n\n"
               "🍳 Find recipes based on your preferences\n"
               "🚫 Avoid ingredients you're allergic to\n"
               "🥗 Suggest meals for specific diets (vegetarian, keto, etc.)\n"
               "⏰ Find quick recipes when you're short on time\n"
               "🌍 Explore different cuisines\n"
               "👥 Scale recipes for different group sizes\n\n"
               "Just tell me what you're craving, and I'll take care of the rest!")
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get summary of current conversation"""
        stats = self.state_manager.get_conversation_statistics()
        profile = self.state_manager.current_state["user_profile"]
        
        return {
            "session_info": stats,
            "user_preferences": {
                "allergies": profile.get("allergies", []),
                "diet_type": profile.get("diet_type"),
                "preferred_cuisines": profile.get("preferred_cuisines", []),
                "cooking_time_preference": profile.get("cooking_time_preference")
            },
            "database_available": self.has_database
        }

def main():
    """Run TastyAI assistant in interactive mode"""
    
    print("🍳 Welcome to TastyAI - Your Personal Recipe Assistant")
    print("=" * 55)
    print("I'm here to help you discover amazing recipes!")
    print("Type 'quit' to exit, 'help' for assistance, or 'summary' for conversation overview")
    print("=" * 55)
    
    # Initialize assistant
    assistant = TastyAIAssistant()
    
    # Show initial greeting
    greeting = assistant.state_manager.current_state["messages"][-1]["content"]
    print(f"\n🤖 TastyAI: {greeting}")
    
    # Main conversation loop
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if not user_input:
                continue
            
            # Handle special commands
            if user_input.lower() in ['quit', 'exit', 'bye']:
                summary = assistant.get_conversation_summary()
                print(f"\n👋 Thanks for using TastyAI!")
                print(f"We had {summary['session_info']['total_messages']} messages in this conversation.")
                if summary['user_preferences']['allergies'] or summary['user_preferences']['diet_type']:
                    print("I learned about your preferences - I'll remember them for next time!")
                break
            
            elif user_input.lower() == 'summary':
                summary = assistant.get_conversation_summary()
                print(f"\n📊 Conversation Summary:")
                print(f"Messages: {summary['session_info']['total_messages']}")
                print(f"Database: {'Available' if summary['database_available'] else 'Not set up'}")
                if summary['user_preferences']['allergies']:
                    print(f"Allergies: {', '.join(summary['user_preferences']['allergies'])}")
                if summary['user_preferences']['diet_type']:
                    print(f"Diet: {summary['user_preferences']['diet_type']}")
                if summary['user_preferences']['preferred_cuisines']:
                    print(f"Cuisines: {', '.join(summary['user_preferences']['preferred_cuisines'])}")
                continue
            
            # Process message with AI assistant
            response = assistant.process_message(user_input)
            print(f"\n🤖 TastyAI: {response}")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! Happy cooking! 🍳")
            break
        except Exception as e:
            print(f"\n❌ Sorry, I encountered an error: {e}")
            print("Please try again or type 'quit' to exit.")

if __name__ == "__main__":
    main()