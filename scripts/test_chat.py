"""
Test Chat Interface for TastyAI State Management
Interactive testing of conversation state and constraint detection
"""
import sys
import os
from pathlib import Path
import json
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from agents.state_manager import ConversationStateManager
from agents.constraint_detector import ConstraintDetector
from agents.conversation_state import MessageRole, DEFAULT_RESPONSES

class TastyAITestChat:
    """Simple test interface for TastyAI conversation state management"""
    
    def __init__(self, save_conversation: bool = True):
        """Initialize test chat interface"""
        self.save_conversation = save_conversation
        
        # Initialize components
        persistence_path = "data/test_conversations/test_session.json" if save_conversation else None
        self.state_manager = ConversationStateManager(
            persistence_path=persistence_path,
            auto_save=save_conversation
        )
        self.constraint_detector = ConstraintDetector()
        
        # Create test data directory
        if save_conversation:
            Path("data/test_conversations").mkdir(parents=True, exist_ok=True)
        
        print("🍳 TastyAI Test Chat Interface")
        print("=" * 50)
        print("Testing conversation state management and constraint detection")
        print("Type 'help' for commands, 'quit' to exit")
        print("=" * 50)
    
    def run_interactive_chat(self):
        """Run interactive chat session"""
        
        # Start with greeting
        greeting = DEFAULT_RESPONSES["greeting"]
        self.state_manager.add_assistant_message(greeting)
        print(f"\n🤖 Assistant: {greeting}")
        
        while True:
            try:
                # Get user input
                user_input = input("\n👤 You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    self._handle_quit()
                    break
                elif user_input.lower() == 'help':
                    self._show_help()
                    continue
                elif user_input.lower() == 'stats':
                    self._show_statistics()
                    continue
                elif user_input.lower() == 'profile':
                    self._show_user_profile()
                    continue
                elif user_input.lower() == 'history':
                    self._show_conversation_history()
                    continue
                elif user_input.lower() == 'clear':
                    self._clear_conversation()
                    continue
                
                # Process user message
                self._process_user_message(user_input)
                
            except KeyboardInterrupt:
                print("\n\nChat interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                continue
    
    def run_test_scenarios(self):
        """Run predefined test scenarios"""
        print("\\n🧪 Running Test Scenarios...")
        print("=" * 40)
        
        test_scenarios = [
            {
                "name": "Allergy Detection",
                "messages": [
                    "Hi, I'm looking for dinner ideas",
                    "I'm allergic to peanuts and shellfish",
                    "Something Italian would be great"
                ]
            },
            {
                "name": "Diet Preference",
                "messages": [
                    "Hello! I need recipe suggestions",
                    "I'm vegetarian and I love spicy food",
                    "Do you have something quick? I don't have much time"
                ]
            },
            {
                "name": "Multiple Constraints",
                "messages": [
                    "I want to cook something special",
                    "I'm on a keto diet and allergic to dairy",
                    "Something for 4 people, preferably Asian cuisine"
                ]
            }
        ]
        
        for i, scenario in enumerate(test_scenarios, 1):
            print(f"\\n📋 Test Scenario {i}: {scenario['name']}")
            print("-" * 30)
            
            # Reset for each scenario
            self.state_manager.reset_session()
            
            for message in scenario["messages"]:
                print(f"👤 User: {message}")
                self._process_user_message(message, show_response=False)
                
                # Show detected constraints
                constraints = self.state_manager.get_active_constraints()
                if constraints:
                    print(f"   🔍 Detected: {constraints}")
            
            # Show final profile
            print(f"   📊 Final Profile Summary:")
            self._show_user_profile(indent="      ")
            print()
    
    def _process_user_message(self, message: str, show_response: bool = True):
        """Process a user message and update state"""
        
        # Add user message to conversation
        self.state_manager.add_user_message(message)
        
        # Extract constraints
        detected_constraints = self.constraint_detector.extract_constraints(message)
        
        # Update user profile with detected constraints
        if detected_constraints:
            self.state_manager.update_user_profile(detected_constraints)
            
            if show_response:
                print(f"\\n🔍 Detected constraints: {detected_constraints}")
        
        # Simulate assistant response (simple rule-based for testing)
        response = self._generate_test_response(message, detected_constraints)
        self.state_manager.add_assistant_message(response)
        
        if show_response:
            print(f"\\n🤖 Assistant: {response}")
    
    def _generate_test_response(self, user_message: str, constraints: dict) -> str:
        """Generate a simple test response"""
        
        # Acknowledge constraints
        if constraints:
            constraint_parts = []
            
            if "allergies" in constraints:
                constraint_parts.append(f"noted your allergy to {', '.join(constraints['allergies'])}")
            
            if "diet_type" in constraints:
                constraint_parts.append(f"following your {constraints['diet_type']} diet")
            
            if "preferred_cuisines" in constraints:
                constraint_parts.append(f"looking for {', '.join(constraints['preferred_cuisines'])} cuisine")
            
            if "cooking_time_preference" in constraints:
                constraint_parts.append(f"keeping it {constraints['cooking_time_preference']}")
            
            if constraint_parts:
                return f"Got it! I've {', '.join(constraint_parts)}. Let me search for recipes that match your preferences."
        
        # Get current constraints for context
        active_constraints = self.state_manager.get_active_constraints()
        
        if active_constraints:
            constraint_summary = []
            if active_constraints.get("allergies"):
                constraint_summary.append(f"avoiding {', '.join(active_constraints['allergies'])}")
            if active_constraints.get("diet_type"):
                constraint_summary.append(f"{active_constraints['diet_type']} options")
            
            if constraint_summary:
                return f"I'll find some great recipes {', '.join(constraint_summary)} for you!"
        
        # Default response
        return "That sounds delicious! Let me help you find some perfect recipes."
    
    def _show_help(self):
        """Show help commands"""
        print("\\n📖 Available Commands:")
        print("  help     - Show this help message")
        print("  stats    - Show conversation statistics")
        print("  profile  - Show current user profile")
        print("  history  - Show conversation history")
        print("  clear    - Clear conversation and start fresh")
        print("  quit     - Exit the chat")
        print("\\n💬 Just type naturally to test constraint detection!")
    
    def _show_statistics(self):
        """Show conversation statistics"""
        stats = self.state_manager.get_conversation_statistics()
        
        print("\\n📊 Conversation Statistics:")
        print(f"  Session ID: {stats['session_id'][:8]}...")
        print(f"  Duration: {stats['session_duration_minutes']:.1f} minutes")
        print(f"  Total Messages: {stats['total_messages']}")
        print(f"  User Messages: {stats['user_messages']}")
        print(f"  Assistant Messages: {stats['assistant_messages']}")
        print(f"  Constraint Updates: {stats['constraint_updates']}")
        print(f"  Conversation Stage: {stats['conversation_stage']}")
    
    def _show_user_profile(self, indent: str = ""):
        """Show current user profile"""
        profile = self.state_manager.current_state["user_profile"]
        
        print(f"\\n{indent}👤 User Profile:")
        
        # Dietary constraints
        dietary_items = []
        if profile["allergies"]:
            dietary_items.append(f"Allergies: {', '.join(profile['allergies'])}")
        if profile["diet_type"]:
            dietary_items.append(f"Diet: {profile['diet_type']}")
        if profile["intolerances"]:
            dietary_items.append(f"Intolerances: {', '.join(profile['intolerances'])}")
        
        if dietary_items:
            print(f"{indent}  🚫 Dietary: {'; '.join(dietary_items)}")
        
        # Preferences
        pref_items = []
        if profile["preferred_cuisines"]:
            pref_items.append(f"Cuisines: {', '.join(profile['preferred_cuisines'])}")
        if profile["cooking_time_preference"]:
            pref_items.append(f"Time: {profile['cooking_time_preference']}")
        if profile["skill_level"] != "beginner":
            pref_items.append(f"Skill: {profile['skill_level']}")
        
        if pref_items:
            print(f"{indent}  ❤️  Preferences: {'; '.join(pref_items)}")
        
        # Active constraints summary
        active_constraints = self.state_manager.get_active_constraints()
        if active_constraints:
            print(f"{indent}  🔍 Active Constraints: {len(active_constraints)} items")
        else:
            print(f"{indent}  📝 No constraints detected yet")
    
    def _show_conversation_history(self):
        """Show conversation history"""
        messages = self.state_manager.current_state["messages"]
        
        print(f"\\n💬 Conversation History ({len(messages)} messages):")
        print("-" * 40)
        
        for i, message in enumerate(messages[-10:], 1):  # Show last 10 messages
            role_icon = "👤" if message["role"] == "user" else "🤖"
            timestamp = message["timestamp"].strftime("%H:%M:%S")
            content = message["content"][:80] + "..." if len(message["content"]) > 80 else message["content"]
            
            print(f"{i:2}. [{timestamp}] {role_icon} {content}")
        
        if len(messages) > 10:
            print(f"    ... ({len(messages) - 10} earlier messages)")
    
    def _clear_conversation(self):
        """Clear conversation and start fresh"""
        self.state_manager.reset_session()
        print("\\n🧹 Conversation cleared! Starting fresh...")
        
        # Send greeting again
        greeting = DEFAULT_RESPONSES["greeting"]
        self.state_manager.add_assistant_message(greeting)
        print(f"\\n🤖 Assistant: {greeting}")
    
    def _handle_quit(self):
        """Handle quit command"""
        stats = self.state_manager.get_conversation_statistics()
        
        print(f"\\n👋 Thanks for testing TastyAI!")
        print(f"Session Summary:")
        print(f"  - Duration: {stats['session_duration_minutes']:.1f} minutes")
        print(f"  - Messages: {stats['total_messages']}")
        print(f"  - Constraints found: {stats['constraint_updates']}")
        
        if self.save_conversation:
            print(f"  - Conversation saved to: data/test_conversations/")

def main():
    """Main function to run the test chat"""
    print("Choose test mode:")
    print("1. Interactive Chat (test manually)")
    print("2. Automated Test Scenarios")
    print("3. Both")
    
    try:
        choice = input("\\nEnter choice (1-3): ").strip()
        
        chat = TastyAITestChat(save_conversation=True)
        
        if choice == "1":
            chat.run_interactive_chat()
        elif choice == "2":
            chat.run_test_scenarios()
        elif choice == "3":
            chat.run_test_scenarios()
            print("\\n" + "="*50)
            print("Now starting interactive chat...")
            chat.run_interactive_chat()
        else:
            print("Invalid choice. Starting interactive chat...")
            chat.run_interactive_chat()
            
    except KeyboardInterrupt:
        print("\\n\\nTest interrupted. Goodbye!")

if __name__ == "__main__":
    main()