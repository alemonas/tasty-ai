"""
TastyAI Main Application with MCP Server Integration
AI assistant using Model Context Protocol pattern with LangGraph workflow
"""
import os
import sys
import argparse
from pathlib import Path
import logging
from typing import Optional, Dict, Any

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from agents.mcp_server import create_mcp_server, TastyAIMCPServer
from database.vector_db import TastyAIVectorDB
from core.config import settings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TastyAIAssistant:
    """TastyAI assistant using MCP (Model Context Protocol) server pattern"""
    
    def __init__(self, session_id: Optional[str] = None):
        """Initialize TastyAI assistant with MCP server"""
        
        self.session_id = session_id or 'default'
        
        # Check if MCP server is enabled
        if not settings.MCP_SERVER_ENABLED:
            raise ValueError("MCP Server is disabled in configuration")
        
        # Check OpenAI API key
        if not settings.OPENAI_API_KEY:
            raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY in .env file")
        
        # Initialize MCP server
        try:
            self.mcp_server = create_mcp_server(session_id=self.session_id)
            logger.info(f"MCP Server initialized for session: {self.session_id}")
        except Exception as e:
            logger.error(f"Failed to initialize MCP server: {e}")
            raise
        
        # Check vector database availability
        self._check_database_status()
        
        # Initialize conversation if new
        self._initialize_conversation()
    
    def _check_database_status(self):
        """Check vector database status for user information"""
        try:
            vector_db = TastyAIVectorDB()
            db_stats = vector_db.get_collection_stats()
            self.has_database = db_stats["total_recipes"] > 0
            if self.has_database:
                logger.info(f"Vector database ready with {db_stats['total_recipes']} recipes")
            else:
                logger.warning("Vector database is empty - recipe search may be limited")
                self.has_database = False
        except Exception as e:
            logger.warning(f"Vector database not available: {e}")
            self.has_database = False
    
    def _initialize_conversation(self):
        """Initialize conversation with greeting if new session"""
        try:
            # Get conversation state
            conversation_state = self.mcp_server.state_manager.current_state
            
            if not conversation_state["messages"]:
                # Generate and add greeting for new conversation
                greeting = self.mcp_server.generate_greeting()
                logger.info("New conversation initialized with greeting")
            else:
                logger.info(f"Existing conversation loaded with {len(conversation_state['messages'])} messages")
                
        except Exception as e:
            logger.error(f"Conversation initialization failed: {e}")
    
    def process_message(self, user_message: str) -> str:
        """
        Process user message using MCP server workflow
        
        Args:
            user_message: User's input message
            
        Returns:
            AI assistant response
        """
        try:
            logger.info(f"Processing message: {user_message[:50]}{'...' if len(user_message) > 50 else ''}")
            
            # Process through MCP server workflow
            response = self.mcp_server.process_user_message(user_message)
            
            logger.info(f"MCP server response generated: {len(response)} characters")
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            error_response = ("I apologize, but I encountered an issue processing your request. "
                            "Could you please try rephrasing your question?")
            
            # Try to save error response to conversation
            try:
                self.mcp_server.state_manager.add_assistant_message(error_response)
            except:
                pass
            
            return error_response
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get summary of current conversation including MCP server info"""
        try:
            summary = self.mcp_server.get_conversation_summary()
            summary["database_available"] = self.has_database
            summary["architecture"] = "MCP Server (Model Context Protocol)"
            summary["llm_integration"] = "Enabled" if settings.OPENAI_API_KEY else "Disabled"
            
            return summary
            
        except Exception as e:
            logger.error(f"Summary generation failed: {e}")
            return {
                "session_id": self.session_id,
                "error": str(e),
                "architecture": "MCP Server (Error State)"
            }
    
    def get_last_greeting(self) -> str:
        """Get the last greeting message for display"""
        try:
            messages = self.mcp_server.state_manager.current_state["messages"]
            if messages and messages[-1]["role"] == "assistant":
                return messages[-1]["content"]
        except:
            pass
        
        # Fallback greeting
        return ("¡Hola! I'm TastyAI, your personal recipe assistant powered by AI. "
               "I can help you find delicious recipes, provide cooking advice, "
               "and learn your preferences. What are you in the mood for today? 🍳")

def main():
    """Run TastyAI assistant with MCP server in interactive mode"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='TastyAI - AI-Powered Recipe Assistant')
    parser.add_argument('--session', '-s', type=str, help='Session ID for conversation')
    parser.add_argument('--reset', action='store_true', help='Open reset manager')
    args = parser.parse_args()
    
    # Handle reset option
    if args.reset:
        from reset_assistant import interactive_reset_menu
        interactive_reset_menu()
        return
    
    # Use provided session ID or default
    session_id = args.session or 'default'
    
    print("🤖 Welcome to TastyAI - AI-Powered Recipe Assistant")
    print("=" * 60)
    print("Powered by MCP (Model Context Protocol) Server with LangGraph")
    if session_id != 'default':
        print(f"🆔 Session: {session_id}")
    print("Type 'quit' to exit, 'help' for assistance, or 'summary' for conversation overview")
    print("=" * 60)
    
    # Check for API key before starting
    if not settings.OPENAI_API_KEY:
        print("\n❌ Error: OpenAI API key not found!")
        print("Please create a .env file with your OPENAI_API_KEY")
        print("Example: OPENAI_API_KEY=your_key_here")
        return
    
    try:
        # Initialize assistant with MCP server
        assistant = TastyAIAssistant(session_id=session_id)
        print(f"\n✅ MCP Server initialized successfully")
        print(f"🔗 Model: {settings.DEFAULT_MODEL}")
        print(f"🆔 Session ID: {assistant.session_id}")
        print(f"📊 Database: {'Available' if assistant.has_database else 'Limited (no recipe data)'}")
        
        # Show initial greeting
        greeting = assistant.get_last_greeting()
        print(f"\n🤖 TastyAI: {greeting}")
        
    except ValueError as e:
        print(f"\n❌ Configuration Error: {e}")
        return
    except Exception as e:
        print(f"\n❌ Initialization Error: {e}")
        print("Please check your configuration and try again.")
        return
    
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
                print(f"Session: {summary.get('session_id', 'unknown')}")
                if summary.get('session_info'):
                    print(f"Messages: {summary['session_info'].get('total_messages', 0)}")
                print("I learned your preferences and will remember them for next time! 🍳")
                break
            
            elif user_input.lower() == 'summary':
                summary = assistant.get_conversation_summary()
                print(f"\n📊 Conversation Summary:")
                print(f"Session ID: {summary.get('session_id', 'unknown')}")
                print(f"Architecture: {summary.get('architecture', 'unknown')}")
                print(f"LLM Model: {summary.get('llm_model', 'unknown')}")
                print(f"Database: {'Available' if summary.get('database_available') else 'Limited'}")
                
                if summary.get('session_info'):
                    info = summary['session_info']
                    print(f"Messages: {info.get('total_messages', 0)}")
                    print(f"Duration: {info.get('session_duration_minutes', 0):.1f} minutes")
                
                if summary.get('user_preferences'):
                    prefs = summary['user_preferences']
                    if any(prefs.values()):
                        print("Learned Preferences:")
                        if prefs.get('allergies'):
                            print(f"  Allergies: {', '.join(prefs['allergies'])}")
                        if prefs.get('diet_type'):
                            print(f"  Diet: {prefs['diet_type']}")
                        if prefs.get('preferred_cuisines'):
                            print(f"  Cuisines: {', '.join(prefs['preferred_cuisines'])}")
                        if prefs.get('cooking_time_preference'):
                            print(f"  Time preference: {prefs['cooking_time_preference']}")
                continue
            
            elif user_input.lower() == 'help':
                print(f"\n🔧 TastyAI Help:")
                print("• Ask for recipes: 'I want to make pasta' or 'Show me vegan desserts'")
                print("• Set preferences: 'I'm allergic to nuts' or 'I follow a keto diet'")
                print("• Get cooking advice: 'How do I sauté vegetables?' or 'Knife techniques'")
                print("• Search by cuisine: 'Italian recipes' or 'Mexican food'")
                print("• Commands: 'summary' (conversation info), 'quit' (exit)")
                print("• Reset options: 'reset' (profile only), or restart with --reset flag")
                print("🤖 Powered by GPT-4 with intelligent tool selection!")
                continue
            
            elif user_input.lower() == 'reset':
                print(f"\n🔄 Reset Options:")
                print("1. Restart app with: python main_mcp.py --reset")
                print("2. Use new session: python main_mcp.py --session fresh_user")
                print("3. Current session will remember preferences until you restart")
                continue
            
            # Process message with MCP server
            print("\n🤖 TastyAI: ", end="", flush=True)
            response = assistant.process_message(user_input)
            print(response)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! Happy cooking with AI! 🍳🤖")
            break
        except Exception as e:
            print(f"\n❌ Sorry, I encountered an error: {e}")
            print("Please try again or type 'quit' to exit.")

if __name__ == "__main__":
    main()