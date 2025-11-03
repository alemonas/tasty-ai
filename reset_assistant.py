"""
TastyAI Reset Utility
Tools to reset user profiles, conversation history, and start fresh sessions
"""
import os
import json
import uuid
from pathlib import Path
from typing import Optional
import logging

from agents.conversation_state import create_empty_conversation_state
from agents.state_manager import ConversationStateManager

logger = logging.getLogger(__name__)

class TastyAIResetManager:
    """Manage conversation resets and fresh user creation"""
    
    @staticmethod
    def list_sessions() -> list:
        """List all existing conversation sessions"""
        conversations_dir = Path("data/conversations")
        if not conversations_dir.exists():
            return []
        
        sessions = []
        for file_path in conversations_dir.glob("session_*.json"):
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    sessions.append({
                        "file": file_path.name,
                        "session_id": data.get("session_id", "unknown"),
                        "created_at": data.get("created_at", "unknown"),
                        "total_messages": data.get("total_messages", 0),
                        "user_profile": data.get("user_profile", {})
                    })
            except Exception as e:
                logger.warning(f"Could not read session file {file_path}: {e}")
        
        return sessions
    
    @staticmethod
    def delete_session(session_id: str) -> bool:
        """Delete a specific session"""
        file_path = Path(f"data/conversations/session_{session_id}.json")
        if file_path.exists():
            try:
                file_path.unlink()
                logger.info(f"Deleted session: {session_id}")
                return True
            except Exception as e:
                logger.error(f"Failed to delete session {session_id}: {e}")
                return False
        else:
            logger.warning(f"Session file not found: {session_id}")
            return False
    
    @staticmethod
    def delete_all_sessions() -> int:
        """Delete all conversation sessions"""
        conversations_dir = Path("data/conversations")
        if not conversations_dir.exists():
            return 0
        
        deleted_count = 0
        for file_path in conversations_dir.glob("session_*.json"):
            try:
                file_path.unlink()
                deleted_count += 1
            except Exception as e:
                logger.error(f"Failed to delete {file_path}: {e}")
        
        logger.info(f"Deleted {deleted_count} session files")
        return deleted_count
    
    @staticmethod
    def reset_session_profile(session_id: str) -> bool:
        """Reset user profile but keep conversation history"""
        try:
            state_manager = ConversationStateManager(
                session_id=session_id,
                persistence_path=f"data/conversations/session_{session_id}.json",
                auto_save=False
            )
            
            # Reset only the user profile
            from agents.conversation_state import create_empty_user_profile
            state_manager.current_state["user_profile"] = create_empty_user_profile()
            state_manager.current_state["constraint_updates"] = 0
            
            # Save the changes
            state_manager.save_state()
            logger.info(f"Reset user profile for session: {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to reset profile for session {session_id}: {e}")
            return False
    
    @staticmethod
    def create_fresh_session() -> str:
        """Create a completely new session ID"""
        fresh_session_id = f"fresh_{uuid.uuid4().hex[:8]}"
        logger.info(f"Created fresh session ID: {fresh_session_id}")
        return fresh_session_id
    
    @staticmethod
    def clone_session_without_profile(source_session_id: str, new_session_id: Optional[str] = None) -> str:
        """Clone conversation history but reset user profile"""
        if new_session_id is None:
            new_session_id = f"clone_{uuid.uuid4().hex[:8]}"
        
        try:
            # Load source session
            source_manager = ConversationStateManager(
                session_id=source_session_id,
                persistence_path=f"data/conversations/session_{source_session_id}.json",
                auto_save=False
            )
            
            # Create new session with same conversation but empty profile
            new_manager = ConversationStateManager(
                session_id=new_session_id,
                persistence_path=f"data/conversations/session_{new_session_id}.json",
                auto_save=False
            )
            
            # Copy messages but reset profile
            new_manager.current_state["messages"] = source_manager.current_state["messages"].copy()
            new_manager.current_state["total_messages"] = source_manager.current_state["total_messages"]
            
            # Reset user profile
            from agents.conversation_state import create_empty_user_profile
            new_manager.current_state["user_profile"] = create_empty_user_profile()
            new_manager.current_state["constraint_updates"] = 0
            
            # Save new session
            new_manager.save_state()
            logger.info(f"Cloned session {source_session_id} to {new_session_id} without profile")
            return new_session_id
            
        except Exception as e:
            logger.error(f"Failed to clone session: {e}")
            raise

def interactive_reset_menu():
    """Interactive menu for resetting TastyAI sessions"""
    reset_manager = TastyAIResetManager()
    
    while True:
        print("\n🔄 TastyAI Reset Manager")
        print("=" * 40)
        print("1. List all sessions")
        print("2. Delete specific session")
        print("3. Delete all sessions") 
        print("4. Reset user profile only (keep chat)")
        print("5. Create fresh session ID")
        print("6. Clone session without profile")
        print("7. Exit")
        print("=" * 40)
        
        choice = input("Choose option (1-7): ").strip()
        
        if choice == "1":
            sessions = reset_manager.list_sessions()
            if not sessions:
                print("No sessions found.")
            else:
                print(f"\nFound {len(sessions)} sessions:")
                for session in sessions:
                    print(f"  📁 {session['file']}")
                    print(f"     Session ID: {session['session_id']}")
                    print(f"     Messages: {session['total_messages']}")
                    profile = session['user_profile']
                    if profile.get('allergies') or profile.get('diet_type') or profile.get('preferred_cuisines'):
                        print(f"     Has preferences: ✅")
                    else:
                        print(f"     Has preferences: ❌")
                    print()
        
        elif choice == "2":
            sessions = reset_manager.list_sessions()
            if not sessions:
                print("No sessions to delete.")
                continue
            
            print("\nAvailable sessions:")
            for i, session in enumerate(sessions):
                print(f"  {i+1}. {session['session_id']} ({session['total_messages']} messages)")
            
            try:
                session_idx = int(input("Enter session number to delete: ")) - 1
                if 0 <= session_idx < len(sessions):
                    session_id = sessions[session_idx]['session_id']
                    if reset_manager.delete_session(session_id):
                        print(f"✅ Deleted session: {session_id}")
                    else:
                        print(f"❌ Failed to delete session: {session_id}")
                else:
                    print("Invalid session number.")
            except ValueError:
                print("Invalid input.")
        
        elif choice == "3":
            confirm = input("Delete ALL sessions? Type 'yes' to confirm: ")
            if confirm.lower() == 'yes':
                deleted_count = reset_manager.delete_all_sessions()
                print(f"✅ Deleted {deleted_count} sessions")
            else:
                print("Cancelled.")
        
        elif choice == "4":
            sessions = reset_manager.list_sessions()
            if not sessions:
                print("No sessions found.")
                continue
            
            print("\nAvailable sessions:")
            for i, session in enumerate(sessions):
                print(f"  {i+1}. {session['session_id']} ({session['total_messages']} messages)")
            
            try:
                session_idx = int(input("Enter session number to reset profile: ")) - 1
                if 0 <= session_idx < len(sessions):
                    session_id = sessions[session_idx]['session_id']
                    if reset_manager.reset_session_profile(session_id):
                        print(f"✅ Reset profile for session: {session_id}")
                    else:
                        print(f"❌ Failed to reset profile for session: {session_id}")
                else:
                    print("Invalid session number.")
            except ValueError:
                print("Invalid input.")
        
        elif choice == "5":
            fresh_id = reset_manager.create_fresh_session()
            print(f"✅ Fresh session ID created: {fresh_id}")
            print(f"Run: python main_mcp.py --session {fresh_id}")
        
        elif choice == "6":
            sessions = reset_manager.list_sessions()
            if not sessions:
                print("No sessions to clone.")
                continue
            
            print("\nAvailable sessions to clone:")
            for i, session in enumerate(sessions):
                print(f"  {i+1}. {session['session_id']} ({session['total_messages']} messages)")
            
            try:
                session_idx = int(input("Enter session number to clone: ")) - 1
                if 0 <= session_idx < len(sessions):
                    source_session_id = sessions[session_idx]['session_id']
                    new_session_id = reset_manager.clone_session_without_profile(source_session_id)
                    print(f"✅ Cloned to new session: {new_session_id}")
                    print(f"Run: python main_mcp.py --session {new_session_id}")
                else:
                    print("Invalid session number.")
            except ValueError:
                print("Invalid input.")
        
        elif choice == "7":
            print("Goodbye! 👋")
            break
        
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Run interactive menu
    interactive_reset_menu()