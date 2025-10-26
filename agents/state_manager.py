"""
Conversation State Manager for TastyAI
Handles conversation history, user profile updates, and state persistence
"""
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

from .conversation_state import (
    ConversationState, UserProfile, MessageState, MessageRole,
    create_empty_conversation_state, create_empty_user_profile, 
    create_message, MAX_CONVERSATION_HISTORY, MAX_SESSION_DURATION_HOURS,
    CONSTRAINT_CATEGORIES
)

# Set up logging
logger = logging.getLogger(__name__)

class ConversationStateManager:
    """Manages conversation state, user profiles, and message history"""
    
    def __init__(self, 
                 session_id: Optional[str] = None,
                 persistence_path: Optional[str] = None,
                 auto_save: bool = True):
        """
        Initialize conversation state manager
        
        Args:
            session_id: Optional session ID, will generate if None
            persistence_path: Path to save conversation state
            auto_save: Whether to automatically save state changes
        """
        self.current_state: ConversationState = create_empty_conversation_state(session_id)
        self.persistence_path = Path(persistence_path) if persistence_path else None
        self.auto_save = auto_save
        
        # Initialize state from persistence if available
        if self.persistence_path and self.persistence_path.exists():
            self.load_state()
        
        logger.info(f"ConversationStateManager initialized with session: {self.current_state['session_id']}")
    
    def add_user_message(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> ConversationState:
        """
        Add a user message to the conversation
        
        Args:
            content: User message content
            metadata: Optional metadata for the message
            
        Returns:
            Updated conversation state
        """
        # Create message
        message = create_message(MessageRole.USER, content, metadata)
        
        # Add to conversation
        self.current_state["messages"].append(message)
        self.current_state["current_query"] = content
        self.current_state["total_messages"] += 1
        self.current_state["updated_at"] = datetime.now()
        
        # Trim conversation history if too long
        self._trim_conversation_history()
        
        # Auto-save if enabled
        if self.auto_save:
            self.save_state()
        
        logger.info(f"Added user message: {content[:50]}{'...' if len(content) > 50 else ''}")
        return self.current_state
    
    def add_assistant_message(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> ConversationState:
        """
        Add an assistant message to the conversation
        
        Args:
            content: Assistant response content
            metadata: Optional metadata for the message
            
        Returns:
            Updated conversation state
        """
        # Create message
        message = create_message(MessageRole.ASSISTANT, content, metadata)
        
        # Add to conversation
        self.current_state["messages"].append(message)
        self.current_state["generated_response"] = content
        self.current_state["total_messages"] += 1
        self.current_state["updated_at"] = datetime.now()
        
        # Trim conversation history if too long
        self._trim_conversation_history()
        
        # Auto-save if enabled
        if self.auto_save:
            self.save_state()
        
        logger.info(f"Added assistant message: {content[:50]}{'...' if len(content) > 50 else ''}")
        return self.current_state
    
    def update_user_profile(self, updates: Dict[str, Any]) -> ConversationState:
        """
        Update user profile with new constraints or preferences
        
        Args:
            updates: Dictionary with profile updates
            
        Returns:
            Updated conversation state
        """
        profile = self.current_state["user_profile"]
        updates_made = []
        
        for key, value in updates.items():
            if key in profile:
                if isinstance(profile[key], list) and isinstance(value, list):
                    # Merge lists, avoid duplicates
                    original_length = len(profile[key])
                    profile[key] = list(set(profile[key] + value))
                    if len(profile[key]) > original_length:
                        updates_made.append(f"Added {key}: {value}")
                elif isinstance(profile[key], list) and not isinstance(value, list):
                    # Add single item to list
                    if value not in profile[key]:
                        profile[key].append(value)
                        updates_made.append(f"Added {key}: {value}")
                else:
                    # Direct assignment
                    if profile[key] != value:
                        profile[key] = value
                        updates_made.append(f"Updated {key}: {value}")
        
        # Update constraint tracking
        if updates_made:
            self.current_state["constraint_updates"] += 1
            self.current_state["updated_at"] = datetime.now()
            
            # Add metadata about the update
            if self.current_state["messages"]:
                last_message = self.current_state["messages"][-1]
                if "constraints_extracted" not in last_message["metadata"]:
                    last_message["metadata"]["constraints_extracted"] = []
                last_message["metadata"]["constraints_extracted"].extend(updates_made)
        
        # Auto-save if enabled
        if self.auto_save:
            self.save_state()
        
        logger.info(f"Updated user profile: {updates_made}")
        return self.current_state
    
    def get_conversation_context(self, max_messages: int = 10) -> str:
        """
        Get formatted conversation history for LLM context
        
        Args:
            max_messages: Maximum number of recent messages to include
            
        Returns:
            Formatted conversation context string
        """
        messages = self.current_state["messages"][-max_messages:]
        
        context_parts = []
        
        # Add user profile summary
        profile_summary = self._format_user_profile_summary()
        if profile_summary:
            context_parts.append(f"User Profile: {profile_summary}")
        
        # Add conversation history
        context_parts.append("Conversation History:")
        for message in messages:
            role = message["role"].capitalize()
            content = message["content"]
            context_parts.append(f"{role}: {content}")
        
        return "\n".join(context_parts)
    
    def get_active_constraints(self) -> Dict[str, Any]:
        """
        Get all active user constraints for search filtering
        
        Returns:
            Dictionary of active constraints
        """
        profile = self.current_state["user_profile"]
        constraints = {}
        
        # Collect non-empty constraints
        for category, fields in CONSTRAINT_CATEGORIES.items():
            for field in fields:
                value = profile.get(field)
                if value:  # Not None, not empty list, not empty string
                    constraints[field] = value
        
        return constraints
    
    def apply_constraints_to_search_query(self, base_query: str) -> str:
        """
        Enhance search query with user constraints
        
        Args:
            base_query: Original search query
            
        Returns:
            Enhanced query with constraints
        """
        constraints = self.get_active_constraints()
        query_parts = [base_query]
        
        # Add dietary constraints
        if constraints.get("diet_type"):
            query_parts.append(f"{constraints['diet_type']} diet")
        
        # Add allergy exclusions
        if constraints.get("allergies"):
            for allergy in constraints["allergies"]:
                query_parts.append(f"no {allergy}")
        
        # Add cuisine preferences
        if constraints.get("preferred_cuisines"):
            query_parts.extend(constraints["preferred_cuisines"])
        
        # Add cooking time preferences
        if constraints.get("cooking_time_preference"):
            query_parts.append(f"{constraints['cooking_time_preference']} cooking time")
        
        enhanced_query = " ".join(query_parts)
        logger.info(f"Enhanced query: '{base_query}' → '{enhanced_query}'")
        return enhanced_query
    
    def update_search_results(self, results: List[Dict[str, Any]]) -> ConversationState:
        """
        Update conversation state with search results
        
        Args:
            results: List of recipe search results
            
        Returns:
            Updated conversation state
        """
        self.current_state["search_results"] = results
        self.current_state["recipes_shown"] += len(results)
        self.current_state["updated_at"] = datetime.now()
        
        # Add mentioned recipes to user profile
        for result in results:
            recipe_summary = {
                "title": result.get("metadata", {}).get("title", "Unknown Recipe"),
                "similarity_score": result.get("similarity_score", 0),
                "timestamp": datetime.now().isoformat()
            }
            self.current_state["user_profile"]["mentioned_recipes"].append(recipe_summary)
        
        # Auto-save if enabled
        if self.auto_save:
            self.save_state()
        
        logger.info(f"Updated search results: {len(results)} recipes")
        return self.current_state
    
    def update_conversation_stage(self, stage: str) -> ConversationState:
        """
        Update the current conversation stage
        
        Args:
            stage: New conversation stage
            
        Returns:
            Updated conversation state
        """
        self.current_state["conversation_stage"] = stage
        self.current_state["updated_at"] = datetime.now()
        
        if self.auto_save:
            self.save_state()
        
        logger.info(f"Updated conversation stage: {stage}")
        return self.current_state
    
    def is_session_expired(self) -> bool:
        """Check if the current session has expired"""
        session_age = datetime.now() - self.current_state["created_at"]
        return session_age > timedelta(hours=MAX_SESSION_DURATION_HOURS)
    
    def reset_session(self, new_session_id: Optional[str] = None) -> ConversationState:
        """
        Reset conversation state to start fresh
        
        Args:
            new_session_id: Optional new session ID
            
        Returns:
            New conversation state
        """
        logger.info(f"Resetting session: {self.current_state['session_id']}")
        self.current_state = create_empty_conversation_state(new_session_id)
        
        if self.auto_save:
            self.save_state()
        
        return self.current_state
    
    def save_state(self) -> bool:
        """
        Save conversation state to persistence layer
        
        Returns:
            True if saved successfully, False otherwise
        """
        if not self.persistence_path:
            return False
        
        try:
            # Create directory if it doesn't exist
            self.persistence_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Convert datetime objects to ISO strings for JSON serialization
            state_copy = self._serialize_state_for_json()
            
            with open(self.persistence_path, 'w', encoding='utf-8') as f:
                json.dump(state_copy, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Saved conversation state to: {self.persistence_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save conversation state: {e}")
            return False
    
    def load_state(self) -> bool:
        """
        Load conversation state from persistence layer
        
        Returns:
            True if loaded successfully, False otherwise
        """
        if not self.persistence_path or not self.persistence_path.exists():
            return False
        
        try:
            with open(self.persistence_path, 'r', encoding='utf-8') as f:
                state_data = json.load(f)
            
            # Convert ISO strings back to datetime objects
            self.current_state = self._deserialize_state_from_json(state_data)
            
            logger.info(f"Loaded conversation state from: {self.persistence_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load conversation state: {e}")
            return False
    
    def get_conversation_statistics(self) -> Dict[str, Any]:
        """Get statistics about the current conversation"""
        now = datetime.now()
        duration = (now - self.current_state["created_at"]).total_seconds() / 60  # minutes
        
        user_messages = sum(1 for msg in self.current_state["messages"] if msg["role"] == "user")
        assistant_messages = sum(1 for msg in self.current_state["messages"] if msg["role"] == "assistant")
        
        return {
            "session_id": self.current_state["session_id"],
            "session_duration_minutes": round(duration, 2),
            "total_messages": self.current_state["total_messages"],
            "user_messages": user_messages,
            "assistant_messages": assistant_messages,
            "constraint_updates": self.current_state["constraint_updates"],
            "recipes_shown": self.current_state["recipes_shown"],
            "conversation_stage": self.current_state["conversation_stage"]
        }
    
    # Private helper methods
    
    def _trim_conversation_history(self):
        """Trim conversation history to maximum length"""
        if len(self.current_state["messages"]) > MAX_CONVERSATION_HISTORY:
            # Keep first message (usually greeting) and recent messages
            messages = self.current_state["messages"]
            self.current_state["messages"] = ([messages[0]] + 
                                            messages[-(MAX_CONVERSATION_HISTORY-1):])
    
    def _format_user_profile_summary(self) -> str:
        """Format user profile for context"""
        profile = self.current_state["user_profile"]
        summary_parts = []
        
        if profile["allergies"]:
            summary_parts.append(f"Allergies: {', '.join(profile['allergies'])}")
        
        if profile["diet_type"]:
            summary_parts.append(f"Diet: {profile['diet_type']}")
        
        if profile["preferred_cuisines"]:
            summary_parts.append(f"Prefers: {', '.join(profile['preferred_cuisines'])}")
        
        if profile["cooking_time_preference"]:
            summary_parts.append(f"Time preference: {profile['cooking_time_preference']}")
        
        return "; ".join(summary_parts)
    
    def _serialize_state_for_json(self) -> Dict[str, Any]:
        """Convert state to JSON-serializable format"""
        state_copy = dict(self.current_state)
        
        # Convert datetime objects to ISO strings
        if isinstance(self.current_state["created_at"], datetime):
            state_copy["created_at"] = self.current_state["created_at"].isoformat()
        else:
            state_copy["created_at"] = self.current_state["created_at"]
            
        if isinstance(self.current_state["updated_at"], datetime):
            state_copy["updated_at"] = self.current_state["updated_at"].isoformat()
        else:
            state_copy["updated_at"] = self.current_state["updated_at"]
        
        for message in state_copy["messages"]:
            if isinstance(message["timestamp"], datetime):
                message["timestamp"] = message["timestamp"].isoformat()
        
        return state_copy
    
    def _deserialize_state_from_json(self, state_data: Dict[str, Any]) -> ConversationState:
        """Convert JSON data back to ConversationState"""
        # Convert ISO strings back to datetime objects
        if isinstance(state_data["created_at"], str):
            state_data["created_at"] = datetime.fromisoformat(state_data["created_at"])
        if isinstance(state_data["updated_at"], str):
            state_data["updated_at"] = datetime.fromisoformat(state_data["updated_at"])
        
        for message in state_data["messages"]:
            if isinstance(message["timestamp"], str):
                message["timestamp"] = datetime.fromisoformat(message["timestamp"])
        
        return ConversationState(state_data)