"""
TastyAI Agents Package
Multi-agent conversation system for recipe recommendations
"""

from .conversation_state import (
    ConversationState, 
    UserProfile, 
    MessageState, 
    MessageRole,
    create_empty_conversation_state,
    create_empty_user_profile,
    create_message
)

from .state_manager import ConversationStateManager
from .constraint_detector import ConstraintDetector

__all__ = [
    'ConversationState',
    'UserProfile', 
    'MessageState',
    'MessageRole',
    'create_empty_conversation_state',
    'create_empty_user_profile', 
    'create_message',
    'ConversationStateManager',
    'ConstraintDetector'
]