#!/usr/bin/env python3
"""
Test script for language detection integration in TastyAI
"""
import os
import sys
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from agents.mcp_server import create_mcp_server
from agents.state_manager import ConversationStateManager

def test_language_detection():
    """Test language detection with multiple languages"""
    
    print("🧪 Testing TastyAI Language Detection Integration\n")
    
    # Test messages in different languages
    test_cases = [
        {
            "language": "English",
            "message": "I want to cook some delicious pasta tonight",
            "expected_lang": "en"
        },
        {
            "language": "Spanish", 
            "message": "Quiero cocinar una paella deliciosa esta noche",
            "expected_lang": "es"
        },
        {
            "language": "French",
            "message": "Je veux cuisiner quelque chose de délicieux ce soir",
            "expected_lang": "fr"
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        session_id = f"lang_test_{i}"
        print(f"📝 Test {i}: {test_case['language']}")
        print(f"Message: '{test_case['message']}'")
        
        try:
            # Create MCP server for this test
            mcp_server = create_mcp_server(session_id=session_id)
            
            # Process the message
            result = mcp_server.process_user_message(test_case['message'])
            
            # Check if language was detected
            state_manager = ConversationStateManager(
                session_id=session_id,
                persistence_path=f"data/conversations/session_{session_id}.json"
            )
            
            profile = state_manager.current_state['user_profile']
            detected_lang = profile.get('language', 'unknown')
            confidence = profile.get('language_confidence', 0.0)
            cultural_prefs = profile.get('cultural_preferences', [])
            
            print(f"✅ Detected: {detected_lang} (confidence: {confidence:.1%})")
            if cultural_prefs:
                print(f"🌍 Cultural context: {', '.join(cultural_prefs)}")
            
            # Verify detection was correct
            if detected_lang == test_case['expected_lang']:
                print("✅ Language detection SUCCESS")
            else:
                print(f"❌ Expected {test_case['expected_lang']}, got {detected_lang}")
            
            print(f"🤖 AI Response: {result[:100]}...")
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
        
        print("-" * 50)
    
    print("🎉 Language detection testing complete!")

if __name__ == "__main__":
    test_language_detection()