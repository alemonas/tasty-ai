#!/usr/bin/env python3
"""
Simple Test Script for TastyAI LLM Coordinator with Forced Recipe Search
"""
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.llm_coordinator import create_llm_coordinator
from src.conversation_state import ConversationState

def test_spanish_recipe_request():
    """Test Spanish recipe request with forced search"""
    print("🧪 Testing Spanish Recipe Request with Forced Search")
    print("=" * 60)
    
    # Create coordinator and state
    session_id = "test_spanish_request"
    coordinator = create_llm_coordinator(session_id)
    conversation_state = ConversationState()
    
    # Test query
    test_query = "Hola, busco una cena italiana que sea baja en carbohidratos"
    print(f"Query: {test_query}")
    print()
    
    # Process request
    print("Processing request...")
    result = coordinator.process_message(test_query, conversation_state)
    
    # Show results
    print("Results:")
    print("-" * 40)
    print(f"Response: {result['response'][:200]}{'...' if len(result['response']) > 200 else ''}")
    print(f"Tool calls: {[tc['name'] for tc in result.get('tool_calls', [])]}")
    print(f"Status: {result.get('status')}")
    
    if result.get('tool_results'):
        print("Tool results preview:")
        for i, tr in enumerate(result['tool_results'][:2]):  # Show first 2
            print(f"  {i+1}. {tr[:100]}{'...' if len(tr) > 100 else ''}")
    
    return result

def test_multiple_languages():
    """Test multiple language recipe requests"""
    print("\n🧪 Testing Multiple Language Recipe Requests")
    print("=" * 60)
    
    test_cases = [
        ("Spanish", "Hola, busco una receta vegetariana para la cena"),
        ("English", "I need a quick healthy dinner recipe"),
        ("French", "Je cherche une recette italienne pour ce soir"),
        ("Italian", "Cerco una ricetta di pasta per pranzo")
    ]
    
    session_id = "test_multilingual"
    coordinator = create_llm_coordinator(session_id)
    
    for language, query in test_cases:
        print(f"\n{language} Query: {query}")
        conversation_state = ConversationState()  # Fresh state for each test
        
        try:
            result = coordinator.process_message(query, conversation_state)
            tools_called = [tc['name'] for tc in result.get('tool_calls', [])]
            
            print(f"  Tools called: {tools_called}")
            print(f"  Status: {result.get('status')}")
            print(f"  Response length: {len(result['response'])} chars")
            
            # Check if search_recipes was called
            if 'search_recipes' in tools_called:
                print("  ✅ search_recipes called correctly")
            else:
                print("  ❌ search_recipes NOT called")
                
        except Exception as e:
            print(f"  ❌ Error: {e}")

def interactive_test():
    """Interactive testing mode"""
    print("\n🧪 Interactive Testing Mode")
    print("=" * 60)
    print("Type recipe requests to test forced search functionality")
    print("Type 'quit' to exit")
    
    session_id = "interactive_test"
    coordinator = create_llm_coordinator(session_id)
    conversation_state = ConversationState()
    
    # Generate greeting
    greeting = coordinator.generate_greeting()
    print(f"\n🤖 Assistant: {greeting}")
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("Interactive test ended!")
                break
                
            if not user_input:
                continue
                
            print("Processing...")
            result = coordinator.process_message(user_input, conversation_state)
            
            print(f"\n🤖 Assistant: {result['response']}")
            
            # Show debug info
            if result.get('tool_calls'):
                tools = [tc['name'] for tc in result['tool_calls']]
                print(f"🔧 Tools called: {tools}")
                
            if result.get('status') == 'error':
                print(f"⚠️  Error: {result.get('error')}")
                
        except KeyboardInterrupt:
            print("\nInteractive test interrupted!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def main():
    """Main function"""
    print("TastyAI LLM Coordinator Testing")
    print("================================")
    print("1. Test Spanish Recipe Request")
    print("2. Test Multiple Languages")
    print("3. Interactive Testing")
    print("4. All Tests")
    
    try:
        choice = input("\nEnter choice (1-4): ").strip()
        
        if choice == '1':
            test_spanish_recipe_request()
        elif choice == '2':
            test_multiple_languages()
        elif choice == '3':
            interactive_test()
        elif choice == '4':
            test_spanish_recipe_request()
            test_multiple_languages()
            interactive_test()
        else:
            print("Invalid choice. Running all tests...")
            test_spanish_recipe_request()
            test_multiple_languages()
            
    except KeyboardInterrupt:
        print("\nTesting interrupted!")
    except Exception as e:
        print(f"❌ Testing error: {e}")

if __name__ == "__main__":
    main()