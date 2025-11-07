#!/usr/bin/env python3
"""
Test script for the DALL-E image generation tool
"""
import os
import sys
from dotenv import load_dotenv

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
load_dotenv()

from agents.mcp_tools import generate_recipe_image_tool

def test_image_generation():
    """Test the image generation tool with user confirmation workflow"""
    
    print("🎨 Testing TastyAI Image Generation Tool")
    print("="*50)
    
    # Test 1: Without user confirmation (should ask for confirmation)
    print("\n1. Testing without user confirmation:")
    result1 = generate_recipe_image_tool.invoke({
        "recipe_title": "Spaghetti Carbonara",
        "recipe_description": "Creamy pasta with bacon and parmesan",
        "cuisine_type": "Italian",
        "user_confirmed": False
    })
    print(f"Result: {result1}")
    
    # Test 2: With user confirmation (should generate image if API key is available)
    print("\n2. Testing with user confirmation:")
    
    # Check if OpenAI API key is available
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("⚠️  No OpenAI API key found. This test will show the error handling.")
        print("   To test image generation, set OPENAI_API_KEY environment variable.")
    else:
        print("✅ OpenAI API key found. Generating image...")
    
    result2 = generate_recipe_image_tool.invoke({
        "recipe_title": "Chocolate Chip Cookies",
        "recipe_description": "Warm, gooey chocolate chip cookies fresh from the oven",
        "cuisine_type": "American",
        "user_confirmed": True
    })
    print(f"Result: {result2}")
    
    print("\n" + "="*50)
    print("✅ Image generation tool test completed!")

if __name__ == "__main__":
    test_image_generation()