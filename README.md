# TastyAI - Smart Recipe Recommendation System

A multi-agent AI system that provides personalized meal recommendations through natural language conversations with multi-language support and AI-generated food imagery.

## 🍳 Project Overview

TastyAI is an intelligent conversational assistant that helps users discover perfect meals through natural language interactions. The system uses a sophisticated multi-agent architecture to understand user preferences, search a vector database of recipes, and provide personalized recommendations in the user's native language.

### Key Features

- 🤖 **MCP Server Architecture**: Single LLM coordinator with specialized tools
- 🔍 **Semantic Recipe Search**: ChromaDB vector database with 50K+ recipes
- 🌍 **Multi-Language Support**: Automatic language detection and response
- 🎨 **AI-Generated Images**: Visual representations of recommended dishes
- 💬 **Conversational Flow**: Natural follow-up questions and recipe comparisons
- 🥗 **Smart Filtering**: Dietary preferences, cooking time, cuisine type, etc.
- 📝 **Session Management**: Persistent user profiles and conversation history

## 🏗️ Architecture

### MCP Server Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   MCP Server (LangGraph)                    │
│              Single LLM Coordinator Pattern                 │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ├─── Language Detection Tool
                  ├─── Preference Parser Tool (Extract constraints)
                  ├─── Recipe Search Tool (Vector/semantic search)
                  ├─── Conversation Manager Tool (Handle follow-ups)
                  ├─── Content Generator Tool (Format responses)
                  └─── Image Generation Tool (Create dish images)
```

### Technology Stack

- **Vector Database**: ChromaDB (local storage)
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **MCP Framework**: LangGraph + LangChain (Model Context Protocol)
- **API Framework**: FastAPI
- **LLM Integration**: OpenAI GPT-4o-mini
- **Image Generation**: DALL-E 3
- **Language Detection**: langdetect, deep-translator

## 📊 Dataset

The system uses a large recipe dataset (2.29GB) with intelligent sampling:
- **Full Dataset**: 500K+ recipes
- **Working Sample**: 50K high-quality recipes
- **Storage**: Local ChromaDB vector database
- **Search**: Semantic similarity using embeddings

## 🚀 Quick Start

### Prerequisites

- **Python**: 3.9, 3.10, 3.11, or 3.12
- **Memory**: At least 8GB RAM (for processing large dataset)
- **Storage**: ~5GB free space for database and embeddings

### 1. Clone and Setup

```bash
git clone <repository-url>
cd tasty-ai
pip install -r requirements.txt
```

### 2. Configure Environment

Create a `.env` file in the project root with your OpenAI API key:

```bash
cp .env.template .env
# Edit .env with your OpenAI API key
```

### 3. Prepare Dataset

Place your `recipes.csv` file in `data/raw/` directory, then run:

```bash
python scripts/setup_database.py
```

This will:
- Sample 50K recipes from the large dataset
- Clean and preprocess the data
- Generate embeddings
- Store in ChromaDB vector database

### 4. Test the Setup

```bash
python database/vector_db.py
```

### 5. Run the Application

Start a conversation with TastyAI using the command-line interface:

```bash
# Run with default session
python main.py

# Run with a specific session ID
python main.py -s your-session-id
```

## 📝 Session Management

TastyAI features persistent session management that enhances user experience through:

### Session Features

- **Persistent User Profiles**: Dietary preferences, allergies, and favorite cuisines are saved
- **Conversation History**: Full conversation context is maintained across sessions
- **Smart Constraint Detection**: Automatically extracts and saves dietary restrictions from natural conversation
- **Multi-Session Support**: Different users can have separate sessions with isolated preferences

### Session Commands

```bash
# Start with default session
python main.py

# Start with custom session ID
python main.py -s username-001

# Example session IDs
python main.py -s alice-cooking
python main.py -s family-dinner
python main.py -s meal-prep-week
```

### Session Data Storage

- **Location**: `data/conversations/session_{session_id}.json`
- **Contains**: User preferences, conversation history, dietary constraints
- **Auto-save**: Preferences are automatically saved during conversations
- **Persistence**: Sessions resume exactly where you left off

### Example Session Flow

```bash
# First conversation
python main.py -s alice-01
User: "Hi, I'm vegetarian and allergic to nuts"
# System automatically saves: allergies=['nuts'], diet_type='vegetarian'

# Later conversation (same session)
python main.py -s alice-01  
User: "Find me a pasta recipe"
# System remembers: searches for vegetarian, nut-free pasta recipes
```

## 📁 Project Structure

```
tasty-ai/
├── src/                        # Source code - MCP server components
├── api/                        # FastAPI application
├── core/                       # Configuration and constants
├── database/                   # ChromaDB integration
├── data/                       # Dataset storage
│   ├── raw/                   # Original CSV file
│   ├── processed/             # Cleaned, sampled data
│   └── conversations/         # Session data and conversation history
├── scripts/                    # Setup and utility scripts
├── utils/                      # Helper functions
├── chroma_db/                  # Vector database files (auto-created)
├── requirements.txt            # Python dependencies
├── .env.template              # Environment configuration template
└── README.md                  # This file
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file with:

```env
# API Keys
OPENAI_API_KEY=your_openai_key

# Database Settings
CHROMA_DB_PATH=./chroma_db
COLLECTION_NAME=tasty_recipes
SAMPLE_SIZE=50000

# LLM Settings
DEFAULT_MODEL=gpt-4o-mini
TEMPERATURE=0.7
```

### Dataset Configuration

- **Sample Size**: Adjust `SAMPLE_SIZE` (default: 50,000 recipes)
- **Embedding Model**: Change `EMBEDDING_MODEL` for different embeddings
- **Database Path**: Modify `CHROMA_DB_PATH` for different storage location

## 💡 Usage Examples

### Basic Commands

```bash
# Start TastyAI with interactive chat
python main.py

# Use specific session for personalized experience
python main.py -s john-family-meals

# Get help
python main.py --help
```

### Session-Based Conversation Flow

```
$ python main.py -s maria-01

🤖 TastyAI: Hello! Welcome to our cooking chat! What are you in the mood for today?

👤 User: Hi, I love Mexican food, I'd like to get a salad recipe but I'm allergic to peanuts

🤖 TastyAI: Perfect! I've noted that you love Mexican cuisine and are allergic to peanuts. 
Here's a delicious Mexican Avocado and Black Bean Salad recipe...

👤 User: quit

# Later session - preferences remembered
$ python main.py -s maria-01

🤖 TastyAI: Welcome back! I remember you enjoy Mexican cuisine and avoid peanuts.

👤 User: Something spicy for dinner tonight?

🤖 TastyAI: Great! Here are some spicy Mexican dinner options that are peanut-free...
```

### Multi-Language Support

```
User (Spanish): "Hola, busco una cena italiana que sea baja en carbohidratos."

Assistant (Spanish): "¡Hola! Te sugiero estas opciones italianas bajas en carbohidratos:
1. Pollo a la Cacciatore con calabacín
2. Lasaña de berenjena con ricotta
3. Pimientos rellenos estilo italiano"

User: "Me gusta la idea del Cacciatore, pero no tengo mucho tiempo. ¿Tienes algo más rápido?"