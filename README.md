# TastyAI - Smart Recipe Recommendation System

A multi-agent AI system that provides personalized meal recommendations through natural language conversations with multi-language support and AI-generated food imagery.

## 🍳 Project Overview

TastyAI is an intelligent conversational assistant that helps users discover perfect meals through natural language interactions. The system uses a sophisticated multi-agent architecture to understand user preferences, search a vector database of recipes, and provide personalized recommendations in the user's native language.

### Key Features

- 🤖 **Multi-Agent Architecture**: Specialized agents for different tasks
- 🔍 **Semantic Recipe Search**: ChromaDB vector database with 50K+ recipes
- 🌍 **Multi-Language Support**: Automatic language detection and response
- 🎨 **AI-Generated Images**: Visual representations of recommended dishes
- 💬 **Conversational Flow**: Natural follow-up questions and recipe comparisons
- 🥗 **Smart Filtering**: Dietary preferences, cooking time, cuisine type, etc.

## 🏗️ Architecture

### Multi-Agent System Design

```
┌─────────────────────────────────────────────────────────────┐
│                    Orchestrator Agent                       │
│              (Main conversation handler)                    │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ├─── Language Detection Agent
                  ├─── Preference Parser Agent (Extract constraints)
                  ├─── Recipe Search Agent (Vector/semantic search)
                  ├─── Conversation Manager Agent (Handle follow-ups)
                  ├─── Content Generator Agent (Format responses)
                  └─── Image Generation Agent (Create dish images)
```

### Technology Stack

- **Vector Database**: ChromaDB (local storage)
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **Multi-Agent Framework**: LangGraph + LangChain
- **API Framework**: FastAPI
- **LLM Integration**: OpenAI GPT, Anthropic Claude, Google Gemini
- **Image Generation**: DALL-E 3, Stable Diffusion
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

```bash
cp .env.example .env
# Edit .env with your API keys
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

## 📁 Project Structure

```
tasty-ai/
├── agents/                     # Multi-agent system components
├── api/                        # FastAPI application
├── core/                       # Configuration and constants
├── database/                   # ChromaDB integration
├── data/                       # Dataset storage
│   ├── raw/                   # Original CSV file
│   └── processed/             # Cleaned, sampled data
├── scripts/                    # Setup and utility scripts
├── utils/                      # Helper functions
├── chroma_db/                  # Vector database files (auto-created)
├── requirements.txt            # Python dependencies
├── .env.example               # Environment configuration template
└── README.md                  # This file
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file with:

```env
# API Keys
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
GOOGLE_API_KEY=your_google_key

# Database Settings
CHROMA_DB_PATH=./chroma_db
COLLECTION_NAME=tasty_recipes
SAMPLE_SIZE=50000

# LLM Settings
DEFAULT_LLM_PROVIDER=openai
DEFAULT_MODEL=gpt-3.5-turbo
TEMPERATURE=0.7
```

### Dataset Configuration

- **Sample Size**: Adjust `SAMPLE_SIZE` (default: 50,000 recipes)
- **Embedding Model**: Change `EMBEDDING_MODEL` for different embeddings
- **Database Path**: Modify `CHROMA_DB_PATH` for different storage location

## 💡 Usage Examples

### Example Conversation Flow

```
User (Spanish): "Hola, busco una cena italiana que sea baja en carbohidratos."

Assistant (Spanish): "¡Hola! Te sugiero estas opciones italianas bajas en carbohidratos:
1. Pollo a la Cacciatore con calabacín
2. Lasaña de berenjena con ricotta
3. Pimientos rellenos estilo italiano"

User: "Me gusta la idea del Cacciatore, pero no tengo mucho tiempo. ¿Tienes algo más rápido?"