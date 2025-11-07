# TastyAI Architecture Documentation

This document contains the architectural diagrams for the TastyAI system using Mermaid charts.

## Table of Contents

1. [System Architecture Overview](#system-architecture-overview)
2. [Conversation Flow](#conversation-flow)
3. [Data Flow Architecture](#data-flow-architecture)
4. [Component Architecture](#component-architecture)
5. [Tool Interaction Map](#tool-interaction-map)

---

## System Architecture Overview

This diagram shows the high-level system architecture with the OpenAI-powered MCP (Model Context Protocol) server pattern.

```mermaid
graph TB
    User[👤 User Input<br/>Natural Language] 
    
    subgraph "TastyAI System"
        MCP[🎯 MCP Server<br/>LangGraph Workflow]
        LLM[🤖 LLM Coordinator<br/>OpenAI GPT-4o-mini]
        
        subgraph "MCP Tools"
            T1[🔍 Recipe Search]
            T2[📝 Constraint Extraction]
            T3[👤 User Profile Update]
            T4[💡 Cooking Advice]
            T5[🌍 Language Detection]
            T6[🎨 Image Generation]
            T7[💬 Context Retrieval]
        end
        
        subgraph "Data Layer"
            VDB[(🔗 ChromaDB<br/>Vector Database)]
            CSV[📊 Recipe Dataset<br/>750K Recipes]
            STATE[💾 Conversation State<br/>Session Management]
        end
        
        subgraph "External Services"
            OPENAI[🤖 OpenAI Services<br/>GPT-4o-mini + DALL-E 3]
        end
    end
    
    User --> MCP
    MCP --> LLM
    LLM --> T1
    LLM --> T2
    LLM --> T3
    LLM --> T4
    LLM --> T5
    LLM --> T6
    LLM --> T7
    
    T1 --> VDB
    VDB --> CSV
    T2 --> STATE
    T3 --> STATE
    T7 --> STATE
    
    T6 --> OPENAI
    LLM --> OPENAI
    
    MCP --> User
    
    classDef userClass fill:#e1f5fe
    classDef mcpClass fill:#f3e5f5
    classDef toolClass fill:#e8f5e8
    classDef dataClass fill:#fff3e0
    classDef apiClass fill:#e8f5e8
    
    class User userClass
    class MCP,LLM mcpClass
    class T1,T2,T3,T4,T5,T6,T7 toolClass
    class VDB,CSV,STATE dataClass
    class OPENAI apiClass
```

---

## Conversation Flow

This sequence diagram shows how a typical conversation flows through the system components.

```mermaid
sequenceDiagram
    participant U as 👤 User
    participant MCP as 🎯 MCP Server
    participant LLM as 🤖 OpenAI GPT-4o-mini
    participant TOOLS as 🛠️ MCP Tools
    participant VDB as 🔗 Vector DB
    participant STATE as 💾 State Manager
    participant OPENAI as 🤖 OpenAI API
    
    U->>MCP: "Hola, busco cena italiana baja en carbohidratos"
    MCP->>LLM: Process user message
    LLM->>TOOLS: detect_language(message)
    TOOLS-->>LLM: Spanish detected
    LLM->>TOOLS: extract_constraints(message)
    TOOLS-->>LLM: Italian, low-carb, dinner
    LLM->>TOOLS: search_recipes(constraints)
    TOOLS->>VDB: Semantic search
    VDB-->>TOOLS: Recipe results
    TOOLS-->>LLM: Best recipe match
    LLM->>STATE: Update conversation state
    LLM-->>MCP: Response in Spanish
    MCP-->>U: "Te sugiero Pollo Cacciatore..."
    
    U->>MCP: "¿Puedes generar una imagen?"
    MCP->>LLM: Process image request
    LLM->>TOOLS: generate_recipe_image()
    TOOLS->>OPENAI: DALL-E 3 request
    OPENAI-->>TOOLS: Generated image
    TOOLS-->>LLM: Image URL
    LLM-->>MCP: Recipe with image
    MCP-->>U: Recipe + AI-generated image
```

---

## Data Flow Architecture

This diagram shows how data flows through the different layers of the system.

```mermaid
flowchart LR
    subgraph "Input Processing"
        MSG[User Message]
        LANG[Language Detection]
        PARSE[Constraint Parsing]
    end
    
    subgraph "Core Intelligence"
        LLM[OpenAI GPT-4o-mini<br/>LLM Coordinator]
        TOOLS[MCP Tools Suite]
    end
    
    subgraph "Data Sources"
        VDB[(ChromaDB<br/>Vector Database)]
        RECIPES[Recipe Dataset<br/>750K entries]
        PROFILE[User Profile<br/>JSON State]
    end
    
    subgraph "Output Generation"
        RESPONSE[Multilingual Response]
        IMAGE[DALL-E 3 Images]
        STATE_UPDATE[Profile Updates]
    end
    
    MSG --> LANG
    MSG --> PARSE
    LANG --> LLM
    PARSE --> LLM
    
    LLM <--> TOOLS
    
    TOOLS --> VDB
    TOOLS --> RECIPES
    TOOLS --> PROFILE
    
    TOOLS --> RESPONSE
    TOOLS --> IMAGE
    TOOLS --> STATE_UPDATE
    
    RESPONSE --> MSG
    IMAGE --> MSG
    STATE_UPDATE --> PROFILE
    
    classDef processClass fill:#e3f2fd
    classDef coreClass fill:#f3e5f5
    classDef dataClass fill:#fff3e0
    classDef outputClass fill:#e8f5e8
    
    class MSG,LANG,PARSE processClass
    class LLM,TOOLS coreClass
    class VDB,RECIPES,PROFILE dataClass
    class RESPONSE,IMAGE,STATE_UPDATE outputClass
```

---

## Component Architecture

This diagram shows the detailed component breakdown across different layers.

```mermaid
graph TD
    subgraph "Application Layer"
        MAIN[main.py<br/>TastyAI Assistant]
        MCP[MCP Server<br/>LangGraph Workflow]
    end
    
    subgraph "Intelligence Layer"
        COORD[LLM Coordinator<br/>OpenAI GPT-4o-mini]
        TOOLS[MCP Tools Collection]
        STATE[State Manager]
    end
    
    subgraph "Business Logic"
        CONSTRAINT[Constraint Detector]
        SEARCH[Recipe Search Engine]
        LANG_DETECT[Language Processor]
        IMG_GEN[Image Generator]
    end
    
    subgraph "Data Layer"
        VDB[ChromaDB Vector Store]
        FILE_STATE[JSON File Storage]
        RECIPES[CSV Recipe Data]
    end
    
    subgraph "External Services"
        OPENAI_API[🤖 OpenAI API<br/>GPT-4o-mini + DALL-E 3]
        EMBEDDING[🔗 Sentence Transformers<br/>Local Embeddings]
    end
    
    MAIN --> MCP
    MCP --> COORD
    MCP --> TOOLS
    COORD --> TOOLS
    TOOLS --> STATE
    
    STATE --> CONSTRAINT
    TOOLS --> SEARCH
    TOOLS --> LANG_DETECT
    TOOLS --> IMG_GEN
    
    SEARCH --> VDB
    STATE --> FILE_STATE
    VDB --> RECIPES
    
    IMG_GEN --> OPENAI_API
    COORD --> OPENAI_API
    VDB --> EMBEDDING
    
    classDef appClass fill:#e3f2fd
    classDef aiClass fill:#f3e5f5
    classDef logicClass fill:#fff3e0
    classDef dataClass fill:#e8f5e8
    classDef externalClass fill:#fce4ec
    
    class MAIN,MCP appClass
    class COORD,TOOLS,STATE aiClass
    class CONSTRAINT,SEARCH,LANG_DETECT,IMG_GEN logicClass
    class VDB,FILE_STATE,RECIPES dataClass
    class OPENAI_API,EMBEDDING externalClass
```

---

## Tool Interaction Map

This mind map shows how the different tools and components interact within the MCP system.

```mermaid
mindmap
  root((🎯 TastyAI<br/>OpenAI-Powered))
    🤖 LLM Core
      🧠 GPT-4o-mini
        🛠️ Function Calling
        💭 Context Management
        🌐 Multilingual Support
      
      🎨 DALL-E 3
        🖼️ Recipe Images
        🍽️ Food Visualization
    
    🛠️ MCP Tools
      🔍 Recipe Search
        📊 Vector Similarity
        🎯 Semantic Matching
        📈 Relevance Scoring
      
      📝 Smart Processing
        🥗 Dietary Constraints
        🕒 Time Preferences
        🌶️ Cuisine Detection
      
      👤 User Intelligence
        💾 Profile Management
        🔄 Preference Learning
        📱 Session Continuity
      
      🌍 Language AI
        🗣️ Auto Detection
        🌐 Cultural Adaptation
        🔤 Response Localization
    
    💾 Data Foundation
      🔗 ChromaDB
        📊 Vector Storage
        🔍 Similarity Search
        📈 Recipe Embeddings
      
      📁 State Management
        💬 Conversation History
        👤 User Profiles
        📊 Recipe Metadata
```

---

## Architecture Benefits

### Key Improvements in the Current Architecture:

1. **Simplified External Dependencies**: Only OpenAI services (GPT-4o-mini + DALL-E 3)
2. **Cleaner Configuration**: Single API key, streamlined settings  
3. **Focused Intelligence**: One powerful LLM handling all language tasks
4. **Unified Image Generation**: DALL-E 3 as the sole image provider
5. **Reduced Complexity**: No provider switching logic needed
6. **Better Performance**: Direct OpenAI integration without abstraction layers
7. **Scalable Dataset**: 750K recipes for comprehensive recommendations
8. **Multilingual Support**: Automatic language detection and culturally-appropriate responses

### Technology Stack Summary:

- **LLM**: OpenAI GPT-4o-mini for conversation and tool coordination
- **Image Generation**: DALL-E 3 for recipe imagery  
- **Vector Database**: ChromaDB with Sentence Transformers embeddings
- **Framework**: LangGraph + LangChain with OpenAI integration
- **Configuration**: Environment-based settings via `.env` files
- **Session Management**: JSON-based conversation state persistence