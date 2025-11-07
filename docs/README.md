# TastyAI Documentation

Welcome to the TastyAI documentation! This directory contains comprehensive documentation for the TastyAI smart recipe recommendation system.

## 📁 Documentation Structure

### 🏗️ MermaidChat Code Architecture Diagrams (`/architecture`)

### 🚀 Setup (`/setup`)
- Database setup guides
- Environment configuration
- Installation instructions

### 💡 Examples (`/examples`)
- Usage examples
- Code samples
- Configuration templates

## 🎨 Using the Mermaid Charts

The architectural diagrams in this documentation use [Mermaid](https://mermaid.js.org/) syntax. You can:

### View in GitHub
GitHub automatically renders Mermaid diagrams in markdown files.

### View in VS Code
1. Install the "Mermaid Preview" extension
2. Open any `.md` file with Mermaid diagrams
3. Use `Ctrl+Shift+P` → "Mermaid Preview" to render

### Export to Images
Use tools like:
- [Mermaid Live Editor](https://mermaid.live/)
- [Mermaid CLI](https://github.com/mermaid-js/mermaid-cli)

### Integration in Documentation
Copy the Mermaid code blocks directly into:
- GitHub README files
- GitLab documentation  
- Confluence pages
- Any Mermaid-supported platform

## 🔗 Quick Links

- **[Main README](../README.md)** - Project overview and setup
- **[Architecture Overview](./architecture/README.md)** - Complete architectural documentation
- **[System Diagram](./architecture/system-overview.md)** - Main system architecture chart

## 📊 Architecture Highlights

### Current Technology Stack
- **LLM**: OpenAI GPT-4o-mini
- **Image Generation**: DALL-E 3
- **Vector Database**: ChromaDB (750K recipes)
- **Framework**: LangGraph + LangChain
- **Architecture**: MCP (Model Context Protocol) Server Pattern

### Key Features
- 🌍 Multilingual conversation support
- 🎨 AI-generated recipe images
- 🔍 Semantic recipe search
- 👤 Persistent user preferences
- 🛠️ Extensible tool architecture