**Final Exercise**

_For decades,_ _**TastyAI**_ _(formerly TastyMonthly) was a leading publisher of recipe magazines. To modernize its services, TastyAI is transitioning to a digital platform powered by a smart, agentic assistant. This assistant will provide users with personalized meal recommendations based on natural language requests. Your mission is to build the core of this innovative meal recommendation system._

Objective:
==========

Your goal is to develop an agentic smart assistant that engages in a natural, conversational flow to help users discover the perfect meal. The assistant must understand user preferences, provide initial suggestions, and refine those suggestions based on follow-up questions. The entire interaction should feel seamless and intelligent. For example, a typical conversation might look like this:

1.  **Initial Request:** A user from México writes in Spanish, "Hola, busco una cena italiana que sea baja en carbohidratos." (Hello, I'm looking for a low-carb Italian dinner.)
    
2.  **Initial Suggestions:** The assistant, responding in Spanish, offers two or three options, like Chicken Cacciatore and Zucchini Lasagna.
    
3.  **Conversational Comparison:** The user replies, "Me gusta la idea del Cacciatore, pero no tengo mucho tiempo. ¿Tienes algo más rápido?" (I like the Cacciatore idea, but I don't have much time. Do you have something quicker?)
    
4.  **Refined Recommendation:** The assistant understands the new "time" constraint and suggests a "Quick Skillet Chicken Parmesan" instead.
    
5.  **Final Details:** Once the user decides, the assistant provides the complete, structured recipe and an AI-generated image of the dish, all in Spanish.
    

Core Requirements:
==================

1.  **Agentic Architecture**
    

You must design and implement a clear agentic architecture for your application. You have the flexibility to choose a model that best fits your design, such as:

*   A single agent equipped with multiple specialized tools.
    
*   A Multi-Agent Coordination Platform (MCP) server managing several tools.
    
*   A multi-agent system where specialized agents (e.g., a Parser Agent, a Search Agent) collaborate.
    

_Your final submission must include a detailed explanation of your chosen architecture and why you selected it._

1.  **Meal Recommendation Engine**
    

The assistant must process natural language queries to identify user constraints and preferences.

*   **Recommendation Logic:** You will use the provided dataset, which must be loaded into a database. We recommend using a vector database (e.g., ChromaDB, Pinecone) to find recipes via semantic search (embeddings), but traditional filtering is also acceptable.
    
*   **Output Format:** Each final recommendation should be detailed and structured. The output is flexible but can include key details like **estimated cooking time, nutritional information, ingredients, and step-by-step preparation instructions.**
    

1.  **Seamless Multi-Language Support**
    

The user experience must be fluid and intuitive. The assistant is required to **automatically detect the language** of the user's initial request and conduct the entire conversation in that language. There is no need for the user to explicitly ask for a translation; the assistant should adapt to them.

1.  **AI-Generated Imagery**
    

For each final recipe choice, the system must generate a representative image of the dish. The image does not need to be photorealistic but should visually align with the recipe's description.

1.  **Conversational Recipe Comparison**
    

Comparison should not be a rigid, separate feature. Instead, it must be an integrated part of the conversation. The assistant needs to understand follow-up questions that compare or refine the initial recommendations based on new criteria.

*   **Example Interaction:** After receiving a suggestion, a user might ask, _"That sounds good, but do you have an option with less carbs?" or "How does the prep time of the first option compare to the second?"_
    

Technical Specifications:
=========================

*   **Dataset:** You must use the provided dataset as the source for all recipes. Data cleaning and preprocessing is encouraged.
    
*   **Database:** The dataset must be loaded into a database of your choice. A vector database is recommended for semantic search capabilities.
    
*   **Models:** You are free to use pre-trained models from providers like Google (Gemini), OpenAI (ChatGPT), Anthropic (Claude), or xAI (Grok). Fine-tuning is not required.
    
*   **Break Down the Problem:** A robust design often involves breaking the main problem into smaller, manageable components. This will make your system more modular and easier to debug.
    
*   **Modular Architecture:** Consider designing your architecture around specialized functions, tools, or agents. This naturally leads to a cleaner separation of concerns. A potential breakdown could include:
    
    *   **Preference Parser Agent:** Extracts structured constraints (e.g., diet: "low-carb" servings: >2) from unstructured text.
        
    *   **Recipe Search Agent:** Queries the database using the structured data to find matching recipes.
        
    *   **Content Generator Agent:** Fetches the full recipe details and handles language consistency.
        
    *   **Image Generation Agent:** Creates the visual representation of the dish.
        

Deliverables:
=============

You must submit a link to a code repository (e.g., GitHub) containing the following:

1.  **Codebase:** The complete source code for your project.
    
    *   Include a README.md file with clear instructions on how to set up and run your application.
        
2.  **Architecture Document:** A Markdown or PDF file explaining your design choices.
    
    *   Describe your chosen agentic architecture.
        
    *   List the models and key technologies you used (e.g., LangGraph, FastAPI, Gemini Pro).
        
    *   Explain your overall methodology and any challenges you faced.
        
3.  **Demonstration:** Provide example queries and their corresponding outputs.
    
    *   This can be in the form of screenshots, a short video, or structured JSON responses included in your documentation.