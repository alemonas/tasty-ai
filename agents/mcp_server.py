"""
TastyAI MCP Server
LangGraph workflow implementing Model Context Protocol pattern
Single LLM coordinator with specialized tools for recipe assistance
"""
import json
import logging
from typing import Dict, Any, List, Optional, TypedDict, Annotated
from datetime import datetime

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .conversation_state import ConversationState, MessageState, create_message, MessageRole
from .state_manager import ConversationStateManager
from .llm_coordinator import LLMCoordinator
from .mcp_tools import MCP_TOOLS
from core.config import settings

logger = logging.getLogger(__name__)

class MCPState(TypedDict):
    """State for MCP server workflow"""
    session_id: str
    user_message: str
    conversation_state: ConversationState
    llm_response: Optional[str]
    tool_calls: List[Dict[str, Any]]
    tool_results: List[str]
    final_response: str
    error: Optional[str]

class TastyAIMCPServer:
    """
    MCP Server for TastyAI using LangGraph workflow
    Implements single LLM coordinator with specialized tools
    """
    
    def __init__(self, session_id: Optional[str] = None):
        """Initialize MCP server for a session"""
        self.session_id = session_id or f"mcp_{datetime.now().isoformat()}"
        self.setup_workflow()
        self.setup_state_manager()
        logger.info(f"TastyAI MCP Server initialized for session: {self.session_id}")
    
    def setup_state_manager(self):
        """Setup conversation state manager"""
        self.state_manager = ConversationStateManager(
            session_id=self.session_id,
            persistence_path=f"data/conversations/session_{self.session_id}.json",
            auto_save=True
        )
    
    def setup_workflow(self):
        """Setup LangGraph workflow for MCP pattern"""
        
        # Create workflow graph
        workflow = StateGraph(MCPState)
        
        # Add nodes
        workflow.add_node("llm_coordinator", self.llm_coordinator_node)
        workflow.add_node("tool_executor", self.tool_executor_node)
        workflow.add_node("response_formatter", self.response_formatter_node)
        
        # Define workflow edges
        workflow.add_edge("llm_coordinator", "tool_executor")
        workflow.add_edge("tool_executor", "response_formatter")
        workflow.add_edge("response_formatter", END)
        
        # Set entry point
        workflow.set_entry_point("llm_coordinator")
        
        # Compile workflow
        self.app = workflow.compile()
        
        logger.info("MCP workflow compiled successfully")
    
    def llm_coordinator_node(self, state: MCPState) -> MCPState:
        """
        LLM coordinator node - single LLM that decides what tools to use
        """
        try:
            # Initialize LLM coordinator
            coordinator = LLMCoordinator(state["session_id"])
            
            # Process message with tool calling
            result = coordinator.process_message(
                state["user_message"], 
                state["conversation_state"]
            )
            
            # Update state with LLM response and tool calls
            state["llm_response"] = result["response"]
            state["tool_calls"] = result["tool_calls"]
            state["tool_results"] = result["tool_results"]
            
            # Reload conversation state if tools were executed
            # (Tools may have updated the state in their own instances)
            if result["tool_calls"]:
                self.state_manager.load_state()
                state["conversation_state"] = self.state_manager.current_state
                logger.info("Reloaded conversation state after tool execution")
            
            if result["status"] == "error":
                state["error"] = result.get("error")
            
            logger.info(f"LLM coordinator processed message with {len(result['tool_calls'])} tool calls")
            
        except Exception as e:
            logger.error(f"LLM coordinator node failed: {e}")
            state["error"] = str(e)
            state["llm_response"] = "I apologize, but I encountered an issue. Please try again."
            state["tool_calls"] = []
            state["tool_results"] = []
        
        return state
    
    def tool_executor_node(self, state: MCPState) -> MCPState:
        """
        Tool executor node - executes tools called by LLM
        Note: Tool execution is already handled in llm_coordinator_node
        This node can add additional processing if needed
        """
        try:
            # Tools are already executed in the LLM coordinator
            # This node can add additional validation or processing
            
            if state["tool_calls"] and state["tool_results"]:
                # Log tool execution summary
                tool_summary = {}
                for tool_call in state["tool_calls"]:
                    tool_name = tool_call.get("name", "unknown")
                    tool_summary[tool_name] = tool_summary.get(tool_name, 0) + 1
                
                logger.info(f"Tools executed: {tool_summary}")
            
            # Parse tool results for additional processing
            parsed_results = []
            for result in state["tool_results"]:
                try:
                    parsed = json.loads(result)
                    parsed_results.append(parsed)
                except json.JSONDecodeError:
                    parsed_results.append({"raw_result": result})
            
            # Store parsed results for response formatter
            state["parsed_tool_results"] = parsed_results
            
        except Exception as e:
            logger.error(f"Tool executor node failed: {e}")
            if not state.get("error"):
                state["error"] = str(e)
        
        return state
    
    def response_formatter_node(self, state: MCPState) -> MCPState:
        """
        Response formatter node - formats final response for user
        """
        try:
            # Use LLM response as base
            final_response = state["llm_response"]
            
            # Enhance response with tool results if available
            if state.get("parsed_tool_results"):
                # Check for specific tool outputs that need formatting
                for result in state["parsed_tool_results"]:
                    if result.get("status") == "success":
                        # Recipe search results formatting
                        if "recipes" in result and result["recipes"]:
                            # Response already formatted by LLM coordinator
                            pass
                        
                        # Profile updates
                        elif "updated_profile" in result:
                            # LLM coordinator already handles this
                            pass
            
            # Handle errors
            if state.get("error"):
                if not final_response or "apologize" not in final_response.lower():
                    final_response = ("I apologize, but I encountered an issue processing your request. "
                                    "Could you please try rephrasing your question?")
            
            state["final_response"] = final_response
            
            logger.info("Response formatted successfully")
            
        except Exception as e:
            logger.error(f"Response formatter failed: {e}")
            state["final_response"] = ("I apologize, but I encountered an issue formatting my response. "
                                     "Please try again.")
            state["error"] = str(e)
        
        return state
    
    def process_user_message(self, user_message: str) -> str:
        """
        Process user message through MCP workflow
        
        Args:
            user_message: User's input message
            
        Returns:
            AI assistant response
        """
        try:
            # Add user message to conversation state
            self.state_manager.add_user_message(user_message)
            
            # Prepare initial state for workflow
            initial_state = MCPState(
                session_id=self.session_id,
                user_message=user_message,
                conversation_state=self.state_manager.current_state,
                llm_response=None,
                tool_calls=[],
                tool_results=[],
                final_response="",
                error=None
            )
            
            # Execute workflow
            result = self.app.invoke(initial_state)
            
            # Get final response
            final_response = result["final_response"]
            
            # Add assistant response to conversation state
            self.state_manager.add_assistant_message(final_response)
            
            logger.info(f"MCP workflow completed successfully")
            
            return final_response
            
        except Exception as e:
            logger.error(f"MCP server processing failed: {e}")
            error_response = ("I apologize, but I encountered an issue processing your request. "
                            "Could you please try again?")
            
            # Try to save error response
            try:
                self.state_manager.add_assistant_message(error_response)
            except:
                pass
            
            return error_response
    
    def generate_greeting(self) -> str:
        """Generate initial greeting for new conversations"""
        try:
            # Check if this is a new conversation
            if not self.state_manager.current_state["messages"]:
                coordinator = LLMCoordinator(self.session_id)
                user_profile = self.state_manager.current_state.get("user_profile")
                greeting = coordinator.generate_greeting(user_profile)
                
                # Add greeting to conversation
                self.state_manager.add_assistant_message(greeting)
                
                return greeting
            else:
                # Return last message if conversation exists
                messages = self.state_manager.current_state["messages"]
                if messages and messages[-1]["role"] == "assistant":
                    return messages[-1]["content"]
                
        except Exception as e:
            logger.error(f"Greeting generation failed: {e}")
        
        # Fallback greeting
        greeting = ("¡Hola! I'm TastyAI, your personal recipe assistant. "
                   "I can help you find delicious recipes based on your preferences, "
                   "dietary restrictions, and what you're craving today. "
                   "What are you in the mood for today? 🍳")
        
        try:
            self.state_manager.add_assistant_message(greeting)
        except:
            pass
            
        return greeting
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get summary of current conversation for debugging"""
        try:
            stats = self.state_manager.get_conversation_statistics()
            profile = self.state_manager.current_state["user_profile"]
            
            return {
                "session_id": self.session_id,
                "session_info": stats,
                "user_preferences": {
                    "allergies": profile.get("allergies", []),
                    "diet_type": profile.get("diet_type"),
                    "preferred_cuisines": profile.get("preferred_cuisines", []),
                    "cooking_time_preference": profile.get("cooking_time_preference")
                },
                "workflow_type": "MCP Server",
                "llm_model": settings.DEFAULT_MODEL
            }
        except Exception as e:
            logger.error(f"Summary generation failed: {e}")
            return {
                "session_id": self.session_id,
                "error": str(e)
            }

# Factory function for easy instantiation
def create_mcp_server(session_id: Optional[str] = None) -> TastyAIMCPServer:
    """Create a new TastyAI MCP server instance"""
    return TastyAIMCPServer(session_id=session_id)