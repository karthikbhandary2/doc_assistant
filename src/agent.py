import operator
import re
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages import (AIMessage, BaseMessage, HumanMessage,
                                     SystemMessage, ToolMessage)
from langchain_core.prompts import (ChatPromptTemplate, MessagesPlaceholder,
                                    SystemMessagePromptTemplate)
from langchain_core.runnables import RunnableConfig
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, create_react_agent, tools_condition
from pydantic import BaseModel

from prompts import (MEMORY_SUMMARY_PROMPT, get_chat_prompt_template,
                     get_intent_classification_prompt)
from schemas import (AnswerResponse, CalculationResponse, SessionState,
                     SummarizationResponse, UpdateMemoryResponse, UserIntent)


# TODO: The AgentState class is already implemented for you.  Study the
# structure to understand how state flows through the LangGraph
# workflow.  See README.md Task 2.1 for detailed explanations of
# each property.
class AgentState(TypedDict):
    """
    The agent state object
    """

    # Current conversation
    user_input: Optional[str]
    messages: Annotated[List[BaseMessage], add_messages]

    # Intent and routing
    intent: Optional[UserIntent]
    next_step: str

    # Memory and context
    conversation_summary: str
    active_documents: Optional[List[str]]

    # Current task state
    current_response: Optional[Dict[str, Any]]
    tools_used: List[str]

    # Session management
    session_id: Optional[str]
    user_id: Optional[str]

    # TODO: Modify actions_taken to use an operator.add reducer
    actions_taken: Annotated[List[str], operator.add]


def _route_for_intent(intent_type: str, user_input: str) -> str:
    """Map classified intent to workflow node, with safeguards for common mislabels."""
    normalized = intent_type.strip().lower().replace("-", "_")
    if normalized in {"q&a", "question", "questions"}:
        normalized = "qa"

    text = (user_input or "").lower()
    search_or_filter = any(
        phrase in text
        for phrase in (
            "find document",
            "find documents",
            "search for",
            "list document",
            "documents with",
            "which document",
            "show me document",
        )
    )
    needs_arithmetic = any(
        phrase in text
        for phrase in (
            "sum",
            "total of",
            "add up",
            "average",
            "calculate",
            "compute",
            "multiply",
            "divide",
            "subtract",
            " plus ",
            " minus ",
        )
    ) or re.search(r"\d\s*[\+\-\*/]\s*\d", text)

    if normalized == "calculation" and search_or_filter and not needs_arithmetic:
        normalized = "qa"
    if normalized == "unknown":
        normalized = "qa"

    match normalized:
        case "qa":
            return "qa_agent"
        case "summarization":
            return "summarization_agent"
        case "calculation":
            return "calculation_agent"
        case _:
            return "qa_agent"


def _is_standalone_math(user_input: str) -> bool:
    """True when the user gave a self-contained expression (no document lookup needed)."""
    text = (user_input or "").strip().lower()
    if not text:
        return False

    document_terms = (
        "document",
        "invoice",
        "contract",
        "claim",
        "policy",
        "inv-",
        "con-",
        "from the",
        "in the file",
    )
    if any(term in text for term in document_terms):
        return False

    return bool(
        re.search(r"\d\s*[\+\-\*/×÷]\s*\d", text)
        or re.search(r"\b(times|multiplied|plus|minus|divided by)\b", text)
    )


def _filter_tools_by_name(tools: List[Any], allowed_names: set[str]) -> List[Any]:
    return [tool for tool in tools if getattr(tool, "name", None) in allowed_names]


def invoke_react_agent(
    response_schema: type[BaseModel], messages: List[BaseMessage], llm, tools
) -> (Dict[str, Any], List[str]):
    llm_with_tools = llm.bind_tools(tools)

    agent = create_react_agent(
        model=llm_with_tools,  # Use the bound model
        tools=tools,
        response_format=response_schema,
    )

    input_message_count = len(messages)
    result = agent.invoke({"messages": messages})
    new_messages = result.get("messages", [])[input_message_count:]
    tools_used: List[str] = []
    for message in new_messages:
        if isinstance(message, ToolMessage) and message.name:
            if message.name not in tools_used:
                tools_used.append(message.name)

    return result, tools_used


# TODO: Implement the classify_intent function.
# This function should classify the user's intent and set the next step in the workflow.
# Refer to README.md Task 2.2
def classify_intent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Classify user intent and update next_step. Also records that this
    function executed by appending "classify_intent" to actions_taken.
    """

    llm = config.get("configurable").get("llm")
    history = state.get("messages", [])

    # TODO Configure the llm chat model for structured output
    structured_llm = llm.with_structured_output(UserIntent)
    # TODO Create a formatted prompt with conversation history and user input
    formatted_prompt = get_intent_classification_prompt()

    prompt = formatted_prompt.invoke(
        {
            "user_input": state.get("user_input", ""),
            "conversation_history": history,
        }
    )

    intent = structured_llm.invoke(prompt)
    next_step = _route_for_intent(intent.intent_type, state.get("user_input", ""))

    return {
        "actions_taken": ["classify_intent"],
        # TODO: Update state intent and next_step
        "intent": intent,
        "next_step": next_step,
    }


def qa_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle Q&A tasks and record the action.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("qa")

    messages = prompt_template.invoke(
        {
            "input": state["user_input"],
            "chat_history": state.get("messages", []),
        }
    ).to_messages()

    result, tools_used = invoke_react_agent(AnswerResponse, messages, llm, tools)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["qa_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


# TODO: Implement the summarization_agent function. Refer to README.md Task 2.3
def summarization_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle summarization tasks and record the action.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("summarization")

    messages = prompt_template.invoke(
        {
            "input": state["user_input"],
            "chat_history": state.get("messages", []),
        }
    ).to_messages()

    result, tools_used = invoke_react_agent(SummarizationResponse, messages, llm, tools)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["summarization_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


# TODO: Implement the calculation_agent function. Refer to README.md Task 2.3
def calculation_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle calculation tasks and record the action.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")
    user_input = state.get("user_input", "")

    if _is_standalone_math(user_input):
        tools = _filter_tools_by_name(tools, {"calculator"})

    prompt_template = get_chat_prompt_template("calculation")

    messages = prompt_template.invoke(
        {
            "input": user_input,
            "chat_history": state.get("messages", []),
        }
    ).to_messages()

    result, tools_used = invoke_react_agent(CalculationResponse, messages, llm, tools)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["calculation_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


# TODO: Finish implementing the update_memory function. Refer to README.md Task 2.4
def update_memory(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Update conversation memory and record the action.
    """

    # TODO: Retrieve the LLM from config
    llm = config.get("configurable").get("llm")

    prompt_with_history = ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(MEMORY_SUMMARY_PROMPT),
            MessagesPlaceholder("chat_history"),
        ]
    ).invoke(
        {
            "chat_history": state.get("messages", []),
        }
    )

    structured_llm = llm.with_structured_output(
        # TODO Pass in the correct schema from scheams.py to extract conversation summary, active documents
        UpdateMemoryResponse
    )

    response = structured_llm.invoke(prompt_with_history)
    return {
        "conversation_summary": response.summary,  # TODO: Extract summary from response
        "active_documents": response.document_ids,  # TODO: Update with the current active documents
        "next_step": END,  # TODO: Update the next step to end
    }


def should_continue(state: AgentState) -> str:
    """Router function"""
    return state.get("next_step", "end")

    # TODO: Complete the create_workflow function. Refer to README.md Task 2.5


def create_workflow(llm, tools):
    """
    Creates the LangGraph workflow.
    Compiles it with an InMemorySaver checkpointer.
    """

    workflow = StateGraph(AgentState)

    # Register all workflow nodes
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("qa_agent", qa_agent)
    workflow.add_node("summarization_agent", summarization_agent)
    workflow.add_node("calculation_agent", calculation_agent)
    workflow.add_node("update_memory", update_memory)

    # Set starting node
    workflow.set_entry_point("classify_intent")

    # Route based on classified intent
    workflow.add_conditional_edges(
        "classify_intent",
        should_continue,
        {
            "qa_agent": "qa_agent",
            "summarization_agent": "summarization_agent",
            "calculation_agent": "calculation_agent",
            "end": END,
        },
    )

    # Connect agents to memory update
    workflow.add_edge("qa_agent", "update_memory")
    workflow.add_edge("summarization_agent", "update_memory")
    workflow.add_edge("calculation_agent", "update_memory")

    # End workflow after memory update
    workflow.add_edge("update_memory", END)

    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[
            ("schemas", "UserIntent"),
            ("schemas", "AnswerResponse"),
            ("schemas", "SummarizationResponse"),
            ("schemas", "CalculationResponse"),
            ("schemas", "UpdateMemoryResponse"),
        ]
    )
    return workflow.compile(checkpointer=InMemorySaver(serde=serde))
