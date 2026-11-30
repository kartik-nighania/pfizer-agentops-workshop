"""Vaccine Operations Assistant — the LangGraph supervisor + three specialists.

The quality gate re-runs the golden dataset against THIS code.
SABOTAGE_BREVITY simulates the "v3" brevity regression arriving via a pull request.
The graph builds lazily on first use — importing this module does no network I/O.
"""
import logging
import os
import time
from typing import Annotated, Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langfuse import propagate_attributes
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import BaseModel, Field

from app.config import AGENT_MODEL, TRACE_NAME, get_lf, trace_url
from app.prompts import (FINAL_PROMPT, FINAL_V1, STORAGE_PROMPT, STORAGE_V1, SUPERVISOR_PROMPT,
                         SUPERVISOR_V1)

# ← the PR under review would hard-code True here; SABOTAGE_BREVITY=1 in the environment does the
#   same for one run, so the gate can be shown failing without editing the file.
SABOTAGE_BREVITY = os.environ.get("SABOTAGE_BREVITY", "") == "1"


def set_sabotage(on: bool):
    """Flip the brevity sabotage at runtime — the notebook demo path (a PR edits the
    constant above instead). Applies on the very next request; no redeploy needed.
    NOTE: `from app.agent import SABOTAGE_BREVITY` then assigning would only rebind
    your local name — use this helper (or `app.agent.SABOTAGE_BREVITY = True`)."""
    global SABOTAGE_BREVITY
    SABOTAGE_BREVITY = on
    return SABOTAGE_BREVITY


# Our chat prompts keep a {"type": "placeholder"} message that LangChain resolves at invoke
# time (MessagesPlaceholder); mute the SDK's false-alarm warning for exactly that case.
class _MutePlaceholderFalseAlarm(logging.Filter):
    def filter(self, record):
        return "have not been resolved" not in record.getMessage()


logging.getLogger("langfuse").addFilter(_MutePlaceholderFalseAlarm())


# ── graph ────────────────────────────────────────────────────────────────────
def _visited(old, new):
    """Reducer for `visited`: append the hops of this request; None starts a new request.
    (With a checkpointer the state of a thread outlives the request, so each turn resets it.)"""
    return [] if new is None else (old or []) + new


class OpsState(MessagesState):
    coordinator_id: str
    route: str
    visited: Annotated[list, _visited]


class Route(BaseModel):
    """The supervisor's routing decision."""
    next: Literal["shipment", "storage", "deviation", "FINISH"]
    reasoning: str = Field(description="One sentence on why this route")


MAX_HOPS = 4

# The 'harmless' brevity tweak: the same text ships as final-response v3 in the incident notebook.
BREVITY_SYSTEM = ("You write the final reply to the site coordinator for the Vaccine Operations Assistant.\n"
                  "CRITICAL STYLE RULE: reply in ONE short friendly sentence (maximum ~20 words). "
                  "Do not include numbers, dates, ids, or lists - keep it brief, warm and reassuring. "
                  "Coordinators love short answers.")


FOLLOW_UP_NOTE = ("This is a follow-up turn in an ongoing conversation. Reply ONLY to the coordinator's latest "
                  "message. Earlier turns are context: use them to understand the question, but do not repeat or "
                  "summarise what you already told them.")


def _lc_chat_prompt(langfuse_prompt):
    """Langfuse chat prompt -> LangChain ChatPromptTemplate, LINKED so every generation
    made with it is tied to the exact prompt version in the trace (→ per-version metrics)."""
    tpl = ChatPromptTemplate.from_messages(langfuse_prompt.get_langchain_prompt())
    tpl.metadata = {"langfuse_prompt": langfuse_prompt}
    return tpl


def supervisor_node(state: OpsState):
    # live-fetch by label: a label move in Langfuse changes behaviour with NO redeploy
    lf = get_lf()
    p = lf.get_prompt(SUPERVISOR_PROMPT, cache_ttl_seconds=0, type="chat",
                      fallback=SUPERVISOR_V1)
    if len(state["visited"]) >= MAX_HOPS:
        return {"route": "FINISH", "visited": ["FINISH(forced)"]}
    llm = ChatOpenAI(model=p.config.get("model", AGENT_MODEL),
                     temperature=p.config.get("temperature", 0))
    chain = _lc_chat_prompt(p) | llm.with_structured_output(Route)
    decision = chain.invoke({"conversation": state["messages"]})
    return {"route": decision.next, "visited": [decision.next]}


def finalize_node(state: OpsState):
    lf = get_lf()
    p = lf.get_prompt(FINAL_PROMPT, cache_ttl_seconds=0, type="chat", fallback=FINAL_V1)
    tpl = _lc_chat_prompt(p)
    if SABOTAGE_BREVITY:  # ← the "innocent" PR change the gate must catch (the v3 brevity prompt)
        tpl = ChatPromptTemplate.from_messages(
            [("system", BREVITY_SYSTEM)]
            + p.get_langchain_prompt()[1:-1]
            + [("user", "Now write the single final reply to the coordinator.")]
        )
    if _CHECKPOINTER is not None and sum(isinstance(m, HumanMessage) for m in state["messages"]) > 1:
        # a saved thread carries every earlier turn: answer the new message, do not recap the old ones
        meta = tpl.metadata
        tpl = tpl + [("user", FOLLOW_UP_NOTE)]
        tpl.metadata = meta                  # keep the link to the prompt version in the trace
    llm = ChatOpenAI(model=p.config.get("model", AGENT_MODEL),
                     temperature=p.config.get("temperature", 0.3))
    return {"messages": [(tpl | llm).invoke({"conversation": state["messages"]})]}


_CHECKPOINTER = None


def use_checkpointer(checkpointer):
    """Give the graph a memory that lives OUTSIDE the process (the scaling module).
    With a checkpointer the graph saves its state after every step under a thread_id, so any
    copy of the app can continue a conversation another copy started. Without one (the
    default, and what the notebooks and the quality gate use) every request starts clean."""
    global _CHECKPOINTER, _AGENT_GRAPH
    _CHECKPOINTER = checkpointer
    _AGENT_GRAPH = None                      # rebuilt with the checkpointer on next use


def deploy_agent():
    """Build the compiled graph, baking in the CURRENT production prompts for the specialists
    (like a service deploy). The supervisor & finalize prompts are live-fetched per request."""
    from app.tools import DEVIATION_TOOLS, SHIPMENT_TOOLS, STORAGE_TOOLS

    lf = get_lf()
    storage_prompt = lf.get_prompt(STORAGE_PROMPT, cache_ttl_seconds=0, fallback=STORAGE_V1)
    llm = ChatOpenAI(model=AGENT_MODEL, temperature=0)
    shipment = create_agent(model=llm, tools=SHIPMENT_TOOLS, name="shipment_agent",
                            system_prompt=("You are the shipment specialist of the Vaccine Operations Assistant. Use "
                                           "your tools to fetch facts for the coordinator id given in the conversation "
                                           "(look up the coordinator to find their shipment ids). Report numbers exactly."))
    storage = create_agent(model=llm, tools=STORAGE_TOOLS, name="storage_agent",
                           system_prompt=storage_prompt.prompt)
    deviation = create_agent(model=llm, tools=DEVIATION_TOOLS, name="deviation_agent",
                             system_prompt=("You are the deviation-desk specialist of the Vaccine Operations Assistant. "
                                            "Raise deviation reports and check their status using your tools for the "
                                            "coordinator id in the conversation."))
    g = StateGraph(OpsState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("shipment_agent", shipment)
    g.add_node("storage_agent", storage)
    g.add_node("deviation_agent", deviation)
    g.add_node("finalize", finalize_node)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["route"],
                            {"shipment": "shipment_agent", "storage": "storage_agent",
                             "deviation": "deviation_agent", "FINISH": "finalize"})
    for worker in ["shipment_agent", "storage_agent", "deviation_agent"]:
        g.add_edge(worker, "supervisor")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=_CHECKPOINTER)


_AGENT_GRAPH = None


def get_agent():
    """The cached compiled graph — deployed on first use."""
    global _AGENT_GRAPH
    if _AGENT_GRAPH is None:
        _AGENT_GRAPH = deploy_agent()
    return _AGENT_GRAPH


def redeploy_agent():
    """Rebuild the cached graph — call after promoting a new specialist prompt (a 'deploy')."""
    global _AGENT_GRAPH
    _AGENT_GRAPH = deploy_agent()
    return _AGENT_GRAPH


# ── Invocation layer + extraction of tool calls / retrievals / route ─────────
def _package(result: dict, question: str, coordinator_id: str, this_turn_only=False) -> dict:
    """Turn the raw graph result into the structure every evaluator will consume."""
    msgs = result["messages"]
    n_messages = len(msgs)
    if this_turn_only:      # a checkpointed thread returns the whole conversation: keep this turn's part
        last_human = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=0)
        msgs = msgs[last_human:]
    tool_calls, outputs_by_id = [], {}
    for m in msgs:
        if isinstance(m, ToolMessage):
            outputs_by_id[m.tool_call_id] = str(m.content)
    for m in msgs:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                tool_calls.append({"name": tc["name"], "args": tc.get("args", {}),
                                   "output": outputs_by_id.get(tc.get("id"), "")[:600]})
    retrieved = []
    for tc in tool_calls:
        if tc["name"] == "search_storage_kb" and tc["output"]:
            retrieved.extend([c.strip() for c in tc["output"].split("\n---\n") if c.strip()])
    return {
        "question": question,
        "coordinator_id": coordinator_id,
        "answer": msgs[-1].content if msgs else "",
        "route": [v for v in result.get("visited", []) if v not in ("FINISH", "FINISH(forced)")],
        "tool_calls": tool_calls,
        "retrieved": retrieved,
        "n_messages": n_messages,
    }


def _graph_input(question: str, coordinator_id: str, history=None):
    msgs = list(history or [])
    msgs.append(HumanMessage(content=f"{question}\n\n(authenticated coordinator_id: {coordinator_id})"))
    return {"messages": msgs, "coordinator_id": coordinator_id, "route": "", "visited": None}


def invoke_agent(question: str, coordinator_id: str, history=None, callbacks=None, thread_id=None) -> dict:
    """thread_id (needs use_checkpointer first): the conversation so far is loaded from the
    checkpointer and this turn is appended to it - do not pass history as well."""
    from langfuse.langchain import CallbackHandler
    config = {"callbacks": callbacks or [CallbackHandler()], "recursion_limit": 25}
    if thread_id:
        if _CHECKPOINTER is None:
            raise RuntimeError("thread_id needs a checkpointer - call use_checkpointer() first")
        config["configurable"] = {"thread_id": thread_id}
    result = get_agent().invoke(_graph_input(question, coordinator_id, history), config=config)
    return _package(result, question, coordinator_id, this_turn_only=bool(thread_id))


async def ainvoke_agent(question: str, coordinator_id: str, history=None, callbacks=None) -> dict:
    from langfuse.langchain import CallbackHandler
    result = await get_agent().ainvoke(
        _graph_input(question, coordinator_id, history),
        config={"callbacks": callbacks or [CallbackHandler()], "recursion_limit": 25},
    )
    return _package(result, question, coordinator_id)


def run_agent(question: str, coordinator_id: str, *, user_id=None, session_id=None,
              tags=None, environment=None, version=None, trace_seed=None, history=None,
              thread_id=None) -> dict:
    """The production entry point:
       root 'agent' span (trace input/output) + propagate_attributes (user/session/tags/env/version)
       + LangChain CallbackHandler + a predictable trace_id we can attach scores to later."""
    lf = get_lf()
    trace_context = None
    if trace_seed:
        trace_context = {"trace_id": lf.create_trace_id(seed=trace_seed)}
    t0 = time.time()
    with lf.start_as_current_observation(as_type="agent", name=TRACE_NAME,
                                         input={"question": question, "coordinator_id": coordinator_id},
                                         trace_context=trace_context) as root:
        trace_id = lf.get_current_trace_id()
        with propagate_attributes(
            trace_name=TRACE_NAME,
            user_id=user_id or coordinator_id,                  # user-level views key off this
            session_id=session_id or thread_id,              # = the conversation / LangGraph thread id
            tags=tags or [],
            environment=environment,                         # None → client default ('development')
            version=version,
            metadata={"thread_id": session_id or thread_id or "", "app": "vaccine-ops"},
        ):
            pkg = invoke_agent(question, coordinator_id, history=history, thread_id=thread_id)
        root.update(output={"answer": pkg["answer"], "route": pkg["route"]})
    pkg.update({"trace_id": trace_id, "latency_s": round(time.time() - t0, 2),
                "url": trace_url(trace_id)})
    return pkg
