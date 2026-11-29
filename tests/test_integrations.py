"""Tests simulés des intégrations annoncées : smolagents et LangChain / LangGraph.
Aucune clé API, aucun appel réseau — comme toute la suite.
"""

import pytest

from ideal_ai import IdealSmolagentsWrapper, IdealUniversalLLMConnector


class StubConnector:
    def __init__(self, text="Bern"):
        self.text = text

    def invoke(self, provider, model_id, messages, **kwargs):
        return {"text": self.text, "raw": {"stub": True}}


class FailingConnector:
    def invoke(self, provider, model_id, messages, **kwargs):
        raise RuntimeError("boom")


# --- Smolagents ---

def test_smolagents_wrapper_returns_chat_message():
    wrapper = IdealSmolagentsWrapper(StubConnector(), provider="openai", model_id="gpt-4o")
    message = wrapper.chat([{"role": "user", "content": "Capitale ?"}])
    assert message.role == "assistant"
    assert message.content == "Bern"
    assert wrapper.last_input_token_count == 0
    assert wrapper.last_output_token_count == 0


def test_smolagents_wrapper_extracts_list_format():
    wrapper = IdealSmolagentsWrapper(
        StubConnector(text="[{'type': 'text', 'text': 'Hello'}]"), provider="openai", model_id="gpt-4o"
    )
    message = wrapper.chat([{"role": "user", "content": "Hi"}])
    assert message.content == "Hello"


def test_smolagents_wrapper_error_path():
    wrapper = IdealSmolagentsWrapper(FailingConnector(), provider="openai", model_id="gpt-4o")
    message = wrapper.chat([{"role": "user", "content": "Hi"}])
    assert "Connector Error" in message.content


# --- LangChain / LangGraph (simulated) ---

def make_fake_connector():
    base = IdealUniversalLLMConnector()
    seen_payloads = []

    def fake_formatter(**context):
        payload = {"model": "fake", "messages": context.get("messages")}
        seen_payloads.append(payload)
        return payload

    def fake_caller(payload, **context):
        return {"choices": [{"message": {"content": "Berne."}}]}

    family = {
        "formatter": fake_formatter,
        "caller": fake_caller,
        "parser": base._parse_openai_style,
    }
    connector = IdealUniversalLLMConnector(
        custom_families={"fake_text": family},
        custom_models={"acme:chat": {"families": {"text": "fake_text"}}},
    )
    return connector, seen_payloads


def test_langchain_messages_reach_payload():
    langchain_core = pytest.importorskip("langchain_core")
    from langchain_core.messages import HumanMessage, SystemMessage

    connector, seen_payloads = make_fake_connector()
    result = connector.invoke(
        "acme",
        "chat",
        [SystemMessage(content="Un mot."), HumanMessage(content="Capitale ?")],
    )
    assert result["text"] == "Berne."
    assert seen_payloads[-1]["messages"] == [
        {"role": "system", "content": "Un mot."},
        {"role": "user", "content": "Capitale ?"},
    ]


def test_langgraph_node_calls_connector():
    pytest.importorskip("langgraph")
    from langgraph.graph import StateGraph

    connector, _ = make_fake_connector()

    def chatbot_node(state):
        response = connector.invoke("acme", "chat", state["messages"])
        return {"messages": state["messages"] + [response["text"]]}

    workflow = StateGraph(dict)
    workflow.add_node("chatbot", chatbot_node)
    workflow.set_entry_point("chatbot")
    workflow.set_finish_point("chatbot")
    app = workflow.compile()

    result = app.invoke({"messages": [{"role": "user", "content": "Capitale ?"}]})
    assert result["messages"][-1] == "Berne."
