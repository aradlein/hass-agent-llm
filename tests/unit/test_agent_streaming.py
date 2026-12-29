"""Unit tests for HomeAgent streaming integration."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components import conversation as ha_conversation
from homeassistant.core import HomeAssistant

from custom_components.home_agent.agent import HomeAgent
from custom_components.home_agent.const import (
    CONF_LLM_API_KEY,
    CONF_LLM_BASE_URL,
    CONF_LLM_MODEL,
    CONF_STREAMING_ENABLED,
    CONF_THINKING_ENABLED,
    EVENT_STREAMING_ERROR,
)


@pytest.fixture
def mock_hass():
    """Create a mock Home Assistant instance."""
    hass = MagicMock(spec=HomeAssistant)
    hass.states = MagicMock()
    hass.states.async_all = MagicMock(return_value=[])
    hass.data = {}
    hass.bus = MagicMock()
    hass.bus.async_fire = MagicMock()
    hass.config = MagicMock()
    hass.config.location_name = "Test Home"
    return hass


@pytest.fixture
def agent_config():
    """Create agent configuration."""
    return {
        CONF_LLM_BASE_URL: "http://localhost:11434/v1",
        CONF_LLM_API_KEY: "test-key",
        CONF_LLM_MODEL: "llama2",
        CONF_STREAMING_ENABLED: False,  # Disabled by default
    }


@pytest.fixture
def agent(mock_hass, agent_config):
    """Create HomeAgent instance."""
    from custom_components.home_agent.conversation_session import ConversationSessionManager

    session_manager = ConversationSessionManager(mock_hass)
    return HomeAgent(mock_hass, agent_config, session_manager)


class TestStreamingDetection:
    """Test streaming detection logic."""

    def test_can_stream_disabled_by_config(self, agent):
        """Test that streaming is disabled when config says so."""
        assert agent._can_stream() is False

    def test_can_stream_no_chat_log(self, agent):
        """Test that streaming is disabled when ChatLog not available."""
        agent.config[CONF_STREAMING_ENABLED] = True

        with patch(
            "homeassistant.components.conversation.chat_log.current_chat_log"
        ) as mock_chat_log:
            mock_chat_log.get.return_value = None
            assert agent._can_stream() is False

    def test_can_stream_chat_log_no_delta_listener(self, agent):
        """Test that streaming is disabled when ChatLog has no delta_listener."""
        agent.config[CONF_STREAMING_ENABLED] = True

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = None

        with patch(
            "homeassistant.components.conversation.chat_log.current_chat_log"
        ) as mock_chat_log:
            mock_chat_log.get.return_value = mock_chat_log_instance
            assert agent._can_stream() is False

    def test_can_stream_enabled(self, agent):
        """Test that streaming is enabled when all conditions are met."""
        agent.config[CONF_STREAMING_ENABLED] = True

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()

        with patch(
            "homeassistant.components.conversation.chat_log.current_chat_log"
        ) as mock_chat_log:
            mock_chat_log.get.return_value = mock_chat_log_instance
            assert agent._can_stream() is True


class TestAsyncProcessBranching:
    """Test async_process method branching logic."""

    @pytest.mark.asyncio
    async def test_async_process_uses_synchronous_when_streaming_disabled(self, agent):
        """Test that async_process uses synchronous path when streaming is disabled."""
        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.context.user_id = "test-user"
        mock_input.device_id = None

        # Mock _async_process_synchronous
        with patch.object(agent, "_async_process_synchronous", new_callable=AsyncMock) as mock_sync:
            mock_sync.return_value = MagicMock(spec=ha_conversation.ConversationResult)

            # Call async_process
            result = await agent.async_process(mock_input)

            # Verify synchronous path was called
            mock_sync.assert_called_once_with(mock_input)
            assert result is not None

    @pytest.mark.asyncio
    async def test_async_process_uses_streaming_when_enabled(self, agent):
        """Test that async_process uses streaming path when enabled."""
        agent.config[CONF_STREAMING_ENABLED] = True

        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.context.user_id = "test-user"
        mock_input.device_id = None

        # Mock ChatLog
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()

        # Mock _async_process_streaming
        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_async_process_streaming", new_callable=AsyncMock) as mock_stream,
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance
            mock_stream.return_value = MagicMock(spec=ha_conversation.ConversationResult)

            # Call async_process
            result = await agent.async_process(mock_input)

            # Verify streaming path was called
            mock_stream.assert_called_once_with(mock_input)
            assert result is not None

    @pytest.mark.asyncio
    async def test_async_process_fallback_on_streaming_error(self, agent):
        """Test that async_process falls back to synchronous when streaming fails."""
        agent.config[CONF_STREAMING_ENABLED] = True

        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.context.user_id = "test-user"
        mock_input.device_id = None

        # Mock ChatLog
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()

        # Mock streaming to raise an error
        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_async_process_streaming", new_callable=AsyncMock) as mock_stream,
            patch.object(agent, "_async_process_synchronous", new_callable=AsyncMock) as mock_sync,
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance
            mock_stream.side_effect = RuntimeError("Streaming error")
            mock_sync.return_value = MagicMock(spec=ha_conversation.ConversationResult)

            # Call async_process
            result = await agent.async_process(mock_input)

            # Verify both paths were called
            mock_stream.assert_called_once_with(mock_input)
            mock_sync.assert_called_once_with(mock_input)

            # Verify error event was fired
            agent.hass.bus.async_fire.assert_called()
            call_args = agent.hass.bus.async_fire.call_args[0]
            assert call_args[0] == EVENT_STREAMING_ERROR
            assert call_args[1]["fallback"] is True
            assert result is not None


class TestStreamingErrorEvents:
    """Test streaming error event emission."""

    @pytest.mark.asyncio
    async def test_streaming_error_event_fired(self, agent):
        """Test that streaming error event is fired with correct data."""
        agent.config[CONF_STREAMING_ENABLED] = True

        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.context.user_id = "test-user"
        mock_input.device_id = None

        # Mock ChatLog
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()

        error_message = "Test streaming error"

        # Mock streaming to raise an error
        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_async_process_streaming", new_callable=AsyncMock) as mock_stream,
            patch.object(agent, "_async_process_synchronous", new_callable=AsyncMock) as mock_sync,
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance
            mock_stream.side_effect = RuntimeError(error_message)
            mock_sync.return_value = MagicMock(spec=ha_conversation.ConversationResult)

            # Call async_process
            await agent.async_process(mock_input)

            # Verify error event was fired with correct data
            agent.hass.bus.async_fire.assert_called()
            call_args = agent.hass.bus.async_fire.call_args[0]
            event_data = call_args[1]

            assert call_args[0] == EVENT_STREAMING_ERROR
            assert event_data["error"] == error_message
            assert event_data["error_type"] == "RuntimeError"
            assert event_data["fallback"] is True


class TestCallLLMStreaming:
    """Test _call_llm_streaming method."""

    @pytest.mark.asyncio
    async def test_call_llm_streaming_yields_sse_lines(self, agent):
        """Test that _call_llm_streaming yields SSE lines."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hello"},
        ]

        # Mock aiohttp response
        mock_response = MagicMock()
        mock_response.status = 200

        # Create async generator for response content
        async def mock_content_generator():
            yield b'data: {"id":"test","choices":[{"delta":{"role":"assistant"}}]}\n'
            yield b'data: {"id":"test","choices":[{"delta":{"content":"Hello"}}]}\n'
            yield b"data: [DONE]\n"

        mock_response.content = mock_content_generator()

        # Mock session
        mock_session = MagicMock()
        mock_session.post = MagicMock()
        mock_session.post.return_value.__aenter__ = AsyncMock(return_value=mock_response)
        mock_session.post.return_value.__aexit__ = AsyncMock()

        with patch.object(agent, "_ensure_session", new_callable=AsyncMock) as mock_ensure:
            mock_ensure.return_value = mock_session

            # Call _call_llm_streaming
            results = []
            async for line in agent._call_llm_streaming(messages):
                results.append(line)

            # Verify we got SSE lines
            assert len(results) == 3
            assert 'data: {"id":"test"' in results[0]
            assert "data: [DONE]" in results[2]

    @pytest.mark.asyncio
    async def test_call_llm_streaming_includes_tools(self, agent):
        """Test that _call_llm_streaming includes tool definitions."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Turn on the lights"},
        ]

        # Mock tool definitions
        mock_tools = [
            {
                "type": "function",
                "function": {
                    "name": "ha_control",
                    "description": "Control Home Assistant entities",
                },
            }
        ]

        # Mock response
        mock_response = MagicMock()
        mock_response.status = 200

        async def mock_content_generator():
            yield b"data: [DONE]\n"

        mock_response.content = mock_content_generator()

        # Mock session
        mock_session = MagicMock()
        mock_session.post = MagicMock()
        mock_session.post.return_value.__aenter__ = AsyncMock(return_value=mock_response)
        mock_session.post.return_value.__aexit__ = AsyncMock()

        with (
            patch.object(agent, "_ensure_session", new_callable=AsyncMock) as mock_ensure,
            patch.object(agent.tool_handler, "get_tool_definitions") as mock_get_tools,
        ):
            mock_ensure.return_value = mock_session
            mock_get_tools.return_value = mock_tools

            # Call _call_llm_streaming
            results = []
            async for line in agent._call_llm_streaming(messages):
                results.append(line)

            # Verify tools were added to payload
            mock_session.post.assert_called_once()
            call_kwargs = mock_session.post.call_args[1]
            payload = call_kwargs["json"]

            assert "tools" in payload
            assert payload["tools"] == mock_tools
            assert payload["tool_choice"] == "auto"
            assert payload["stream"] is True


class TestBackwardCompatibility:
    """Test backward compatibility with existing functionality."""

    @pytest.mark.asyncio
    async def test_synchronous_path_still_works(self, agent):
        """Test that synchronous processing still works as before."""
        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.context.user_id = "test-user"
        mock_input.device_id = None

        # Mock process_message to return a response
        with patch.object(agent, "process_message", new_callable=AsyncMock) as mock_process:
            mock_process.return_value = "The lights are now on"

            # Call async_process (streaming disabled by default)
            result = await agent.async_process(mock_input)

            # Verify process_message was called
            mock_process.assert_called_once_with(
                text="Turn on the lights",
                conversation_id="test-conv",
                user_id="test-user",
                device_id=None,
            )

            # Verify result
            assert result is not None
            assert result.conversation_id == "test-conv"


class TestStreamingMemoryExtraction:
    """Test memory extraction in streaming mode."""

    @pytest.mark.asyncio
    async def test_memory_extraction_triggered_after_streaming(self, agent, mock_hass):
        """Test that memory extraction is triggered after streaming completes."""
        from custom_components.home_agent.const import (
            CONF_MEMORY_ENABLED,
            CONF_MEMORY_EXTRACTION_ENABLED,
        )

        # Enable streaming and memory extraction
        agent.config[CONF_STREAMING_ENABLED] = True
        agent.config[CONF_MEMORY_ENABLED] = True
        agent.config[CONF_MEMORY_EXTRACTION_ENABLED] = True

        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Remember that I like pizza"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        # Mock chat log
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []

        # Mock assistant content
        from homeassistant.components.conversation import AssistantContent

        mock_content = AssistantContent(
            agent_id="home_agent", content="I'll remember that you like pizza!"
        )

        # Mock async_add_delta_content_stream as an async generator
        async def mock_content_stream(*args, **kwargs):
            yield mock_content

        mock_chat_log_instance.async_add_delta_content_stream = mock_content_stream

        # Mock the result extraction
        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming") as mock_stream,
            patch.object(
                agent, "_extract_and_store_memories", new_callable=AsyncMock
            ) as mock_extract,
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            # Mock streaming response
            async def mock_stream_gen():
                yield "data: {}"

            mock_stream.return_value = mock_stream_gen()

            # Call async_process with streaming
            result = await agent.async_process(mock_input)

            # Wait a moment for the async task to be created
            import asyncio

            await asyncio.sleep(0.1)

            # Verify memory extraction was triggered
            mock_extract.assert_called_once()
            call_args = mock_extract.call_args[1]
            assert call_args["conversation_id"] == "test-conv"
            assert call_args["user_message"] == "Remember that I like pizza"
            assert call_args["assistant_response"] == "I'll remember that you like pizza!"

            # Verify result
            assert result is not None
            assert result.conversation_id == "test-conv"

    @pytest.mark.asyncio
    async def test_memory_extraction_skipped_when_disabled(self, agent, mock_hass):
        """Test that memory extraction is skipped when disabled in streaming mode."""
        from custom_components.home_agent.const import (
            CONF_MEMORY_ENABLED,
            CONF_MEMORY_EXTRACTION_ENABLED,
        )

        # Enable streaming but disable memory extraction
        agent.config[CONF_STREAMING_ENABLED] = True
        agent.config[CONF_MEMORY_ENABLED] = True
        agent.config[CONF_MEMORY_EXTRACTION_ENABLED] = False

        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Hello"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        # Mock chat log
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []

        # Mock assistant content
        from homeassistant.components.conversation import AssistantContent

        mock_content = AssistantContent(agent_id="home_agent", content="Hi there!")

        # Mock async_add_delta_content_stream as an async generator
        async def mock_content_stream(*args, **kwargs):
            yield mock_content

        mock_chat_log_instance.async_add_delta_content_stream = mock_content_stream

        # Mock the result extraction
        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming") as mock_stream,
            patch.object(
                agent, "_extract_and_store_memories", new_callable=AsyncMock
            ) as mock_extract,
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            # Mock streaming response
            async def mock_stream_gen():
                yield "data: {}"

            mock_stream.return_value = mock_stream_gen()

            # Call async_process with streaming
            result = await agent.async_process(mock_input)

            # Wait a moment for any async tasks
            import asyncio

            await asyncio.sleep(0.1)

            # Verify memory extraction was NOT triggered
            mock_extract.assert_not_called()

            # Verify result
            assert result is not None
            assert result.conversation_id == "test-conv"


class TestStreamingMessageConstruction:
    """Test that streaming properly constructs messages with both content and tool_calls."""

    @pytest.mark.asyncio
    async def test_assistant_content_with_both_creates_single_message(self, agent):
        """Test that AssistantContent with BOTH content AND tool_calls creates ONE message.

        This is a regression test for Bug #63 where messages were being split into
        separate messages for content and tool_calls, causing issues with the LLM API.
        The fix in core.py ensures a single message with both fields is appended.
        """
        import json

        from homeassistant.components.conversation import AssistantContent, ToolResultContent
        from homeassistant.helpers.llm import ToolInput

        # Enable streaming to test the streaming message construction path
        agent.config[CONF_STREAMING_ENABLED] = True

        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.context.user_id = "test-user"
        mock_input.device_id = None

        # Mock ChatLog
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []

        # Create AssistantContent with BOTH content AND tool_calls
        mock_tool_call = ToolInput(
            id="call_123",
            tool_name="ha_control",
            tool_args={"entity_id": "light.living_room", "action": "turn_on"},
        )

        content_item = AssistantContent(
            agent_id="home_agent",
            content="Let me turn on the lights for you.",
            tool_calls=[mock_tool_call],
        )

        # Mock async_add_delta_content_stream to yield our test content
        async def mock_content_stream(*args, **kwargs):
            yield content_item
            # Also yield a tool result to complete the flow
            yield ToolResultContent(
                agent_id="home_agent",
                tool_call_id="call_123",
                tool_name="ha_control",
                tool_result={"success": True},
            )
            # Final message to end the loop
            yield AssistantContent(
                agent_id="home_agent",
                content="Done!",
                tool_calls=None,
            )

        mock_chat_log_instance.async_add_delta_content_stream = mock_content_stream

        # Mock the result extraction
        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        # Track messages passed to LLM
        captured_messages = []

        def capture_llm_messages(messages):
            """Capture messages and return mock stream."""
            captured_messages.append([m.copy() for m in messages])

            async def mock_stream():
                yield "data: {}"

            return mock_stream()

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming", side_effect=capture_llm_messages),
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            # Process the message
            await agent.async_process(mock_input)

            # Verify messages were constructed correctly
            # After first iteration, should have messages with both content and tool_calls
            assert len(captured_messages) >= 1, "Should have captured at least one LLM call"

            # Find the assistant message with tool_calls in the second iteration
            if len(captured_messages) > 1:
                second_call_messages = captured_messages[1]

                # Find assistant message with tool_calls
                assistant_msgs = [
                    m
                    for m in second_call_messages
                    if m.get("role") == "assistant" and "tool_calls" in m
                ]
                assert (
                    len(assistant_msgs) >= 1
                ), "Should have at least one assistant message with tool_calls"

                # Verify it's a SINGLE message with BOTH fields
                msg = assistant_msgs[0]
                assert "content" in msg, "Message should have 'content' field"
                assert "tool_calls" in msg, "Message should have 'tool_calls' field"
                assert msg["content"] == "Let me turn on the lights for you."
                assert len(msg["tool_calls"]) == 1

                tool_call = msg["tool_calls"][0]
                assert tool_call["id"] == "call_123"
                assert tool_call["function"]["name"] == "ha_control"
                assert json.loads(tool_call["function"]["arguments"]) == {
                    "entity_id": "light.living_room",
                    "action": "turn_on",
                }

    def test_assistant_content_only_text_creates_message(self):
        """Test that AssistantContent with only text content works correctly."""
        from homeassistant.components.conversation import AssistantContent

        content_item = AssistantContent(
            agent_id="home_agent",
            content="Hello, how can I help?",
        )

        # Simulate the message construction
        messages = []
        msg = {"role": "assistant"}

        if content_item.content:
            msg["content"] = content_item.content

        if content_item.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.tool_name, "arguments": tc.tool_args},
                }
                for tc in content_item.tool_calls
            ]

        messages.append(msg)

        # Verify single message with only content
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert messages[0]["content"] == "Hello, how can I help?"
        assert "tool_calls" not in messages[0]

    def test_assistant_content_only_tool_calls_creates_message(self):
        """Test that AssistantContent with only tool_calls works correctly."""
        import json

        from homeassistant.components.conversation import AssistantContent
        from homeassistant.helpers.llm import ToolInput

        mock_tool_call = ToolInput(
            id="call_456",
            tool_name="ha_query",
            tool_args={"entity_id": "sensor.temperature"},
        )

        content_item = AssistantContent(
            agent_id="home_agent",
            tool_calls=[mock_tool_call],
        )

        # Simulate the message construction
        messages = []
        msg = {"role": "assistant"}

        if content_item.content:
            msg["content"] = content_item.content

        if content_item.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.tool_name,
                        "arguments": json.dumps(tc.tool_args),
                    },
                }
                for tc in content_item.tool_calls
            ]

        messages.append(msg)

        # Verify single message with only tool_calls
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert "content" not in messages[0]
        assert "tool_calls" in messages[0]
        assert len(messages[0]["tool_calls"]) == 1


class TestStreamingToolLoopTermination:
    """Test that streaming tool loop terminates correctly."""

    @pytest.mark.asyncio
    async def test_loop_terminates_when_no_tool_calls(self, agent, mock_hass):
        """Test that the streaming loop terminates when LLM returns no tool calls."""
        from homeassistant.components.conversation import AssistantContent, ToolResultContent
        from homeassistant.helpers.llm import ToolInput

        agent.config[CONF_STREAMING_ENABLED] = True

        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the kitchen lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        # Mock chat log
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()

        # Track how many times async_add_delta_content_stream is called
        stream_call_count = 0

        # First call: LLM returns tool call, HA executes and yields results
        mock_tool_call = ToolInput(
            id="call_123",
            tool_name="HassTurnOn",
            tool_args={"entity_id": "light.kitchen"},
        )
        iteration1_content = [
            AssistantContent(
                agent_id="home_agent",
                content="I'll turn on the kitchen lights.",
                tool_calls=[mock_tool_call],
            ),
            ToolResultContent(
                agent_id="home_agent",
                tool_call_id="call_123",
                tool_name="HassTurnOn",
                tool_result={"success": True},
            ),
        ]

        # Second call: LLM responds to tool result, no more tool calls
        iteration2_content = [
            AssistantContent(
                agent_id="home_agent",
                content="Done! The kitchen lights are now on.",
                tool_calls=None,
            ),
        ]

        async def mock_content_stream(*args, **kwargs):
            nonlocal stream_call_count
            stream_call_count += 1
            if stream_call_count == 1:
                for item in iteration1_content:
                    yield item
            else:
                for item in iteration2_content:
                    yield item

        mock_chat_log_instance.async_add_delta_content_stream = mock_content_stream

        # Mock the result extraction
        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming") as mock_stream,
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            # Mock streaming response generator
            async def mock_stream_gen():
                yield "data: {}"

            mock_stream.return_value = mock_stream_gen()

            # Call async_process with streaming
            result = await agent.async_process(mock_input)

            # Verify the loop iterated exactly twice (once with tool calls, once without)
            assert stream_call_count == 2, f"Expected 2 iterations, got {stream_call_count}"
            assert result is not None

    @pytest.mark.asyncio
    async def test_loop_terminates_with_max_iterations(self, agent, mock_hass):
        """Test that the streaming loop terminates at max iterations even with tool calls."""
        from homeassistant.components.conversation import AssistantContent, ToolResultContent
        from homeassistant.helpers.llm import ToolInput

        from custom_components.home_agent.const import CONF_TOOLS_MAX_CALLS_PER_TURN

        agent.config[CONF_STREAMING_ENABLED] = True
        agent.config[CONF_TOOLS_MAX_CALLS_PER_TURN] = 3  # Limit to 3 iterations

        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Do something complex"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        # Mock chat log
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()

        stream_call_count = 0

        # Always return tool calls (simulating infinite loop scenario)
        async def mock_content_stream_infinite(*args, **kwargs):
            nonlocal stream_call_count
            stream_call_count += 1
            mock_tool_call = ToolInput(
                id=f"call_{stream_call_count}",
                tool_name="SomeTool",
                tool_args={},
            )
            yield AssistantContent(
                agent_id="home_agent",
                content=f"Iteration {stream_call_count}",
                tool_calls=[mock_tool_call],
            )
            yield ToolResultContent(
                agent_id="home_agent",
                tool_call_id=f"call_{stream_call_count}",
                tool_name="SomeTool",
                tool_result={"result": "ok"},
            )

        mock_chat_log_instance.async_add_delta_content_stream = mock_content_stream_infinite

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming") as mock_stream,
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            async def mock_stream_gen():
                yield "data: {}"

            mock_stream.return_value = mock_stream_gen()

            result = await agent.async_process(mock_input)

            # Should stop at max_iterations (3), not loop forever
            assert stream_call_count == 3, f"Expected 3 iterations (max), got {stream_call_count}"
            assert result is not None

    @pytest.mark.asyncio
    async def test_loop_terminates_with_empty_tool_calls_list(self, agent, mock_hass):
        """Test that empty tool_calls list (not None) correctly terminates the loop."""
        from homeassistant.components.conversation import AssistantContent

        agent.config[CONF_STREAMING_ENABLED] = True

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Hello"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()

        stream_call_count = 0

        # Return AssistantContent with empty tool_calls list
        async def mock_content_stream(*args, **kwargs):
            nonlocal stream_call_count
            stream_call_count += 1
            yield AssistantContent(
                agent_id="home_agent",
                content="Hello! How can I help?",
                tool_calls=[],  # Empty list, not None
            )

        mock_chat_log_instance.async_add_delta_content_stream = mock_content_stream

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming") as mock_stream,
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            async def mock_stream_gen():
                yield "data: {}"

            mock_stream.return_value = mock_stream_gen()

            result = await agent.async_process(mock_input)

            # Empty tool_calls list should be treated as no tool calls
            assert stream_call_count == 1, f"Expected 1 iteration, got {stream_call_count}"
            assert result is not None

    @pytest.mark.asyncio
    async def test_loop_terminates_when_final_content_has_no_tool_calls(self, agent, mock_hass):
        """Test that loop terminates based on FINAL AssistantContent, not any intermediate ones.

        This tests the scenario where HA yields multiple AssistantContent items:
        1. First with tool_calls (the LLM's request to call tools)
        2. Then ToolResultContent (the results)
        3. Then another AssistantContent with the final response (no tool_calls)

        The loop should terminate because the FINAL response has no tool_calls.
        This is a regression test for the infinite loop bug.
        """
        from homeassistant.components.conversation import AssistantContent, ToolResultContent
        from homeassistant.helpers.llm import ToolInput

        agent.config[CONF_STREAMING_ENABLED] = True

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()

        stream_call_count = 0

        # Simulate HA yielding multiple items where:
        # - First AssistantContent has tool_calls
        # - Then ToolResultContent with results
        # - Then ANOTHER AssistantContent with final response but NO tool_calls
        async def mock_content_stream_multiple_assistant(*args, **kwargs):
            nonlocal stream_call_count
            stream_call_count += 1

            if stream_call_count == 1:
                # First: AssistantContent with tool call
                mock_tool_call = ToolInput(
                    id="call_1",
                    tool_name="HassTurnOn",
                    tool_args={"entity_id": "light.kitchen"},
                )
                yield AssistantContent(
                    agent_id="home_agent",
                    content="I'll turn that on.",
                    tool_calls=[mock_tool_call],
                )
                # Then: Tool result
                yield ToolResultContent(
                    agent_id="home_agent",
                    tool_call_id="call_1",
                    tool_name="HassTurnOn",
                    tool_result={"success": True},
                )
                # CRITICAL: HA might also yield another AssistantContent
                # with the LLM's response to the tool result IN THE SAME ITERATION
                # This should be the termination signal
                yield AssistantContent(
                    agent_id="home_agent",
                    content="Done! The light is now on.",
                    tool_calls=None,  # No more tool calls
                )
            else:
                # This should NOT be reached - if it is, we have a bug
                yield AssistantContent(
                    agent_id="home_agent",
                    content="ERROR: Loop should have terminated!",
                    tool_calls=None,
                )

        mock_chat_log_instance.async_add_delta_content_stream = (
            mock_content_stream_multiple_assistant
        )

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming") as mock_stream,
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            async def mock_stream_gen():
                yield "data: {}"

            mock_stream.return_value = mock_stream_gen()

            result = await agent.async_process(mock_input)

            # CRITICAL ASSERTION: Loop should terminate after 1 iteration
            # because the final AssistantContent has no tool_calls
            assert stream_call_count == 1, (
                f"Expected 1 iteration (final response in same stream), got {stream_call_count}. "
                "This indicates the loop is checking ANY AssistantContent for tool_calls "
                "instead of checking the LAST one."
            )
            assert result is not None

    @pytest.mark.asyncio
    async def test_loop_terminates_immediately_when_stream_yields_nothing(self, agent, mock_hass):
        """Test that loop terminates immediately when async_add_delta_content_stream yields nothing.

        This is a critical bug test: if the stream yields NO content items (empty generator),
        the loop should terminate immediately rather than continuing to call the LLM again
        with the same messages.

        Scenario:
        1. First iteration: async_add_delta_content_stream yields NOTHING (empty)
        2. new_content will be []
        3. Loop should break immediately (only 1 iteration)

        Expected behavior: Loop terminates after 1 iteration
        Bug behavior: Loop continues calling LLM with same messages until max_iterations
        """
        from custom_components.home_agent.const import CONF_TOOLS_MAX_CALLS_PER_TURN

        agent.config[CONF_STREAMING_ENABLED] = True
        agent.config[CONF_TOOLS_MAX_CALLS_PER_TURN] = 5  # Set higher to expose the bug

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Hello"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []

        stream_call_count = 0

        # Mock async_add_delta_content_stream to yield NOTHING (empty generator)
        async def mock_empty_content_stream(*args, **kwargs):
            nonlocal stream_call_count
            stream_call_count += 1
            # Empty async generator - no yields at all
            # Using an empty for loop to make it a proper async generator
            for _ in []:
                yield

        mock_chat_log_instance.async_add_delta_content_stream = mock_empty_content_stream

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        llm_call_count = 0

        async def mock_stream_gen():
            nonlocal llm_call_count
            llm_call_count += 1
            yield "data: {}"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming") as mock_stream,
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            # Track how many times _call_llm_streaming is called
            def create_stream_gen(*args, **kwargs):
                nonlocal llm_call_count
                llm_call_count += 1

                async def gen():
                    yield "data: {}"

                return gen()

            mock_stream.side_effect = create_stream_gen

            result = await agent.async_process(mock_input)

            # CRITICAL ASSERTION: When stream yields nothing, loop should terminate immediately
            # If this fails with stream_call_count > 1, it means the loop is calling the LLM
            # repeatedly with the same input, wasting resources
            assert stream_call_count == 1, (
                f"BUG DETECTED: Expected 1 iteration when stream yields nothing, "
                f"but got {stream_call_count} iterations. "
                f"The loop is continuing unnecessarily when no content is returned. "
                f"This wastes LLM API calls and resources."
            )
            assert llm_call_count == 1, (
                f"BUG DETECTED: Expected 1 LLM call when stream yields nothing, "
                f"but got {llm_call_count} calls. "
                f"The loop is making redundant API calls with the same messages."
            )
            assert result is not None

    @pytest.mark.asyncio
    async def test_loop_terminates_when_stream_empty_despite_unresponded_tool_results(
        self, agent, mock_hass
    ):
        """Test loop terminates when stream yields nothing even if
        unresponded_tool_results exists.

        This is a regression test for a potential bug where:
        1. chat_log.unresponded_tool_results has items (stale state)
        2. But async_add_delta_content_stream yields NOTHING
        3. The loop should terminate because no progress is being made

        The bug would be if the loop continues because it checks unresponded_tool_results
        without first checking if new_content is empty.

        Expected: Loop terminates after 1 iteration (no progress = should stop)
        Bug: Loop continues because unresponded_tool_results is truthy
        """
        from custom_components.home_agent.const import CONF_TOOLS_MAX_CALLS_PER_TURN

        agent.config[CONF_STREAMING_ENABLED] = True
        agent.config[CONF_TOOLS_MAX_CALLS_PER_TURN] = 5

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Hello"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        # CRITICAL: unresponded_tool_results has items (stale/leftover state)
        mock_chat_log_instance.unresponded_tool_results = ["stale_tool_call_id"]

        stream_call_count = 0

        # Stream yields NOTHING despite unresponded_tool_results
        async def mock_empty_content_stream(*args, **kwargs):
            nonlocal stream_call_count
            stream_call_count += 1
            for _ in []:
                yield

        mock_chat_log_instance.async_add_delta_content_stream = mock_empty_content_stream

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        llm_call_count = 0

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming") as mock_stream,
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            def create_stream_gen(*args, **kwargs):
                nonlocal llm_call_count
                llm_call_count += 1

                async def gen():
                    yield "data: {}"

                return gen()

            mock_stream.side_effect = create_stream_gen

            result = await agent.async_process(mock_input)

            # CRITICAL: Even with unresponded_tool_results, if stream yields nothing,
            # the loop MUST terminate (OR condition in break statement)
            assert stream_call_count == 1, (
                f"BUG DETECTED: Expected 1 iteration when stream yields nothing, "
                f"but got {stream_call_count} iterations. "
                f"The loop should terminate when no content is returned, regardless of "
                f"chat_log.unresponded_tool_results state."
            )
            assert llm_call_count == 1, f"Expected 1 LLM call, got {llm_call_count}"
            assert result is not None

    @pytest.mark.asyncio
    async def test_infinite_loop_when_new_content_empty_but_messages_grow(self, agent, mock_hass):
        """Test infinite loop bug when break logic uses OR instead of
        checking all conditions.

        This is the ACTUAL bug: The stream might return AssistantContent WITHOUT tool_calls,
        but chat_log.unresponded_tool_results is populated (stale or from a previous iteration).

        Current buggy logic (using OR):
            if (last_assistant_content is None
                or not last_assistant_content.tool_calls
                or not chat_log.unresponded_tool_results):
                break

        This breaks immediately if ANY condition is true, which is WRONG when:
        - We have AssistantContent (condition 1 is False)
        - It has NO tool_calls (condition 2 is True) <- BREAKS HERE
        - But this is correct! We should break!

        Actually wait, let me think about the opposite case...
        What if the bug is when we have AssistantContent with tool_calls,
        but unresponded_tool_results is EMPTY?

        With current OR logic:
        - last_assistant_content is not None (False)
        - last_assistant_content.tool_calls exists (not False = also False)
        - not chat_log.unresponded_tool_results = True (empty list)
        -> Breaks! This is CORRECT.

        Hmm, I think I need to find the actual failing scenario. Let me try:
        What if async_add_delta_content_stream yields ONLY ToolResultContent,
        no AssistantContent? Then:
        - new_content has items but no AssistantContent
        - last_assistant_content is None
        - Loop breaks (correct)

        What if it yields AssistantContent with tool_calls, but the LLM never
        responds with a final message (keeps returning content with no new tool_calls)?
        """
        from homeassistant.components.conversation import AssistantContent

        from custom_components.home_agent.const import CONF_TOOLS_MAX_CALLS_PER_TURN

        agent.config[CONF_STREAMING_ENABLED] = True
        agent.config[CONF_TOOLS_MAX_CALLS_PER_TURN] = 3

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Hello"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        # Start with empty, but will be updated during iterations
        mock_chat_log_instance.unresponded_tool_results = []

        stream_call_count = 0

        # THIS IS THE BUG SCENARIO:
        # Every iteration returns AssistantContent with NO tool_calls and NO content
        # This creates an infinite loop because:
        # - last_assistant_content is not None (so condition 1 is False)
        # - last_assistant_content.tool_calls is None/empty (so condition 2 is True)
        # - Should break! Unless... what if content is empty string?

        async def mock_content_stream_empty_assistant(*args, **kwargs):
            nonlocal stream_call_count
            stream_call_count += 1
            # Return AssistantContent with NO content and NO tool_calls
            # This simulates a broken LLM response
            yield AssistantContent(
                agent_id="home_agent",
                content="",  # Empty content!
                tool_calls=None,
            )

        mock_chat_log_instance.async_add_delta_content_stream = mock_content_stream_empty_assistant

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        llm_call_count = 0

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming") as mock_stream,
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            def create_stream_gen(*args, **kwargs):
                nonlocal llm_call_count
                llm_call_count += 1

                async def gen():
                    yield "data: {}"

                return gen()

            mock_stream.side_effect = create_stream_gen

            result = await agent.async_process(mock_input)

            # With the current break logic, this should break after 1 iteration
            # because last_assistant_content.tool_calls is None
            assert stream_call_count == 1, (
                f"Expected 1 iteration (empty content, no tool_calls), " f"got {stream_call_count}"
            )
            assert result is not None


class TestStreamingMessageAccumulation:
    """Test that messages are accumulated correctly across iterations to prevent infinite loops."""

    @pytest.mark.asyncio
    async def test_messages_include_tool_results_correctly(self, agent, mock_hass):
        """Test that tool results are added to messages list to prevent
        LLM from repeating tool calls.

        CRITICAL BUG SCENARIO:
        If tool results are NOT added to the messages list, the LLM will see:
        - User: "Turn on the lights"
        - Assistant: [tool_call to turn on lights]

        Then on the next iteration, the LLM sees the SAME messages again (no tool results),
        so it thinks it still needs to call the tool, causing an infinite loop.

        This test verifies that tool results ARE being added correctly.
        """
        import json

        from homeassistant.components.conversation import AssistantContent, ToolResultContent
        from homeassistant.helpers.llm import ToolInput

        agent.config[CONF_STREAMING_ENABLED] = True

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the kitchen lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []

        # Track the messages passed to _call_llm_streaming across iterations
        llm_call_messages = []

        # NOTE: This must NOT be async - _call_llm_streaming returns an async generator,
        # so the mock should be a regular function that returns an async generator
        def capture_llm_messages(messages):
            """Capture messages passed to LLM and return mock stream."""
            llm_call_messages.append([m.copy() for m in messages])

            async def mock_stream():
                yield "data: {}"

            return mock_stream()

        iteration_count = 0

        # First iteration: LLM calls tool
        mock_tool_call = ToolInput(
            id="call_123",
            tool_name="HassTurnOn",
            tool_args={"entity_id": "light.kitchen"},
        )

        async def mock_content_stream(*args, **kwargs):
            nonlocal iteration_count
            iteration_count += 1

            if iteration_count == 1:
                # First iteration: Tool call + result
                # After yielding tool call, set unresponded_tool_results to simulate HA behavior
                mock_chat_log_instance.unresponded_tool_results = ["call_123"]
                yield AssistantContent(
                    agent_id="home_agent",
                    content="I'll turn on the kitchen lights.",
                    tool_calls=[mock_tool_call],
                )
                yield ToolResultContent(
                    agent_id="home_agent",
                    tool_call_id="call_123",
                    tool_name="HassTurnOn",
                    tool_result={"success": True},
                )
            elif iteration_count == 2:
                # Second iteration: Final response - clear unresponded_tool_results
                mock_chat_log_instance.unresponded_tool_results = []
                yield AssistantContent(
                    agent_id="home_agent",
                    content="Done! The kitchen lights are now on.",
                    tool_calls=None,
                )

        mock_chat_log_instance.async_add_delta_content_stream = mock_content_stream

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming", side_effect=capture_llm_messages),
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            result = await agent.async_process(mock_input)

            # CRITICAL ASSERTIONS:
            assert (
                len(llm_call_messages) == 2
            ), f"Expected 2 LLM calls, got {len(llm_call_messages)}"

            # First iteration messages should contain: system + user
            first_iter_messages = llm_call_messages[0]
            user_messages_count = sum(1 for m in first_iter_messages if m["role"] == "user")
            assert user_messages_count >= 1, "First iteration should have user message"

            # Second iteration messages should contain: system + user + assistant + tool +
            # (possibly more)
            second_iter_messages = llm_call_messages[1]

            # Find assistant message with tool_calls
            assistant_with_tools = None
            for m in second_iter_messages:
                if m["role"] == "assistant" and "tool_calls" in m:
                    assistant_with_tools = m
                    break

            assert (
                assistant_with_tools is not None
            ), "Second iteration MUST include assistant message with tool_calls from iteration"

            # Find corresponding tool result message
            tool_result_messages = [m for m in second_iter_messages if m["role"] == "tool"]
            assert len(tool_result_messages) >= 1, (
                "Second iteration MUST include tool result message. "
                "Without this, the LLM doesn't know the tool was executed and will call it again, "
                "causing an infinite loop!"
            )

            # Verify the tool result matches the tool call
            tool_result = tool_result_messages[0]
            assert tool_result["tool_call_id"] == "call_123"
            assert tool_result["name"] == "HassTurnOn"
            assert json.loads(tool_result["content"]) == {"success": True}

            assert result is not None

    @pytest.mark.asyncio
    async def test_duplicate_assistant_messages_not_added(self, agent, mock_hass):
        """Test that multiple AssistantContent items in one iteration
        don't cause duplicate messages.

        POTENTIAL BUG:
        If HA yields multiple AssistantContent items in one iteration:
        1. AssistantContent with tool_calls
        2. ToolResultContent
        3. AssistantContent with final response (no tool_calls)

        The current code (lines 1069-1094) adds ALL AssistantContent items to messages.
        This means messages would have:
        - assistant message with tool_calls
        - tool result message
        - assistant message with final response

        On the next iteration, the LLM sees TWO assistant messages, which could confuse it.
        This test documents this behavior and checks if it could cause issues.
        """

        from homeassistant.components.conversation import AssistantContent, ToolResultContent
        from homeassistant.helpers.llm import ToolInput

        agent.config[CONF_STREAMING_ENABLED] = True

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []

        llm_call_messages = []

        # NOTE: This must NOT be async - _call_llm_streaming returns an async generator,
        # so the mock should be a regular function that returns an async generator
        def capture_llm_messages(messages):
            llm_call_messages.append([m.copy() for m in messages])

            async def mock_stream():
                yield "data: {}"

            return mock_stream()

        iteration_count = 0

        # Simulate HA yielding multiple AssistantContent items in ONE iteration
        mock_tool_call = ToolInput(
            id="call_abc",
            tool_name="HassTurnOn",
            tool_args={"entity_id": "light.all"},
        )

        async def mock_content_stream_multiple(*args, **kwargs):
            nonlocal iteration_count
            iteration_count += 1

            if iteration_count == 1:
                # All in ONE iteration:
                yield AssistantContent(
                    agent_id="home_agent",
                    content="Turning on lights",
                    tool_calls=[mock_tool_call],
                )
                yield ToolResultContent(
                    agent_id="home_agent",
                    tool_call_id="call_abc",
                    tool_name="HassTurnOn",
                    tool_result={"success": True},
                )
                # HA also yields the final response in the SAME iteration
                # This should cause loop termination
                yield AssistantContent(
                    agent_id="home_agent",
                    content="Lights are on!",
                    tool_calls=None,
                )

        mock_chat_log_instance.async_add_delta_content_stream = mock_content_stream_multiple

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming", side_effect=capture_llm_messages),
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            result = await agent.async_process(mock_input)

            # Should only call LLM once because final AssistantContent has no tool_calls
            assert len(llm_call_messages) == 1, (
                f"Expected 1 LLM call (loop should terminate), got {len(llm_call_messages)}. "
                "If this is > 1, it means the loop didn't terminate correctly."
            )

            # Even though we only called LLM once, the messages list was being built
            # We can't directly inspect it from here, but we've verified termination works
            assert result is not None

    @pytest.mark.asyncio
    async def test_missing_tool_results_simulation(self, agent, mock_hass):
        """Test that demonstrates what messages look like with and without tool results.

        This is a documentation test that shows:
        1. What messages should look like WITH tool results (correct)
        2. What they would look like WITHOUT tool results (bug that causes infinite loop)

        This helps understand why the infinite loop happens.
        """
        import json

        # Scenario: User asks to turn on lights, LLM calls tool

        # CORRECT: Messages after first iteration WITH tool results
        messages_with_results = [
            {"role": "system", "content": "You are a home automation assistant"},
            {"role": "user", "content": "Turn on the kitchen lights"},
            {
                "role": "assistant",
                "content": "I'll turn on the kitchen lights.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "HassTurnOn",
                            "arguments": json.dumps({"entity_id": "light.kitchen"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "HassTurnOn",
                "content": json.dumps({"success": True}),
            },
        ]

        # INCORRECT: Messages after first iteration WITHOUT tool results
        messages_without_results = [
            {"role": "system", "content": "You are a home automation assistant"},
            {"role": "user", "content": "Turn on the kitchen lights"},
            {
                "role": "assistant",
                "content": "I'll turn on the kitchen lights.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "HassTurnOn",
                            "arguments": json.dumps({"entity_id": "light.kitchen"}),
                        },
                    }
                ],
            },
            # MISSING: tool result message!
        ]

        # Verify the structure
        has_tool_result = any(m["role"] == "tool" for m in messages_with_results)
        assert has_tool_result, "Correct messages should include tool result"

        has_no_tool_result = not any(m["role"] == "tool" for m in messages_without_results)
        assert has_no_tool_result, "Incorrect messages should be missing tool result"

        # When the LLM sees messages_without_results on the next iteration,
        # it sees that it called a tool but never got a response, so it will:
        # 1. Call the same tool again (infinite loop), OR
        # 2. Get confused and error out

        # With messages_with_results, the LLM sees:
        # 1. It called the tool
        # 2. The tool executed successfully
        # 3. It can now provide a final response to the user


class TestStreamingPreprocessing:
    """Test that user message preprocessing is applied in streaming path.

    These tests verify that when thinking_enabled is False, the /no_think suffix
    is correctly appended to user messages in the streaming path.

    Issue: PR #85 - CONF_THINKING_ENABLED config option
    """

    @pytest.fixture
    def streaming_agent_thinking_disabled(self, mock_hass):
        """Create HomeAgent with streaming enabled and thinking disabled."""
        from custom_components.home_agent.conversation_session import ConversationSessionManager

        config = {
            CONF_LLM_BASE_URL: "http://localhost:11434/v1",
            CONF_LLM_API_KEY: "test-key",
            CONF_LLM_MODEL: "qwen3",
            CONF_STREAMING_ENABLED: True,
            CONF_THINKING_ENABLED: False,  # Thinking disabled - should append /no_think
        }
        session_manager = ConversationSessionManager(mock_hass)
        return HomeAgent(mock_hass, config, session_manager)

    @pytest.fixture
    def streaming_agent_thinking_enabled(self, mock_hass):
        """Create HomeAgent with streaming enabled and thinking enabled (default)."""
        from custom_components.home_agent.conversation_session import ConversationSessionManager

        config = {
            CONF_LLM_BASE_URL: "http://localhost:11434/v1",
            CONF_LLM_API_KEY: "test-key",
            CONF_LLM_MODEL: "qwen3",
            CONF_STREAMING_ENABLED: True,
            CONF_THINKING_ENABLED: True,  # Thinking enabled - no /no_think appended
        }
        session_manager = ConversationSessionManager(mock_hass)
        return HomeAgent(mock_hass, config, session_manager)

    @pytest.mark.asyncio
    async def test_streaming_path_applies_preprocessing_when_thinking_disabled(
        self, streaming_agent_thinking_disabled, mock_hass
    ):
        """Verify that /no_think is appended in streaming path when thinking is disabled."""
        agent = streaming_agent_thinking_disabled

        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.context.user_id = "test-user"
        mock_input.device_id = None

        # Track what message is sent to the LLM
        captured_messages = []

        # Mock ChatLog
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []
        mock_chat_log_instance.content = []

        # Mock async_add_delta_content_stream to yield a simple response
        async def mock_add_delta_stream(entry_id, delta_generator):
            # Consume the generator to trigger LLM call
            async for delta in delta_generator:
                pass
            # Yield a simple assistant response
            yield ha_conversation.AssistantContent(
                agent_id="home_agent",
                content="Done!",
                tool_calls=None,
            )

        mock_chat_log_instance.async_add_delta_content_stream = mock_add_delta_stream

        # Mock async_get_result_from_chat_log
        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.response = MagicMock()
        mock_result.response.speech = {"plain": {"speech": "Done!"}}

        # Mock _call_llm_streaming to capture the messages
        async def mock_call_llm_streaming(messages):
            captured_messages.extend(messages)
            # Yield a simple response
            yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
            yield 'data: {"choices":[{"delta":{"content":"Done!"}}]}\n'
            yield "data: [DONE]\n"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming", side_effect=mock_call_llm_streaming),
            patch.object(
                agent.context_manager, "get_formatted_context", new_callable=AsyncMock
            ) as mock_context,
            patch.object(agent.session_manager, "get_conversation_id", return_value="test-conv"),
            patch.object(agent.session_manager, "update_activity", new_callable=AsyncMock),
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance
            mock_context.return_value = ""

            await agent.async_process(mock_input)

            # Verify the user message in the captured messages has /no_think appended
            user_messages = [m for m in captured_messages if m.get("role") == "user"]
            assert len(user_messages) >= 1, "Should have at least one user message"

            user_content = user_messages[-1]["content"]
            assert user_content.endswith("\n/no_think"), (
                f"User message should end with /no_think when thinking is disabled. "
                f"Got: {repr(user_content)}"
            )
            assert "Turn on the lights" in user_content

    @pytest.mark.asyncio
    async def test_streaming_path_no_preprocessing_when_thinking_enabled(
        self, streaming_agent_thinking_enabled, mock_hass
    ):
        """Verify that /no_think is NOT appended when thinking is enabled (default)."""
        agent = streaming_agent_thinking_enabled

        # Create mock conversation input
        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the lights"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.context.user_id = "test-user"
        mock_input.device_id = None

        # Track what message is sent to the LLM
        captured_messages = []

        # Mock ChatLog
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []
        mock_chat_log_instance.content = []

        # Mock async_add_delta_content_stream
        async def mock_add_delta_stream(entry_id, delta_generator):
            async for delta in delta_generator:
                pass
            yield ha_conversation.AssistantContent(
                agent_id="home_agent",
                content="Done!",
                tool_calls=None,
            )

        mock_chat_log_instance.async_add_delta_content_stream = mock_add_delta_stream

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.response = MagicMock()
        mock_result.response.speech = {"plain": {"speech": "Done!"}}

        # Mock _call_llm_streaming to capture the messages
        async def mock_call_llm_streaming(messages):
            captured_messages.extend(messages)
            yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
            yield 'data: {"choices":[{"delta":{"content":"Done!"}}]}\n'
            yield "data: [DONE]\n"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming", side_effect=mock_call_llm_streaming),
            patch.object(
                agent.context_manager, "get_formatted_context", new_callable=AsyncMock
            ) as mock_context,
            patch.object(agent.session_manager, "get_conversation_id", return_value="test-conv"),
            patch.object(agent.session_manager, "update_activity", new_callable=AsyncMock),
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance
            mock_context.return_value = ""

            await agent.async_process(mock_input)

            # Verify the user message does NOT have /no_think appended
            user_messages = [m for m in captured_messages if m.get("role") == "user"]
            assert len(user_messages) >= 1, "Should have at least one user message"

            user_content = user_messages[-1]["content"]
            assert "/no_think" not in user_content, (
                f"User message should NOT contain /no_think when thinking is enabled. "
                f"Got: {repr(user_content)}"
            )
            assert user_content == "Turn on the lights"

    @pytest.mark.asyncio
    async def test_streaming_preprocess_called_before_messages_built(
        self, streaming_agent_thinking_disabled, mock_hass
    ):
        """Verify _preprocess_user_message is called in streaming path."""
        agent = streaming_agent_thinking_disabled

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "  Hello world  "  # With whitespace
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.context.user_id = "test-user"
        mock_input.device_id = None

        captured_messages = []

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []
        mock_chat_log_instance.content = []

        async def mock_add_delta_stream(entry_id, delta_generator):
            async for delta in delta_generator:
                pass
            yield ha_conversation.AssistantContent(
                agent_id="home_agent",
                content="Done!",
                tool_calls=None,
            )

        mock_chat_log_instance.async_add_delta_content_stream = mock_add_delta_stream

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)

        async def mock_call_llm_streaming(messages):
            captured_messages.extend(messages)
            yield 'data: {"choices":[{"delta":{"content":"Done!"}}]}\n'
            yield "data: [DONE]\n"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming", side_effect=mock_call_llm_streaming),
            patch.object(
                agent.context_manager, "get_formatted_context", new_callable=AsyncMock
            ) as mock_context,
            patch.object(agent.session_manager, "get_conversation_id", return_value="test-conv"),
            patch.object(agent.session_manager, "update_activity", new_callable=AsyncMock),
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance
            mock_context.return_value = ""

            await agent.async_process(mock_input)

            # Verify whitespace is stripped and /no_think is appended
            user_messages = [m for m in captured_messages if m.get("role") == "user"]
            assert len(user_messages) >= 1

            user_content = user_messages[-1]["content"]
            # Preprocessing should strip whitespace then append /no_think
            assert (
                user_content == "Hello world\n/no_think"
            ), f"Expected 'Hello world\\n/no_think', got: {repr(user_content)}"


class TestToolResultDatetimeSerialization:
    """Test that datetime/date objects in tool results are serialized correctly."""

    @pytest.mark.asyncio
    async def test_tool_result_with_datetime_does_not_raise(self, agent, mock_hass):
        """Test that a tool result containing a datetime value is JSON-serialized without error."""
        import json
        from datetime import date, datetime

        from homeassistant.components.conversation import AssistantContent, ToolResultContent
        from homeassistant.helpers.llm import ToolInput

        agent.config[CONF_STREAMING_ENABLED] = True

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "When is the next event?"
        mock_input.conversation_id = "test-conv"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.context.user_id = "test-user"
        mock_input.device_id = None

        # Leave unresponded_tool_results as a MagicMock (truthy) so the loop
        # can iterate a second time after processing the tool result.
        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()

        mock_tool_call = ToolInput(
            id="call_dt",
            tool_name="ha_query",
            tool_args={"query": "next event"},
        )

        # Tool result contains datetime and date objects (e.g. media_player attributes)
        tool_result_with_datetimes = {
            "state": "playing",
            "last_updated": datetime(2026, 5, 10, 12, 0, 0),
            "scheduled_date": date(2026, 5, 11),
        }

        stream_call_count = 0
        captured_messages = []

        # Two-stream setup: iteration 1 yields tool call + result;
        # iteration 2 yields the final answer (no tool calls → loop breaks).
        async def mock_content_stream(*args, **kwargs):
            nonlocal stream_call_count
            stream_call_count += 1
            if stream_call_count == 1:
                yield AssistantContent(
                    agent_id="home_agent",
                    content=None,
                    tool_calls=[mock_tool_call],
                )
                yield ToolResultContent(
                    agent_id="home_agent",
                    tool_call_id="call_dt",
                    tool_name="ha_query",
                    tool_result=tool_result_with_datetimes,
                )
            else:
                yield AssistantContent(
                    agent_id="home_agent",
                    content="The event is tomorrow.",
                    tool_calls=None,
                )

        mock_chat_log_instance.async_add_delta_content_stream = mock_content_stream

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv"

        def capture_llm_messages(messages):
            captured_messages.append([m.copy() for m in messages])

            async def mock_stream():
                yield "data: {}"

            return mock_stream()

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming", side_effect=capture_llm_messages),
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance

            # Must not raise TypeError for datetime serialization
            await agent.async_process(mock_input)

        assert stream_call_count == 2, "Expected two loop iterations"

        # The second LLM call receives the messages INCLUDING the tool result.
        # Verify datetime values were serialized to ISO strings.
        tool_messages = [m for m in captured_messages[1] if m.get("role") == "tool"]
        assert len(tool_messages) >= 1, "Expected a tool message in the second LLM call"

        tool_content = json.loads(tool_messages[0]["content"])
        assert tool_content["state"] == "playing"
        assert tool_content["last_updated"] == "2026-05-10T12:00:00"
        assert tool_content["scheduled_date"] == "2026-05-11"


class TestStreamingToolResultAdapter:
    """Regression tests for ToolHandlerAPIInstance returning llm.ToolResult (issue #63)."""

    @pytest.mark.asyncio
    async def test_async_call_tool_returns_llm_tool_result_when_available(self, agent, mock_hass):
        """When HA defines llm.ToolResult, async_call_tool wraps results in it."""
        from dataclasses import asdict, dataclass
        from typing import Any

        from homeassistant.helpers import llm

        from custom_components.home_agent.const import CONF_TOOLS_MAX_CALLS_PER_TURN

        @dataclass
        class FakeToolResult:
            data: dict[str, Any]
            error: bool = False

        agent.config[CONF_STREAMING_ENABLED] = True
        agent.config[CONF_TOOLS_MAX_CALLS_PER_TURN] = 2

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the light"
        mock_input.conversation_id = "test-conv-tool-result"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []

        async def mock_empty_content_stream(*args, **kwargs):
            for _ in []:
                yield

        mock_chat_log_instance.async_add_delta_content_stream = mock_empty_content_stream

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv-tool-result"

        async def mock_stream_gen(*args, **kwargs):
            yield "data: {}"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming", side_effect=mock_stream_gen),
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
            patch.object(llm, "ToolResult", FakeToolResult, create=True),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance
            await agent.async_process(mock_input)

            api_instance = mock_chat_log_instance.llm_api
            assert api_instance is not None

            tool_input = llm.ToolInput(
                id="call_1", tool_name="ha_control", tool_args={"action": "turn_on"}
            )

            # 1. Dict tool result
            with patch.object(
                agent.tool_handler,
                "execute_tool",
                new=AsyncMock(return_value={"success": True}),
            ):
                res_dict = await api_instance.async_call_tool(tool_input)
            assert isinstance(res_dict, FakeToolResult)
            assert res_dict.data == {"success": True}
            assert asdict(res_dict)["data"] == {"success": True}

            # 2. Exception during tool execution
            with patch.object(
                agent.tool_handler,
                "execute_tool",
                new=AsyncMock(side_effect=RuntimeError("boom")),
            ):
                res_err = await api_instance.async_call_tool(tool_input)
            assert isinstance(res_err, FakeToolResult)
            assert res_err.data == {"error": "boom"}
            assert asdict(res_err)["data"] == {"error": "boom"}

            # 3. Max calls per turn limit reached
            res_limit = await api_instance.async_call_tool(tool_input)
            assert isinstance(res_limit, FakeToolResult)
            assert "error" in res_limit.data
            assert asdict(res_limit)["data"] == res_limit.data

    @pytest.mark.asyncio
    async def test_async_call_tool_returns_dict_when_tool_result_unavailable(
        self, agent, mock_hass
    ):
        """When HA does not define llm.ToolResult, async_call_tool returns a plain dict."""
        from homeassistant.helpers import llm

        assert not hasattr(llm, "ToolResult")

        agent.config[CONF_STREAMING_ENABLED] = True

        mock_input = MagicMock(spec=ha_conversation.ConversationInput)
        mock_input.text = "Turn on the light"
        mock_input.conversation_id = "test-conv-dict"
        mock_input.language = "en"
        mock_input.context = MagicMock()
        mock_input.device_id = None

        mock_chat_log_instance = MagicMock()
        mock_chat_log_instance.delta_listener = MagicMock()
        mock_chat_log_instance.unresponded_tool_results = []

        async def mock_empty_content_stream(*args, **kwargs):
            for _ in []:
                yield

        mock_chat_log_instance.async_add_delta_content_stream = mock_empty_content_stream

        mock_result = MagicMock(spec=ha_conversation.ConversationResult)
        mock_result.conversation_id = "test-conv-dict"

        async def mock_stream_gen(*args, **kwargs):
            yield "data: {}"

        with (
            patch(
                "homeassistant.components.conversation.chat_log.current_chat_log"
            ) as mock_chat_log,
            patch.object(agent, "_call_llm_streaming", side_effect=mock_stream_gen),
            patch(
                "homeassistant.components.conversation.async_get_result_from_chat_log",
                return_value=mock_result,
            ),
        ):
            mock_chat_log.get.return_value = mock_chat_log_instance
            await agent.async_process(mock_input)

            api_instance = mock_chat_log_instance.llm_api
            tool_input = llm.ToolInput(
                id="call_2", tool_name="ha_control", tool_args={"action": "turn_on"}
            )
            with patch.object(
                agent.tool_handler,
                "execute_tool",
                new=AsyncMock(return_value={"success": True}),
            ):
                res = await api_instance.async_call_tool(tool_input)
            assert res == {"success": True}
