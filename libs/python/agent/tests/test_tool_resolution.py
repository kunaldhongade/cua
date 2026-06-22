"""
Tests for centralized tool resolution in ComputerAgent.

Tests that:
1. FARA (specialized model) auto-wraps Computer to BrowserTool with warning
2. FARA accepts explicit BrowserTool without warning
3. Claude (general model) accepts any tool without wrapping
4. Custom function tools pass through unchanged
"""

import importlib
import sys
import types
import warnings
from unittest.mock import AsyncMock, Mock, call, patch

import pytest
from cua_agent.computers import is_agent_computer
from cua_agent.tools.browser_tool import BrowserTool
from cua_agent.types import AgentConfigInfo


# Mock agent config class for testing
class MockAgentConfig:
    """Mock agent config class for testing"""

    async def predict_step(self, **kwargs):
        return {"output": [], "usage": {}}

    async def predict_click(self, **kwargs):
        return None

    def get_capabilities(self):
        return ["step"]


class TestToolResolution:
    """Tests for ComputerAgent._resolve_tools()"""

    @pytest.fixture
    def mock_computer(self):
        """Create a mock Computer object"""
        computer = Mock()
        computer.interface = Mock()
        computer.interface.interface = Mock()  # For hotkey, etc.
        computer.interface.playwright_exec = Mock()
        return computer

    @pytest.fixture
    def mock_browser_tool(self):
        """Create a mock BrowserTool"""
        tool = Mock(spec=BrowserTool)
        return tool

    @pytest.mark.asyncio
    async def test_fara_auto_wraps_computer_to_browser_tool(self, mock_computer):
        """FARA auto-wraps Computer to BrowserTool with warning."""
        from cua_agent.agent import ComputerAgent

        # Patch find_agent_config to return FARA config
        fara_config = AgentConfigInfo(
            agent_class=MockAgentConfig,
            models_regex=r"(?i).*fara.*",
            priority=0,
            tool_type="browser",
        )

        # Patch is_agent_computer to recognize our mock as a computer
        def mock_is_agent_computer(tool):
            return tool is mock_computer

        with patch("cua_agent.agent.find_agent_config", return_value=fara_config):
            with patch("cua_agent.agent.is_agent_computer", side_effect=mock_is_agent_computer):
                agent = ComputerAgent(model="cua/microsoft/fara-7b", tools=[mock_computer])
                # Tool resolution happens in _resolve_tools, which is async
                with pytest.warns(UserWarning, match="Auto-wrapping Computer to BrowserTool"):
                    resolved = await agent._resolve_tools(agent.tools, "browser")

        # Should have wrapped to BrowserTool
        assert len(resolved) == 1
        assert isinstance(resolved[0], BrowserTool)

    def test_fara_accepts_explicit_browser_tool_no_warning(self, mock_browser_tool):
        """FARA accepts explicit BrowserTool without warning."""
        from cua_agent.agent import ComputerAgent

        # Patch find_agent_config to return FARA config
        fara_config = AgentConfigInfo(
            agent_class=MockAgentConfig,
            models_regex=r"(?i).*fara.*",
            priority=0,
            tool_type="browser",
        )

        with patch("cua_agent.agent.find_agent_config", return_value=fara_config):
            # Should not raise any warnings
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                agent = ComputerAgent(model="cua/microsoft/fara-7b", tools=[mock_browser_tool])

        # Should keep the original BrowserTool
        assert len(agent.tools) == 1
        assert agent.tools[0] is mock_browser_tool

    def test_claude_accepts_any_tool_no_wrapping(self, mock_computer):
        """Claude (general model) accepts any tool without wrapping."""
        from cua_agent.agent import ComputerAgent

        # Patch find_agent_config to return Claude config (no tool_type)
        claude_config = AgentConfigInfo(
            agent_class=MockAgentConfig,
            models_regex=r".*claude.*",
            priority=0,
            tool_type=None,  # General model, no tool type requirement
        )

        with patch("cua_agent.agent.find_agent_config", return_value=claude_config):
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # Fail if any warning
                agent = ComputerAgent(model="claude-sonnet-4", tools=[mock_computer])

        # Should keep original Computer, not wrapped
        assert len(agent.tools) == 1
        assert agent.tools[0] is mock_computer

    @pytest.mark.asyncio
    async def test_custom_tools_pass_through(self, mock_computer):
        """Custom function tools pass through unchanged."""
        from cua_agent.agent import ComputerAgent

        def custom_tool():
            """A custom tool function."""
            pass

        # Patch find_agent_config to return FARA config
        fara_config = AgentConfigInfo(
            agent_class=MockAgentConfig,
            models_regex=r"(?i).*fara.*",
            priority=0,
            tool_type="browser",
        )

        # Patch is_agent_computer to recognize our mock as a computer
        def mock_is_agent_computer(tool):
            return tool is mock_computer

        with patch("cua_agent.agent.find_agent_config", return_value=fara_config):
            with patch("cua_agent.agent.is_agent_computer", side_effect=mock_is_agent_computer):
                agent = ComputerAgent(
                    model="cua/microsoft/fara-7b", tools=[mock_computer, custom_tool]
                )
                # Tool resolution happens in _resolve_tools, which is async
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    resolved = await agent._resolve_tools(agent.tools, "browser")

        # Should have wrapped computer but kept custom tool unchanged
        assert len(resolved) == 2
        assert isinstance(resolved[0], BrowserTool)
        assert resolved[1] is custom_tool


class TestAgentConfigInfo:
    """Tests for AgentConfigInfo with tool_type field"""

    def test_agent_config_info_with_tool_type(self):
        """AgentConfigInfo accepts tool_type parameter"""
        config = AgentConfigInfo(
            agent_class=MockAgentConfig,
            models_regex=r".*fara.*",
            priority=0,
            tool_type="browser",
        )
        assert config.tool_type == "browser"

    def test_agent_config_info_without_tool_type(self):
        """AgentConfigInfo defaults tool_type to None"""
        config = AgentConfigInfo(
            agent_class=MockAgentConfig,
            models_regex=r".*claude.*",
            priority=0,
        )
        assert config.tool_type is None

    def test_agent_config_info_matches_model(self):
        """AgentConfigInfo.matches_model works correctly"""
        config = AgentConfigInfo(
            agent_class=MockAgentConfig,
            models_regex=r"(?i).*fara-7b.*",
            priority=0,
            tool_type="browser",
        )
        assert config.matches_model("cua/microsoft/fara-7b")
        assert config.matches_model("FARA-7B")
        assert not config.matches_model("claude-sonnet-4")


class TestRegisterAgentDecorator:
    """Tests for @register_agent decorator with tool_type"""

    def test_register_agent_with_tool_type(self):
        """@register_agent accepts tool_type parameter"""
        from cua_agent.decorators import _agent_configs, register_agent

        # Clear registry for test
        original_configs = _agent_configs.copy()
        _agent_configs.clear()

        try:

            @register_agent(models=r"test-model.*", tool_type="browser")
            class TestAgentConfig:
                async def predict_step(self, **kwargs):
                    pass

                async def predict_click(self, **kwargs):
                    pass

                def get_capabilities(self):
                    return ["step"]

            # Find the registered config
            from cua_agent.decorators import find_agent_config

            config = find_agent_config("test-model-123")
            assert config is not None
            assert config.tool_type == "browser"

        finally:
            # Restore original registry
            _agent_configs.clear()
            _agent_configs.extend(original_configs)

    def test_register_agent_without_tool_type(self):
        """@register_agent without tool_type defaults to None"""
        from cua_agent.decorators import _agent_configs, register_agent

        # Clear registry for test
        original_configs = _agent_configs.copy()
        _agent_configs.clear()

        try:

            @register_agent(models=r"general-model.*")
            class GeneralAgentConfig:
                async def predict_step(self, **kwargs):
                    pass

                async def predict_click(self, **kwargs):
                    pass

                def get_capabilities(self):
                    return ["step"]

            # Find the registered config
            from cua_agent.decorators import find_agent_config

            config = find_agent_config("general-model-123")
            assert config is not None
            assert config.tool_type is None

        finally:
            # Restore original registry
            _agent_configs.clear()
            _agent_configs.extend(original_configs)


class TestLocalhostRecognition:
    """Tests for Localhost compatibility with ComputerAgent tool resolution."""

    @staticmethod
    def _make_fake_localhost_class():
        class FakeLocalhost:
            def __repr__(self):
                return "Localhost()"

        return FakeLocalhost

    @pytest.mark.asyncio
    async def test_sandbox_detection_survives_missing_localhost_export(self, monkeypatch):
        """Sandbox support should still work if cua_sandbox lacks a Localhost root export."""
        import cua_agent.computers as computers_module

        class FakeSandbox:
            pass

        fake_cua_sandbox = types.ModuleType("cua_sandbox")
        fake_cua_sandbox.Sandbox = FakeSandbox

        original_root = sys.modules.get("cua_sandbox")
        original_localhost = sys.modules.get("cua_sandbox.localhost")

        monkeypatch.setitem(sys.modules, "cua_sandbox", fake_cua_sandbox)
        monkeypatch.delitem(sys.modules, "cua_sandbox.localhost", raising=False)

        try:
            importlib.reload(computers_module)

            sandbox = FakeSandbox()
            assert computers_module.cuaSandbox is FakeSandbox
            assert computers_module.cuaLocalhost is None
            assert computers_module.is_agent_computer(sandbox)
            handler = await computers_module.make_computer_handler(sandbox)
            assert handler.__class__.__name__ == "SandboxComputerHandler"
        finally:
            if original_root is not None:
                monkeypatch.setitem(sys.modules, "cua_sandbox", original_root)
            else:
                monkeypatch.delitem(sys.modules, "cua_sandbox", raising=False)

            if original_localhost is not None:
                monkeypatch.setitem(sys.modules, "cua_sandbox.localhost", original_localhost)
            else:
                monkeypatch.delitem(sys.modules, "cua_sandbox.localhost", raising=False)

            importlib.reload(computers_module)

    def test_is_agent_computer_accepts_localhost_like_object(self, monkeypatch):
        """A Localhost-like object should be treated as a computer tool."""
        import cua_agent.computers as computers_module

        fake_localhost = self._make_fake_localhost_class()
        monkeypatch.setattr(computers_module, "cuaLocalhost", fake_localhost)

        host = fake_localhost()
        assert is_agent_computer(host)

    @pytest.mark.asyncio
    async def test_make_computer_handler_accepts_localhost_like_object(self, monkeypatch):
        """A Localhost-like object should produce a computer handler."""
        import cua_agent.computers as computers_module
        from cua_agent.computers import make_computer_handler
        from cua_agent.computers.sandbox import SandboxComputerHandler

        fake_localhost = self._make_fake_localhost_class()
        monkeypatch.setattr(computers_module, "cuaLocalhost", fake_localhost)

        host = fake_localhost()
        handler = await make_computer_handler(host)

        assert isinstance(handler, SandboxComputerHandler)

    @pytest.mark.asyncio
    async def test_openai_agent_loop_accepts_localhost_like_tool_as_computer_tool(
        self, monkeypatch, capsys
    ):
        """Issue #1897 regression: Localhost-like tools should become computer tools."""
        from cua_agent.agent import ComputerAgent
        import cua_agent.computers as computers_module
        from cua_agent.computers.sandbox import SandboxComputerHandler

        fake_localhost = self._make_fake_localhost_class()
        monkeypatch.setattr(computers_module, "cuaLocalhost", fake_localhost)

        host = fake_localhost()
        agent = ComputerAgent(model="openai/gpt-5.4", tools=[host])

        await agent._initialize_computers()
        captured = capsys.readouterr()

        assert "Unknown tool type: Localhost()" not in captured.out
        assert isinstance(agent.computer_handler, SandboxComputerHandler)
        assert agent.tool_schemas == [{"type": "computer", "computer": host}]

    @pytest.mark.asyncio
    async def test_browser_only_model_rejects_localhost_like_tool_without_browser_interface(
        self, monkeypatch
    ):
        """Browser-only models should fail fast for Localhost-like tools."""
        from cua_agent.agent import ComputerAgent
        import cua_agent.computers as computers_module

        fara_config = AgentConfigInfo(
            agent_class=MockAgentConfig,
            models_regex=r"(?i).*fara.*",
            priority=0,
            tool_type="browser",
        )

        fake_localhost = self._make_fake_localhost_class()
        monkeypatch.setattr(computers_module, "cuaLocalhost", fake_localhost)

        host = fake_localhost()

        with patch("cua_agent.agent.find_agent_config", return_value=fara_config):
            agent = ComputerAgent(model="cua/microsoft/fara-7b", tools=[host])
            with pytest.raises(ValueError, match="does not expose a browser interface"):
                await agent._resolve_tools(agent.tools, "browser")

    @pytest.mark.asyncio
    async def test_actual_localhost_connect_integrates_with_openai_agent_loop(self, capsys):
        """Integration check for the real cua_sandbox.Localhost optional dependency."""
        from cua_agent.agent import ComputerAgent
        from cua_agent.computers.sandbox import SandboxComputerHandler

        localhost_mod = pytest.importorskip("cua_sandbox.localhost")

        async with localhost_mod.Localhost.connect() as host:
            agent = ComputerAgent(model="openai/gpt-5.4", tools=[host])

            await agent._initialize_computers()
            captured = capsys.readouterr()

            assert "Unknown tool type: Localhost()" not in captured.out
            assert isinstance(agent.computer_handler, SandboxComputerHandler)
            assert agent.tool_schemas == [{"type": "computer", "computer": host}]


class TestSandboxComputerHandler:
    """Tests for sandbox-backed computer handler behavior."""

    @pytest.mark.asyncio
    async def test_drag_replays_path_with_mouse_down_move_up(self):
        """Drag should use path points instead of calling Mouse.drag(path)."""
        from cua_agent.computers.sandbox import SandboxComputerHandler

        mouse = types.SimpleNamespace(
            mouse_down=AsyncMock(),
            move=AsyncMock(),
            mouse_up=AsyncMock(),
            drag=AsyncMock(),
        )
        sandbox = types.SimpleNamespace(mouse=mouse)

        handler = SandboxComputerHandler(sandbox)
        path = [{"x": 1, "y": 2}, {"x": 3, "y": 4}, {"x": 5, "y": 6}]

        await handler.drag(path=path)

        mouse.mouse_down.assert_awaited_once_with(1, 2, button="left")
        assert mouse.move.await_args_list == [call(3, 4), call(5, 6)]
        mouse.mouse_up.assert_awaited_once_with(5, 6, button="left")
        mouse.drag.assert_not_awaited()
