"""Unit tests for tool schema validation."""

import pytest
from langchain.tools import ToolRuntime
from langchain_core.tools import StructuredTool
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from soothe_deepagents.backends.state import StateBackend
from soothe_deepagents.backends.store import StoreBackend
from soothe_deepagents.backends.utils import MAX_GREP_PATTERNS
from soothe_deepagents.middleware.filesystem import FilesystemMiddleware, GrepSchema


class TestFilesystemToolSchemas:
    """Test that filesystem tool JSON schemas have types and descriptions for all args."""

    def test_all_filesystem_tools_have_arg_descriptions(self) -> None:
        """Verify all filesystem tool args have type and description in JSON schema.

        Uses tool_call_schema.model_json_schema() which is the schema passed to the LLM.
        """
        # Create the middleware to get the tools
        backend = StateBackend()
        middleware = FilesystemMiddleware(backend=backend)
        tools = middleware.tools

        # Expected tools and their user-facing args
        expected_tools = {
            "ls": ["path"],
            "read_file": ["file_path", "offset", "limit"],
            "file_info": ["path"],
            "write_file": ["file_path", "content"],
            "edit_file": ["file_path", "old_string", "new_string", "replace_all"],
            "edit_lines": ["file_path", "start_line", "end_line", "new_content"],
            "insert_lines": ["file_path", "line", "content"],
            "delete_lines": ["file_path", "start_line", "end_line"],
            "apply_diff": ["file_path", "diff"],
            "delete": ["file_path", "backup", "backup_dir"],
            "glob": ["pattern", "path"],
            "grep": ["pattern", "path", "glob", "output_mode"],
            "execute": ["command"],
        }

        tool_map = {tool.name: tool for tool in tools}

        for tool_name, expected_args in expected_tools.items():
            assert tool_name in tool_map, f"Tool '{tool_name}' not found in filesystem tools"
            tool = tool_map[tool_name]

            # Get the JSON schema that's passed to the LLM
            schema = tool.tool_call_schema.model_json_schema()
            properties = schema.get("properties", {})

            for arg_name in expected_args:
                assert arg_name in properties, f"Arg '{arg_name}' not found in schema for tool '{tool_name}'"
                arg_schema = properties[arg_name]

                # Check type is present
                has_type = "type" in arg_schema or "anyOf" in arg_schema or "$ref" in arg_schema
                assert has_type, f"Arg '{arg_name}' in tool '{tool_name}' is missing type in JSON schema"

                # Check description is present
                assert "description" in arg_schema, (
                    f"Arg '{arg_name}' in tool '{tool_name}' is missing description in JSON schema. "
                    f"Add an Annotated type hint with a description string."
                )

    def test_sync_async_schema_parity(self) -> None:
        """Verify sync and async functions produce identical JSON schemas.

        This ensures that the sync_* and async_* function pairs would generate
        the same tool schema if used independently.
        """
        backend = StateBackend()
        middleware = FilesystemMiddleware(backend=backend)
        tools = middleware.tools

        for tool in tools:
            # Create temporary tools from sync and async functions independently
            sync_tool = StructuredTool.from_function(func=tool.func, name=f"{tool.name}_sync")
            async_tool = StructuredTool.from_function(coroutine=tool.coroutine, name=f"{tool.name}_async")

            sync_schema = sync_tool.tool_call_schema.model_json_schema()
            async_schema = async_tool.tool_call_schema.model_json_schema()

            # Remove fields that differ by design (title from name, description from docstring)
            for schema in (sync_schema, async_schema):
                schema.pop("title", None)
                schema.pop("description", None)

            assert sync_schema == async_schema, (
                f"Tool '{tool.name}' has mismatched JSON schemas between sync and async functions.\n"
                f"Sync schema: {sync_schema}\n"
                f"Async schema: {async_schema}"
            )

    def test_glob_path_defaults_to_nullable_backend_root(self) -> None:
        """Verify `glob.path` matches `grep.path` optional default semantics."""
        middleware = FilesystemMiddleware(backend=StateBackend())
        glob_tool = next(tool for tool in middleware.tools if tool.name == "glob")

        schema = glob_tool.tool_call_schema.model_json_schema()
        path_schema = schema["properties"]["path"]

        assert path_schema["default"] is None
        assert {"type": "null"} in path_schema["anyOf"]
        assert "backend's default root" in path_schema["description"]


class TestGrepSchemaMultiPattern:
    """`GrepSchema.pattern` accepts a string or a 1-8 entry list of literals."""

    def test_string_accepted(self) -> None:
        assert GrepSchema(pattern="TODO").pattern == "TODO"

    def test_list_accepted(self) -> None:
        assert GrepSchema(pattern=["alpha", "beta"]).pattern == ["alpha", "beta"]

    def test_empty_list_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            GrepSchema(pattern=[])

    def test_over_cap_rejected(self) -> None:
        with pytest.raises(ValidationError, match=f"at most {MAX_GREP_PATTERNS}"):
            GrepSchema(pattern=["p"] * (MAX_GREP_PATTERNS + 1))

    def test_empty_entry_rejected(self) -> None:
        with pytest.raises(ValidationError, match="non-empty string"):
            GrepSchema(pattern=["alpha", ""])

    def test_schema_advertises_list_form(self) -> None:
        middleware = FilesystemMiddleware(backend=StateBackend())
        grep_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        pattern_schema = grep_tool.tool_call_schema.model_json_schema()["properties"]["pattern"]
        assert "anyOf" in pattern_schema
        assert "list" in pattern_schema["description"]

    def test_grep_tool_runs_pattern_list_end_to_end(self) -> None:
        mem_store = InMemoryStore()
        for path, content in {
            "/a.txt": "alpha here\n",
            "/b.txt": "beta here\n",
            "/c.txt": "gamma only\n",
        }.items():
            mem_store.put(("filesystem",), path, {"content": content, "encoding": "utf-8", "created_at": "", "modified_at": ""})
        middleware = FilesystemMiddleware(backend=StoreBackend(store=mem_store, namespace=lambda _ctx: ("filesystem",)))
        grep_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        runtime = ToolRuntime(state={}, context=None, tool_call_id="call-1", store=None, stream_writer=lambda _: None, config={})

        msg = grep_tool.invoke({"pattern": ["alpha", "beta"], "path": "/", "runtime": runtime})

        assert msg.status != "error"
        assert "a.txt" in msg.content
        assert "b.txt" in msg.content
        assert "c.txt" not in msg.content

    def test_grep_tool_rejects_oversized_pattern_list_at_tool_boundary(self) -> None:
        middleware = FilesystemMiddleware(backend=StateBackend())
        grep_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        runtime = ToolRuntime(state={}, context=None, tool_call_id="call-2", store=None, stream_writer=lambda _: None, config={})

        with pytest.raises(ValidationError):
            grep_tool.invoke({"pattern": ["p"] * (MAX_GREP_PATTERNS + 1), "path": "/", "runtime": runtime})
