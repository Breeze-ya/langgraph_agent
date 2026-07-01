import os
import shlex
import shutil
from dataclasses import dataclass


@dataclass(frozen=True)
class ZoteroMCPSettings:
    command: str
    args: tuple[str, ...]
    env: dict[str, str]

    def connection(self) -> dict:
        return {
            "transport": "stdio",
            "command": self.command,
            "args": list(self.args),
            "env": dict(self.env),
        }


def load_zotero_mcp_settings() -> ZoteroMCPSettings:
    configured_command = os.getenv("ZOTERO_MCP_COMMAND", "zotero-mcp").strip()
    command = shutil.which(configured_command) or configured_command
    raw_args = os.getenv(
        "ZOTERO_MCP_ARGS",
        "serve --transport stdio",
    ).strip()
    args = tuple(shlex.split(raw_args, posix=os.name != "nt"))

    server_env = {
        "ZOTERO_LOCAL": os.getenv("ZOTERO_LOCAL", "true"),
    }
    for name in (
        "ZOTERO_API_KEY",
        "ZOTERO_LIBRARY_ID",
        "ZOTERO_LIBRARY_TYPE",
    ):
        value = os.getenv(name)
        if value:
            server_env[name] = value

    return ZoteroMCPSettings(command=command, args=args, env=server_env)
