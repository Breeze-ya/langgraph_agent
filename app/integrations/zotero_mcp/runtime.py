import asyncio
import atexit
import threading
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any

from app.integrations.zotero_mcp.config import load_zotero_mcp_settings


class ZoteroMCPRuntime:
    """在独立事件循环中维护一个进程级 Zotero MCP stdio 会话。"""

    def __init__(self, startup_timeout: float = 30.0) -> None:
        self.startup_timeout = startup_timeout
        self._start_lock = threading.Lock()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session = None
        self._shutdown_event: asyncio.Event | None = None
        self._startup_error: BaseException | None = None

    def call_tool(
        self,
        name: str,
        arguments: dict | None = None,
        timeout: float = 90.0,
    ) -> Any:
        return self.call_tools([(name, arguments or {})], timeout=timeout)[0]

    def call_tools(
        self,
        calls: list[tuple[str, dict]],
        timeout: float = 90.0,
    ) -> list[Any]:
        if not calls:
            return []
        self._ensure_started()
        if self._loop is None or self._session is None:
            raise RuntimeError("Zotero MCP 会话尚未就绪。")
        future = asyncio.run_coroutine_threadsafe(
            self._call_tools_async(calls),
            self._loop,
        )
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"Zotero MCP 调用超过 {timeout:.0f} 秒。") from exc

    def close(self) -> None:
        loop = self._loop
        shutdown_event = self._shutdown_event
        if loop is None or shutdown_event is None or not loop.is_running():
            return
        loop.call_soon_threadsafe(shutdown_event.set)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

    def warm_up(self) -> None:
        if self._session is not None and self._thread and self._thread.is_alive():
            return
        with self._start_lock:
            if self._thread is None or not self._thread.is_alive():
                self._start_thread_locked()

    def _ensure_started(self) -> None:
        if self._session is not None and self._thread and self._thread.is_alive():
            return
        with self._start_lock:
            if self._thread is None or not self._thread.is_alive():
                self._start_thread_locked()
        if not self._ready.wait(timeout=self.startup_timeout):
            raise TimeoutError(
                f"Zotero MCP Server 启动超过 {self.startup_timeout:.0f} 秒。"
            )
        if self._startup_error is not None:
            raise RuntimeError(f"Zotero MCP Server 启动失败：{self._startup_error}")

    def _start_thread_locked(self) -> None:
        self._ready.clear()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._thread_main,
            name="zotero-mcp-runtime",
            daemon=True,
        )
        self._thread.start()

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._session_main())
        finally:
            self._session = None
            self._shutdown_event = None
            self._loop = None
            loop.close()

    async def _session_main(self) -> None:
        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient

            settings = load_zotero_mcp_settings()
            client = MultiServerMCPClient({"zotero": settings.connection()})
            async with client.session("zotero") as session:
                self._session = session
                self._shutdown_event = asyncio.Event()
                self._ready.set()
                await self._shutdown_event.wait()
        except BaseException as exc:
            self._startup_error = exc
            self._ready.set()

    async def _call_tools_async(
        self,
        calls: list[tuple[str, dict]],
    ) -> list[Any]:
        if self._session is None:
            raise RuntimeError("Zotero MCP 会话已关闭。")
        results = await asyncio.gather(
            *(
                self._session.call_tool(name, arguments=arguments)
                for name, arguments in calls
            ),
            return_exceptions=True,
        )
        normalized = []
        for result in results:
            if isinstance(result, BaseException):
                normalized.append({"isError": True, "error": str(result), "content": []})
            elif hasattr(result, "model_dump"):
                normalized.append(result.model_dump(mode="python"))
            else:
                normalized.append(result)
        return normalized


_RUNTIME = ZoteroMCPRuntime()
atexit.register(_RUNTIME.close)


def get_zotero_mcp_runtime() -> ZoteroMCPRuntime:
    return _RUNTIME


def warm_zotero_mcp_in_background() -> None:
    _RUNTIME.warm_up()
