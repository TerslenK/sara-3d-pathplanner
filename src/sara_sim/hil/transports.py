"""Pluggable HIL transports: UDP socket (zero dependencies), USB Serial (pyserial), & In-Memory."""

from __future__ import annotations

import queue
import socket
from abc import ABC, abstractmethod
from typing import Any


class HILTransport(ABC):
    """Line-oriented transport abstraction connecting SARA plant to external hardware."""

    @abstractmethod
    def send_line(self, line: str) -> None:
        """Send one newline-terminated UTF-8 JSON frame."""

    @abstractmethod
    def recv_line(self, timeout_s: float) -> str | None:
        """Receive one JSON line within ``timeout_s`` seconds, or return None on timeout."""

    @abstractmethod
    def close(self) -> None:
        """Close underlying OS handles cleanly."""

    def __enter__(self) -> HILTransport:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class UdpHILTransport(HILTransport):
    """Zero-dependency UDP NDJSON transport for Raspberry Pi, Jetson, ROS2, or localhost HIL."""

    def __init__(
        self,
        listen_host: str = "127.0.0.1",
        listen_port: int = 9001,
        remote_host: str = "127.0.0.1",
        remote_port: int = 9002,
        buffer_bytes: int = 8192,
    ) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((listen_host, listen_port))
        self.local_addr = self._sock.getsockname()
        self.remote_addr = (remote_host, remote_port)
        self._buf_bytes = buffer_bytes

    def send_line(self, line: str) -> None:
        payload = (line.rstrip("\r\n") + "\n").encode("utf-8")
        self._sock.sendto(payload, self.remote_addr)

    def recv_line(self, timeout_s: float) -> str | None:
        self._sock.settimeout(max(0.001, timeout_s))
        try:
            data, _ = self._sock.recvfrom(self._buf_bytes)
        except TimeoutError:
            return None
        text = data.decode("utf-8", errors="ignore").strip()
        return text if text else None

    def close(self) -> None:
        self._sock.close()


class SerialHILTransport(HILTransport):
    """USB-Serial / UART NDJSON transport for STM32, Arduino, Teensy, and Pixhawk HIL.

    Requires optional ``pyserial`` (install via ``uv sync --extra hil``).
    """

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        timeout_s: float = 0.1,
    ) -> None:
        try:
            import serial  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "SerialHILTransport requires pyserial. Install with: uv sync --extra hil"
            ) from exc
        self._ser: Any = serial.Serial(port=port, baudrate=baudrate, timeout=timeout_s)

    def send_line(self, line: str) -> None:
        payload = (line.rstrip("\r\n") + "\n").encode("utf-8")
        self._ser.write(payload)
        self._ser.flush()

    def recv_line(self, timeout_s: float) -> str | None:
        self._ser.timeout = max(0.001, timeout_s)
        raw: bytes = self._ser.readline()
        if not raw:
            return None
        text = raw.decode("utf-8", errors="ignore").strip()
        return text if text else None

    def close(self) -> None:
        if getattr(self, "_ser", None) is not None and self._ser.is_open:
            self._ser.close()


class InMemoryHILTransport(HILTransport):
    """Deterministic paired queue transport for fast headless unit testing."""

    def __init__(self, tx_q: queue.Queue[str], rx_q: queue.Queue[str]) -> None:
        self._tx = tx_q
        self._rx = rx_q

    def send_line(self, line: str) -> None:
        self._tx.put(line.rstrip("\r\n"))

    def recv_line(self, timeout_s: float) -> str | None:
        try:
            return self._rx.get(timeout=max(0.001, timeout_s))
        except queue.Empty:
            return None

    def close(self) -> None:
        return None


def create_inmemory_transport_pair() -> tuple[InMemoryHILTransport, InMemoryHILTransport]:
    """Return ``(sim_side, board_side)`` paired in-memory HIL transports."""
    q_sim_to_board: queue.Queue[str] = queue.Queue()
    q_board_to_sim: queue.Queue[str] = queue.Queue()
    return (
        InMemoryHILTransport(q_sim_to_board, q_board_to_sim),
        InMemoryHILTransport(q_board_to_sim, q_sim_to_board),
    )
