"""Hardware-in-the-Loop (HIL) bridge for connecting real STM32/Arduino/Pi/Jetson boards."""

from sara_sim.hil.protocol import (
    ActuatorPacket,
    SensorPacket,
    actuator_cmd_to_packet,
    packet_to_actuator_cmd,
    packet_to_sensor_frame,
    parse_hil_line,
    sensor_frame_to_packet,
    serialize_hil_packet,
)
from sara_sim.hil.runner import GuiHilStreamPublisher, HILResult, HILSimulationRunner
from sara_sim.hil.transports import (
    HILTransport,
    InMemoryHILTransport,
    SerialHILTransport,
    UdpHILTransport,
    create_inmemory_transport_pair,
)

__all__ = [
    "ActuatorPacket",
    "GuiHilStreamPublisher",
    "HILResult",
    "HILSimulationRunner",
    "HILTransport",
    "InMemoryHILTransport",
    "SensorPacket",
    "SerialHILTransport",
    "UdpHILTransport",
    "actuator_cmd_to_packet",
    "create_inmemory_transport_pair",
    "packet_to_actuator_cmd",
    "packet_to_sensor_frame",
    "parse_hil_line",
    "sensor_frame_to_packet",
    "serialize_hil_packet",
]
