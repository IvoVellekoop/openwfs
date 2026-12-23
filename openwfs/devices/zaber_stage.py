import threading
import time
import weakref

import astropy.units as u
import numpy as np
from astropy.units import Quantity
from serial.tools import list_ports
from zaber_motion import Units, ascii, binary

from ..core import Stage


class _SerialPortConnection:
    """Wrapper for a serial port connection managed by the zaber_motion library.

    This wrapper automatically closes the connection when it is deleted.
    Note: this may not be needed if Zaber already does this automatically,
        but that behavior is not documented.
    Note: do not instantiate this class directly.
        Instead use `_SerialPortConnection.open` to open a connection,
        and re-use an existing connection if possible.
    """

    def __init__(self, port: str, protocol: str):
        self.protocol = protocol.lower()
        if self.protocol == "ascii":
            self.connection = ascii.Connection.open_serial_port(port)
        elif self.protocol == "binary":
            self.connection = binary.Connection.open_serial_port(port)
        else:
            raise ValueError("protocol must be 'ascii' or 'binary'")

    def __del__(self):
        self.connection.close()

    _ports = weakref.WeakValueDictionary()
    _lock = threading.RLock()

    @staticmethod
    def open(port: str, protocol: str | None = None) -> "_SerialPortConnection":
        """Opens a connection to a serial port.

        Establishes or retrieves an existing serial port connection, ensuring that only one connection
        is allowed per port with the same protocol. If a connection for the given port exists but uses
        a different protocol, an exception is raised.

        Args:
            port: The identifier of the serial port, e.g. "COM3"
            protocol ("ascii" | "binary" | None):
                The protocol associated with the connection.
                When 'None' and the port was already open, use the protocol with which it was opened earlier.
                If no port was open, use "ascii".

        Returns:
            _SerialPortConnection: A new or existing serial port connection for the given port.

        Raises:
            RuntimeError: If the specified port is already open with a different protocol.
        """
        with _SerialPortConnection._lock:
            connection = _SerialPortConnection._ports.get(port)
            if connection is not None:
                if protocol is not None and connection.protocol != protocol:
                    raise RuntimeError(f"Port {port} is already open with a different connection class.")
            else:
                connection = _SerialPortConnection(port, protocol or "ascii")
                _SerialPortConnection._ports[port] = connection

            return connection


class ZaberLinearStage(Stage):
    """
    Wrapper for a single Zaber linear stage connected via serial port.

    todo: asynchroneous behavior (now setting the position blocks until the stage has moved completely)
    todo: add a `settle_time` parameter to tell openwfs how long to wait after a move before starting a measurement.
    todo: at the moment it is possible to construct two stage objects referring to the same device. This condition
        should be checked and result in an error being raised.

    Args:
        port: COM port string, e.g. "COM3"
        device_number: index of the device on the port (0-based)
        protocol: "ascii" or "binary"

    Example:
        stage = ZaberLinearStage(port="COM3", device_number=0, protocol="ascii")
        stage.x = 5000 * u.um  # move to 5000 micrometers
        print(stage.x)  # get current position
        stage.home()  # home the stage
    """

    def __init__(
        self,
        port: str,
        device_number: int = 0,
        protocol: str = "ascii",
        axis_number: int = None,
        transform: None | np.ndarray = None,
        backslash_distance: Quantity | None = None,
    ):
        super().__init__(
            self,
            duration=0 * u.ms,
            latency=0 * u.ms,
            num_axis=1,
            transform=transform,
            backslash_distance=backslash_distance,
        )

        # open a serial port connection and store the object to keep the connection alive
        self._serial_port = _SerialPortConnection.open(port, protocol)

        # store device number (for debugging only), and obtain an object for controlling the device
        self._device_number = device_number

        if axis_number is not None and protocol == "binary":
            raise ValueError("axis_number can only be specified for ASCII protocol.")
        try:
            device = self._serial_port.connection.detect_devices()[device_number]
            self._stage = device.get_axis(axis_number) if protocol == "ascii" else device
        except IndexError:
            raise RuntimeError(
                f"No Zaber device found on port {port} at position {device_number} using {protocol} protocol."
            )

    def _get_position(self) -> Quantity[u.um]:
        return self._stage.get_position(unit=Units.LENGTH_MICROMETRES) * u.um

    def _set_position(self, value: Quantity[u.um]):
        super()._start()  # wait for all previous commands to finish
        # Note: at the moment setting the stage position blocks until the stage has
        # moved completely. This should be changed so that 'busy' checks
        # if the movement has finished, but this behavior is not easily supported by
        # the binary Zaber API, which is needed for older stages.
        try:
            self._stage.move_absolute(value.to_value(u.um), Units.LENGTH_MICROMETRES)
        finally:
            # Set the end time to *now*. This tells the framework that it can start using
            # cameras and other detectors.
            # todo: here we should add a stabilization time to take into account
            #   vibrations after the motor stops.
            self._end_time_ns = time.time_ns()

    def home(self):
        self._stage.home()

    @staticmethod
    def list_all_devices():
        """
        List all COM ports and devices connected to them using both ASCII and Binary protocols.
        Works even if some ports are already open by objects.

        Returns: dict { "COMx": [{"protocol": "ascii"|"binary", "devices": [...] }], ... }
        """
        all_devices = {}
        for port in list_ports.comports():
            for protocol in ["ascii", "binary"]:
                try:
                    serial_port = _SerialPortConnection.open(port.device, protocol)
                except RuntimeError:
                    continue  # happens if the port is currently open using a different protocol.
                print(f"Port: {port}")
                try:
                    devices = serial_port.connection.detect_devices()
                    all_devices[port] = {"protocol": protocol, "devices": devices}
                    print(f"  Protocol: {protocol}")
                    for i, d in enumerate(devices):
                        print(f"    Device {i}: {d}")
                except Exception:
                    pass
                serial_port = None  # closes the port

        return all_devices
