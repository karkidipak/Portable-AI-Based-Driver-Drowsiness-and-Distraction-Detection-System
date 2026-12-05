"""mDNS discovery for the local FastAPI backend."""

import ipaddress
import socket
import threading

import psutil
from zeroconf import IPVersion, ServiceInfo, Zeroconf


SERVICE_TYPE = "_drowsiness._tcp.local."
SERVICE_NAME = "Driver Monitor._drowsiness._tcp.local."
SERVICE_PORT = 8000
_WIFI_NAME_MARKERS = ("wi-fi", "wifi", "wireless", "wlan", "802.11", "wlp")

_lock = threading.Lock()
_zeroconf = None
_service_info = None


def _is_usable_ipv4(address):
    try:
        parsed = ipaddress.IPv4Address(address)
    except ipaddress.AddressValueError:
        return False
    return not (
        parsed.is_loopback
        or parsed.is_link_local
        or parsed.is_unspecified
        or parsed.is_multicast
    )


def _default_route_ipv4():
    """Ask the OS which local IPv4 it would use for an outbound connection."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            address = probe.getsockname()[0]
            return address if _is_usable_ipv4(address) else None
    except OSError:
        return None


def get_active_ipv4():
    """Select an active Wi-Fi adapter address, preferring the default route."""
    route_address = _default_route_ipv4()
    candidates = []

    for interface, addresses in psutil.net_if_addrs().items():
        if not any(marker in interface.lower() for marker in _WIFI_NAME_MARKERS):
            continue
        stats = psutil.net_if_stats().get(interface)
        if stats is None or not stats.isup:
            continue
        for address in addresses:
            if address.family == socket.AF_INET and _is_usable_ipv4(address.address):
                candidates.append(address.address)

    if route_address in candidates:
        return route_address
    return sorted(candidates)[0] if candidates else None


def register():
    """Register or refresh the mDNS service and return (ip, port, success)."""
    global _zeroconf, _service_info

    address = get_active_ipv4()
    with _lock:
        if _zeroconf is not None and _service_info is not None:
            registered_address = socket.inet_ntoa(_service_info.addresses[0])
            if registered_address == address:
                return address, SERVICE_PORT, True
            _close_service(_zeroconf, _service_info)
            _zeroconf = None
            _service_info = None

        if address is None:
            print("[WARN] mDNS could not find an active Wi-Fi IPv4 address.", flush=True)
            return None, SERVICE_PORT, False

        try:
            zeroconf = Zeroconf(ip_version=IPVersion.V4Only)
            service_info = ServiceInfo(
                type_=SERVICE_TYPE,
                name=SERVICE_NAME,
                addresses=[socket.inet_aton(address)],
                port=SERVICE_PORT,
                properties={"api": "/status"},
            )
            zeroconf.register_service(service_info)
        except Exception as exc:
            if "zeroconf" in locals():
                try:
                    zeroconf.close()
                except Exception as close_exc:
                    print(f"[WARN] mDNS cleanup failed: {close_exc}", flush=True)
            print(f"[WARN] mDNS registration failed: {exc}", flush=True)
            return address, SERVICE_PORT, False

        _zeroconf = zeroconf
        _service_info = service_info

    print(
        f"[INFO] Selected Wi-Fi IPv4: {address}",
        flush=True,
    )
    print(
        f"[INFO] mDNS service registered: {_service_info.name} "
        f"at {address}:{SERVICE_PORT}",
        flush=True,
    )
    return address, SERVICE_PORT, True


def _close_service(zeroconf, service_info):
    try:
        if service_info is not None:
            zeroconf.unregister_service(service_info)
    except Exception as exc:
        print(f"[WARN] mDNS unregister failed: {exc}", flush=True)
    finally:
        try:
            zeroconf.close()
        except Exception as exc:
            print(f"[WARN] mDNS shutdown failed: {exc}", flush=True)


def unregister():
    """Unregister and close the active mDNS service exactly once."""
    global _zeroconf, _service_info

    with _lock:
        zeroconf = _zeroconf
        service_info = _service_info
        _zeroconf = None
        _service_info = None

    if zeroconf is None:
        return

    _close_service(zeroconf, service_info)
    print("[INFO] mDNS discovery service unregistered.", flush=True)
