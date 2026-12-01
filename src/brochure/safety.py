"""Checks that keep the app from reading private network addresses (SSRF).

A URL is judged by the addresses its host resolves to, not by its spelling:
"127.1" and "localhost." look harmless as text, but both mean this machine.

Known limit: the name is looked up here and again when the page is downloaded.
A hostile DNS server could answer differently the second time (DNS rebinding).
"""

import ipaddress
import socket
from urllib.parse import urlsplit

ALLOWED_PORTS = {80, 443}
DEFAULT_PORTS = {"http": 80, "https": 443}

# IPv6 ranges that can carry an IPv4 address inside. Normal websites do not need them.
# Listed here because older Python versions treat some of them as global.
IPV4_IN_IPV6 = [
    ipaddress.ip_network("64:ff9b::/96"),    # NAT64
    ipaddress.ip_network("64:ff9b:1::/48"),  # NAT64, local use
    ipaddress.ip_network("2002::/16"),       # 6to4
    ipaddress.ip_network("2001::/32"),       # Teredo
    ipaddress.ip_network("::/96"),           # old IPv4-compatible form
]


class UnsafeURLError(ValueError):
    """The app should not visit this URL. The message is safe to show to users."""


def is_public_ip(text: str) -> bool:
    """True only for an address on the public internet."""
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return False

    if ip.version == 6:
        if ip.ipv4_mapped is not None:  # ::ffff:127.0.0.1 is really 127.0.0.1
            ip = ip.ipv4_mapped
        elif any(ip in network for network in IPV4_IN_IPV6):
            return False

    # is_global alone is not enough: it is True for some multicast addresses.
    return ip.is_global and not (ip.is_multicast or ip.is_reserved)


def _split(url: str) -> tuple[str, int]:
    """Host and port of an allowed URL. Raises UnsafeURLError for everything else."""
    # Libraries disagree about these characters, so one could check a different
    # host than another one visits.
    if "\\" in url or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        raise UnsafeURLError("The address contains characters that are not allowed.")

    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port  # .port raises ValueError for "abc" or 99999
    except ValueError:
        raise UnsafeURLError("That does not look like a website address.") from None

    if parts.scheme not in DEFAULT_PORTS or not host:
        raise UnsafeURLError("Only http and https addresses are allowed.")
    if "@" in parts.netloc:
        raise UnsafeURLError("Addresses with login data are not allowed.")
    if port is None:
        port = DEFAULT_PORTS[parts.scheme]
    if port not in ALLOWED_PORTS:
        raise UnsafeURLError("Only the standard web ports 80 and 443 are allowed.")
    return host, port


def check_public_url(url: str) -> None:
    """Raise UnsafeURLError unless every address behind the URL is public.

    Every address counts, because the download may use any of them.
    """
    host, port = _split(url)
    try:
        answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):  # unknown name, or a name that cannot be encoded
        raise UnsafeURLError("The website address could not be found.") from None

    addresses = {answer[4][0] for answer in answers}
    # all() is True for an empty set, so an empty answer is refused separately.
    if not addresses or not all(is_public_ip(address) for address in addresses):
        raise UnsafeURLError("Local and private network addresses are not allowed.")
