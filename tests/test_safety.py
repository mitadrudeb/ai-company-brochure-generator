"""Offline tests for brochure.safety. DNS is replaced by a fake, so nothing is looked up."""

import ipaddress
import socket

import pytest

from brochure.safety import UnsafeURLError, check_public_url, is_public_ip

PUBLIC_V4 = "93.184.215.14"
PUBLIC_V6 = "2606:2800:21f:cb07:6820:80da:af6b:8b2c"


@pytest.fixture
def dns(monkeypatch):
    """A fake DNS: fill the dictionary with host -> list of addresses."""
    answers = {}

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host not in answers:
            raise socket.gaierror("unknown host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in answers[host]]

    monkeypatch.setattr("brochure.safety.socket.getaddrinfo", fake_getaddrinfo)
    answers["example.com"] = [PUBLIC_V4]
    return answers


# ---------- single addresses ----------

@pytest.mark.parametrize("ip", [PUBLIC_V4, "8.8.8.8", PUBLIC_V6, "::ffff:8.8.8.8"])
def test_public_addresses(ip):
    assert is_public_ip(ip)


@pytest.mark.parametrize("ip", [
    "127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.10", "0.0.0.0",
    "169.254.169.254",       # cloud metadata service
    "100.64.0.1",            # shared range of internet providers
    "224.0.0.1", "ff02::1",  # multicast
    "240.0.0.1", "255.255.255.255",
    "::1", "::", "fe80::1", "fe80::1%eth0", "fd00::1",
    "::ffff:127.0.0.1", "::ffff:10.0.0.1",  # IPv4 inside IPv6
    "64:ff9b::7f00:1",                      # NAT64 form of 127.0.0.1
    "2002:7f00:1::",                        # 6to4 form of 127.0.0.1
    "not an address", "",
])
def test_non_public_addresses(ip):
    assert not is_public_ip(ip)


@pytest.mark.parametrize("ip", [
    "64:ff9b::7f00:1", "64:ff9b:1::1", "2002:7f00:1::", "2001:0:1::1", "::7f00:1",
])
def test_ipv4_in_ipv6_is_refused_even_if_python_calls_it_global(monkeypatch, ip):
    monkeypatch.setattr(ipaddress.IPv6Address, "is_global", True)
    monkeypatch.setattr(ipaddress.IPv6Address, "is_reserved", False)
    assert not is_public_ip(ip)


# ---------- URLs ----------

@pytest.mark.parametrize("url", [
    "https://example.com", "http://example.com/about?x=1",
    "https://example.com:443/", "http://example.com:80/", "HTTPS://EXAMPLE.COM/",
])
def test_accepts_public_urls(dns, url):
    check_public_url(url)  # no exception


def test_accepts_a_host_with_several_public_addresses(dns):
    dns["example.com"] = [PUBLIC_V4, PUBLIC_V6]
    check_public_url("https://example.com")


@pytest.mark.parametrize("url", [
    "ftp://example.com", "file:///etc/passwd", "javascript:alert(1)", "example.com", "", "https://",
])
def test_refuses_other_schemes_and_missing_hosts(dns, url):
    with pytest.raises(UnsafeURLError, match="Only http"):
        check_public_url(url)


@pytest.mark.parametrize("url", [
    "http://example.com:22", "http://example.com:8080", "http://example.com:0",
    "http://example.com:99999", "http://example.com:abc",
])
def test_refuses_other_ports(dns, url):
    with pytest.raises(UnsafeURLError):
        check_public_url(url)


@pytest.mark.parametrize("url", [
    "https://user:secret@example.com", "https://example.com@127.0.0.1/",
])
def test_refuses_login_data(dns, url):
    with pytest.raises(UnsafeURLError, match="login data"):
        check_public_url(url)


# match= makes sure that this check refuses the URL, and not a later one by chance.
@pytest.mark.parametrize("url", [
    "https://example.com\\@127.0.0.1/", "https://example.com /", "https://example.com/a\u00a0b",
    "https://example.com\n/", "https://example.com/\x00", "https://example.com/\x7f",
])
def test_refuses_confusing_characters(dns, url):
    with pytest.raises(UnsafeURLError, match="characters"):
        check_public_url(url)


@pytest.mark.parametrize("host", ["127.1", "2130706433", "0x7f.1", "localhost", "localhost."])
def test_refuses_other_spellings_of_a_local_address(dns, host):
    dns[host] = ["127.0.0.1"]  # what the system really answers for these
    with pytest.raises(UnsafeURLError):
        check_public_url(f"http://{host}/")


def test_refuses_a_name_that_points_to_a_private_address(dns):
    dns["intranet.example.com"] = ["10.0.0.5"]
    with pytest.raises(UnsafeURLError):
        check_public_url("https://intranet.example.com/")


@pytest.mark.parametrize("ips", [[PUBLIC_V4, "10.0.0.5"], ["10.0.0.5", PUBLIC_V4]])
def test_one_private_address_is_enough_to_refuse(dns, ips):
    dns["mixed.example.com"] = ips
    with pytest.raises(UnsafeURLError):
        check_public_url("https://mixed.example.com/")


def test_refuses_an_ipv6_literal(dns):
    dns["::1"] = ["::1"]
    with pytest.raises(UnsafeURLError):
        check_public_url("http://[::1]/")


def test_refuses_a_host_without_any_address(dns):
    dns["empty.example.com"] = []
    with pytest.raises(UnsafeURLError):
        check_public_url("https://empty.example.com/")


def test_unknown_host_is_reported(dns):
    with pytest.raises(UnsafeURLError, match="could not be found"):
        check_public_url("https://unknown.example.com/")


def test_a_host_that_cannot_be_encoded_is_reported(monkeypatch):
    def fail(*args, **kwargs):
        raise UnicodeError("label too long")

    monkeypatch.setattr("brochure.safety.socket.getaddrinfo", fail)
    with pytest.raises(UnsafeURLError):
        check_public_url("https://example.com/")


def test_message_does_not_reveal_the_internal_address(dns):
    dns["intranet.example.com"] = ["10.0.0.5"]
    with pytest.raises(UnsafeURLError) as error:
        check_public_url("https://intranet.example.com/")
    assert "10.0.0.5" not in str(error.value)


def test_error_is_a_value_error():
    assert issubclass(UnsafeURLError, ValueError)  # app.py already handles ValueError
