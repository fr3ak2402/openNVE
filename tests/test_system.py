"""The computer model on macOS: the name of "About This Mac" instead of only "Mac16,9"."""

import json
import plistlib
import sys

from opennve import system


def _fake(monkeypatch, outputs):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(system, "_run", lambda command, timeout=5: outputs.get(command[0], ""))


def _ioreg(name: str) -> str:
    # ioreg -ar -d 1 -k product-name: the device tree root with product-name as data (zero-terminated)
    tree = [{"IOObjectClass": "IOPlatformExpertDevice", "IORegistryEntryChildren": [], "product-name": name.encode() + b"\0"}]
    return plistlib.dumps(tree).decode()


def test_mac_name_from_the_device_tree(monkeypatch):
    _fake(monkeypatch, {"ioreg": _ioreg("Mac Studio (2025)"), "sysctl": "Mac16,9\n",
                        "system_profiler": json.dumps({"SPHardwareDataType": [{"machine_name": "Mac Studio"}]})})
    assert system._model() == "Mac Studio (2025)"
    assert system._model_identifier() == "Mac16,9"


def test_mac_name_without_the_device_tree(monkeypatch):
    # Intel Macs: system_profiler (no year); without it the identifier
    _fake(monkeypatch, {"sysctl": "MacBookPro16,1\n",
                        "system_profiler": json.dumps({"SPHardwareDataType": [{"machine_name": "MacBook Pro"}]})})
    assert system._model() == "MacBook Pro"
    _fake(monkeypatch, {"sysctl": "MacBookPro16,1\n", "ioreg": "not a property list"})
    assert system._model() == "MacBookPro16,1"


def test_identifier_only_on_macos(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert system._model_identifier() is None
    assert "model_identifier" in system.system_info(devices=False)
