# SPDX-FileCopyrightText: (c) 2026 Hasek-10
#
# SPDX-License-Identifier: Apache-2.0

import io
import struct

import pytest
from ttxla_tools.serialization import parse_executable

pytestmark = pytest.mark.push


def test_parse_executable_with_padding():
    header = struct.pack("<8s6Q", b"TTSERv00", 1, 2, 4, 2, 7, 2)
    payload = io.BytesIO(header + b"_ab_cd_\x00\xff")
    assert parse_executable(payload) == ("ab", "cd", b"\x00\xff")


def test_parse_executable_with_empty_ir():
    header = struct.pack("<8s6Q", b"TTSERv00", 0, 0, 0, 0, 0, 2)
    assert parse_executable(io.BytesIO(header + b"ab")) == ("", "", b"ab")


def test_parse_executable_truncated_header():
    with pytest.raises(ValueError, match="header"):
        parse_executable(io.BytesIO(b"TTSERv00" + bytes(47)))


@pytest.mark.parametrize(
    "sections, message",
    [
        ((2, 0, 1, 0, 3, 1), "order"),
        ((0, 2, 1, 1, 3, 1), "TTIR and TTNN"),
        ((0, 1, 1, 3, 3, 1), "TTNN and flatbuffer"),
        ((0, 1, 1, 1, 3, 2), "exceeds"),
    ],
)
def test_parse_executable_invalid_sections(sections, message):
    header = struct.pack("<8s6Q", b"TTSERv00", *sections)
    with pytest.raises(ValueError, match=message):
        parse_executable(io.BytesIO(header + b"abcd"))
