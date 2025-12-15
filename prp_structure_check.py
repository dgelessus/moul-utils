#!/usr/bin/env python3
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Checks that a PRP's structure is consistent within itself and tries to detect various oddities.

Can optionally also print out all details about the PRP structure (useful for diffing, for example).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import enum
import hashlib
import io
import pathlib
import struct
import sys
from typing import *

def flags_desc_suffix(flags: enum.Flag) -> str:
    if flags:
        return " (" + flags.name + ")"
    else:
        return ""

def read_exact(stream: BinaryIO, byte_count: int) -> bytes:
    """Read byte_count bytes from the stream and raise an exception if too few bytes are read
    (i. e. if EOF was hit prematurely).
    """

    data = stream.read(byte_count)
    if len(data) != byte_count:
        raise EOFError(f"Attempted to read {byte_count} bytes of data, but only got {len(data)} bytes")
    return data

def stream_unpack(stream: BinaryIO, st: Union[struct.Struct, str]) -> tuple[Any, ...]:
    """Unpack data from the stream according to the struct st.

    The number of bytes to read is determined using st.size,
    so variable-sized structs cannot be used with this method.
    """

    if not isinstance(st, struct.Struct):
        st = struct.Struct(st)

    return st.unpack(read_exact(stream, st.size))

def _bit_flip(data: bytes) -> bytes:
    return bytes(~b & 0xff for b in data)

def read_safe_string(stream: BinaryIO) -> bytes:
    (count,) = stream_unpack(stream, "<H")
    if count & 0xf000:
        count &= ~0xf000
    else:
        # Cyan's open-sourced client code says:
        # "Backward compat hack - remove in a week or so (from 6/30/03)"
        # So we prrrobably don't need this anymore in the year of our Lord 2025.
        ##read_exact(stream, 2)
        raise ValueError(f"SafeString byte count ({count:#x}) doesn't have high 4 bits set!")

    string = read_exact(stream, count)
    unmasked_string = _bit_flip(string)

    if string and not string[0] & 0x80:
        raise ValueError(f"SafeString seems to be in cleartext: {string} (unmasked: {unmasked_string})")

    return unmasked_string

def bit_numbers_from_int(bits: int) -> Iterable[int]:
    if bits < 0:
        raise ValueError("Cannot convert negative integer to bit set")

    i = 0
    while bits:
        if bits & 1:
            yield i
        bits >>= 1
        i += 1

def can_split_sequence_number(sequence_number: int) -> bool:
    """Check whether the given sequence number can be safely split using :func:`split_sequence_number`."""

    # Sequence numbers up to and including 32 (0x20) are local-only or otherwise special.
    # Sequence number 0xff000000 is reserved for the server.
    # Sequence numbers 0xff000001 through 0xff010000 (inclusive) are in the reserved/global range,
    # but cannot be parsed meaningfully
    # (the age prefix number comes out as 0,
    # which is non-global and so should be encoded differently).
    # Sequence number 0xffffffff is invalid.
    return sequence_number in range(0x21, 0xffffffff) and sequence_number not in range(0xff000000, 0xff010001)


def split_sequence_number(sequence_number: int) -> tuple[int, int]:
    """Split a sequence number (from a location) into its prefix (age) and suffix (page) parts.

    :raises ValueError: If the sequence number is out of range, ambiguous, or has a known special meaning.
    """

    if sequence_number not in range(0x100000000):
        raise ValueError(f"Sequence number out of range: {sequence_number:#x}")
    elif not can_split_sequence_number(sequence_number):
        raise ValueError(f"Sequence number has special meaning and shouldn't be split: {sequence_number:#x}")

    if sequence_number in range(0xff010001, 0xffffffff):
        sequence_number -= 0xff000001
        age = -(sequence_number >> 16)
    else:
        sequence_number -= 33
        age = sequence_number >> 16

    page = sequence_number & 0xffff
    # Decode "common" page numbers as negative for readability.
    # The cutoff at >= -32 matches libHSPlasma.
    if page >= 0x10000 - 32:
        page -= 0x10000

    return age, page

@dataclasses.dataclass(frozen=True, order=True)
class Location(object):
    class Flags(enum.IntFlag):
        local_only = 1 << 0
        volatile = 1 << 1
        reserved = 1 << 2
        built_in = 1 << 3
        itinerant = 1 << 4

    supported_flags: ClassVar[Location.Flags] = (
        Flags.local_only
        | Flags.volatile
        | Flags.reserved
        | Flags.built_in
        | Flags.itinerant
    )

    sequence_number: int
    flags: Location.Flags

    @classmethod
    def from_stream(cls, stream: BinaryIO) -> Location:
        sequence_number, flags = stream_unpack(stream, "<IH")
        return cls(sequence_number, Location.Flags(flags))

    def __str__(self) -> str:
        ret = f"0x{self.sequence_number:>08x}"
        if can_split_sequence_number(self.sequence_number):
            age_number, page_number = split_sequence_number(self.sequence_number)
            ret += f" <{age_number}|{page_number}>"

        if self.flags:
            ret += f", {self.flags.name}"

        return f"({ret})"

def is_keyed_object_class_index(class_index: int) -> bool:
    return class_index in range(0x200)

def name_sort_key(name: bytes) -> Any:
    # Sort case-insensitively,
    # but use case-sensitive sorting to break ties
    # between names that differ only in case.
    return name.lower(), name

@dataclasses.dataclass(frozen=True)
class Uoid(object):
    class Flags(enum.IntFlag):
        has_clone_ids = 1 << 0
        has_load_mask = 1 << 1

    supported_flags: ClassVar[Uoid.Flags] = (
        Flags.has_clone_ids
        | Flags.has_load_mask
    )

    flags: Uoid.Flags
    location: Location
    load_mask: Optional[int]
    class_index: int
    id: int
    name: bytes
    clone_ids: Optional[tuple[int, int, int]]

    @classmethod
    def from_stream(cls, stream: BinaryIO) -> Uoid:
        (flags,) = read_exact(stream, 1)
        flags = Uoid.Flags(flags)
        location = Location.from_stream(stream)

        if Uoid.Flags.has_load_mask in flags:
            (load_mask,) = read_exact(stream, 1)
        else:
            load_mask = None

        class_index, object_id = stream_unpack(stream, "<HI")
        name = read_safe_string(stream)

        if Uoid.Flags.has_clone_ids in flags:
            clone_ids = stream_unpack(stream, "<HHI")
        else:
            clone_ids = None

        return cls(flags, location, load_mask, class_index, object_id, name, clone_ids)

    def sort_key(self) -> Any:
        return self.location, self.class_index, name_sort_key(self.name), self.load_mask, self.id, self.clone_ids

@dataclasses.dataclass(frozen=True)
class PRPHeader(object):
    MOUL_PRP_VERSION_MAGIC: ClassVar[bytes] = b"\x06\x00\x00\x00"

    location: Location
    age_name: bytes
    page_name: bytes
    plasma_major_version: int
    body_length: int # "checksum"
    data_offset: int
    index_offset: int
    class_versions: list[tuple[int, int]]

    @classmethod
    def from_stream(cls, stream: BinaryIO) -> PRPHeader:
        prp_version_magic = read_exact(stream, 4)
        if prp_version_magic != cls.MOUL_PRP_VERSION_MAGIC:
            raise ValueError(f"Not a valid MOUL(a) PRP: expected version/magic number {cls.MOUL_PRP_VERSION_MAGIC.hex()}, but found {prp_version_magic.hex()}")

        location = Location.from_stream(stream)
        age_name = read_safe_string(stream)
        page_name = read_safe_string(stream)
        plasma_major_version, body_length, data_offset, index_offset, class_versions_count = stream_unpack(stream, "<HIIIH")

        class_versions = []
        for _ in range(class_versions_count):
            class_versions.append(stream_unpack(stream, "<HH"))

        return cls(location, age_name, page_name, plasma_major_version, body_length, data_offset, index_offset, class_versions)

@dataclasses.dataclass(frozen=True)
class Key(object):
    uoid: Uoid
    data_offset: int
    data_length: int

    @classmethod
    def from_stream(cls, stream: BinaryIO) -> Key:
        uoid = Uoid.from_stream(stream)
        data_offset, data_length = stream_unpack(stream, "<II")
        return cls(uoid, data_offset, data_length)

@dataclasses.dataclass(frozen=True)
class KeyList(object):
    class Flags(enum.IntFlag):
        unsorted = 1 << 0

    supported_flags: ClassVar[KeyList.Flags] = Flags.unsorted

    body_length: int
    flags: KeyList.Flags
    keys: list[Key]

    @classmethod
    def from_stream(cls, stream: BinaryIO) -> KeyList:
        body_length, flags, key_count = stream_unpack(stream, "<IBI")

        keys = []
        for _ in range(key_count):
            keys.append(Key.from_stream(stream))

        return cls(body_length, KeyList.Flags(flags), keys)

ERROR = "ERROR"
WARNING = "WARNING"
UNSORTED = "UNSORTED"

all_problem_kinds = [
    ERROR,
    WARNING,
    UNSORTED,
]

def check_prp_header(prp_path: pathlib.Path, header: PRPHeader, header_end_offset: int, total_length: int, *, print_func: Optional[Callable[[str], None]]) -> Iterable[tuple[str, str]]:

    if print_func:
        print_func("page info (PRP header):")
        print_func(f"\tsequence number: {header.location.sequence_number:#x}")

    if can_split_sequence_number(header.location.sequence_number):
        age_number, page_number = split_sequence_number(header.location.sequence_number)
        decoded_location = f"<{age_number}|{page_number}>"
        if page_number < 0:
            if Location.Flags.built_in not in header.location.flags:
                yield ERROR, f"Page number {page_number} ({page_number & 0xffff:#x}) in PRP header is in \"common\" range, but the \"built-in\" flag isn't set in the location flags"
        elif Location.Flags.built_in in header.location.flags:
            yield ERROR, f"Page number {page_number} ({page_number:#x}) in PRP header isn't in \"common\" range, but the \"built-in\" flag is set in the location flags"
    else:
        yield ERROR, f"Sequence number in PRP header is special or invalid: 0x{header.location.sequence_number:>08x}"
        decoded_location = f"<special or invalid: 0x{header.location.sequence_number:>08x}>"

    if header.location.sequence_number >= 0xff000000:
        if Location.Flags.reserved not in header.location.flags:
            yield ERROR, f"Sequence number 0x{header.location.sequence_number:>08x} in PRP header is in reserved range, but the \"reserved\" flag isn't set in the location flags"
    elif Location.Flags.reserved in header.location.flags:
        yield ERROR, f"Sequence number 0x{header.location.sequence_number:>08x} in PRP header isn't in reserved range, but the \"reserved\" flag is set in the location flags"

    if print_func:
        print_func(f"\t\tdecoded sequence number: {decoded_location}")

    if print_func:
        print_func(f"\tlocation flags: 0x{header.location.flags.value:04x}{flags_desc_suffix(header.location.flags)}")

    if Location.Flags.local_only in header.location.flags:
        yield WARNING, 'Location flags in PRP header contain unusual "local-only" flag'
    if Location.Flags.volatile in header.location.flags:
        yield WARNING, 'Location flags in PRP header contain unusual "volatile" flag'

    unsupported_flags = header.location.flags & ~Location.supported_flags
    if unsupported_flags:
        yield ERROR, f"Unsupported location flags in PRP header: {unsupported_flags.value:#x}"

    for byte in header.age_name:
        if byte not in range(0x20, 0x7f):
            yield ERROR, f"Non-ASCII or non-printable character 0x{byte:>02x} in age name: {header.age_name!r}"
            age_name_str = None
            break
    else:
        age_name_str = header.age_name.decode("ascii")
        if print_func:
            print_func(f"\tage name: {age_name_str}")

    for byte in header.page_name:
        if byte not in range(0x20, 0x7f):
            yield ERROR, f"Non-ASCII or non-printable character 0x{byte:>02x} in page name: {header.page_name!r}"
            page_name_str = None
            break
    else:
        page_name_str = header.page_name.decode("ascii")
        if print_func:
            print_func(f"\tpage name: {page_name_str}")

    if age_name_str is not None and page_name_str is not None:
        expected_file_name = f"{age_name_str}_District_{page_name_str}.prp"
        if prp_path.name != expected_file_name:
            yield ERROR, f"Age/page name in PRP doesn't match file name {prp_path.name} - expected {expected_file_name}"

    if print_func:
        print_func(f"\tPlasma 2.0 version: {header.plasma_major_version}.x")
        print_func(f'\tbody length ("checksum"): {header.body_length} ({header.body_length:#x}) bytes')
        print_func(f'\tdata start offset: {header.data_offset} ({header.data_offset:#x}) bytes')
        print_func(f'\tindex (keyring) start offset: {header.index_offset} ({header.index_offset:#x}) bytes')

    if header.body_length >= total_length:
        yield ERROR, f'"Checksum" (body length) {header.body_length:#x} is greater than total file length {total_length:#x} - truncated PRP file?'

    if header.data_offset < header_end_offset:
        yield ERROR, f"Data start offset {header.data_offset:#x} is before end of header {total_length:#x}"
    if header.data_offset > header_end_offset:
        yield WARNING, f"Gap between PRP header and data: {header_end_offset:#x} < {header.data_offset:#x}"
    if header.data_offset >= total_length:
        yield ERROR, f"Data start offset {header.data_offset:#x} is greater than total file length {total_length:#x} - truncated PRP file?"

    if header.index_offset < header_end_offset:
        yield ERROR, f"Index start offset {header.index_offset:#x} is before end of header {total_length:#x}"
    if header.index_offset >= total_length:
        yield ERROR, f"Index start offset {header.index_offset:#x} is greater than total file length {total_length:#x} - truncated PRP file?"

    if header.data_offset > header.index_offset:
        yield ERROR, f"Data start offset {header.data_offset:#x} is after index start offset {header.index_offset:#x} - this might technically work for Plasma, but this script is now very confused and will probably report many errors"

    actual_body_length = total_length - header.data_offset
    if actual_body_length != header.body_length:
        yield ERROR, f'\t"Checksum" mismatch: header declares body length {header.body_length:#x}, but actual body length is {actual_body_length:#x} ({total_length:#x} - {header.data_offset:#x})'

    if print_func:
        print_func(f"\t{len(header.class_versions)} class versions:")

    class_versions_map = {}
    for class_index, version in header.class_versions:
        if class_index in class_versions_map:
            yield ERROR, f"Class versions map contains multiple entries for class index 0x{class_index:>04x}: versions {class_versions_map[class_index]} and {version}"
        else:
            class_versions_map[class_index] = version

        if print_func:
            print_func(f"\t\tclass 0x{class_index:>04x}: version {version}")

    if sorted(header.class_versions) != header.class_versions:
        yield UNSORTED, "Class versions aren't sorted by class index"

def check_prp_key(page_location: Location, class_index: int, key: Key, *, print_func: Optional[Callable[[str], None]]) -> Iterable[tuple[str, str]]:
    if print_func:
        name = repr(key.uoid.name).removeprefix("b")
        print_func(f"\t\t[{key.uoid.id}] {name}:")

        if key.uoid.flags:
            print_func(f"\t\t\tUOID flags: 0x{key.uoid.flags:>02x}{flags_desc_suffix(key.uoid.flags)}")

    unsupported_flags = key.uoid.flags & ~Uoid.supported_flags
    if unsupported_flags:
        yield ERROR, f"Unsupported UOID flags in key with class 0x{key.uoid.class_index:>04x}, ID {key.uoid.id}, name {key.uoid.name!r}: {unsupported_flags.value:#x}"

    if key.uoid.location != page_location:
        yield ERROR, f"Key with class 0x{key.uoid.class_index:>04x}, ID {key.uoid.id}, name {key.uoid.name!r} has location {key.uoid.location}, which doesn't match the location {page_location} in the PRP header"

    if print_func:
        if key.uoid.load_mask is not None:
            print_func(f"\t\t\tload mask: 0x{key.uoid.load_mask:>02x}")

    if key.uoid.class_index != class_index:
        yield ERROR, f"Key with class 0x{key.uoid.class_index:>04x}, ID {key.uoid.id}, name {key.uoid.name!r} is in key list for a different class 0x{class_index:>04x}"

    if key.uoid.clone_ids is not None:
        yield ERROR, f"Key with class 0x{key.uoid.class_index:>04x}, ID {key.uoid.id}, name {key.uoid.name!r} has clone IDs: {key.uoid.clone_ids}"

    if print_func:
        print_func(f"\t\t\tdata start offset: {key.data_offset} ({key.data_offset:#x}) bytes")
        print_func(f"\t\t\tdata length: {key.data_length} ({key.data_length:#x}) bytes")

def check_prp_key_list(page_location: Location, class_index: int, key_list: KeyList, actual_body_length: int, *, print_func: Optional[Callable[[str], None]]) -> Iterable[tuple[str, str]]:
    if print_func:
        print_func(f"key list for class 0x{class_index:>04x}:")

    if not is_keyed_object_class_index(class_index):
        yield ERROR, f"Keyring contains a key list for class index 0x{class_index:>04x}, which isn't in the range for keyed object class indices"

    if print_func:
        print_func(f"\tbody length: {key_list.body_length} ({key_list.body_length:#x}) bytes")

    if key_list.body_length != actual_body_length:
        yield ERROR, f"Key list for class 0x{class_index:>04x} claims to have a body length of {key_list.body_length:#x} bytes, but the actual body length is {actual_body_length:#x} bytes"

    if print_func:
        print_func(f"\tflags: 0x{key_list.flags.value:>02x}{flags_desc_suffix(key_list.flags)}")

    unsupported_flags = key_list.flags & ~KeyList.supported_flags
    if unsupported_flags:
        yield ERROR, f"Unsupported flags in key list for class 0x{class_index:>04x}: {unsupported_flags.value:#x}"

    if print_func:
        print_func(f"\t{len(key_list.keys)} keys:")

    keys_by_id = {}
    keys_by_name = {}
    expected_id = 1
    for key in key_list.keys:
        if key.uoid.id == 0:
            yield ERROR, f"Key list for class 0x{class_index:>04x} contains key without an ID: name {key.uoid.name!r}"
        else:
            if key.uoid.id in keys_by_id:
                yield ERROR, f"Key list for class 0x{class_index:>04x} contains multiple keys with ID {key.uoid.id}: names {keys_by_id[key.uoid.id].uoid.name!r} and {key.uoid.name!r}"
            else:
                keys_by_id[key.uoid.id] = key

            if key.uoid.id != expected_id:
                yield UNSORTED, f"Key list for class 0x{class_index:>04x} has non-contiguous object IDs: expected ID {expected_id}, but found {key.uoid.id}"
                expected_id = key.uoid.id

        if key.uoid.name in keys_by_name:
            yield ERROR, f"Key list for class 0x{class_index:>04x} contains multiple keys with name {key.uoid.name!r}: IDs {keys_by_name[key.uoid.name].uoid.id} and {key.uoid.id}"
        else:
            keys_by_name[key.uoid.name] = key

        yield from check_prp_key(page_location, class_index, key, print_func=print_func)

        expected_id += 1

    if sorted(key_list.keys, key=lambda k: name_sort_key(k.uoid.name)) != key_list.keys:
        yield UNSORTED, f"Key list for class 0x{class_index:>04x} isn't sorted alphabetically"
        if KeyList.Flags.unsorted not in key_list.flags:
            yield WARNING, f"Key list flags for class 0x{class_index:>04x} indicate that it's sorted alphabetically, but it isn't"

def check_prp_keyring(page_location: Location, keyring: list[tuple[int, KeyList, int]], *, print_func: Optional[Callable[[str], None]]) -> Iterable[tuple[str, str]]:
    if print_func:
        print_func(f"PRP index (keyring): {len(keyring)} classes:")

    keyring_map = {}
    for class_index, key_list, actual_body_length in keyring:
        if class_index in keyring_map:
            yield ERROR, f"Keyring contains multiple key lists for class index 0x{class_index:>04x}"
        else:
            keyring_map[class_index] = key_list

        yield from check_prp_key_list(page_location, class_index, key_list, actual_body_length, print_func=print_func)

    if sorted(keyring, key=lambda t: t[0]) != keyring:
        yield UNSORTED, "Keyring isn't sorted by class index"

def check_prp_object_data(prp_stream: BinaryIO, header: PRPHeader, keyring: list[tuple[int, KeyList, int]], *, print_func: Optional[Callable[[str], None]]) -> Iterable[tuple[str, str]]:
    all_keys = []
    for class_index, key_list, _ in keyring:
        all_keys.extend(key_list.keys)

    all_keys_in_data_order = sorted(all_keys, key=lambda k: (k.data_offset, k.data_length))
    if all_keys != all_keys_in_data_order:
        yield UNSORTED, f"Object data is in a different order than the keys (this may be the work of plPageOptimizer)"

    expected_data_offset = header.data_offset
    for key in all_keys_in_data_order:
        ko_data_end_offset = key.data_offset + key.data_length
        if key.data_offset < header.data_offset:
            yield ERROR, f"Data for object with class 0x{key.uoid.class_index:04x}, ID {key.uoid.id}, name {key.uoid.name!r} starts before PRP data start: {key.data_offset} ({key.data_offset:#x}) < {header.data_offset} ({header.data_offset:#x})"
        if ko_data_end_offset > header.index_offset:
            yield ERROR, f"Data for object with class 0x{key.uoid.class_index:04x}, ID {key.uoid.id}, name {key.uoid.name!r} ends beyond PRP index start: {ko_data_end_offset} ({ko_data_end_offset:#x}) > {header.index_offset} ({header.index_offset:#x})"

        if key.data_offset < expected_data_offset:
            yield ERROR, f"Data for object with class 0x{key.uoid.class_index:04x}, ID {key.uoid.id}, name {key.uoid.name!r} overlaps a preceding object: {key.data_offset} ({key.data_offset:#x}) < {expected_data_offset} ({expected_data_offset:#x})"
        elif key.data_offset > expected_data_offset:
            yield WARNING, f"Gap in PRP data before object with class 0x{key.uoid.class_index:04x}, ID {key.uoid.id}, name {key.uoid.name!r}: {expected_data_offset} ({expected_data_offset:#x}) < {key.data_offset} ({key.data_offset:#x})"

        prp_stream.seek(key.data_offset)
        ko_class_index, ko_key_not_nil = stream_unpack(prp_stream, "<HB")

        if ko_class_index != key.uoid.class_index:
            yield ERROR, f"Data for object with class 0x{key.uoid.class_index:04x}, ID {key.uoid.id}, name {key.uoid.name!r} contains different class index 0x{ko_class_index:04x}"

        if ko_key_not_nil == 0:
            yield ERROR, f"Data for object with class 0x{key.uoid.class_index:04x}, ID {key.uoid.id}, name {key.uoid.name!r} contains a nil key"
        elif ko_key_not_nil != 1:
            yield ERROR, f"Data for object with class 0x{key.uoid.class_index:04x}, ID {key.uoid.id}, name {key.uoid.name!r} contains an unexpected value in the key nil byte: 0x{ko_key_not_nil:>02x}"

        ko_uoid = Uoid.from_stream(prp_stream)
        if ko_uoid != key.uoid:
            yield ERROR, f"Data for object with class 0x{key.uoid.class_index:04x}, ID {key.uoid.id}, name {key.uoid.name!r} contains a different UOID: {ko_uoid}"

        ko_header_end_offset = prp_stream.tell()
        if ko_header_end_offset > ko_data_end_offset:
            yield ERROR, f"Data for object with class 0x{key.uoid.class_index:04x}, ID {key.uoid.id}, name {key.uoid.name!r} is too short for a hsKeyedObject header: {ko_header_end_offset} ({ko_header_end_offset:#x}) > {ko_data_end_offset} ({ko_data_end_offset:#x})"

        expected_data_offset = ko_data_end_offset

    if expected_data_offset < header.index_offset:
        yield WARNING, f"Gap between PRP data and index sections: {expected_data_offset} ({expected_data_offset:#x}) < {header.index_offset} ({header.index_offset:#x})"

    if print_func:
        all_keys.sort(key=lambda k: k.uoid.sort_key())

        print_func("")
        print_func(f"object IDs for all {len(all_keys)} keys, sorted:")
        for key in all_keys:
            name = repr(key.uoid.name).removeprefix("b")
            print_func(f"[{key.uoid.class_index:>04x}] {name}:")
            print_func(f"\tID: {key.uoid.id}")

        print_func("")
        print_func(f"data offsets for all {len(all_keys)} keys, sorted:")
        for key in all_keys:
            name = repr(key.uoid.name).removeprefix("b")
            print_func(f"[{key.uoid.class_index:>04x}] {name}:")
            print_func(f"\tdata offset: {key.data_offset} ({key.data_offset:#x}) bytes")

        print_func("")
        print_func(f"object data for all {len(all_keys)} keys, sorted:")
        for key in all_keys:
            name = repr(key.uoid.name).removeprefix("b")
            print_func(f"[{key.uoid.class_index:>04x}] {name}:")
            print_func(f"\tdata length: {key.data_length} ({key.data_length:#x}) bytes")

            prp_stream.seek(key.data_offset)
            data = read_exact(prp_stream, key.data_length)
            hexdigest = hashlib.sha256(data).hexdigest()
            print_func(f"\thash: sha256:{hexdigest}")

def check_prp(prp_path: pathlib.Path, prp_stream: BinaryIO, *, print_func: Optional[Callable[[str], None]]) -> Iterable[tuple[str, str]]:
    assert prp_stream.tell() == 0

    if print_func:
        print_func(f"file name: {prp_path.name}")

        hasher_md5 = hashlib.md5()
        hasher_sha1 = hashlib.sha1()
        hasher_sha256 = hashlib.sha256()
        while chunk := prp_stream.read(4*1024*1024):
            hasher_md5.update(chunk)
            hasher_sha1.update(chunk)
            hasher_sha256.update(chunk)

        total_length = prp_stream.tell()

        print_func(f"size: {total_length} ({total_length:#x}) bytes")
        print_func("hashes:")
        print_func(f"\tmd5:{hasher_md5.hexdigest()}")
        print_func(f"\tsha1:{hasher_sha1.hexdigest()}")
        print_func(f"\tsha256:{hasher_sha256.hexdigest()}")
        print_func("")
    else:
        total_length = prp_stream.seek(0, io.SEEK_END)

    prp_stream.seek(0)
    header = PRPHeader.from_stream(prp_stream)
    header_end_offset = prp_stream.tell()
    assert header_end_offset <= total_length

    yield from check_prp_header(prp_path, header, header_end_offset, total_length, print_func=print_func)

    if print_func:
        print_func("")

    prp_stream.seek(header.index_offset)
    assert prp_stream.tell() == header.index_offset

    (keyring_class_count,) = stream_unpack(prp_stream, "<I")

    keyring = []
    for i in range(keyring_class_count):
        (class_index,) = stream_unpack(prp_stream, "<H")
        # Add 4 for the 32-bit length field,
        # which isn't part of the key list body.
        body_start_offset = prp_stream.tell() + 4
        key_list = KeyList.from_stream(prp_stream)
        body_end_offset = prp_stream.tell()
        actual_length = body_end_offset - body_start_offset
        keyring.append((class_index, key_list, actual_length))

    index_end_offset = prp_stream.tell()
    if index_end_offset < total_length:
        yield WARNING, f"Gap between PRP data and index: {index_end_offset} ({index_end_offset:#x}) < {total_length} ({total_length:#x})"

    yield from check_prp_keyring(header.location, keyring, print_func=print_func)
    yield from check_prp_object_data(prp_stream, header, keyring, print_func=print_func)

def do_check(paths: Sequence[str], check_sorting: bool, progress: bool, verbose: bool) -> NoReturn:
    files_with_problems = collections.Counter()
    prp_paths = []
    for path_str in paths:
        path = pathlib.Path(path_str)
        if path.is_dir():
            child_prp_paths = []
            for child_path in path.glob("*.prp"):
                if not child_path.name.startswith("."):
                    child_prp_paths.append(child_path)

            if not child_prp_paths:
                print(f"{WARNING}: No PRP files found in directory {path}", file=sys.stderr)
                files_with_problems[WARNING] += 1
                continue

            child_prp_paths.sort()
            prp_paths += child_prp_paths
        else:
            prp_paths.append(path)

    for prp_path in prp_paths:
        current_problem_counts = collections.Counter()
        try:
            with open(prp_path, "rb") as prp_stream:
                print_func = print if verbose else None
                for kind, message in check_prp(prp_path, prp_stream, print_func=print_func):
                    if kind == UNSORTED and not check_sorting:
                        continue

                    print(f"{kind}: {message}", file=sys.stderr)
                    current_problem_counts[kind] += 1
        except Exception as exc:
            print(f"{ERROR}: Unhandled internal exception while checking PRP file {prp_path!r}: {type(exc).__module__}.{type(exc).__qualname__}: {exc}", file=sys.stderr)
            current_problem_counts[ERROR] += 1

        printed = False
        if current_problem_counts[ERROR] > 0:
            print(f"{prp_path}: {ERROR}: {current_problem_counts[ERROR]} errors", file=sys.stderr)
            printed = True
        if current_problem_counts[WARNING] > 0:
            print(f"{prp_path}: {WARNING}: {current_problem_counts[WARNING]} warnings", file=sys.stderr)
            printed = True
        if current_problem_counts[UNSORTED] > 0:
            print(f"{prp_path}: {UNSORTED}: {current_problem_counts[UNSORTED]} sorting issues", file=sys.stderr)
            printed = True

        if progress and not printed:
            print(f"{prp_path}: OK")

        if verbose:
            print()

        for kind in all_problem_kinds:
            if current_problem_counts[kind] > 0:
                files_with_problems[kind] += 1

    if not prp_paths:
        print(f"summary: {WARNING}: No PRP files processed")
    elif len(prp_paths) > 1:
        printed = False
        if files_with_problems[ERROR] > 0:
            print(f"summary: {ERROR}: Found errors in {files_with_problems[ERROR]} PRPs (of {len(prp_paths)} total)", file=sys.stderr)
            printed = True
        if files_with_problems[WARNING] > 0:
            print(f"summary: {WARNING}: Found warnings in {files_with_problems[WARNING]} PRPs (of {len(prp_paths)} total)", file=sys.stderr)
            printed = True
        if files_with_problems[UNSORTED] > 0:
            print(f"summary: {UNSORTED}: Found sorting issues in {files_with_problems[UNSORTED]} PRPs (of {len(prp_paths)} total)", file=sys.stderr)
            printed = True

        if not printed:
            print(f"summary: OK: No problems found in {len(prp_paths)} PRPs")

    sys.exit(1 if files_with_problems[ERROR] > 0 else 0)

def main() -> NoReturn:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-sorting", action="store_true", help="Check that lists of classes and objects are sorted")
    ap.add_argument("--no-progress", action="store_false", dest="progress", help="Don't print progress messages for each file, only errors and warnings")
    ap.add_argument("-v", "--verbose", action="store_true", help="Also print out the PRP structure while checking")
    ap.add_argument("prp", nargs="+", help="PRP file(s) to check/print (also accepts directories containing PRPs)")

    args = ap.parse_args()

    # Python tries to be "helpful" on Windows by converting \n to \r\n.
    # Disable this automatic translation (except when stdout is an interactive console, to avoid breakage).
    if sys.platform == "win32":
        try:
            stdout_isatty = sys.stdout.isatty()
        except AttributeError:
            stdout_isatty = False

        if not stdout_isatty:
            sys.stdout.reconfigure(newline="")

    do_check(args.prp, check_sorting=args.check_sorting, progress=args.progress, verbose=args.verbose)

if __name__ == "__main__":
    main()
