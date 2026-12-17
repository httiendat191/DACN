"""Read ordered node references from a raw/zlib OSM PBF snapshot."""
import zlib


def number(data, pos):
    value = 0
    for shift in range(0, 70, 7):
        b = data[pos]
        pos += 1
        value |= (b & 127) << shift
        if b < 128:
            return value, pos
    raise ValueError("Invalid PBF varint")


def fields(data):
    pos = 0
    while pos < len(data):
        tag, pos = number(data, pos)
        wire = tag & 7
        if wire == 0:
            val, pos = number(data, pos)
        else:
            if wire == 2:
                size, pos = number(data, pos)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError("Invalid protobuf field")
            val = data[pos:pos+size]
            pos += size
            if pos > len(data):
                raise ValueError("Truncated protobuf field")
        yield tag >> 3, val


def decode_refs(buf):
    ref = pos = 0
    while pos < len(buf):
        delta, pos = number(buf, pos)
        ref += (delta >> 1) ^ -(delta & 1)
        yield ref


def read_ways(path, wanted, start=0, end=None):
    with path.open("rb") as f:
        f.seek(start)
        while (end is None or f.tell() < end) and (prefix := f.read(4)):
            header = dict(fields(f.read(int.from_bytes(prefix, "big"))))
            blob = f.read(header[3])
            if header[1] != b"OSMData":
                continue
            payload = dict(fields(blob))
            raw = payload.get(1)
            if raw is None:
                if 3 not in payload:
                    raise ValueError("Expected raw or zlib PBF")
                raw = zlib.decompress(payload[3])
            for key, group in fields(memoryview(raw)):
                if key != 2:
                    continue
                for kind, way in fields(group):
                    if kind != 3:
                        continue
                    first, val = next(fields(way))
                    wid = val if first == 1 else dict(fields(way))[1]
                    if wid in wanted:
                        packed = b"".join(v for k, v in fields(way) if k == 8)
                        yield wid, list(decode_refs(packed))

