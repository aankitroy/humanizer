"""Strip metadata from PNG, JPEG and WebP files without re-encoding.

Works at the container level: metadata chunks/segments are dropped and the
compressed image data is copied byte for byte, so pixels are unchanged.
Colour information (ICC profiles, sRGB/gamma, Adobe colour transform) is kept so
the image looks the same.

What is removed: EXIF, XMP, IPTC/Photoshop, comments, PNG text chunks (where
Stable Diffusion, ComfyUI etc. store prompts and settings), and C2PA / JUMBF
content credentials. Invisible watermarks embedded in the pixels themselves
(e.g. SynthID) are NOT affected; this only removes metadata.
"""

import re
import struct

# Byte patterns inside removed metadata that point to AI generation.
AI_HINTS = [
    (re.compile(rb"c2pa|jumb", re.I), "C2PA content credentials"),
    (re.compile(rb"trainedAlgorithmicMedia|compositeSynthetic|algorithmicMedia"), "IPTC 'AI-generated' source type"),
    (re.compile(rb"DALL[-\xb7 ]?E|OpenAI|ChatGPT", re.I), "OpenAI / DALL-E tag"),
    (re.compile(rb"Midjourney", re.I), "Midjourney tag"),
    (re.compile(rb"Stable Diffusion|stability\.ai|sd-metadata|Steps: \d+, Sampler", re.I), "Stable Diffusion settings"),
    (re.compile(rb"ComfyUI|\"class_type\"", re.I), "ComfyUI workflow"),
    (re.compile(rb"Adobe Firefly|Firefly", re.I), "Adobe Firefly tag"),
    (re.compile(rb"Imagen|Gemini|Google AI", re.I), "Google AI tag"),
    (re.compile(rb"NovelAI|Flux|Leonardo\.Ai|Ideogram|Runway", re.I), "AI image tool tag"),
]

PNG_SIG = b"\x89PNG\r\n\x1a\n"
# Chunks that affect how the image is decoded or displayed; everything else is dropped.
PNG_KEEP = {
    b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"cHRM", b"gAMA", b"iCCP", b"sBIT",
    b"sRGB", b"cICP", b"mDCv", b"cLLi", b"pHYs", b"bKGD", b"acTL", b"fcTL", b"fdAT",
}
PNG_NAMES = {
    b"tEXt": "text", b"zTXt": "compressed text", b"iTXt": "text", b"eXIf": "EXIF",
    b"tIME": "timestamp", b"caBX": "C2PA content credentials",
}

JPEG_NAMES = {
    0xE1: "EXIF/XMP (APP1)", 0xEB: "C2PA/JUMBF (APP11)", 0xED: "IPTC/Photoshop (APP13)", 0xFE: "comment",
}


class UnsupportedImage(ValueError):
    pass


def _hints(blob: bytes) -> list[str]:
    return [label for pat, label in AI_HINTS if pat.search(blob)]


def _strip_png(data: bytes):
    out, removed, dropped = bytearray(PNG_SIG), [], bytearray()
    pos = 8
    while pos + 12 <= len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        ctype = data[pos + 4 : pos + 8]
        end = pos + 12 + length
        if end > len(data):
            raise UnsupportedImage("PNG file is truncated")
        if ctype in PNG_KEEP:
            out += data[pos:end]
        else:
            body = data[pos + 8 : pos + 8 + length]
            label = PNG_NAMES.get(ctype, ctype.decode("latin-1"))
            if ctype in (b"tEXt", b"zTXt", b"iTXt"):
                key = body.split(b"\0", 1)[0].decode("latin-1", "replace")
                label = f"{label}: {key}"
            removed.append(label)
            dropped += ctype + body
        pos = end
        if ctype == b"IEND":
            break
    return bytes(out), removed, bytes(dropped)


def _strip_jpeg(data: bytes):
    out, removed, dropped = bytearray(b"\xff\xd8"), [], bytearray()
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            raise UnsupportedImage("JPEG structure not recognised")
        marker = data[pos + 1]
        if marker == 0xFF:  # fill byte
            pos += 1
            continue
        if marker == 0xDA:  # start of scan: copy image data up to and including EOI
            eoi = data.find(b"\xff\xd9", pos)
            tail = data[pos:] if eoi < 0 else data[pos : eoi + 2]
            if eoi >= 0 and eoi + 2 < len(data):
                removed.append("data after end of image")
                dropped += data[eoi + 2 :]
            out += tail
            return bytes(out), removed, bytes(dropped)
        (length,) = struct.unpack(">H", data[pos + 2 : pos + 4])
        seg = data[pos : pos + 2 + length]
        body = seg[4:]
        keep = (
            not (0xE0 <= marker <= 0xEF or marker == 0xFE)
            or (marker == 0xE0 and body.startswith(b"JFIF"))
            or (marker == 0xE2 and body.startswith(b"ICC_PROFILE"))
            or (marker == 0xEE and body.startswith(b"Adobe"))  # colour transform, needed to decode
        )
        if keep:
            out += seg
        else:
            removed.append(JPEG_NAMES.get(marker, f"APP{marker - 0xE0}" if marker != 0xFE else "comment"))
            dropped += body
        pos += 2 + length
    raise UnsupportedImage("JPEG has no image data")


def _strip_webp(data: bytes):
    chunks, removed, dropped = [], [], bytearray()
    pos = 12
    while pos + 8 <= len(data):
        ctype = data[pos : pos + 4]
        (size,) = struct.unpack("<I", data[pos + 4 : pos + 8])
        end = pos + 8 + size + (size & 1)
        if ctype in (b"EXIF", b"XMP ") or ctype not in (b"VP8 ", b"VP8L", b"VP8X", b"ALPH", b"ANIM", b"ANMF", b"ICCP"):
            removed.append({b"EXIF": "EXIF", b"XMP ": "XMP", b"C2PA": "C2PA content credentials"}.get(ctype, ctype.decode("latin-1").strip()))
            dropped += ctype + data[pos + 8 : pos + 8 + size]
        else:
            chunk = bytearray(data[pos:end])
            if ctype == b"VP8X":
                chunk[8] &= ~0x0C & 0xFF  # clear EXIF (0x08) and XMP (0x04) flags
            chunks.append(bytes(chunk))
        pos = end
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body, removed, bytes(dropped)


def strip(data: bytes) -> dict:
    """Returns {format, data, removed: [labels], ai_markers: [labels]}."""
    if data.startswith(PNG_SIG):
        fmt, (clean, removed, dropped) = "png", _strip_png(data)
    elif data.startswith(b"\xff\xd8"):
        fmt, (clean, removed, dropped) = "jpeg", _strip_jpeg(data)
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        fmt, (clean, removed, dropped) = "webp", _strip_webp(data)
    else:
        raise UnsupportedImage("Only PNG, JPEG and WebP images are supported")
    return {
        "format": fmt,
        "data": clean,
        "removed": list(dict.fromkeys(removed)),
        "ai_markers": _hints(bytes(dropped)),
    }
