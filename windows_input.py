"""Short local PCM captures using Windows waveIn. No files or background listener."""
from array import array
import ctypes as c
import math
import sys
import time

RATE = 16000
SECONDS = 8
U16, U32, PTR = c.c_uint16, c.c_uint32, c.c_void_p


class Format(c.Structure):
    _pack_ = 1
    _fields_ = [("tag", U16), ("channels", U16), ("rate", U32), ("bytes_per_second", U32),
                ("align", U16), ("bits", U16), ("extra", U16)]


class Header(c.Structure):
    _fields_ = [("data", PTR), ("length", U32), ("received", U32), ("user", PTR),
                ("flags", U32), ("loops", U32), ("next", PTR), ("reserved", PTR)]


class DeviceCaps(c.Structure):
    _fields_ = [("manufacturer", U16), ("product", U16), ("version", U32),
                ("name", c.c_wchar * 32), ("formats", U32), ("channels", U16), ("reserved", U16)]


def _winmm():
    if sys.platform != "win32":
        raise RuntimeError("Windows audio is unavailable.")
    return c.windll.winmm


def inputs():
    """Enumerate recording devices without opening one."""
    api = _winmm()
    devices = {}
    for number in range(api.waveInGetNumDevs()):
        caps = DeviceCaps()
        if not api.waveInGetDevCapsW(c.c_size_t(number), c.byref(caps), c.sizeof(caps)):
            devices[number] = caps.name
    return devices


def _verify(code):
    if code:
        raise RuntimeError(f"Windows audio error {code}.")


def capture(device=None):
    """Stop at Enter or a fixed upper bound. Release the device before recognition."""
    import msvcrt
    api = _winmm()
    available = inputs()
    if not available or (device is not None and device not in available):
        raise RuntimeError("No matching microphone.")
    fmt = Format(1, 1, RATE, RATE * 2, 2, 16, 0)
    buffer = c.create_string_buffer(SECONDS * RATE * 2)
    header = Header(c.addressof(buffer), len(buffer))
    handle = PTR()
    args = (handle, c.byref(header), c.sizeof(header))
    # WAVE_MAPPER (-1) uses the system's preferred audio capture device.
    _verify(api.waveInOpen(c.byref(handle), U32(-1 if device is None else device),
                           c.byref(fmt), c.c_size_t(0), c.c_size_t(0), 0))
    prepared = False
    try:
        index = U32()
        label = "default input"
        if not api.waveInGetID(handle, c.byref(index)):
            label = available.get(index.value, label)
        _verify(api.waveInPrepareHeader(*args))
        prepared = True
        _verify(api.waveInAddBuffer(*args))
        _verify(api.waveInStart(handle))
        print(f"Listening on {label}. Press Enter when finished (up to {SECONDS} seconds).", flush=True)
        end = time.monotonic() + SECONDS
        while not header.flags & 1 and time.monotonic() < end:
            if msvcrt.kbhit() and msvcrt.getwch() in ("\r", "\n"):
                break
            time.sleep(.04)
    finally:
        if prepared:
            api.waveInReset(handle)
            api.waveInUnprepareHeader(*args)
        api.waveInClose(handle)
    print("Microphone closed.", flush=True)
    return buffer.raw[:header.received]


def prepare(pcm):
    """Report unmodified input levels, then gently boost quieter signals in memory."""
    samples = array("h", pcm)
    peak = max(map(abs, samples), default=0)
    # Loudest 100 ms RMS is less sensitive to waiting time than whole-clip RMS.
    width = RATE // 10
    power = max((sum(x*x for x in samples[i:i+width]) / width
                 for i in range(0, len(samples), width)), default=0)
    level = round(10 * math.log10(max(1, power) / 32768**2))
    info = {"duration": round(len(samples)/RATE, 2), "level": level, "peak": peak}
    if len(samples) < RATE // 4:
        return b"", {**info, "issue": "Too short. Wait for Listening, speak, then press Enter."}
    if level < -65:
        return b"", {**info, "issue": "Almost silent. Check mute, input selection and microphone level."}
    gain = min(4, 16000 / peak)
    if gain > 1:
        pcm = array("h", (round(x * gain) for x in samples)).tobytes()
    # Add silence so short final words can finish in the recognizer.
    return pcm + bytes(RATE), info
