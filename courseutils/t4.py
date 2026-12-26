"""
courseutils.t4 -- change the gains on the Teensy 4 (T4) while it runs, without uploading new code.

Works with sketches that read ASCII commands over USB serial, one per line (the same style as
Propeller_Pend_new_comms), for example Lab3.ino:  "kp 10", "kff 1", "kd 0.0167", "status".
The board answers each command with the gains it is now using, e.g. "Kp=10.0000 Kff=1.0000 Kd=0.016667 use_Kd=1".

    from courseutils import t4
    t4.set_gains(Kp=5, Kff=1, Kd=0)          # G3: gain only
    t4.set_gains(Kp=10, Kff=1, Kd=10/600)    # G5: PD, zero at 600 rad/s
    t4.get_gains()                           # what the board is using now
    t4.set_ts(1000)                          # sample period in us (Lab 3 runs at 50; Lab 5 bonus)
    t4.sat_reset(); ...; t4.sat_count()      # (cycles in which u clipped, all cycles) in between
    t4.set_system(P=500, Z=50, K=1.2)        # Lab2.ino: G(s) = K(s + 2 pi Z)/(s + 2 pi P), P, Z in Hz

courseutils.ad2 uses sat_reset/sat_count around each capture when a Teensy is connected, and
reports how often u saturated during the test.

Only one program can use the serial port at a time: close the PlatformIO / Arduino serial monitor first.
"""
import platform
import re
import time

import serial
import serial.tools.list_ports

__version__ = "16.06-0.4"

BAUD = 115200
PORT_HINT = ""   # set to part of the port name (e.g. "usbmodem1480" or "COM5") if the wrong port is picked


def find_port(preferred_port=None, verbose=False):
    """Pick the Teensy's serial port (same ranking as Propeller_Pend_new_comms/plotter.py)."""
    if preferred_port:
        return preferred_port
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        return None
    system = platform.system().lower()
    hint = (PORT_HINT or "").lower()

    def text(p):
        parts = [p.device or "", p.description or "", p.hwid or "", getattr(p, "manufacturer", "") or "",
                 getattr(p, "product", "") or "", getattr(p, "interface", "") or ""]
        return " | ".join(parts).lower()

    def score_port(p):
        s = 0
        dev = (p.device or "").lower()
        desc = (p.description or "").lower()
        txt = text(p)
        if hint and hint in txt:
            s += 100
        if "teensy" in txt or "16c0:0483" in txt:     # 16C0:0483 = Teensy USB serial (VID:PID)
            s += 80
        if "arduino" in txt:
            s += 50
        if "usb serial" in txt or "serial" in desc:
            s += 15
        if "darwin" in system or "mac" in system:
            if "/dev/cu.usbmodem" in dev:
                s += 70
            elif "/dev/cu.usbserial" in dev:
                s += 60
            elif "/dev/tty.usbmodem" in dev:
                s += 30
            elif "/dev/tty.usbserial" in dev:
                s += 20
        elif "linux" in system:
            if "/dev/ttyacm" in dev:
                s += 70
            elif "/dev/ttyusb" in dev:
                s += 60
            elif "/dev/serial/by-id/" in dev:
                s += 50
        return s

    ranked = sorted(ports, key=score_port, reverse=True)
    if verbose:
        print("Available serial ports:")
        for p in ranked:
            print(f"  {p.device:20s}  {p.description}")
        print(f"Auto-selected port: {ranked[0].device}")
    return ranked[0].device


_reply = re.compile(r"Kp=([-0-9.]+) Kff=([-0-9.]+) Kd=([-0-9.]+) use_Kd=(\d)(?: sat=(\d+) n=(\d+))?(?: Ts=(\d+))?")


def find_teensy():
    """The serial port of a connected Teensy (USB VID:PID 16C0:0483), or None. Unlike find_port,
    never guesses another device."""
    for p in serial.tools.list_ports.comports():
        if (p.vid, p.pid) == (0x16C0, 0x0483) or "teensy" in (p.description or "").lower():
            return p.device
    return None


def _send(ser, line, timeout=1.0):
    """Send one command line and return the board's parsed gains reply."""
    ser.reset_input_buffer()
    ser.write((line + "\n").encode("ascii"))
    t_end = time.time() + timeout
    while time.time() < t_end:
        txt = ser.readline().decode("ascii", errors="replace").strip()
        m = _reply.search(txt)
        if m:
            out = dict(Kp=float(m.group(1)), Kff=float(m.group(2)), Kd=float(m.group(3)),
                       use_Kd=bool(int(m.group(4))))
            if m.group(5) is not None:
                out.update(sat=int(m.group(5)), n=int(m.group(6)))
            if m.group(7) is not None:
                out.update(Ts_us=int(m.group(7)))
            return out
        if txt.startswith("unknown command"):
            raise RuntimeError(f"T4: {txt}")
    raise RuntimeError(f"No reply from the T4 to '{line}'. Is Lab3.ino (with serial gains) uploaded, "
                       "and is the serial monitor closed?")


def _open(port):
    port = find_port(port)
    if port is None:
        raise RuntimeError("No serial port found. Check the T4 USB cable.")
    try:
        return serial.Serial(port, BAUD, timeout=0.2)
    except serial.SerialException as e:
        raise RuntimeError(f"Could not open {port} ({e}). Close the serial monitor (only one program can "
                           "use the port).") from None


def set_gains(Kp=None, Kff=None, Kd=None, port=None, verbose=True):
    """
    Send new gains to the T4 (any of Kp, Kff, Kd; Kd = 0 turns the derivative term off) and check
    that the board took them. Returns the gains the board reports (dict with Kp, Kff, Kd, use_Kd).
    """
    with _open(port) as ser:
        got = _send(ser, "status")
        for name, val in (("kp", Kp), ("kff", Kff), ("kd", Kd)):
            if val is not None:
                got = _send(ser, f"{name} {val:.6g}")
    for name, val, tol in (("Kp", Kp, 1e-3), ("Kff", Kff, 1e-3), ("Kd", Kd, 1e-5)):
        if val is not None and abs(got[name] - val) > tol * max(1.0, abs(val)):
            raise RuntimeError(f"T4 reports {name} = {got[name]}, not {val} (out of range?)")
    if verbose:
        print(f"T4 gains: Kp = {got['Kp']:g}, Kff = {got['Kff']:g}, "
              + (f"Kd = {got['Kd']:.4g} (PD)" if got["use_Kd"] else "no derivative"))
    return got


def get_gains(port=None, verbose=True):
    """Ask the T4 which gains it is using now."""
    return set_gains(port=port, verbose=verbose)


def set_ts(Ts_us, port=None, verbose=True):
    """
    Set the T4's sample period in microseconds (20 to 5000; Lab 3 uses 50) and check that the board
    took it. The gains do not change. Returns the board's reply (dict, with Ts_us).
    """
    with _open(port) as ser:
        got = _send(ser, f"ts {int(round(Ts_us))}")
    if "Ts_us" not in got:
        raise RuntimeError("The code on the T4 does not report Ts: upload the current Lab3.ino.")
    if got["Ts_us"] != int(round(Ts_us)):
        raise RuntimeError(f"T4 reports Ts = {got['Ts_us']} us, not {Ts_us} us (allowed: 20 to 5000)")
    if verbose:
        print(f"T4 sample period: Ts = {got['Ts_us']} us ({1e6/got['Ts_us']:g} Hz)")
    return got


_sys_reply = re.compile(r"P=([-0-9.]+) Z=([-0-9.]+) Gain=([-0-9.]+) Ts=(\d+)")


def set_system(P=None, Z=None, K=None, port=None, verbose=True):
    """
    Lab2.ino: set the system G(s) = K (s + 2 pi Z)/(s + 2 pi P) on the T4 (P and Z in Hz) without
    uploading, and check that the board took it. With no arguments, just reports what it is using.
    The system restarts from rest. Returns dict(P, Z, K, Ts_us).
    """
    if (P is None) != (Z is None) or (P is None) != (K is None):
        raise ValueError("give all three of P, Z, K (or none, to read them)")
    line = "status" if P is None else f"sys {P:.6g} {Z:.6g} {K:.6g}"
    with _open(port) as ser:
        ser.reset_input_buffer()
        ser.write((line + "\n").encode("ascii"))
        t_end = time.time() + 1.0
        while time.time() < t_end:
            txt = ser.readline().decode("ascii", errors="replace").strip()
            m = _sys_reply.search(txt)
            if m:
                got = dict(P=float(m.group(1)), Z=float(m.group(2)), K=float(m.group(3)), Ts_us=int(m.group(4)))
                break
            if txt.startswith("unknown command"):
                raise RuntimeError(f"T4: {txt}")
        else:
            raise RuntimeError("No reply from the T4. Is the 2027 Lab2.ino uploaded, and is the serial "
                               "monitor closed?")
    for name, val in (("P", P), ("Z", Z), ("K", K)):
        if val is not None and abs(got[name] - val) > 1e-3 * max(1.0, abs(val)):
            raise RuntimeError(f"T4 reports {name} = {got[name]}, not {val} (out of range?)")
    if verbose:
        print(f"T4 system: P = {got['P']:g} Hz, Z = {got['Z']:g} Hz, K = {got['K']:g} "
              f"(Ts = {got['Ts_us']} us)")
    return got


def get_system(port=None, verbose=True):
    """Lab2.ino: which P, Z, K the T4 is using now."""
    return set_system(port=port, verbose=verbose)


def sat_reset(port=None):
    """Zero the T4's saturation count (control cycles in which u clipped)."""
    with _open(port) as ser:
        return _send(ser, "satreset")


def sat_count(port=None):
    """(sat, n): control cycles in which u clipped, and all control cycles, since sat_reset().
    Returns None if the code on the T4 does not count saturation."""
    with _open(port) as ser:
        got = _send(ser, "status")
    return (got["sat"], got["n"]) if "sat" in got else None
