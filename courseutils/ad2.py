"""
courseutils.ad2 -- record data from the Analog Discovery 2 (AD2) in Python, without the WaveForms GUI.

Uses the WaveForms SDK library (dwf), which is installed together with the WaveForms application on
Windows, macOS and Linux. Only one program can use the AD2 at a time: close the WaveForms app first.

Typical use (square-wave / step test):

    import courseutils.ad2 as ad2
    res = ad2.square_wave_test(amp=0.1, filename="data/sq_G3_K5_ff0.csv")
    t, y = ad2.normalize_step(res)          # y normalized by the step in r (scope channel 2)
    plt.plot(1e3*t, y)

Frequency response (like the WaveForms Network Analyzer):

    sw = ad2.frequency_sweep(10, 3000, filename="data/G3_cl_K5_ff1.csv")
    plt.semilogx(sw.f, sw.mag)              # |y/r|

Wiring for both: W1 = reference r (also to scope 2+), scope 1+ = output y, scope 1- and 2- to ground.

Plain scope view (like the WaveForms Wavegen + Scope): a sine (or square / triangle) on W1 and a few
periods of both scope channels:

    sc = ad2.scope_test("sine", freq=10, amp=1.0, filename="data/lab1_sine.csv")
"""
import sys
import time
from ctypes import cdll, c_int, c_double, c_byte, byref
from types import SimpleNamespace

import numpy as np

__version__ = "16.06-0.18"

# WaveForms SDK constants (from dwfconstants.py)
_funcSine = 1
_funcSquare = 2
_funcTriangle = 3
_trigsrcDetectorAnalogIn = 2
_trigsrcAnalogOut1 = 7
_trigtypeEdge = 0
_trigcondRisingPositive = 0
_DwfStateDone = 2


def _load_dwf():
    """Load the WaveForms SDK library for this operating system."""
    try:
        if sys.platform.startswith("win"):
            return cdll.dwf
        if sys.platform.startswith("darwin"):
            return cdll.LoadLibrary("/Library/Frameworks/dwf.framework/dwf")
        return cdll.LoadLibrary("libdwf.so")
    except OSError as err:
        raise RuntimeError("Could not load the WaveForms SDK library (dwf). Is WaveForms installed?") from err


def _progress(iterable, total, desc, show):
    """Progress bar: tqdm if installed (works in Jupyter and terminals), else a plain text bar."""
    if not show:
        return iterable
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, total=total, desc=desc)
    except ImportError:
        def gen():
            for k, item in enumerate(iterable):
                n = int(30 * (k + 1) / total)
                print(f"\r{desc}: [{'#' * n}{'.' * (30 - n)}] {k + 1}/{total}", end="", flush=True)
                yield item
            print()
        return gen()


class _LivePlot:
    """Bode-style plot (|y/r| and phase) that fills in while the sweep runs, like the WaveForms GUI.
    In Jupyter (inline backend) it updates one displayed image; with a GUI backend it updates the window."""

    def __init__(self, f_start, f_stop, amp, every=1.0, mag_scale="linear", style="b-"):
        import matplotlib
        import matplotlib.pyplot as plt
        if mag_scale not in ("linear", "log"):
            raise ValueError("mag_scale must be 'linear' or 'log'")
        self.plt, self.every, self.t_last = plt, every, 0.0
        self.mag_log = mag_scale == "log"
        # smallest y ranges shown: |y/r| (0.5 linear, or 1 decade on a log axis) and phase (degrees)
        self.min_span_mag, self.min_span_dec, self.min_span_ph = 0.5, 1.0, 90.0
        self.inline = "inline" in matplotlib.get_backend().lower()
        self.fig, self.ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True, constrained_layout=True)
        self.l_mag, = (self.ax[0].loglog if self.mag_log else self.ax[0].semilogx)([], [], style)
        self.l_ph, = self.ax[1].semilogx([], [], style)
        self.ax[0].set_ylabel("|y/r|")
        self.ax[1].set_ylabel("Phase of y/r [deg]"); self.ax[1].set_xlabel("Frequency [Hz]")
        self.ax[0].set_title(f"Frequency sweep: amp {amp} V", loc="left")
        for a in self.ax:
            a.set_xlim(f_start, f_stop); a.grid(True, which="both", alpha=0.4)
        self.img = self.handle = None
        if self.inline:
            from IPython.display import display
            try:   # one Image widget whose picture is replaced: nothing is cleared, so there is never a
                   # second copy (clearing an Output widget inside run_button's output left one in VS Code)
                import ipywidgets as widgets
                self.img = widgets.Image(format="png")
                self._show()
                display(self.img)
            except Exception:
                self.handle = display(self.fig, display_id=True)
        else:
            plt.ion(); plt.show(block=False)

    def _show(self):
        import io
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=100)
        self.img.value = buf.getvalue()

    def update(self, f, H, force=False):
        if not force and time.time() - self.t_last < self.every:
            return
        self.t_last = time.time()
        self.l_mag.set_data(f, np.abs(H))
        self.l_ph.set_data(f, np.degrees(np.unwrap(np.angle(H))))
        # autoscale, but never narrower than a minimum span (and always showing |y/r| = 1 and 0 deg),
        # so a nearly flat start of the sweep does not blow small noise up to full height
        axes = ((self.ax[1], self.min_span_ph, 0.0),)
        if self.mag_log:       # log |y/r|: same rule in decades (always showing |y/r| = 1)
            m = np.abs(H)
            m = m[m > 0]
            if m.size:
                lo, hi = min(np.log10(m.min()), 0.0) - 0.1, max(np.log10(m.max()), 0.0) + 0.1
                if hi - lo < self.min_span_dec:
                    mid = 0.5 * (lo + hi)
                    lo, hi = mid - self.min_span_dec / 2, mid + self.min_span_dec / 2
                self.ax[0].set_ylim(10 ** lo, 10 ** hi)
        else:
            axes = ((self.ax[0], self.min_span_mag, 1.0),) + axes
        for a, span, ref in axes:
            a.set_autoscaley_on(True)          # set_ylim below turns it off; re-enable so the axis can grow
            a.relim(); a.autoscale_view(scalex=False)
            lo, hi = a.get_ylim()
            lo, hi = min(lo, ref), max(hi, ref)
            if hi - lo < span:
                mid = 0.5 * (lo + hi)
                lo, hi = mid - span / 2, mid + span / 2
            a.set_ylim(lo, hi)
        if self.img is not None:
            self._show()
        elif self.inline:
            self.handle.update(self.fig)
        else:
            self.fig.canvas.draw_idle(); self.plt.pause(0.001)

    def finish(self, f, H):
        self.update(f, H, force=True)
        if self.inline:
            self.plt.close(self.fig)          # already displayed; avoid a second copy
        else:
            self.plt.ioff(); self.plt.show()


def _open(dwf):
    h = c_int()
    dwf.FDwfDeviceOpen(c_int(-1), byref(h))
    if h.value == 0:
        raise RuntimeError("Could not open the AD2. Close the WaveForms app (only one program can use the AD2) "
                           "and check the USB cable.")
    return h


class SetupNotConfirmed(Exception):
    """Raised by confirm_setup when the bench setup is not confirmed (stops "Run All" too)."""


CHECK_SETUP = True   # set ad2.CHECK_SETUP = False to skip the setup checks (run_button, confirm_setup)

# ---------------- automatic checks of the wiring, from the captured data ----------------
# The expected setup (sensor node, scope 2 on W1 or unplugged) comes from the node=/scope2= arguments
# of square_wave_test / frequency_sweep or, inside run_button, from its checklist text.
_EXPECT = {}


def _parse_setup(conditions):
    """Read the expected node and scope-2 state from checklist text such as
    'Sensor (A9) and scope 1+ on Node 5' and 'Scope 2+ UNPLUGGED' / 'Scope 2+ on W1'."""
    import re
    txt = " ".join(conditions)
    exp = {}
    m = re.search(r"[Nn]ode\s*(\d)", txt)
    if m:
        exp["node"] = int(m.group(1))
    s2 = [c.lower() for c in conditions if re.search(r"scope\s*2", c, re.I)]
    if s2:
        exp["scope2"] = not any("unplug" in c for c in s2)
    return exp


def _warn_setup(res, msgs):
    res.setup_warnings = msgs
    for m in msgs:
        print(f"*** SETUP WARNING: {m}")


def _check_square(res, node, scope2):
    """Compare a square-wave record with the expected node / scope-2 state; returns warning strings.
    Node: G5 (Node 5) stays flat for about 1 ms after the step (measured |y| < 0.06 of the step at
    0.3-0.7 ms); G3 (Node 3) is most of the way there (0.8-0.97). Scope 2: on W1 it shows the full
    step 2*amp; unplugged it shows almost nothing."""
    t, msgs = res.t, []
    pre = (t > -0.004) & (t < -1e-4)
    post = t > t[-1] - 0.01
    dr_rel = (res.ch2[post].mean() - res.ch2[pre].mean()) / (2 * res.amp)
    if scope2 is True and abs(dr_rel) < 0.5:
        msgs.append(f"scope 2 shows only {100 * dr_rel:.0f}% of the step in r, but it should be on W1.")
    elif scope2 is False and abs(dr_rel) > 0.5:
        msgs.append(f"scope 2 shows the step in r ({100 * dr_rel:.0f}%), but it should be UNPLUGGED "
                    "(its edge couples into scope 1 as a small wrong-way dip).")
    if node in (3, 5):
        early = (t > 0.3e-3) & (t < 0.7e-3)
        y_early = (res.ch1[early].mean() - res.ch1[pre].mean()) / (2 * res.amp)
        if node == 5 and y_early > 0.2:
            msgs.append(f"y reached {100 * y_early:.0f}% of the step within 0.7 ms. At Node 5 it stays flat "
                        "for about 1 ms, so the sensor/scope 1+ look like they are on a faster node "
                        "(Node 3?). Check A9 and scope 1+.")
        elif node == 3 and y_early < 0.4:
            msgs.append(f"y reached only {100 * y_early:.0f}% of the step within 0.7 ms. At Node 3 it is "
                        "most of the way there by then, so the sensor/scope 1+ look like they are on a "
                        "slower node (Node 5?). Check A9 and scope 1+.")
    return msgs


def _check_sweep(res, node):
    """Sweep checks: scope 2 must carry r (|r| about amp), and |y/r| near 300 Hz tells Node 3
    (about 0.97 measured) from Node 5 (about 0.1)."""
    msgs = []
    if np.median(res.mag_r) < 0.5:
        msgs.append(f"scope 2 sees only {100 * np.median(res.mag_r):.0f}% of the W1 amplitude: the sweep "
                    "needs scope 2+ on W1 as the reference, so |y/r| above is not valid.")
    elif node in (3, 5) and res.f[0] <= 300 <= res.f[-1]:
        m300 = float(np.interp(np.log(300), np.log(res.f), res.mag))
        if node == 5 and m300 > 0.5:
            msgs.append(f"|y/r| = {m300:.2f} at 300 Hz. At Node 5 the loop has rolled off well below "
                        "that, so the sensor/scope 1+ look like they are on Node 3. Check A9 and scope 1+.")
        elif node == 3 and m300 < 0.5:
            msgs.append(f"|y/r| = {m300:.2f} at 300 Hz. At Node 3 it is still close to 1 there, so the "
                        "sensor/scope 1+ look like they are on Node 5. Check A9 and scope 1+.")
    return msgs


class _SatCounter:
    """The T4's count of control cycles in which u clipped (Lab3.ino "satreset"/"status"), read over
    one serial connection. Inactive (all methods do nothing) if check_sat is False, no Teensy is
    connected, or its code does not count saturation. Only the measurement windows are counted: the
    jumps in r when W1 starts or changes frequency can clip u briefly, but they are over before the
    data is recorded."""

    def __init__(self, check_sat):
        self.ser = None
        if not check_sat:
            return
        try:
            from . import t4
            self._t4 = t4
            port = t4.find_teensy()
            if port is None:
                return
            ser = t4._open(port)
            try:
                ok = "sat" in t4._send(ser, "satreset")
            except Exception:      # T4 code without serial commands (e.g. Lab 1, Lab 2)
                ok = False
            if ok:
                self.ser = ser
            else:
                ser.close()
        except Exception:          # no pyserial, port busy: skip the count
            self.ser = None

    def reset(self):
        if self.ser:
            self._t4._send(self.ser, "satreset")

    def read(self):
        """(sat, n) since the last reset, or None."""
        if not self.ser:
            return None
        got = self._t4._send(self.ser, "status")
        return got["sat"], got["n"]

    def close(self):
        if self.ser:
            self.ser.close()
            self.ser = None


def _report_sat(res, sat_n, verbose, f_sat=None, half_period=None):
    """Print the saturation result of a test (res.sat = (sat, n) or None). For a square wave, pass
    half_period (s) to also report how long u stays clipped after each edge."""
    res.sat = sat_n
    if sat_n is None:
        return
    sat, n = sat_n
    if sat:
        where = ""
        if f_sat is not None and len(f_sat):
            where = (f" at {len(f_sat)} frequenc{'y' if len(f_sat) == 1 else 'ies'} "
                     f"({f_sat[0]:.3g}-{f_sat[-1]:.3g} Hz)")
        if half_period:
            where += f", i.e. for about {1e3 * half_period * sat / n:.2g} ms after each edge"
        print(f"*** SATURATION WARNING: u clipped in {sat:,} of {n:,} control cycles while measuring{where}. "
              "That part of the data is not the linear response: reduce amp and repeat.")
        if sat >= 0.9 * n:
            print("    u clipped almost all the time: the loop is probably not closed. Check that the "
                  "sensor wire (the measured node) is on T4 A9 before reducing amp.")
    elif verbose:
        print(f"Saturation check: u stayed inside the DAC range in all {n:,} control cycles while measuring.")


def _run_with_expect(conditions, run):
    global _EXPECT
    _EXPECT = _parse_setup(conditions)
    try:
        return run()
    finally:
        _EXPECT = {}


def _skip_check(check, test, conditions):
    """True if the setup check is turned off (check=False, or check=None and ad2.CHECK_SETUP False)."""
    if (CHECK_SETUP if check is None else check):
        return False
    print(f"Running: {test}  (setup check skipped; expected: {'; '.join(conditions)})")
    return True


def run_button(test, conditions, run, label="Wiring is correct: run", check=None):
    """
    Show the bench setup a test needs and a button; the test runs only when the button is clicked.
    Running the cell (or "Run All") just shows the checklist and the button, so nothing is captured,
    no gains are changed and no file is written until you click.

    check=False (or ad2.CHECK_SETUP = False for every test) skips the checklist and button and runs
    the test right away, e.g. when repeating a test with the wiring unchanged.

        def test():
            t4.set_gains(Kp=5, Kff=0, Kd=0)
            res = ad2.square_wave_test(amp=0.1, filename=DATA / "sq_G3_K5_ff0.csv")
            return res
        g3_ff0 = ad2.run_button("G3 square wave, K = 5, Kff = 0",
                                ["Sensor (A9) and scope 1+ on Node 3", "Scope 2+ on W1"], test)

    Returns a SimpleNamespace whose .result is set to what run() returns, once it has run
    (None before). The output of run() (text, progress bar, plots) appears below the button.
    """
    import ipywidgets as widgets
    from IPython.display import display
    job = SimpleNamespace(result=None, done=False)
    if _skip_check(check, test, conditions):
        job.result = _run_with_expect(conditions, run)
        job.done = True
        return job
    items = "".join(f"<li>{c}</li>" for c in conditions)
    head = widgets.HTML(f"<b>{test}</b><br>Before you click, check that the bench is set up like this:<ul>{items}</ul>")
    btn = widgets.Button(description=label, button_style="warning", icon="play",
                         layout=widgets.Layout(width="auto"))
    # VS Code already shows output from a button click in the cell; capturing it in an Output widget
    # as well showed everything twice. Other front ends (JupyterLab) need the Output widget.
    use_out = BUTTON_OUTPUT_WIDGET if BUTTON_OUTPUT_WIDGET is not None else not _in_vscode()
    out = widgets.Output() if use_out else None

    def on_click(_):
        btn.disabled = True
        btn.description = "Running..."
        if out is not None:
            out.clear_output()
        try:
            if out is not None:
                with out:
                    job.result = _run_with_expect(conditions, run)
            else:
                job.result = _run_with_expect(conditions, run)
            job.done = True
        finally:
            btn.disabled = False
            btn.description = label + " again" if job.done else label
            btn.button_style = "success" if job.done else "danger"

    btn.on_click(on_click)
    display(widgets.VBox([head, btn] + ([out] if out is not None else [])))
    return job


BUTTON_OUTPUT_WIDGET = None   # None: automatic (no Output widget in VS Code); True/False to force


def _in_vscode():
    import os
    return any(k in os.environ for k in ("VSCODE_PID", "VSCODE_CWD", "VSCODE_IPC_HOOK_CLI")) or \
        "vscode" in os.environ.get("JPY_PARENT_PID_NAME", "").lower()


def confirm_setup(test, conditions, check=None):
    """
    Ask the user to confirm the bench setup before a capture. Put it first in each capture cell:

        ad2.confirm_setup("G3 square wave, Kff = 0", [
            "Sensor (A9) and scope 1+ on Node 3",
            "T4 running Lab3.ino with use_Kd = false, Kp = 5.0, Kff = 0.0 (uploaded)",
            "Scope 2+ on W1",
        ])

    Prints the checklist and waits for 'y'. Any other answer (or no way to answer, e.g. a batch run)
    raises SetupNotConfirmed, so the cell stops before the AD2 is touched or a data file is written.
    check=False (or ad2.CHECK_SETUP = False) skips the question.
    """
    if _skip_check(check, test, conditions):
        return
    print(f"About to run: {test}\nConfirm the bench is set up like this:")
    for c in conditions:
        print(f"  [ ] {c}")
    sys.stdout.flush()
    try:
        ans = input("All correct? Type y to run: ")
    except (EOFError, OSError, RuntimeError):     # no way to ask (batch run, no stdin)
        ans = ""
    if ans.strip().lower() not in ("y", "yes"):
        raise SetupNotConfirmed(f"Not run: {test}. Fix the setup, then run this cell again.")
    print("Confirmed.")


def square_wave_test(amp=0.1, freq=5.0, offset=1.65, n_avg=32, fs=100e3, t_before=0.005, t_window=0.05,
                     ch_range=5.0, trigger="W1", trig_level=1.65, filename=None, verbose=True,
                     plot=True, node=None, scope2=None, check_sat=True):
    """
    Apply a square wave on W1 and record scope channels 1 and 2 around its rising edges.

    Parameters
    ----------
    amp : float
        W1 amplitude in V; the step in r is 2*amp (e.g. 0.1 -> a 0.2 V step).
    freq, offset : float
        W1 frequency (Hz) and offset (V). Each half period (1/(2 freq)) must be long enough for the
        system to settle; 5 Hz gives 100 ms.
    n_avg : int
        Number of triggered captures to average (reduces noise by about sqrt(n_avg)). Use 1 to see the noise.
    fs : float
        Sample rate (Hz).
    t_before, t_window : float
        Record from t = -t_before to t = t_window - t_before (s); t = 0 is the rising edge of r.
    ch_range : float
        Scope input range (V, total); 5 V covers 0-2.5 V signals around a 1.65 V bias... and +-2.5 V.
    trigger : "W1" or "ch2"
        "W1" triggers on the waveform generator itself (robust); "ch2" triggers on scope channel 2
        rising through trig_level.
    filename : str or None
        If given, save "Time (s), Channel 1 (V), Channel 2 (V)" to this CSV file.
    plot : bool
        If True (default), plot ch1 (y) and ch2 (r) against time (ms).
    node, scope2 : int / bool or None
        Expected setup, checked against the data: node = 3 or 5 (where A9 and scope 1+ are) and
        scope2 = True (on W1) or False (unplugged). A mismatch prints a SETUP WARNING (also in
        res.setup_warnings). Inside run_button they are taken from its checklist.
    check_sat : bool
        If a Teensy running Lab3.ino is connected, zero its saturation count before the test and
        report afterwards how many control cycles u clipped in (res.sat = (sat, n)).

    Returns
    -------
    SimpleNamespace with t, ch1, ch2 (numpy arrays, volts) and the settings used.
    """
    dwf = _load_dwf()
    h = _open(dwf)
    sat = _SatCounter(check_sat)
    sat_n = None
    N = int(round(t_window * fs))
    pos = t_window / 2 - t_before          # trigger position relative to the buffer center
    try:
        # W1: square wave
        dwf.FDwfAnalogOutNodeEnableSet(h, c_int(0), c_int(0), c_int(1))
        dwf.FDwfAnalogOutNodeFunctionSet(h, c_int(0), c_int(0), c_byte(_funcSquare))
        dwf.FDwfAnalogOutNodeFrequencySet(h, c_int(0), c_int(0), c_double(freq))
        dwf.FDwfAnalogOutNodeAmplitudeSet(h, c_int(0), c_int(0), c_double(amp))
        dwf.FDwfAnalogOutNodeOffsetSet(h, c_int(0), c_int(0), c_double(offset))
        dwf.FDwfAnalogOutConfigure(h, c_int(0), c_int(1))
        time.sleep(0.5)

        # Scope
        dwf.FDwfAnalogInFrequencySet(h, c_double(fs))
        dwf.FDwfAnalogInBufferSizeSet(h, c_int(N))
        for ch in (0, 1):
            dwf.FDwfAnalogInChannelEnableSet(h, c_int(ch), c_int(1))
            dwf.FDwfAnalogInChannelRangeSet(h, c_int(ch), c_double(ch_range))
            dwf.FDwfAnalogInChannelOffsetSet(h, c_int(ch), c_double(0.0))
        if trigger == "W1":
            dwf.FDwfAnalogInTriggerSourceSet(h, c_byte(_trigsrcAnalogOut1))
        else:
            dwf.FDwfAnalogInTriggerSourceSet(h, c_byte(_trigsrcDetectorAnalogIn))
            dwf.FDwfAnalogInTriggerChannelSet(h, c_int(1))
            dwf.FDwfAnalogInTriggerLevelSet(h, c_double(trig_level))
            dwf.FDwfAnalogInTriggerHysteresisSet(h, c_double(0.05))
        dwf.FDwfAnalogInTriggerTypeSet(h, c_int(_trigtypeEdge))
        dwf.FDwfAnalogInTriggerConditionSet(h, c_int(_trigcondRisingPositive))
        dwf.FDwfAnalogInTriggerAutoTimeoutSet(h, c_double(0))
        dwf.FDwfAnalogInTriggerPositionSet(h, c_double(pos))
        dwf.FDwfAnalogInConfigure(h, c_int(1), c_int(0))
        time.sleep(0.5)

        buf = (c_double * N)()
        s1, s2 = np.zeros(N), np.zeros(N)
        sts = c_byte()
        timeout = 2 / freq + 1
        sat.reset()                                 # W1 start-up is over; count from here
        for _ in _progress(range(n_avg), n_avg, "Averaging", verbose and n_avg > 1):
            dwf.FDwfAnalogInConfigure(h, c_int(0), c_int(1))
            t0 = time.time()
            while True:
                dwf.FDwfAnalogInStatus(h, c_int(1), byref(sts))
                if sts.value == _DwfStateDone:
                    break
                if time.time() - t0 > timeout:
                    raise RuntimeError("No trigger: check the W1 connection (and scope 2+ if trigger='ch2').")
                time.sleep(0.005)
            dwf.FDwfAnalogInStatusData(h, c_int(0), buf, c_int(N)); s1 += np.frombuffer(buf)
            dwf.FDwfAnalogInStatusData(h, c_int(1), buf, c_int(N)); s2 += np.frombuffer(buf)
        sat_n = sat.read()
    finally:
        dwf.FDwfAnalogOutConfigure(h, c_int(0), c_int(0))
        dwf.FDwfDeviceCloseAll()
        sat.close()

    t = (np.arange(N) - N / 2) / fs + pos
    res = SimpleNamespace(t=t, ch1=s1 / n_avg, ch2=s2 / n_avg, amp=amp, freq=freq, offset=offset,
                          n_avg=n_avg, fs=fs)
    _report_sat(res, sat_n, verbose, half_period=0.5 / freq)
    if filename:
        np.savetxt(filename, np.column_stack([res.t, res.ch1, res.ch2]), delimiter=",",
                   header=f"AD2 square wave: W1 amp {amp} V, {freq} Hz, offset {offset} V, avg of {n_avg}\n"
                          "Time (s),Channel 1 (V),Channel 2 (V)", comments="#")
        if verbose:
            print(f"Saved {filename}")
    if verbose:
        pre, post = t < -1e-4, t > t[-1] - 0.01
        print(f"ch2 (r): {res.ch2[pre].mean():.3f} -> {res.ch2[post].mean():.3f} V;  "
              f"ch1 (y): {res.ch1[pre].mean():.3f} -> {res.ch1[post].mean():.3f} V")
    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
        ax.plot(1e3 * t, res.ch1, "b", label="ch1 (y)")   # course colors (basic_material): b, r
        ax.plot(1e3 * t, res.ch2, "r", label="ch2 (r)")
        ax.set_xlim(1e3 * t[0], 1e3 * t[-1])
        ax.set_xlabel("Time [ms]"); ax.set_ylabel("V"); ax.grid(True, alpha=0.4); ax.legend()
        ax.set_title(f"Raw scope data (V): amp {amp} V, avg of {n_avg}", loc="left")
        plt.show()
    node = _EXPECT.get("node") if node is None else node
    scope2 = _EXPECT.get("scope2") if scope2 is None else scope2
    _warn_setup(res, _check_square(res, node, scope2))
    return res


def scope_test(func="sine", freq=10.0, amp=1.0, offset=1.65, periods=3, n_avg=1, ch_range=5.0,
               labels=("ch1", "ch2"), filename=None, verbose=True, plot=True):
    """
    Put a waveform on W1 and record a few periods of scope channels 1 and 2 (like the WaveForms
    Wavegen + Scope tools). t = 0 is the start of a W1 period (W1 trigger), so traces line up.

    Parameters
    ----------
    func : "sine", "square" or "triangle"
        W1 waveform.
    freq, amp, offset : float
        W1 frequency (Hz), amplitude (V, so W1 swings offset +- amp) and offset (V). Keep the signal
        inside 0-3.3 V when it goes to the Teensy: offset 1.65 V and amp <= 1.5 V.
    periods : float
        Length of the record, in W1 periods.
    n_avg : int
        Number of triggered records to average (1 = a single record, as the Scope shows it).
    ch_range : float
        Scope input range (V, total), centered on `offset`: 5 V covers offset +- 2.5 V.
    labels : (str, str)
        Names for channels 1 and 2 in the plot and printout, e.g. ("OUTA", "OUTB").
    filename : str or None
        If given, save "Time (s), Channel 1 (V), Channel 2 (V)" to this CSV file (read it back with
        read_square_wave).

    Returns
    -------
    SimpleNamespace with t, ch1, ch2 (numpy arrays, volts), gain (least-squares slope of ch1 against
    ch2, both about their means: the amplitude ratio ch1/ch2 for signals in phase) and the settings.
    """
    codes = {"sine": _funcSine, "square": _funcSquare, "triangle": _funcTriangle}
    if func not in codes:
        raise ValueError(f"func must be one of {list(codes)}")
    dwf = _load_dwf()
    h = _open(dwf)
    t_window = periods / freq
    try:
        nmin, nmax = c_int(), c_int()
        dwf.FDwfAnalogInBufferSizeInfo(h, byref(nmin), byref(nmax))
        N = min(nmax.value, 8192)
        dwf.FDwfAnalogOutNodeEnableSet(h, c_int(0), c_int(0), c_int(1))
        dwf.FDwfAnalogOutNodeFunctionSet(h, c_int(0), c_int(0), c_byte(codes[func]))
        dwf.FDwfAnalogOutNodeFrequencySet(h, c_int(0), c_int(0), c_double(freq))
        dwf.FDwfAnalogOutNodeAmplitudeSet(h, c_int(0), c_int(0), c_double(amp))
        dwf.FDwfAnalogOutNodeOffsetSet(h, c_int(0), c_int(0), c_double(offset))
        dwf.FDwfAnalogOutConfigure(h, c_int(0), c_int(1))
        time.sleep(0.5)

        fs_act = c_double()
        dwf.FDwfAnalogInFrequencySet(h, c_double(min(100e6, N / t_window)))
        dwf.FDwfAnalogInFrequencyGet(h, byref(fs_act))
        fs = fs_act.value
        N = min(N, int(np.ceil(t_window * fs)))
        dwf.FDwfAnalogInBufferSizeSet(h, c_int(N))
        for ch in (0, 1):
            dwf.FDwfAnalogInChannelEnableSet(h, c_int(ch), c_int(1))
            dwf.FDwfAnalogInChannelRangeSet(h, c_int(ch), c_double(ch_range))
            dwf.FDwfAnalogInChannelOffsetSet(h, c_int(ch), c_double(offset))
        dwf.FDwfAnalogInTriggerSourceSet(h, c_byte(_trigsrcAnalogOut1))
        dwf.FDwfAnalogInTriggerTypeSet(h, c_int(_trigtypeEdge))
        dwf.FDwfAnalogInTriggerConditionSet(h, c_int(_trigcondRisingPositive))
        dwf.FDwfAnalogInTriggerAutoTimeoutSet(h, c_double(0))
        dwf.FDwfAnalogInTriggerPositionSet(h, c_double(N / fs / 2))     # trigger at the start of the record
        dwf.FDwfAnalogInConfigure(h, c_int(1), c_int(0))
        time.sleep(0.2)

        buf = (c_double * N)()
        s1, s2 = np.zeros(N), np.zeros(N)
        sts = c_byte()
        timeout = 2 * t_window + 2 / freq + 1
        for _ in _progress(range(n_avg), n_avg, "Averaging", verbose and n_avg > 1):
            dwf.FDwfAnalogInConfigure(h, c_int(0), c_int(1))
            t0 = time.time()
            while True:
                dwf.FDwfAnalogInStatus(h, c_int(1), byref(sts))
                if sts.value == _DwfStateDone:
                    break
                if time.time() - t0 > timeout:
                    raise RuntimeError("Scope did not trigger: check the AD2 USB connection.")
                time.sleep(0.005)
            dwf.FDwfAnalogInStatusData(h, c_int(0), buf, c_int(N)); s1 += np.frombuffer(buf)
            dwf.FDwfAnalogInStatusData(h, c_int(1), buf, c_int(N)); s2 += np.frombuffer(buf)
    finally:
        dwf.FDwfAnalogOutConfigure(h, c_int(0), c_int(0))
        dwf.FDwfDeviceCloseAll()

    t = np.arange(N) / fs
    ch1, ch2 = s1 / n_avg, s2 / n_avg
    d1, d2 = ch1 - ch1.mean(), ch2 - ch2.mean()
    gain = float(np.dot(d1, d2) / np.dot(d2, d2)) if np.dot(d2, d2) > 0 else float("nan")
    res = SimpleNamespace(t=t, ch1=ch1, ch2=ch2, gain=gain, func=func, amp=amp, freq=freq, offset=offset,
                          n_avg=n_avg, fs=fs)
    lo, hi = offset - ch_range / 2 + 0.02, offset + ch_range / 2 - 0.02
    over = [lab for lab, c in zip(labels, (ch1, ch2)) if c.min() < lo or c.max() > hi]
    if filename:
        np.savetxt(filename, np.column_stack([t, ch1, ch2]), delimiter=",",
                   header=f"AD2 scope: W1 {func} amp {amp} V, {freq} Hz, offset {offset} V, avg of {n_avg}\n"
                          "Time (s),Channel 1 (V),Channel 2 (V)", comments="#")
        if verbose:
            print(f"Saved {filename}")
    if verbose:
        for lab, c in zip(labels, (ch1, ch2)):
            print(f"{lab}: mean {c.mean():.3f} V, min {c.min():.3f} V, max {c.max():.3f} V "
                  f"(peak-to-peak {c.max() - c.min():.3f} V)")
        print(f"{labels[0]}/{labels[1]} amplitude ratio (least squares): {gain:.3f}")
        if over:
            print(f"Warning: {', '.join(over)} went outside the scope range ({lo:.2f} to {hi:.2f} V); "
                  "reduce amp or raise ch_range.")
    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
        ax.plot(1e3 * t, ch1, "b", label=labels[0])
        ax.plot(1e3 * t, ch2, "r", label=labels[1])
        ax.set_xlim(1e3 * t[0], 1e3 * t[-1])
        ax.set_xlabel("Time [ms]"); ax.set_ylabel("V"); ax.grid(True, alpha=0.4); ax.legend()
        avg = f", avg of {n_avg}" if n_avg > 1 else ""
        ax.set_title(f"Scope: W1 {func}, {freq:g} Hz, amp {amp} V{avg}", loc="left")
        plt.show()
    return res


def frequency_sweep(f_start=10.0, f_stop=3000.0, steps=201, amp=0.1, offset=1.65, min_periods=16,
                    settle=0.05, ch_range=5.0, filename=None, verbose=True, plot=True, node=None,
                    check_sat=True, mag_scale="linear", style="b-"):
    """
    Measure the frequency response y/r with W1 = r, like the WaveForms Network Analyzer (Bode).

    Wiring (same as square_wave_test): W1 = reference r (also to scope 2+), scope 1+ = output y,
    scope 1- and 2- to ground. Scope channel 2 (r) is the reference, so the result is y/r measured
    directly, independent of the exact W1 amplitude.

    Parameters
    ----------
    f_start, f_stop : float
        Sweep range (Hz), log spaced with `steps` points.
    amp, offset : float
        W1 sine amplitude and offset (V). Keep offset at 1.65 V when the Teensy is in the loop.
        Keep amp small (0.1 V) in closed loop: at high frequency the controller output u is several
        times r and clips at the DAC limits, which makes |y/r| look too small.
    min_periods : int
        Minimum number of periods averaged at each frequency (as in WaveForms "MinPeriods").
        Low frequencies are slow: 16 periods at 10 Hz is 1.6 s.
    settle : float
        Extra wait (s) after each frequency change, on top of 2 periods, before measuring.
    ch_range : float
        Scope input range (V, total), centered on `offset`.
    filename : str or None
        If given, save a CSV with the same columns as the WaveForms Network Analyzer export:
        "Frequency (Hz), Channel 1 Magnitude (X), Channel 1 Phase (deg), Channel 2 Magnitude (X)",
        where Channel 1 is relative to Channel 2 (i.e. |y/r| and the phase of y/r) and Channel 2 is
        |r| relative to the W1 amplitude.
    plot : bool
        If True (default), plot |y/r| and the phase of y/r against frequency (log axis); the plot
        fills in while the sweep runs.
    mag_scale : "linear" or "log"
        Axis for |y/r| in that plot: "linear" (default; shows where |y/r| stays near 1) or "log"
        (Bode style; also shows the high-frequency roll-off). The data saved is the same.
    style : str
        Matplotlib line style for that plot (default "b-", a solid blue line).
    node : int or None
        Expected sensor node (3 or 5), checked against |y/r| near 300 Hz; the sweep also checks that
        scope 2 carries r. A mismatch prints a SETUP WARNING (also in res.setup_warnings). Inside
        run_button the node is taken from its checklist.
    check_sat : bool
        If a Teensy running Lab3.ino is connected, report how many control cycles u clipped in during
        the sweep (res.sat = (sat, n)), as in square_wave_test.

    Returns
    -------
    SimpleNamespace with f (Hz), mag (|y/r|), phase (deg, of y/r), mag_r (|r|/amp), H (complex y/r)
    and the settings used.
    """
    # Done with plain W1 + scope captures (sine-fit / single-frequency DFT on each channel): the SDK's
    # AnalogImpedance ("network analyzer") functions returned NaN gains with WaveForms SDK 3.20.1.
    dwf = _load_dwf()
    h = _open(dwf)
    sat = _SatCounter(check_sat)
    f = np.logspace(np.log10(f_start), np.log10(f_stop), steps)
    H, mag_r, warn_f = np.zeros(steps, complex), np.zeros(steps), []
    sat_f, n_f = np.zeros(steps, int), np.zeros(steps, int)   # clipped / all control cycles at each f
    sts = c_byte()
    t_start = time.time()
    lo, hi = offset - ch_range / 2 + 0.02, offset + ch_range / 2 - 0.02
    try:
        nmin, nmax = c_int(), c_int()
        dwf.FDwfAnalogInBufferSizeInfo(h, byref(nmin), byref(nmax))
        n_max = nmax.value
        # W1: sine
        dwf.FDwfAnalogOutNodeEnableSet(h, c_int(0), c_int(0), c_int(1))
        dwf.FDwfAnalogOutNodeFunctionSet(h, c_int(0), c_int(0), c_byte(_funcSine))
        dwf.FDwfAnalogOutNodeAmplitudeSet(h, c_int(0), c_int(0), c_double(amp))
        dwf.FDwfAnalogOutNodeOffsetSet(h, c_int(0), c_int(0), c_double(offset))
        # Scope: both channels, no trigger (only the phase between the channels matters)
        for ch in (0, 1):
            dwf.FDwfAnalogInChannelEnableSet(h, c_int(ch), c_int(1))
            dwf.FDwfAnalogInChannelRangeSet(h, c_int(ch), c_double(ch_range))
            dwf.FDwfAnalogInChannelOffsetSet(h, c_int(ch), c_double(offset))
        dwf.FDwfAnalogInTriggerSourceSet(h, c_byte(0))
        fs_act = c_double()
        live = _LivePlot(f_start, f_stop, amp, mag_scale=mag_scale, style=style) if plot else None
        for i, hz in _progress(enumerate(f), steps, "Sweep", verbose):
            dwf.FDwfAnalogOutNodeFrequencySet(h, c_int(0), c_int(0), c_double(hz))
            dwf.FDwfAnalogOutConfigure(h, c_int(0), c_int(1))
            time.sleep(settle + 2.0 / hz)                       # let the circuit reach steady state
            # record min_periods periods with as many samples as the buffer allows
            dwf.FDwfAnalogInFrequencySet(h, c_double(min(100e6, hz * (n_max // min_periods))))
            dwf.FDwfAnalogInFrequencyGet(h, byref(fs_act))
            fs = fs_act.value
            N = min(n_max, int(np.ceil(min_periods / hz * fs)))
            dwf.FDwfAnalogInBufferSizeSet(h, c_int(N))
            sat.reset()                                         # count only while recording
            dwf.FDwfAnalogInConfigure(h, c_int(1), c_int(1))
            t0 = time.time()
            while True:
                dwf.FDwfAnalogInStatus(h, c_int(1), byref(sts))
                if sts.value == _DwfStateDone:
                    break
                if time.time() - t0 > 5 + 2 * N / fs:
                    raise RuntimeError("Sweep timed out: check the AD2 connection.")
                time.sleep(0.001)
            sn = sat.read()
            if sn:
                sat_f[i], n_f[i] = sn
            buf = (c_double * N)()
            dwf.FDwfAnalogInStatusData(h, c_int(0), buf, c_int(N)); y = np.frombuffer(buf).copy()
            dwf.FDwfAnalogInStatusData(h, c_int(1), buf, c_int(N)); r = np.frombuffer(buf).copy()
            if min(y.min(), r.min()) < lo or max(y.max(), r.max()) > hi:
                warn_f.append(hz)
            # complex amplitude of each channel at hz (Hann window limits leakage from a non-integer
            # number of periods; the window cancels in the ratio y/r)
            tt = np.arange(N) / fs
            win = np.hanning(N)
            e = win * np.exp(-2j * np.pi * hz * tt)
            Y, R = np.sum((y - y.mean()) * e), np.sum((r - r.mean()) * e)
            H[i] = Y / R
            mag_r[i] = 2 * abs(R) / win.sum() / amp
            if live:
                live.update(f[:i + 1], H[:i + 1])
    finally:
        dwf.FDwfAnalogOutConfigure(h, c_int(0), c_int(0))
        dwf.FDwfDeviceCloseAll()
        counted = sat.ser is not None
        sat.close()

    mag, phase = np.abs(H), np.degrees(np.unwrap(np.angle(H)))
    res = SimpleNamespace(f=f, mag=mag, phase=phase, mag_r=mag_r, H=H,
                          amp=amp, offset=offset, min_periods=min_periods, warnings=sorted(set(warn_f)),
                          sat_f=sat_f if counted else None)
    _report_sat(res, (int(sat_f.sum()), int(n_f.sum())) if counted else None, verbose,
                f_sat=f[sat_f > 0])
    if filename:
        np.savetxt(filename, np.column_stack([f, mag, phase, res.mag_r]), delimiter=",",
                   header=f"AD2 frequency sweep (courseutils.ad2): W1 amp {amp} V, offset {offset} V, "
                          f"{f_start}-{f_stop} Hz, {steps} steps, MinPeriods {min_periods}\n"
                          "Channel 1 relative to Channel 2 (y/r)\n"
                          "Frequency (Hz),Channel 1 Magnitude (X),Channel 1 Phase (deg),Channel 2 Magnitude (X)",
                   comments="#")
        if verbose:
            print(f"Saved {filename}")
    if verbose:
        print(f"Sweep took {time.time() - t_start:.0f} s")
        if res.warnings:
            print(f"Warning: input over range at {len(res.warnings)} frequencies "
                  f"({res.warnings[0]:.0f}-{res.warnings[-1]:.0f} Hz); reduce amp.")
    if live:
        live.finish(f, H)
    _warn_setup(res, _check_sweep(res, _EXPECT.get("node") if node is None else node))
    return res


def read_sweep(filename):
    """Read a CSV saved by frequency_sweep or exported by the WaveForms Network Analyzer.
    Returns SimpleNamespace with f, mag, phase (Channel 1 columns). The phase is unwrapped (WaveForms
    exports it wrapped to +-180 deg), so files from both sources plot the same way."""
    d = np.loadtxt(filename, delimiter=",", comments=["#", "F"])
    return SimpleNamespace(f=d[:, 0], mag=d[:, 1], phase=np.unwrap(d[:, 2], period=360.0))


def read_square_wave(filename):
    """
    Read a CSV saved by square_wave_test; returns the same SimpleNamespace (t, ch1, ch2), plus amp,
    freq and offset parsed from the header line (None if the header is missing), so a reloaded record
    works with normalize_step(res, use_ch2=False).
    """
    import re
    d = np.loadtxt(filename, delimiter=",", comments="#")
    with open(filename) as fh:
        head = fh.readline()
    def _num(pattern):
        m = re.search(pattern, head)
        return float(m.group(1)) if m else None
    return SimpleNamespace(t=d[:, 0], ch1=d[:, 1], ch2=d[:, 2],
                           amp=_num(r"amp ([-+0-9.eE]+) V"), freq=_num(r"([-+0-9.eE]+) Hz"),
                           offset=_num(r"offset ([-+0-9.eE]+) V"))


def normalize_step(res, dr=None, t_settle=0.01, use_ch2=True):
    """
    Normalize a square-wave record to a unit step starting at t = 0.

    Subtracts the level of ch1 just before the edge and divides by the step in r, measured from ch2
    (or given as dr). With use_ch2=False the step is taken as 2*amp from the W1 setting (accurate to
    ~0.3%), so scope 2 can be unplugged: the AD2 couples about -0.7% of a fast edge on scope 2 into
    scope 1, which shows up as a small "wrong-way" dip at the start of a slow response such as G5.
    Returns (t, y) for t >= 0.
    """
    t = res.t
    pre = (t > -0.004) & (t < -1e-4)
    if dr is None and not use_ch2:
        if getattr(res, "amp", None) is None:
            raise ValueError("use_ch2=False needs res.amp (W1 amplitude); pass dr= instead")
        dr = 2 * res.amp
    if dr is None:
        post = t > t[-1] - t_settle
        dr = res.ch2[post].mean() - res.ch2[pre].mean()
        amp = getattr(res, "amp", None)
        if amp and abs(dr) < 0.2 * 2 * amp:       # scope 2 is not on r (e.g. unplugged)
            print(f"normalize_step: step on scope 2 is only {1e3 * dr:.1f} mV (expected {2e3 * amp:.0f} mV); "
                  f"scope 2 is not on r, so using 2*amp instead (or pass use_ch2=False).")
            dr = 2 * amp
    keep = t >= 0
    return t[keep], (res.ch1[keep] - res.ch1[pre].mean()) / dr
