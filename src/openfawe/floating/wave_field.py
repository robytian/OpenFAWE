"""A long-crested first-order wave field from the elevation at one point (OF-0011 revision 7 addendum 30 supplement 1).

SeaState generates its irregular waves as a sum of frequency components (an inverse FFT over ``WaveTMax`` at ``WaveDT``),
all travelling in one direction when ``WaveDirMod = 0`` and of first order when the second-order switches are off. Such
a field is given completely by the elevation at one point over the whole wave period: its Fourier components are the
complex amplitudes, and at another place each component is the same with its phase shifted by k (x cos b + y sin b),
k from the linear dispersion relation w^2 = g k tanh(k h). SeaState itself keeps the elevation only on its small grid
(``X_HalfWidth``, ``NX``), so this is how the surface is found anywhere - for drawing, and for recording a flight's waves
in one small file. Nothing here enters a computation.

  eta(x, y, t) = Re sum_k A_k exp(i (w_k t - k_k (x cos b + y sin b)))

Not for fields with directional spreading or second-order components (``from_seastate_file`` refuses those inputs).
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

FORMAT = "openfawe-wave-field-1"


def wavenumber(omega, depth_m, g=9.80665):
    """k >= 0 of w^2 = g k tanh(k h) for each w >= 0 (Newton from the deep- and shallow-water values)."""
    omega = np.abs(np.asarray(omega, dtype=float))
    k = np.maximum(omega*omega/g, omega/math.sqrt(g*depth_m))
    for _ in range(60):
        kh = np.minimum(k*depth_m, 50.0)                             # tanh is one beyond; keeps cosh finite
        f = g*k*np.tanh(kh) - omega*omega
        df = g*np.tanh(kh) + g*k*depth_m/np.cosh(kh)**2
        step = np.where(df > 0.0, f/np.where(df > 0.0, df, 1.0), 0.0)
        k = np.maximum(k - step, 0.0)
        if np.all(np.abs(step) <= 1e-14*np.maximum(k, 1e-12)):
            break
    return k


class WaveField:
    """``elevation_m``: the elevation at the reference point at t = 0, dt, ..., (n - 1) dt, one whole wave period (the
    series repeats after n dt); ``direction_deg``: the heading the waves travel towards, from +x towards +y;
    ``reference_xy``: the point the series is of."""

    def __init__(self, elevation_m, dt_s, direction_deg, depth_m, g=9.80665, reference_xy=(0.0, 0.0), source=None):
        self.series = np.asarray(elevation_m, dtype=float).copy()
        if self.series.ndim != 1 or len(self.series) < 4 or len(self.series) % 2:
            raise ValueError("the elevation of one whole wave period is needed, an even number of samples")
        self.dt, self.direction_deg, self.depth, self.g = float(dt_s), float(direction_deg), float(depth_m), float(g)
        self.reference = (float(reference_xy[0]), float(reference_xy[1]))
        self.source = dict(source or {})
        self.checks = np.zeros((0, 4))                               # (t, x, y, the generator's own elevation)
        n = len(self.series)
        spectrum = np.fft.rfft(self.series)/n
        spectrum[1:-1] *= 2.0                                        # one-sided: all but the mean and the Nyquist term
        self.amplitude = spectrum                                    # complex, by component
        self.omega = 2.0*np.pi*np.arange(len(spectrum))/(n*self.dt)
        self.k = wavenumber(self.omega, self.depth, self.g)
        b = np.deg2rad(self.direction_deg)
        self.along = np.array([math.cos(b), math.sin(b)])

    @property
    def period_s(self):
        return len(self.series)*self.dt

    def distance(self, x, y):
        """The distance of the points along the waves' heading from the reference point."""
        dx, dy = np.asarray(x, dtype=float) - self.reference[0], np.asarray(y, dtype=float) - self.reference[1]
        return dx*self.along[0] + dy*self.along[1]

    def along_heading(self, t, s, chunk=2000):
        """The elevation at time t at the distances ``s`` along the heading (any shape): the Fourier sum at t itself.
        At a wave time step this is SeaState's value; between two steps SeaState interpolates its stored series and
        differs from the sum by its interpolation error (about 1 cm for the 0.25 s steps of a 1.5 m sea)."""
        s = np.asarray(s, dtype=float)
        flat = s.reshape(-1)
        out = np.empty(len(flat))
        phase = self.amplitude*np.exp(1j*self.omega*float(t))
        for start in range(0, len(flat), chunk):
            part = flat[start:start + chunk]
            out[start:start + chunk] = np.real(np.exp(-1j*np.outer(part, self.k))@phase)
        return out.reshape(s.shape)

    def elevation(self, t, x, y):
        """The elevation at time t at the points (x, y) (arrays of one shape, or numbers)."""
        return self.along_heading(t, self.distance(x, y))

    def surface(self, t, xs, ys, table_m=0.1):
        """The elevation on the grid of the coordinates ``xs`` and ``ys`` (shape [len(xs), len(ys)]): the field is the
        same along its crests, so it is tabulated along the heading every ``table_m`` and interpolated linearly."""
        X, Y = np.meshgrid(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), indexing="ij")
        s = self.distance(X, Y)
        table = np.arange(math.floor(float(s.min())/table_m) - 1, math.ceil(float(s.max())/table_m) + 2)*table_m
        return np.interp(s, table, self.along_heading(t, table))

    def significant_height_m(self):
        """Four standard deviations of the reference series."""
        return float(4.0*np.std(self.series))

    def save(self, path, checks=None):
        """One file with the whole field: the series and what moves it to another place, and the check rows (t, x, y,
        eta: the generator's own values at other points; ``checks`` replaces the field's own)."""
        np.savez_compressed(path, format=FORMAT, elevation_m=self.series, dt_s=self.dt, direction_deg=self.direction_deg,
                            depth_m=self.depth, g_m_s2=self.g, reference_xy=np.asarray(self.reference),
                            source=np.array(json.dumps(self.source, sort_keys=True)),
                            checks=np.asarray(self.checks if checks is None else checks, dtype=float).reshape(-1, 4))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"]) != FORMAT:
                raise ValueError(f"not a wave field of the format {FORMAT}: {path}")
            field = cls(data["elevation_m"], float(data["dt_s"]), float(data["direction_deg"]), float(data["depth_m"]),
                        float(data["g_m_s2"]), tuple(data["reference_xy"]))
            field.source = json.loads(str(data["source"]))
            field.checks = np.array(data["checks"])
        return field


def seastate_settings(path):
    """What this module needs of a SeaState input file, and a refusal of what it cannot represent."""
    from .openfast_text import OpenFASTText
    text = OpenFASTText.read(path)
    value = lambda key: str(text.scalar(key)).strip().strip('"')      # noqa: E731
    settings = dict(wave_mod=value("WaveMod"), t_max_s=float(value("WaveTMax")), dt_s=float(value("WaveDT")),
                    direction_deg=float(value("WaveDir")), dir_mod=int(value("WaveDirMod")),
                    second_order=[value(key).upper() for key in ("WvDiffQTF", "WvSumQTF")],
                    half_width_m=(float(value("X_HalfWidth")), float(value("Y_HalfWidth"))), nodes=(int(value("NX")), int(value("NY"))),
                    sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    if settings["dir_mod"] != 0 or any(flag not in ("FALSE", "F") for flag in settings["second_order"]):
        raise ValueError("a wave field with directional spreading or second-order components is not one series at a point")
    if settings["wave_mod"] in ("0", "6"):
        raise ValueError("no first-order wave components in this sea (WaveMod 0 or 6)")
    return settings


def from_seastate(binding, settings, depth_m, g, checks=12, seed=0):
    """The field of an initialised ``SeaStateBinding`` whose input file's ``seastate_settings`` are given: the series at
    (0, 0) over the whole wave period, and ``checks`` values of SeaState's own at its grid's nodes and time steps."""
    n = int(round(settings["t_max_s"]/settings["dt_s"]))
    if n % 2:
        raise ValueError("an odd number of wave time steps")
    series = np.array([float(binding.surface_elevation(j*settings["dt_s"], 0.0, 0.0)) for j in range(n)])
    field = WaveField(series, settings["dt_s"], settings["direction_deg"], depth_m, g,
                      source=dict(seastate_sha256=settings["sha256"], wave_t_max_s=settings["t_max_s"]))
    rng = np.random.default_rng(seed)
    (hx, hy), (nx, ny) = settings["half_width_m"], settings["nodes"]
    xs, ys = np.linspace(-hx, hx, 2*nx - 1), np.linspace(-hy, hy, 2*ny - 1)
    rows = []
    for _ in range(int(checks)):
        t, x, y = float(rng.integers(0, n))*settings["dt_s"], float(rng.choice(xs)), float(rng.choice(ys))
        rows.append((t, x, y, float(binding.surface_elevation(t, x, y))))
    field.checks = np.array(rows).reshape(-1, 4)
    return field


def from_hydrodyn(hydrodyn, settings, channel="Wave1Elev"):
    """The field of a flight's own HydroDyn (``hydrodyn_files.HydroDynFiles``: ``loads``, ``depth``, ``gravity``,
    ``ptfm_ref_xy``) whose SeaState input's ``seastate_settings`` are given: its channel ``channel`` - the elevation at
    the platform's reference point - at every wave time step of the wave period. Only output queries; for after a
    flight's last period. The reference point is the platform's place in the field (a unit's station in a farm)."""
    n = int(round(settings["t_max_s"]/settings["dt_s"]))
    if n % 2:
        raise ValueError("an odd number of wave time steps")
    zero = [0.0]*6
    series = np.empty(n)
    for j in range(n):
        channels = hydrodyn.loads(j*settings["dt_s"], zero, zero, zero)[1]
        if channel not in channels:
            raise ValueError(f"HydroDyn has no output channel {channel}")
        series[j] = float(channels[channel])
    return WaveField(series, settings["dt_s"], settings["direction_deg"], float(hydrodyn.depth), float(hydrodyn.gravity),
                     reference_xy=tuple(float(v) for v in hydrodyn.ptfm_ref_xy),
                     source=dict(seastate_sha256=settings["sha256"], wave_t_max_s=settings["t_max_s"], channel=channel))


def check(field, rows=None):
    """The greatest difference between the field moved to the check points and the generator's own values there."""
    rows = np.asarray(field.checks if rows is None else rows, dtype=float).reshape(-1, 4)
    if not len(rows):
        return None
    mine = np.array([float(field.elevation(t, x, y)) for t, x, y, _ in rows])
    return float(np.max(np.abs(mine - rows[:, 3])))
