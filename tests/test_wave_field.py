"""OF-0011 revision 7 addendum 30 supplement 1: a long-crested first-order wave field from the elevation at one point
(``openfawe.floating.wave_field``) - the dispersion relation, the field of known components moved to other places and
times, the file, the reading of a SeaState input and its refusals, and the check against a generator's own values.
NumPy only (SeaState's library is not needed: a stand-in with a known field takes the binding's place)."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from openfawe.floating import wave_field as WF

G = 9.80665
SEASTATE = """------- SeaState Input File ----------------------------------------------------
A made-up sea for the tests.
False            Echo           - Echo the input file data (flag)
---------------------- ENVIRONMENTAL CONDITIONS --------------------------------
"default"        WtrDens        - Water density (kg/m^3)
"default"        WtrDpth        - Water depth (meters) relative to MSL
"default"        MSL2SWL        - Offset between still-water level and mean sea level (meters)
---------------------- SPATIAL DISCRETIZATION ---------------------------------------------------
            30   X_HalfWidth    - Half-width of the domain in the X direction (m)
            20   Y_HalfWidth    - Half-width of the domain in the Y direction (m)
           130   Z_Depth        - Depth of the domain the Z direction (m) relative to SWL
             3   NX             - Number of nodes in half of the X-direction domain (-) [>=2]
             2   NY             - Number of nodes in half of the Y-direction domain (-) [>=2]
            40   NZ             - Number of nodes in the Z direction (-) [>=2]
---------------------- WAVES ---------------------------------------------------
             2   WaveMod        - Incident wave kinematics model (switch)
             0   WaveStMod      - Model for stretching incident wave kinematics (switch)
         100.0   WaveTMax       - Analysis time for incident wave calculations (sec)
          0.25   WaveDT         - Time step for incident wave calculations     (sec)
           1.5   WaveHs         - Significant wave height of incident waves (meters)
           6.5   WaveTp         - Peak-spectral period of incident waves       (sec)
"DEFAULT"        WavePkShp      - Peak-shape parameter of incident wave spectrum (-) or DEFAULT (string)
         160.0   WaveDir        - Incident wave propagation heading direction                         (degrees)
             0   WaveDirMod     - Directional spreading function {0: none, 1: COS2S}                  (-)
     123456789   WaveSeed(1)    - First  random seed of incident waves [-2147483648 to 2147483647]    (-)
"RANLUX"         WaveSeed(2)    - Second random seed of incident waves
---------------------- 2ND-ORDER WAVES -----------------------------------------
FALSE            WvDiffQTF      - Full difference-frequency 2nd-order wave kinematics (flag)
FALSE            WvSumQTF       - Full summation-frequency  2nd-order wave kinematics (flag)
END of the made-up file.
"""


def known(t, x, y, depth, direction_deg, period_s, parts):
    """The sum of regular waves ``parts``: (whole number of cycles in the wave period, amplitude, phase)."""
    b = math.radians(direction_deg)
    s = np.asarray(x, dtype=float)*math.cos(b) + np.asarray(y, dtype=float)*math.sin(b)
    total = 0.0
    for cycles, amplitude, phase in parts:
        omega = 2.0*math.pi*cycles/period_s
        total = total + amplitude*np.cos(omega*t - float(WF.wavenumber([omega], depth, G)[0])*s + phase)
    return total


class StandIn:
    """In the binding's place: a generator with a known field (optionally travelling another way than its file says)."""

    def __init__(self, depth, direction_deg, period_s, parts):
        self.args = (depth, direction_deg, period_s, parts)
        self.calls = 0

    def surface_elevation(self, t, x, y):
        self.calls += 1
        return np.float32(known(t, x, y, *self.args))


class Dispersion(unittest.TestCase):
    def test_the_relation_and_its_limits(self):
        omega = np.array([0.0, 0.05, 0.3, 0.9666, 2.0, 12.566])
        for depth in (10.0, 320.0):
            k = WF.wavenumber(omega, depth, G)
            np.testing.assert_allclose(G*k*np.tanh(k*depth), omega**2, rtol=1e-12, atol=1e-15)
            self.assertEqual(k[0], 0.0)
        np.testing.assert_allclose(WF.wavenumber([2.0, 12.566], 320.0, G), np.array([2.0, 12.566])**2/G, rtol=1e-12)     # deep water
        self.assertAlmostEqual(float(WF.wavenumber([0.05], 10.0, G)[0])/(0.05/math.sqrt(G*10.0)), 1.0, places=3)           # shallow
        self.assertAlmostEqual(2.0*math.pi/float(WF.wavenumber([2.0*math.pi/6.5], 320.0, G)[0]), G*6.5**2/(2.0*math.pi), places=6)


class Field(unittest.TestCase):
    PARTS = ((8, 0.5, 0.3), (15, 0.25, -1.1), (31, 0.1, 2.0))
    N, DT, DIRECTION = 400, 0.25, 160.0

    def field(self, depth=320.0, **options):
        t = np.arange(self.N)*self.DT
        return WF.WaveField(known(t, 0.0, 0.0, depth, self.DIRECTION, self.N*self.DT, self.PARTS), self.DT, self.DIRECTION, depth, G,
                            **options)

    def test_moved_to_other_places_and_times(self):
        rng = np.random.default_rng(3)
        for depth in (320.0, 12.0):                                      # deep and finite depth
            field = self.field(depth)
            self.assertAlmostEqual(field.period_s, 100.0)
            for _ in range(40):
                t, x, y = float(rng.uniform(-50.0, 300.0)), float(rng.uniform(-900.0, 900.0)), float(rng.uniform(-900.0, 900.0))
                self.assertAlmostEqual(float(field.elevation(t, x, y)), float(known(t, x, y, depth, self.DIRECTION, 100.0, self.PARTS)),
                                       places=10)
        field = self.field()
        x, y = rng.uniform(-500.0, 500.0, (7, 5)), rng.uniform(-500.0, 500.0, (7, 5))
        np.testing.assert_allclose(field.elevation(33.3, x, y), known(33.3, x, y, 320.0, self.DIRECTION, 100.0, self.PARTS), atol=1e-10)
        self.assertAlmostEqual(float(field.elevation(12.0, 40.0, -70.0)), float(field.elevation(112.0, 40.0, -70.0)), places=10)   # repeats
        # along a crest nothing changes; along the heading the first component's crest has moved a phase speed on
        b = math.radians(self.DIRECTION)
        self.assertAlmostEqual(float(field.elevation(5.0, 10.0, 20.0)),
                               float(field.elevation(5.0, 10.0 - 37.0*math.sin(b), 20.0 + 37.0*math.cos(b))), places=10)
        self.assertAlmostEqual(field.significant_height_m(), 4.0*math.sqrt(0.5*(0.5**2 + 0.25**2 + 0.1**2)), places=10)

    def test_the_series_itself_at_the_reference_point(self):
        series = np.random.default_rng(5).normal(0.3, 0.5, 64)          # any series: a mean and a Nyquist term too
        field = WF.WaveField(series, 0.5, 35.0, 50.0, G)
        back = np.array([float(field.elevation(j*0.5, 0.0, 0.0)) for j in range(64)])
        np.testing.assert_allclose(back, series, atol=1e-12)

    def test_a_reference_point_away_from_the_origin(self):
        t = np.arange(self.N)*self.DT
        series = known(t, 25.0, -40.0, 320.0, self.DIRECTION, 100.0, self.PARTS)
        field = WF.WaveField(series, self.DT, self.DIRECTION, 320.0, G, reference_xy=(25.0, -40.0))
        self.assertAlmostEqual(float(field.elevation(7.7, -300.0, 120.0)),
                               float(known(7.7, -300.0, 120.0, 320.0, self.DIRECTION, 100.0, self.PARTS)), places=10)

    def test_the_surface_on_a_grid(self):
        field = self.field()
        xs, ys = np.linspace(-200.0, 150.0, 41), np.linspace(-90.0, 260.0, 23)
        surface = field.surface(18.2, xs, ys)
        self.assertEqual(surface.shape, (41, 23))
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        np.testing.assert_allclose(surface, known(18.2, X, Y, 320.0, self.DIRECTION, 100.0, self.PARTS), atol=2e-4)   # the 0.1 m table

    def test_the_file(self):
        field = self.field(source=dict(seastate_sha256="ab"*32, wave_t_max_s=100.0))
        field.checks = np.array([[1.0, 15.0, -30.0, 0.123], [2.5, 0.0, 30.0, -0.2]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"wave-field.npz"
            field.save(path)
            back = WF.WaveField.load(path)
            np.testing.assert_array_equal(back.series, field.series)
            self.assertEqual((back.dt, back.direction_deg, back.depth, back.g, back.reference), (0.25, 160.0, 320.0, G, (0.0, 0.0)))
            self.assertEqual(back.source, dict(seastate_sha256="ab"*32, wave_t_max_s=100.0))
            np.testing.assert_array_equal(back.checks, field.checks)
            self.assertAlmostEqual(float(back.elevation(3.0, 50.0, 60.0)), float(field.elevation(3.0, 50.0, 60.0)), places=14)
            np.savez(Path(folder)/"other.npz", format="something-else", elevation_m=field.series)
            with self.assertRaises(ValueError):
                WF.WaveField.load(Path(folder)/"other.npz")

    def test_what_is_refused(self):
        with self.assertRaises(ValueError):
            WF.WaveField(np.zeros(399), 0.25, 0.0, 320.0)               # an odd number of samples: not SeaState's series
        with self.assertRaises(ValueError):
            WF.WaveField(np.zeros((4, 2)), 0.25, 0.0, 320.0)


class FromSeaState(unittest.TestCase):
    PARTS = ((8, 0.5, 0.3), (15, 0.25, -1.1))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"SeaState.dat"
        self.path.write_text(SEASTATE, encoding="utf-8")

    def test_the_settings_and_the_refusals(self):
        import hashlib
        settings = WF.seastate_settings(self.path)
        self.assertEqual((settings["t_max_s"], settings["dt_s"], settings["direction_deg"], settings["half_width_m"], settings["nodes"]),
                         (100.0, 0.25, 160.0, (30.0, 20.0), (3, 2)))
        self.assertEqual(settings["sha256"], hashlib.sha256(SEASTATE.encode()).hexdigest())
        for old, new in (("             0   WaveDirMod", "             1   WaveDirMod"),
                         ("FALSE            WvDiffQTF", "TRUE             WvDiffQTF"),
                         ("FALSE            WvSumQTF", "TRUE             WvSumQTF"),
                         ("             2   WaveMod", "             0   WaveMod")):
            self.assertIn(old, SEASTATE)
            self.path.write_text(SEASTATE.replace(old, new), encoding="utf-8")
            with self.assertRaises(ValueError, msg=new):
                WF.seastate_settings(self.path)

    def test_the_field_of_a_generator_and_the_check(self):
        settings = WF.seastate_settings(self.path)
        generator = StandIn(320.0, 160.0, 100.0, self.PARTS)
        field = WF.from_seastate(generator, settings, 320.0, G, checks=30)
        self.assertEqual((len(field.series), generator.calls, len(field.checks)), (400, 430, 30))
        self.assertEqual(field.source, dict(seastate_sha256=settings["sha256"], wave_t_max_s=100.0))
        self.assertTrue(set(field.checks[:, 1]) <= {-30.0, -15.0, 0.0, 15.0, 30.0} and set(field.checks[:, 2]) <= {-20.0, 0.0, 20.0})
        np.testing.assert_allclose(field.checks[:, 0]/0.25, np.round(field.checks[:, 0]/0.25), atol=1e-12)     # on the wave time steps
        self.assertTrue(len(set(map(tuple, field.checks[:, 1:3]))) > 3)                                        # at several nodes
        self.assertTrue(len(set(field.checks[:, 1])) > 1 and len(set(field.checks[:, 2])) > 1)                 # off both axes
        self.assertLess(WF.check(field), 1e-6)                           # the generator's values are single precision
        # a generator whose waves travel another way than its file says, or in another depth: the check says so
        for other in (StandIn(320.0, 170.0, 100.0, self.PARTS), StandIn(8.0, 160.0, 100.0, self.PARTS)):
            wrong = WF.from_seastate(other, settings, 320.0, G, checks=30)
            self.assertGreater(WF.check(wrong), 0.02)
        self.assertIsNone(WF.check(WF.WaveField(field.series, 0.25, 160.0, 320.0)))                           # no rows, nothing to say


if __name__ == "__main__":
    unittest.main()
