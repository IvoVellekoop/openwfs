import astropy.units as u
import numpy as np
from astropy.units import Quantity
import pytest

from openwfs.processors import HDRCamera
from openwfs.devices import MultiAxesStage
from openwfs.simulation import StaticSource, SLM, Camera, LinearStage
from openwfs.utilities import Transform


def test_mock_slm():
    # TODO: at some point, merge this with the test_slm.py file
    # create a mock SLM object with a given shape
    slm = SLM(shape=(480, 640))

    # clear the slm
    slm.set_phases(0)

    # test if all elements of slm.phases are 0
    assert np.all(slm.phases.read() == 0)

    # set a pattern, don't update yet
    pattern = np.random.uniform(0.0, 1.9 * np.pi, size=(48, 64))
    slm.set_phases(pattern, update=False)

    # test if all elements of slm.phases are still 0
    assert np.all(slm.phases.read() == 0)

    # update the slm, and read back
    slm.update()
    scaled_pattern = np.repeat(np.repeat(pattern, 10, axis=0), 10, axis=1)
    assert np.allclose(slm.phases.read(), scaled_pattern, atol=1.0 * np.pi / 256)


def test_single_stage():
    stage = LinearStage(Quantity(10, u.um))
    assert stage.position == 0

    stage.position = Quantity(5, u.um)
    assert stage.position == Quantity(0, u.um)

    stage.position = Quantity(15, u.um)
    assert stage.position == Quantity(20, u.um)

    stage.position = Quantity(-5, u.um)
    assert stage.position == Quantity(0, u.um)

    stage.position = Quantity(-15, u.um)
    assert stage.position == Quantity(-20, u.um)

    t = Transform(np.eye(1) * 2)
    stage_t = LinearStage(10 * u.um, transform=t)
    xi = 20 * u.um
    stage_t.position = xi
    assert stage_t.position == xi
    assert stage_t._get_position() == xi * 2

    xi = 15 * u.um
    stage_t.position = xi
    assert stage_t.position == xi
    assert stage_t._get_position() == xi * 2

    t = Transform(np.eye(1) * 0.5)
    stage_t = LinearStage(10 * u.um, transform=t)
    xi = 15 * u.um
    stage_t.position = xi
    assert stage_t.position == 20 * u.um
    assert stage_t._get_position() == 10 * u.um

    t = np.eye(1)
    t = Transform(t, destination_origin=10 * u.um)
    stage_t = LinearStage(10 * u.um, transform=t)
    xi = 10 * u.um
    stage_t.position = xi
    assert stage_t.position == xi
    assert stage_t._get_position() == xi + 10 * u.um

    xi_v = np.ones((1, 5)) * xi
    stage_t.position = xi_v
    assert np.allclose(stage_t.position, xi)
    assert np.allclose(stage_t._get_position(), xi + 10 * u.um)

    stage = LinearStage(Quantity(10, u.um), backslash_distance=Quantity(5, u.um))
    stage.position = Quantity(5, u.um)
    assert stage.position == 0


def test_multi_stage_transform_2d():
    stage1 = LinearStage(1 * u.um)
    stage2 = LinearStage(1 * u.um)
    t = Transform(np.array([[0, 1], [1, 0]]))
    transform_stage = MultiAxesStage([stage1, stage2], transform=t)
    p = [10, 20] * u.um
    transform_stage.position = p
    assert stage1.position == p[1]
    assert stage2.position == p[0]
    assert u.allclose(transform_stage.position, p)

    pv = np.ones((2, 3)) * p[:, None] + np.array([1, -2, 3])[None, :] * u.um
    transform_stage.position = pv
    assert np.allclose(stage1.position, pv[1])
    assert np.allclose(stage2.position, pv[0])
    assert u.allclose(transform_stage.position, pv)


def test_multi_stage_transform_3d():
    stage1 = LinearStage(1 * u.um)
    stage2 = LinearStage(1 * u.um)
    t_2d = Transform(np.array([[0, 1], [1, 0]]))
    stage_2d = MultiAxesStage([stage1, stage2], t_2d)
    stage3 = LinearStage(1 * u.um)
    t_3d = Transform(np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]))
    stage_3d = MultiAxesStage([stage_2d, stage3], transform=t_3d)
    p = np.array([10, 20, 30]) * u.um
    stage_3d.position = p
    assert stage3.position == p[0]  # Flipped pos 0 and 2 by the trasnform of stage_3d
    assert stage2.position == p[2]  # Flipped pos again by the combined transform of stage_2d and stage_3d
    assert stage1.position == p[1]
    assert u.allclose(stage_3d.position, p)

    pv = np.ones((3, 2)) * p[:, None] + np.array([1, -2])[None, :] * u.um
    stage_3d.position = pv
    assert np.allclose(stage3.position, pv[0])
    assert np.allclose(stage2.position, pv[2])
    assert np.allclose(stage1.position, pv[1])
    assert u.allclose(stage_3d.position, pv)


def test_movement_time():
    # Test the case where the acceleration is infinite (constant max speed from t = 0)
    d = 1 * u.m
    v = 3.3 * u.m / u.s
    t = LinearStage.movement_time(d, v, np.inf * u.m / u.s**2)
    assert u.isclose(t, d / v)

    # Test the case where the distance is small enough that we never reach max speed
    d = 0.1 * u.mm
    v = np.inf * u.m / u.s
    a = 1 * u.mm / u.s**2
    t = LinearStage.movement_time(d, v, a)

    # If d is smaller than acceleration distance, then we never reach max speed, and the time is t = 2 * sqrt(d / a)
    assert u.isclose(t / 2, np.sqrt(d / a))


def test_mock_camera():
    """Tests a simulated camera and HDR processing"""

    # create a mock camera object with a static image
    img = np.random.uniform(0, 2.0, size=(48, 64))
    img[0, 0] = 0.9813272622363753
    src = StaticSource(img, pixel_size=50 * u.nm)
    cam = Camera(
        src,
        digital_max=0xFF,
        analog_max=3.0,
        amplifier_bias=10,
        shot_noise=False,
        gaussian_noise_std=0.0,
        exposure=0.1 * u.ms,
    )

    # read the image from the camera, there should be an offset and small quantization error
    assert np.allclose(cam.read(), (255 / 3.0) * img + 10, atol=0.5)

    # change the exposure time and read again.
    # the image should be the same, but the exposure time should be different, and some pixels saturated
    cam.exposure = cam.exposure * 10
    assert np.allclose(cam.read(), np.minimum((255 / 3.0 * 10) * img + 10, 0xFF), atol=0.5)

    # perform HDR imaging with the camera, this should return the image without saturation
    # start with a trivial test, only one exposure, no background subtraction
    hdr = HDRCamera(cam, exposure_factors=(1.0,), background=0, saturation_threshold=255)
    assert np.allclose(hdr.read(), cam.read())

    hdr = HDRCamera(cam, exposure_factors=(1.0, 0.1, 0.01), background=10, saturation_threshold=250)
    frame = hdr.read()

    atol = (3 * 0.5) / 1.11 * 10  # worst case rounding error
    assert np.allclose(frame, (255 / 3.0 * 10) * img, atol=atol)
