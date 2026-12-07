import logging  # noqa

import astropy.units as u
import glfw
import numpy as np
import pytest
import skimage
import torch

from openwfs.algorithms import StepwiseSequential
from openwfs.processors import SingleRoi
from openwfs.simulation import Microscope, Camera, StaticSource, SLM
from openwfs.simulation.microscope import _PSF, _Pupil_Field, _Propagator
from openwfs.utilities import get_pixel_size, Transform, set_extent, project, get_extent
from openwfs.utilities.patterns import tilt, gaussian, parabola, binary_grating, propagation, disk, airy_psf
from openwfs.utilities.tests import get_test_microscope
import cv2
from openwfs.devices.slm import SLM as realSLM, slm
from astropy.units import Quantity
from numpy.testing import assert_allclose


def test_mock_camera_and_single_roi():
    """
    The MockCamera wraps a Detector producing 2-D data, so that the data can be read by MicroManager.
    The data is converted into a 16-bit int, and methods are added to set width, height, top and bottom.
    By default, the MockCamera scales the input image such that the maximum value is mapped to the unsigned integer
    0xFFFF = (2 ** 16) - 1.
    """
    img = np.zeros((1000, 1000), dtype=np.int16)
    img[200, 300] = 39.39  # some random float
    src = Camera(StaticSource(img, pixel_size=450 * u.nm), analog_max=None)
    roi_detector = SingleRoi(src, pos=(200, 300), radius=0)  # Only measure that specific point
    assert roi_detector.read() == int(2**16 - 1)  # it should cast the array into some int


@pytest.mark.parametrize("shape", [(1000, 1000), (999, 999)])
def test_microscope_without_magnification(shape):
    """
    Checks if the microscope can be constructed and read out without exceptions being thrown.
    Also checks if the microscope does not offset the image (for odd and even number of pixels)
    """
    # construct input image
    img = np.zeros(shape, dtype=np.int16)
    img[256, 256] = 100
    src = Camera(StaticSource(img, pixel_size=400 * u.nm), analog_max=0xFFFF)

    # construct microscope
    sim = Microscope(source=src, numerical_aperture=1, wavelength=800 * u.nm)
    cam = Camera(sim, analog_max=None)
    img = cam.read()
    assert img[256, 256] == 2**16 - 1


def test_microscope_and_aberration():
    """
    This test concerns the basic effect of casting an aberration or SLM pattern on the back pupil.
    """
    img = np.zeros((1000, 1000), dtype=np.int16)
    img[256, 256] = 100
    src = Camera(StaticSource(img, pixel_size=400 * u.nm), analog_max=None)

    slm = SLM(shape=(512, 512))

    aberrations = skimage.data.camera() * ((2 * np.pi) / 255.0)

    sim = Microscope(
        source=src,
        incident_field=slm.field,
        numerical_aperture=1,
        wavelength=800 * u.nm,
    )

    without_aberration = sim.read()[256, 256]
    slm.set_phases(aberrations)
    with_aberration = sim.read()[256, 256]
    assert with_aberration < without_aberration


def test_slm_and_aberration():
    """
    As mentioned in the previous test, casting a pattern on the pupil plane with an SLM and an aberration
    should produce the same effect. We will test that here by projecting two opposing patterns on the pupil plane.
    (Which should do nothing in the image plane)
    """
    img = np.zeros((1000, 1000), dtype=np.int16)
    img[256, 256] = 100
    src = Camera(StaticSource(img, pixel_size=400 * u.nm), analog_max=None)

    slm = SLM(shape=(512, 512))

    aberrations = skimage.data.camera() * ((2 * np.pi) / 255.0) * 0
    slm.set_phases(-aberrations)
    aberration = StaticSource(aberrations, pixel_size=1.0 / 512 * u.dimensionless_unscaled)

    sim1 = Microscope(
        source=src,
        incident_field=slm.field,
        numerical_aperture=1.0,
        aberrations=aberration,
        wavelength=800 * u.nm,
    )
    sim2 = Microscope(source=src, numerical_aperture=1.0, wavelength=800 * u.nm)

    # We correlate the two.
    # Any discrepancy between the two matrices should throw an error
    # try putting one of the wavelengths to 800

    a = sim1.read()
    b = sim2.read()
    norm_a = a / np.linalg.norm(a[:])
    norm_b = b / np.linalg.norm(b[:])

    assert abs(np.vdot(norm_a, norm_b)) >= 1


def shift_between_img_max(ref_img, shifted_img):
    return np.subtract(
        np.unravel_index(np.argmax(ref_img), ref_img.shape), np.unravel_index(np.argmax(shifted_img), shifted_img.shape)
    )


def test_slm_tilt():
    """
    Display a tilt on the SLM should result in an image plane shift. If the magnification is 1, this should
    correspond to a tilt of 1 pixel for a 2 pi phase shift.
    """
    mic, slm, src = get_test_microscope(mic_args={"numerical_aperture": 0.5})

    ref_img = mic.read()
    shift = np.multiply(get_pixel_size(ref_img), (10, -5))
    gradient = shift * np.pi * mic.numerical_aperture / mic.wavelength
    tilt_pattern = tilt(slm.pixels.data_shape, extent=(2, 2), g=gradient)
    slm.set_phases(tilt_pattern)

    shifted_img = mic.read()
    measured_shift = shift_between_img_max(ref_img, shifted_img)
    assert np.allclose(np.multiply(get_pixel_size(ref_img), measured_shift), shift)


def test_microscope_wavefront_shaping(caplog):
    """
    Reproduces a bug that occurs due to the location of the measurements.wait() command.
    """
    # caplog.set_level(logging.DEBUG)
    aberrations = skimage.data.camera() * ((2 * np.pi) / 255.0) + np.pi

    aberration = StaticSource(aberrations, pixel_size=1.0 / 512 * u.dimensionless_unscaled)  # note: incorrect scaling!

    img = np.zeros((1000, 1000), dtype=np.int16)
    img[256, 256] = 100

    img = np.zeros((1000, 1000), dtype=np.int16)
    signal_location = (250, 200)

    img[signal_location] = 100
    src = StaticSource(img, pixel_size=400 * u.nm)

    slm = SLM(shape=(1000, 1000))

    sim = Microscope(
        source=src,
        incident_field=slm.field,
        numerical_aperture=1,
        aberrations=aberration,
        wavelength=800 * u.nm,
    )

    cam = Camera(sim, analog_max=100)
    roi_detector = SingleRoi(cam, pos=signal_location, radius=0)  # Only measure that specific point

    alg = StepwiseSequential(feedback=roi_detector, slm=slm, phase_steps=3, n_x=3, n_y=3)
    t = alg.execute().t

    # test if the modes differ. The error causes them not to differ
    assert np.std(t[:][1:]) > 0


def phase_response_test_function(phi, b, c, gamma):
    """A synthetic phase response function: 2π*(b + c*(phi/2π)^gamma)"""
    return np.clip(2 * np.pi * (b + c * (phi / (2 * np.pi)) ** gamma), 0, None)


def inverse_phase_response_test_function(f, b, c, gamma):
    """Inverse of the synthetic phase response function: 2π*(b + c*(phi/2π)^gamma)"""
    return 2 * np.pi * ((f / (2 * np.pi) - b) / c) ** (1 / gamma)


def lookup_table_test_function(f, b, c, gamma):
    """
    Compute the lookup indices (i.e. a lookup table)
    for countering the synthetic phase response test function: 2π*(b + c*(phi/2π)^gamma).
    """
    phase = inverse_phase_response_test_function(f, b, c, gamma)
    return (np.mod(phase, 2 * np.pi) * 256 / (2 * np.pi) + 0.5).astype(np.uint8)


def test_mock_slm_lut_and_phase_response():
    """
    Test the lookup table and phase response of the MockSLM.
    """
    # === Test default lookup table and phase response ===
    # Includes edge cases like rounding/wrapping: -0.501 -> 255, -0.499 -> 0
    input_phases_a = (
        np.asarray(
            (
                -1,
                -0.501,
                -0.499,
                0,
                1,
                64,
                128,
                192,
                255,
                255.499,
                255.501,
                256,
                257,
                511,
                512,
            )
        )
        * 2
        * np.pi
        / 256
    )
    expected_output_phases_a = (
        np.asarray((255, 255, 0, 0, 1, 64, 128, 192, 255, 255, 0, 0, 1, 255, 0)) * 2 * np.pi / 256
    )
    slm1 = SLM(shape=(3, input_phases_a.shape[0]))
    slm1.set_phases(input_phases_a)
    assert np.all(np.abs(slm1.phases.read() - expected_output_phases_a) < 1e6)

    # === Test setting custom phase response of SLM ===
    # Construct custom phase response
    b = -0.02
    c = 1.2
    gamma = 1.6
    linear_phase = np.arange(0, 2 * np.pi, 2 * np.pi / 256)
    phase_response = phase_response_test_function(linear_phase, b, c, gamma)

    # Apply and test custom synthetic phase response
    slm2 = SLM(shape=(3, 256))
    slm2.phase_response = phase_response
    slm2.set_phases(linear_phase)
    assert np.all(np.abs(slm2.phases.read() - phase_response) < 1e-6)

    # === Test custom lookup table ===
    lookup_table = lookup_table_test_function(linear_phase, b, c, gamma)
    slm3 = SLM(shape=(3, 256))
    slm3.lookup_table = lookup_table
    slm3.set_phases(linear_phase)
    assert np.all(
        np.abs(slm3.phases.read() - inverse_phase_response_test_function(linear_phase, b, c, gamma))
        < (1.1 * np.pi / 256)
    )

    # === Test custom lookup table that counters custom synthetic phase response ===
    linear_phase_highres = np.arange(0, 2 * np.pi * 255.49 / 256, 0.25 * 2 * np.pi / 256)
    slm4 = SLM(shape=(3, linear_phase_highres.shape[0]))
    slm4.phase_response = phase_response
    slm4.lookup_table = lookup_table
    slm4.set_phases(linear_phase_highres)
    assert np.all(np.abs(slm4.phases.read()[0] - linear_phase_highres) < (3 * np.pi / 256))


@pytest.mark.parametrize("extent", [2, 4])
def test_parabola_shift(extent):
    """
    Tests that a display of a parabola pattern on the SLM with an certain offset results in the expected shift in the image plane.
    """
    offset_focal = np.array([1100, 400]) * u.nm
    coef_parabola = 0.1

    mic, slm, src = get_test_microscope()

    # Pupil shift required to shift the image by offset_focal. See docs of parabola
    pupil_offset = (
        np.multiply(np.multiply(offset_focal, mic.numerical_aperture), -np.pi / mic.wavelength) / coef_parabola
    )
    phi = parabola((1024, 1024), extent, coef_parabola)
    slm.set_phases(phi)
    slm.transform = Transform(np.eye(2) * extent / 2, np.zeros(2), np.zeros(2))
    img_1 = mic.read()

    phi = parabola((1024, 1024), extent, coef_parabola, offset=pupil_offset)
    slm.set_phases(phi)
    img_2 = mic.read()
    measured_shift = shift_between_img_max(img_1, img_2) * get_pixel_size(img_1)
    assert np.allclose(measured_shift, offset_focal)


@pytest.mark.parametrize("extent", [2, 4])
def test_binary_gratting(extent):
    # Test that the binary_grating pattern produces the expected shift in the image plane
    na = 0.9
    wav = 500 * u.nm
    mic, slm, src = get_test_microscope(
        mic_args={"numerical_aperture": na, "wavelength": wav}, src_args={"pixel_size": 50 * u.nm}
    )
    desired_shift = 1000 * u.nm
    periodicity = mic.wavelength / desired_shift / mic.numerical_aperture

    phi = binary_grating((512, 512), extent=extent, period=periodicity, values=(0, np.pi), angle=45 * u.deg)

    slm.transform = Transform(np.eye(2) * extent / 2, np.zeros(2), np.zeros(2))
    slm.set_phases(0)
    img_ref = mic.read()
    slm.set_phases(phi)
    img = mic.read()

    assert np.allclose(
        np.abs(shift_between_img_max(img_ref, img) * get_pixel_size(img_ref)),
        np.ones(2) * np.sqrt(2) / 2 * desired_shift.to(u.nm),
        rtol=0.05,
    )


@pytest.mark.parametrize("n", [1, 2])
def test_propagation(n):
    # Test that a SLM propagation pattern can compensate for the defocus of the microscope
    mic, slm, src = get_test_microscope(mic_args={"immersion_refractive_index": n})
    img_ref = mic.read()
    phi = propagation(
        512,
        distance=10 * u.um,
        wavelength=mic.wavelength,
        numerical_aperture=mic.numerical_aperture,
        refractive_index=n,
    )
    slm.set_phases(phi)
    mic.z_stage.position = -10 * u.um
    img = mic.read()

    assert np.allclose(img, img_ref, atol=1e-3)


def test_non_linear_microscope():
    mic_1, slm_1, src_1 = get_test_microscope()
    img_ref = mic_1.read()

    mic_2, slm_2, src_2 = get_test_microscope(mic_args={"nonlinearity": 2})
    img_2p = mic_2.read()

    assert np.allclose(img_2p, img_ref**2)


def test_microscope_z_stack():
    mic, slm, src = get_test_microscope()
    z = [10, -10] * u.um
    imgs = mic.z_stack_read(z)

    mic.z_stage.position = z[0]
    img_z_first = mic.read()

    mic.z_stage.position = z[1]
    img_z_second = mic.read()

    assert np.allclose(imgs[0, :, :], img_z_first)
    assert np.allclose(imgs[1, :, :], img_z_second)
    assert imgs.shape == (z.size, img_z_second.shape[0], img_z_second.shape[1])


def test_microscope_convolution():
    slm = SLM(shape=(7, 7))
    slm.set_phases(0)
    data = np.ones((7, 7))
    data[3, 3] = 0
    source = StaticSource(data=data, pixel_size=1 * u.um)
    mic = Microscope(
        source=source,
        numerical_aperture=1.0,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm.field,
    )
    img = mic.read()
    img == data

    assert np.allclose(img, data)

    slm = SLM(shape=(8, 8))
    slm.set_phases(0)
    data = np.ones((8, 8))
    data[3, 3] = 0
    source = StaticSource(data=data, pixel_size=1 * u.um)
    mic = Microscope(
        source=source,
        numerical_aperture=1.0,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm.field,
    )
    img = mic.read()

    assert np.allclose(img, data)

    slm = SLM(shape=(7, 8))
    slm.set_phases(0)
    data = np.ones((7, 8))
    data[3, 3] = 0
    source = StaticSource(data=data, pixel_size=1 * u.um)
    mic = Microscope(
        source=source,
        numerical_aperture=1.0,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm.field,
    )
    img = mic.read()

    assert np.allclose(img, data)

    slm = SLM(shape=(8, 7))
    slm.set_phases(0)
    data = np.ones((8, 7))
    data[3, 3] = 0
    source = StaticSource(data=data, pixel_size=1 * u.um)
    mic = Microscope(
        source=source,
        numerical_aperture=1.0,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm.field,
    )
    img = mic.read()

    assert np.allclose(img, data)


def test_mock_microscope_with_transform():
    # test that the transform is applied correctly to the incident field in the microscope, and that the inverse transform can be used to cancel out the transform in the SLM
    glfw.init()
    if not glfw.get_monitors():
        pytest.skip("No monitors found", allow_module_level=True)

    transform = Transform(np.eye(2) * 0.6)
    slm = realSLM(
        shape=(700, 1400),
        monitor_id=0,
        transform=transform,
        coordinate_system="full",
        physical_size=u.Quantity([2, 7], u.mm),
    )

    # slm without transform, to test that the transform is applied correctly
    slm_I = realSLM(shape=(700, 1400), monitor_id=0, coordinate_system="full", physical_size=u.Quantity([2, 7], u.mm))

    data = np.ones((700, 1400))  # mock data for the source, with a rectangle in the middle
    data[300:600, 300:1000] = 0
    source = StaticSource(data=data, pixel_size=0.2 * u.um)

    assert np.allclose(source.read(), data)

    phases = parabola((700, 1400), alpha=1, extent=(3, 4)) * 30
    slm.set_phases(phases)
    slm_I.set_phases(phases)

    assert not np.allclose(
        slm.phases.read(), slm_I.phases.read(), rtol=1e-2, atol=1e-2
    )  # because of the transform the phases should be different

    mic = Microscope(
        source=source,
        numerical_aperture=0.8,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm.field,
        incident_transform=Transform(np.diag(2 / slm.field.extent)),
    )
    mic_I = Microscope(
        source=source,
        numerical_aperture=0.8,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm_I.field,
        incident_transform=Transform(np.diag(2 / slm_I.field.extent)),
    )

    # assert that the following gives an error because the both arrays should be different, since the transform is applied to the incident field in mic instead of the inverse transform (which would have canceled out the transform in slm)
    img = mic.read()
    img_I = mic_I.read()
    assert not np.allclose(img, img_I, rtol=1e-2, atol=1e-2)

    transform2 = Transform(np.diag(2 / get_extent(slm.phases.read())))
    # when the inverse transform is applied to the incident field in mic, the two arrays should be the same
    mic_inverse = Microscope(
        source=source,
        numerical_aperture=0.8,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm.field,
        incident_transform=transform.inverse().compose(transform2),
    )
    inverse = mic_inverse.read()
    assert np.allclose(inverse, img_I, rtol=1e-2, atol=1e-2)

    # add test with off centre transform
    transform = Transform(np.eye(2) * 0.6, source_origin=(0, 0), destination_origin=(-0.2, 0.3))
    slm = realSLM(
        shape=(700, 1400),
        monitor_id=0,
        transform=transform,
        coordinate_system="full",
        physical_size=u.Quantity([2, 7], u.mm),
    )
    slm.set_phases(phases)
    assert not np.allclose(
        slm.phases.read(), slm_I.phases.read(), rtol=1e-2, atol=1e-2
    )  # because of the transform the phases should be different

    mic = Microscope(
        source=source,
        numerical_aperture=0.8,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm.field,
        incident_transform=Transform(np.diag(2 / slm.field.extent)),
    )

    # assert that the following gives an error because the both arrays should be different, since the transform is applied to the incident field in mic instead of the inverse transform (which would have canceled out the transform in slm)
    img = mic.read()
    assert not np.allclose(img, img_I, rtol=1e-2, atol=1e-2)

    transform2 = Transform(
        np.diag(2 / get_extent(slm.phases.read())),
        source_origin=u.Quantity([0, 0]) * u.mm,
        destination_origin=u.Quantity([0, 0]),
    )
    # when the inverse transform is applied to the incident field in mic, the two arrays should be the same
    mic_inverse = Microscope(
        source=source,
        numerical_aperture=0.8,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm.field,
        incident_transform=transform.inverse().compose(transform2),
    )

    inverse = mic_inverse.read()
    assert np.allclose(inverse, img_I, rtol=1e-2, atol=1e-2)


def test_transform_and_inverse_transform():
    # example phase mask
    phases = propagation(
        (700, 1400),
        30 * u.um,
        500 * u.nm,
        0.8,
        1.33,
        (2, 4),
    )
    phases = set_extent(phases, (2, 4))
    transform = Transform(np.eye(2) * 1.2, (0, 0), (0.1, 0.1))

    # move through a series of projections and back projections to test that the transform and inverse transform are applied correctly
    out = project(phases, out_extent=3, out_shape=(500, 500), transform=transform, interp=cv2.INTER_LINEAR)
    out2 = project(
        out, out_extent=(2, 4), out_shape=phases.shape, transform=transform.inverse(), interp=cv2.INTER_LINEAR
    )

    out3 = project(out2, out_extent=1.5, out_shape=(300, 300), transform=None, interp=cv2.INTER_LINEAR)

    phases3 = project(phases, out_extent=1.5, out_shape=(300, 300), transform=None, interp=cv2.INTER_LINEAR)

    # compare the final output to the original phases projected directly to the final extent and shape
    assert np.allclose(out3, phases3, atol=3e-2), "The projected fields do not match!"


def test_mock_microscope_individual_components():
    """
    Test that the individual components of the microscope can be constructed and read out without exceptions being thrown.
    """
    # test that the transform is applied correctly to the incident field in the microscope, and that the inverse transform can be used to cancel out the transform in the SLM
    slm = SLM(shape=(70, 140))

    data = np.ones((70, 140))
    data[30:60, 30:60] = 0
    source = StaticSource(data=data, pixel_size=100 * u.um)
    assert np.allclose(source.read(), data)

    slm.set_phases(0)

    source = source
    data_shape = source.data_shape
    numerical_aperture = 1
    wavelength = 500 * u.nm
    nonlinearity = 1
    immersion_refractive_index = 1.0
    incident_field = slm.field
    multi_threaded: bool = True

    slm_aberrations = _Pupil_Field(
        pupil_shape=data_shape,
        pupil_extent=wavelength / source.pixel_size / numerical_aperture,
        incident_field=incident_field,
    )
    expected = disk(shape=data_shape, radius=1.0, extent=wavelength / source.pixel_size / numerical_aperture)

    assert np.allclose(np.abs(slm_aberrations.read()), expected, atol=1e-2)

    pupil_field = _Propagator(
        pupil_field=slm_aberrations,
        pupil_shape=data_shape,
        numerical_aperture=numerical_aperture,
        wavelength=wavelength,
        immersion_refractive_index=immersion_refractive_index,
        multi_threaded=multi_threaded,
    )

    assert np.allclose(np.abs(pupil_field.read()), expected, atol=1e-2)

    psf = _PSF(
        pupil_field=pupil_field,
        multi_threaded=multi_threaded,
    )
    psf_expected = np.zeros(data_shape)
    psf_expected[data_shape[0] // 2 - 1, data_shape[1] // 2 - 1] = 1

    assert np.allclose(np.argmax(psf.read()), np.argmax(psf_expected), atol=1e-2)

    mic = Microscope(
        source=source,
        data_shape=data_shape,
        numerical_aperture=numerical_aperture,
        wavelength=wavelength,
        nonlinearity=nonlinearity,
        immersion_refractive_index=immersion_refractive_index,
        incident_field=incident_field,
        multi_threaded=multi_threaded,
    )

    assert np.allclose(mic.read(), data)
    assert np.allclose(mic.psf.read(), psf.read())


@pytest.mark.parametrize("physical_size", [u.Quantity([2, 2], u.mm), u.Quantity([2, 4], u.mm)])
def test_transform_Pupil_Field(physical_size):
    # test that the transform is applied correctly to the incident field in the microscope, and that the inverse transform can be used to cancel out the transform in the SLM
    glfw.init()
    if not glfw.get_monitors():
        pytest.skip("No monitors found", allow_module_level=True)
    slm = realSLM(shape=(700, 1400), monitor_id=0, coordinate_system="full", physical_size=physical_size)
    phi = disk((700, 1400), radius=1, extent=2)
    data = np.ones((700, 1400))
    data[300:600, 300:600] = 0
    source = StaticSource(data=data, pixel_size=100 * u.um)
    assert np.allclose(source.read(), data)
    source = source
    data_shape = source.data_shape
    numerical_aperture = 0.8
    wavelength = 500 * u.nm
    immersion_refractive_index = 1.0
    incident_field = slm.field
    transform = Transform(np.diag(2 / get_extent(incident_field.read())))

    slm_aberrations = _Pupil_Field(
        pupil_shape=data_shape,
        pupil_extent=2,
        incident_field=incident_field,
        incident_transform=transform,
    )

    # use random seed and set phases
    phases = propagation(
        (700, 1400),
        10 * u.um,
        wavelength=wavelength,
        numerical_aperture=numerical_aperture,
        refractive_index=immersion_refractive_index,
        extent=2,
    )

    slm.set_phases(phases)

    assert np.allclose(
        np.mod(phi * phases, 2 * np.pi), np.mod(phi * np.angle(slm_aberrations.read()), 2 * np.pi), rtol=1e-2, atol=1e-2
    )


def test_transform_slm():
    # test that the transform is applied correctly to the incident field in the microscope, and that the inverse transform can be used to cancel out the transform in the SLM
    glfw.init()
    if not glfw.get_monitors():
        pytest.skip("No monitors found", allow_module_level=True)
    # check that transform shifts the SLM pattern correctly
    extent = u.Quantity([2, 7], u.mm)

    transform = Transform(np.eye(2), (0, 0), (0.0, 1))
    slm = realSLM(shape=(700, 1400), monitor_id=0, transform=transform, coordinate_system="full", physical_size=extent)
    slm.set_phases(disk((700, 1400), radius=1, extent=3))

    disk2 = disk((700, 1400), radius=1, extent=3, offset=(0, 1.5))

    assert np.allclose(disk2, np.angle(slm.field.read()), rtol=1e-2, atol=1e-2)


# test that xy stage in mock micrsocope shifts the image correctly
def test_mock_microscope_xy_stage():
    data = np.ones((70, 140))  # mock data for the source, with a rectangle in the middle
    data[30:60, 30:100] = 0
    source = StaticSource(data=data, pixel_size=0.1 * u.um)

    mic = Microscope(
        source=source,
        numerical_aperture=0.8,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
    )
    # roll image to t right by 5/0.1 [pixels] = 50 pixels, which is 5 um
    img_rolled = np.roll(mic.read(), 50, axis=1)
    mic.xy_stage.x = 5 * u.um
    # assert images are equal on the part from 51 to end, because the first 50 pixels are rolled in the second image
    assert np.allclose(img_rolled[:, 51:-15], mic.read()[:, 51:-15], rtol=1e-2, atol=1e-2)


def test_microscope_incident_field_extent_units():
    # skip if no monitors are found
    glfw.init()
    if not glfw.get_monitors():
        pytest.skip("No monitors found", allow_module_level=True)

    # test that a transform is required when incident field has physical units instead of
    # normalized units.
    transform = Transform(np.eye(2) * 0.6, source_origin=(0, 0), destination_origin=(-0.2, 0.3))
    slm = realSLM(
        shape=(700, 1400),
        monitor_id=0,
        transform=transform,
        coordinate_system="full",
        physical_size=u.Quantity([2, 7], u.mm),
    )
    source = StaticSource(data=np.ones((700, 1400)), pixel_size=0.2 * u.um)

    # asssert that the following should throw an error
    with pytest.raises(ValueError, match="incident field"):
        Microscope(
            source=source,
            numerical_aperture=0.8,
            wavelength=500 * u.nm,
            immersion_refractive_index=1.33,
            incident_field=slm.field,
        )

    transform2 = Transform(
        np.diag(2 / get_extent(slm.phases.read())),
        source_origin=u.Quantity([0, 0]) * u.mm,
        destination_origin=u.Quantity([0, 0]),
    )
    # when the inverse transform is applied to the incident field in mic, the two arrays should be the same,
    # just test that there is no error
    Microscope(
        source=source,
        numerical_aperture=0.8,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm.field,
        incident_transform=transform.inverse().compose(transform2),
    )

    slm = SLM(shape=(700, 1400))

    Microscope(
        source=source,
        numerical_aperture=0.8,
        wavelength=500 * u.nm,
        immersion_refractive_index=1.33,
        incident_field=slm.field,
    )


def test_psf_area_scaling_with_na():
    #  If the coordinates of the back focal plane are the same, then the area of the back focal plane should scale quadratically with the numerical aperture.
    # This means that if the NA = 1, the PSF is normalized to 1. For other NA's, the PSF area scales correspond to a smaller or larger area in the
    # back focal plane, and the same illumination intensity.
    data = np.ones((700, 1400))
    data[30:60, 30:60] = 0
    source = StaticSource(data=data, pixel_size=0.01 * u.um)
    data_shape = source.data_shape
    numerical_aperture = 1
    wavelength = 500 * u.nm
    nonlinearity = 1
    immersion_refractive_index = 1.0
    multi_threaded: bool = True

    mic = Microscope(
        source=source,
        data_shape=data_shape,
        numerical_aperture=numerical_aperture,
        wavelength=wavelength,
        nonlinearity=nonlinearity,
        immersion_refractive_index=immersion_refractive_index,
        multi_threaded=multi_threaded,
    )

    psf = mic.psf.read()
    psf_area = np.sum(psf)

    low_na = 0.8
    mic = Microscope(
        source=source,
        data_shape=data_shape,
        numerical_aperture=low_na,
        wavelength=wavelength,
        nonlinearity=nonlinearity,
        immersion_refractive_index=immersion_refractive_index,
        multi_threaded=multi_threaded,
    )

    psf_low_na = mic.psf.read()
    psf_low_na_area = np.sum(psf_low_na)

    assert np.isclose(psf_low_na_area / psf_area, (low_na / numerical_aperture) ** 2, rtol=1e-2)


def test_vector_z_stage_matches_scalar_loop():
    # NOTE: the margins on this test are very small, any deviation, even small, means the code is wrong somewhere, do not fix this by
    # increasing the absolute and relative margins of the test, find the bug and fix it!!!
    shape = (1024 * 2,) * 2
    domain_extent = 600 * u.um
    pat = disk(shape, radius=0.1 * u.um, extent=domain_extent).astype(np.float32)
    pat = set_extent(pat, extent=domain_extent)

    slm = realSLM(
        monitor_id=0,
        shape=(1200, 1920),
        physical_size=Quantity((9.6, 15.36), "mm"),
        coordinate_system="full",
    )
    src = StaticSource(data=pat)
    mic = Microscope(
        source=src,
        incident_field=slm.field,
        numerical_aperture=0.9,
        wavelength=800 * u.nm,
        incident_transform=Transform(np.diag(2 / slm.physical_size)),
    )
    micz = Microscope(
        source=src,
        incident_field=slm.field,
        numerical_aperture=0.9,
        wavelength=800 * u.nm,
        incident_transform=Transform(np.diag(2 / slm.physical_size)),
    )

    # test that using the z_stage position as a vector in the mock microcope gives the same results as using a scalar z_stage position in a loop over the vector positions.
    d = 5 * u.um
    mic.z_stage.position = d
    micz.z_stage.position = d
    assert np.all(mic.pupil_field.read() == micz.pupil_field.read())
    assert np.all(mic.propagated_pupil_field.read() == micz.propagated_pupil_field.read())
    assert np.all(mic.psf.read() == micz.psf.read())

    distances = np.linspace(-50, 20, 5) * u.um

    # Compute all z positions at once
    micz.z_stage.position = distances

    pupil_field_z = micz.pupil_field.read()
    propagated_field_z = micz.propagated_pupil_field.read()
    psf_z = micz.psf.read()
    imgs_z = micz.read()

    assert propagated_field_z.shape[0] == len(distances)
    assert psf_z.shape[0] == len(distances)

    # Compare each z-slice with the scalar microscope
    for index, distance in enumerate(distances):
        mic.z_stage.position = distance

        pupil_field = mic.pupil_field.read()
        propagated_field = mic.propagated_pupil_field.read()
        psf = mic.psf.read()

        np.testing.assert_allclose(
            pupil_field,
            pupil_field_z,
            rtol=0,
            atol=0,
        )

        np.testing.assert_allclose(
            propagated_field,
            propagated_field_z[index],
            rtol=0,
            atol=0,
        )

        # compare extent of propagated field and propagated field z
        assert np.all(get_extent(propagated_field) == get_extent(propagated_field_z)[1:])
        assert np.all(get_extent(psf) == get_extent(psf_z)[1:])
        
        # NOTE: the margins on this test are very small (10^-15), any deviation, even small, means the code is wrong somewhere, do not fix this by
        # increasing the absolute and relative margins of the test, find the bug and fix it!!!
        np.testing.assert_allclose(
            psf,
            psf_z[index],
            rtol=0,
            atol=0,
        )

        np.testing.assert_allclose(
            mic.read(),
            imgs_z[index],
            rtol=0,
            atol=0,
        )


def test_microscope_incident_field_extent():
    slm = SLM((256, 256))
    src = StaticSource(data=np.zeros((256, 256)), pixel_size=6.5 * u.um)
    mic1 = Microscope(source=src, incident_field=slm.field, wavelength=0.5 * u.um)
    assert_allclose(get_extent(slm.field.read()), np.array([2, 2]))

    slm = realSLM(monitor_id=0, hidden=True, shape=(256, 256), physical_size=(2 * u.um, 4 * u.um))
    src = StaticSource(data=np.zeros((256, 256)), pixel_size=6.5 * u.um)

    # assert that this gives an error since the incident field has physical units (um) and no incident transform is provided
    pytest.raises(ValueError, Microscope, source=src, incident_field=slm.field, wavelength=0.5 * u.um)

    # if units are wrong of the incident transform, it should also give an error
    pytest.raises(
        ValueError,
        Microscope,
        source=src,
        incident_field=slm.field,
        wavelength=0.5 * u.um,
        incident_transform=Transform(np.diag(2 / (Quantity(slm.physical_size).value * u.um**2))),
    )

    mic3 = Microscope(
        source=src,
        incident_field=slm.field,
        wavelength=0.5 * u.um,
        incident_transform=Transform(np.diag(2 / Quantity(slm.physical_size))),
    )

    assert_allclose(get_extent(mic3.pupil_field.read()), get_extent(mic1.pupil_field.read()))


def test_microscope_theoretical_psf():
    """
    Test that the theoretical PSF of the microscope matches the PSF computed from the pupil field.
    """
    # create microscope object
    shape = (2048 + 1,) * 2
    domain_extent = 40 * u.um
    pat = disk(shape, radius=1 * u.um, extent=domain_extent).astype(np.float32)
    pat = set_extent(pat, extent=domain_extent)
    numerical_aperture = 0.4
    wavelength = 750 * u.nm
    refractive_index = 1.0

    src = StaticSource(data=pat)
    mic = Microscope(
        src,
        data_shape=shape,
        wavelength=wavelength,
        numerical_aperture=numerical_aperture,
        immersion_refractive_index=refractive_index,
    )

    # loop over NA and wavelength to generate PSFs and assert theory mathces simulation
    wavelengths = np.linspace(500, 1000, 2) * u.nm
    NA = np.linspace(0.4, 1.0, 2)
    refractive_indices = np.linspace(1.0, 1.7, 2)

    # loop over NA and wavelength to generate PSFs and assert theory mathces simulation
    for w in wavelengths:
        for na in NA:
            for n in refractive_indices:
                mic.wavelength = w
                mic.numerical_aperture = na
                mic.immersion_refractive_index = n

                assert mic.wavelength == w
                assert mic.numerical_aperture == na
                assert mic.propagated_pupil_field.wavelength == w
                assert mic.propagated_pupil_field.numerical_aperture == na
                psf_sim = mic.psf.read()
                psf_sim = psf_sim / np.max(psf_sim)
                psf_theory = airy_psf(psf_sim.shape, get_extent(psf_sim), w, na)

                assert_allclose(psf_theory, psf_sim, rtol=1e-2, atol=1e-2)


def test_psf_torch_matches_numpy():
    grid_size = 128
    extent = 20
    wavelength = 1000 * u.nm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # NumPy version
    pupil_np = disk(
        shape=(grid_size, grid_size),
        radius=1,
        extent=extent,
    )
    pupil_np = set_extent(pupil_np, extent)

    source_np = StaticSource(data=pupil_np)
    source_np.wavelength = wavelength

    psf_np = _PSF(pupil_field=source_np).read()

    # Torch version
    pupil_torch = torch.as_tensor(
        np.asarray(pupil_np),
        dtype=torch.complex128,
        device=device,
    )
    pupil_torch = set_extent(pupil_torch, extent)

    source_torch = StaticSource(data=pupil_torch)
    source_torch.wavelength = wavelength

    psf_torch = _PSF(pupil_field=source_torch).read()
    psf_torch = psf_torch.detach().cpu().numpy()

    np.testing.assert_allclose(
        psf_torch,
        psf_np,
        rtol=1e-10,
        atol=1e-12,
    )

    assert np.argmax(psf_torch) == np.argmax(psf_np)
