from typing import Union, Sequence, Optional

import numpy as np
from astropy.units import Quantity
import torch

from .utilities import ExtentType, CoordinateType, unitless
from scipy.special import j1
from .utilities import set_extent
from . import patterns_f
from math import factorial
import astropy.units as u

# shape of a numpy array, or a single integer that is broadcast to a square shape
ShapeType = Union[int, Sequence[int]]

# a scalar quantity with optional unit attached
ScalarType = Union[float, np.ndarray, Quantity]

"""
Library of functions to create commonly used patterns

Each of the functions takes a `shape` input, which may be a scalar integer or a 2-element Sequence of integers
indicating the size (shape) in pixels of the returned field. If `shape` is a scalar, the same value is
used for both axes.

For the coordinates, the OpenGL convention is used, where the coordinates indicate the centers of the pixels.
For an extent of (2, 2), the returned pattern is assumed to cover a -1,1 x -1,1 square.
In this case, the coordinates range from -1+dx/2 to 1-dx/2, where dx=2.0/shape is the pixel size.

Extent and shape may be specified individually to work with anisotropic pixels or rectangular patterns.
For example, a square pattern with anisotropic pixels may be described by shape=(80,100) and extent(2,2)
whereas shape=(80,100) and extent(8,10) describes square pixels that form a rectangle.

The functions were designed to use normalised pupil coordinates (i.e. an extent of (2,2) which covers the entire back focal plane) so they can be used directly in a pupil-conjugate configuration. 

Some patterns (e.g. disk) depend on the ratio between the extent and other parameters (e.g. radius) so any coordinate system can be used by tuning both parameters. The documentation is written in terms of normalised pupil coordinates for consistency.

The (0,0) coordinate is always located in the center of the pattern, which may be on a grid point (for odd shape)
or between grid points (for even shape).

The returned array has a pixel_size property attached.

Functions are available on openwfs.utilities.patterns_f that accept the coordinates as input instead of requiring an extent and shape.
"""


def coordinate_range(
    shape: ShapeType, extent: ExtentType, offset: Optional[CoordinateType] = None
) -> (Quantity, Quantity):
    """
    Returns coordinate vectors for the two coordinates (y and x).

    Given a range from `-extent/2` to `+extent/2`, uniformly divided into `shape` pixels,
    the returned coordinates correspond to the centers of these coordinates.

    Arguments:
        shape (ShapeType): size of the full grid (y, x) in pixels
        extent (ExtentType): extent of the coordinate range
        offset (Optional[CoordinateType]): offset to be added to the coordinates (optional)

    Returns:
        Tuple[Quantity, Quantity]: coordinate vectors for the two coordinates (y and x)
    """
    if np.size(shape) == 1:
        shape = np.array(shape).repeat(2)

    extent = Quantity(extent)
    if extent.size == 1:
        extent = extent.repeat(2)

    if offset is None:
        offset = 0.0 * extent  # by default, let center be (0,0) (in whatever unit)

    def c_range(res, ex, cx):
        dx = ex / res
        return np.arange(res) * dx + (0.5 * dx - 0.5 * ex + cx)

    return (
        c_range(shape[0], extent[0], offset[0]).reshape((-1, 1)),
        c_range(shape[1], extent[1], offset[1]).reshape((1, -1)),
    )


def r2_range(shape: ShapeType, extent: ExtentType, offset: Optional[CoordinateType] = None):
    """Convenience function to return square distance to the origin
    Equivalent to computing cx^2 + cy^2
    """
    c0, c1 = coordinate_range(shape, extent, offset)
    return c0**2 + c1**2


def tilt(
    shape: ShapeType,
    g: ExtentType,
    extent: ExtentType = (2.0, 2.0),
    phase_offset: float = 0.0,
    offset: Optional[CoordinateType] = None,
):
    """Constructs a linear gradient pattern φ=2g·r

    Note, these are the Zernike tilt modes (modes 2 and 3 in the Noll index convention) with normalization
    so that :math:`\\frac{\\int_0^{2\\pi} \\int_0^1 |Z(\\rho, \\phi)|^2 \\rho d\\rho d\\phi}{\\int_0^{2\\pi} \\int_0^1 \\rho d\\rho d\\phi} = 1`.

    Args:
        shape: Number of pixels of the returned pattern.
        extent: extent of the return pattern defined in normalised pupil coordinates, i.e. an extent of (2, 2) covers the entire back pupil plane of a microscope objective.
        g(tuple of two floats): gradient vector. For an extent of (2,2), the shift in the focal plane is given by (gx, gy) * -1 / π * wavelength / numerical_aperture_aperture. Where 'numerical_aperture' is the numerical aperture of the microscope objective, and 'wavelength' is the wavelength of the light.
          (Note: a positive x-gradient g causes the focal point to move in the _negative_ x-direction)
        phase_offset: optional additional phase offset to be added to the pattern
    """

    offset = np.multiply(offset, -1) if offset is not None else None
    g = Quantity(g)
    if g.size == 1:
        g = g.repeat(2)
    return unitless(patterns_f.tilt(*coordinate_range(shape, extent), gx=g[0], gy=g[1], phase_offset=phase_offset))


def lens(
    shape: ShapeType,
    f: Quantity,
    wavelength: Quantity,
    numerical_aperture: float,
    extent: ExtentType = (2.0, 2.0),
    offset=None,
):
    """Constructs a phase mask mimicking a lens: (f-sqrt(f²+r²)) · 2π/λ

    `extent`, `wavelength` and `f` should have compatible units (typically astropy length units).

    Args:
        shape: number of pixels of the returned pattern.
        extent: extent of the return pattern defined in normalised pupil coordinates, i.e. an extent of (2, 2) covers the entire back pupil plane of the lens mimicked by the pattern.
        f: focal length
        wavelength: wavelength
        numerical_aperture: numerical aperturn of the lens mimicked by the pattern. This is used to convert the `extent` from normalised pupil coordinates to k-space (unit radians/meter), together with the `wavelength` and `f`.

    Returns:
        An array of the same shape as the input `shape`, containing the phase values of the lens phase mask.
    """
    offset = np.multiply(offset, -1) if offset is not None else None

    return patterns_f.lens(
        *coordinate_range(shape, extent, offset=offset),
        f=f,
        wavelength=wavelength,
        numerical_aperture=numerical_aperture,
    )


def propagation(
    shape: ShapeType,
    distance: Quantity,
    wavelength: Quantity,
    numerical_aperture: float,
    refractive_index: float = 1.0,
    extent: ExtentType = (2.0, 2.0),
    offset=None,
):
    """Computes a wavefront that corresponds to digitally propagating the field in the object plane.

    k_z = sqrt(n² k_0²-k_x²-k_y²)
    φ = k_z · distance

    Args:
          shape: number of pixels of the returned pattern.
          extent: Extent of the return image. This value is defined in normalised pupil coordinates, i.e. an extent of (2, 2) covers the entire back pupil plane of a microscope objective with NA of `numerical_aperture`.
          distance (Quantity): physical distance to propagate axially.
          wavelength (Quantity): wavelength of the light.
          refractive_index (float): refractive index of the medium in which the light is propagating.
          numerical_aperture (float): numerical aperture of the microscope objective. This is used to convert the `extent` from pupil coordinates to k-space, together with the `wavelength` and `refractive_index`.

    Return
            An array of the same shape as the input `shape`, containing the phase values of the wavefront.

    """
    offset = np.multiply(offset, -1) if offset is not None else None
    y, x = coordinate_range(
        shape,
        extent,
        offset=offset,
    )

    # Use the same backend, device, and dtype as the tensor parameter.
    if isinstance(distance, torch.Tensor):
        x = torch.as_tensor(
            unitless(x),
            device=distance.device,
            dtype=distance.dtype,
        )
        y = torch.as_tensor(
            unitless(y),
            device=distance.device,
            dtype=distance.dtype,
        )

    return patterns_f.propagation(
        x,
        y,
        distance=distance,
        wavelength=wavelength,
        refractive_index=refractive_index,
        numerical_aperture=numerical_aperture,
    )


def parabola(
    shape: ShapeType,
    alpha: ScalarType,
    extent: ExtentType = (2.0, 2.0),
    offset: Optional[CoordinateType] = None,
):
    """Constructs a parabola phase mask: alpha * (x^2 + y^2)

    `extent` and `alpha` should have compatible units (typically astropy length units).

    Args:
          shape: number of pixels of the returned pattern.
          extent: Extent of the return image. This value is defined in normalised pupil coordinates, i.e. an extent of (2, 2) covers the entire back pupil plane of a microscope objective.
          alpha (float): coefficient of the parabola phase mask. This is used together with the `extent` to determine the curvature of the parabola.
          offset: offsets the centre of the parabola by offset. If the parabola is not centered on the back pupil plane, the image in the focal plane will be shifted. The resulting shift is given by offset * alpha * wavelength / (numerical_aperture * π), where `numerical_aperture` is the numerical aperture of the microscope objective, and `wavelength` is the wavelength of the light.

    Return:
            An array of the same shape as the input `shape`, containing the phase values of the parabola phase mask.

    """
    offset = np.multiply(offset, -1) if offset is not None else None
    return patterns_f.parabola(*coordinate_range(shape, extent, offset=offset), alpha=alpha)


def disk(
    shape: ShapeType,
    radius: float = 1,
    extent: ExtentType = (2.0, 2.0),
    offset: Optional[CoordinateType] = None,
):
    """Constructs an image of a centered (ellipsoid) disk.

    (x / rx)^2 + (y / ry)^2 <= 1.0

    Args:
          shape: number of pixels of the returned pattern.
          extent: extent of the return pattern. This value is used to compute the coordinates of each pixel of the image. Scaling both the extent and radius by the same factor does not change the returned pattern, but changing their ratio does.
          radius (ScalarType): radius of the disk, should have the same unit as `extent`.
          offset: offsets the centre of the disk by offset

    Return:
            An array of the same shape as the input `shape`, containing the values of the disk pattern. The values are 1 inside the disk and 0 outside the disk.
    """

    offset = np.multiply(offset, -1) if offset is not None else None
    return patterns_f.disk(*coordinate_range(shape, extent, offset=offset), radius=radius)


def gaussian(
    shape: ShapeType,
    waist: ScalarType,
    extent: ExtentType = (2.0, 2.0),
    truncation_radius: ScalarType = None,
    offset: Optional[CoordinateType] = None,
):
    """Constructs an image of a centered Gaussian

    `waist`, `extent` and the optional `truncation_radius` should all have the same unit.

    Args:
        shape: Number of pixels of the returned pattern.
        extent: Extent of the return pattern. This value is used to compute the coordinates for the Gaussian profile. Changing the ratio of `extent` and `waist` changes the returned pattern, but scaling both by the same factor does not change the returned pattern.
        waist: location of the beam waist (1/e value)
            relative to half of the size of the pattern (i.e. relative to the `radius` of the square)
        truncation_radius: when not None, specifies the radius of a disk that is used to truncate the
            Gaussian. All values outside the disk are set to 0.
        offset: offsets the centre of the Gaussian. The centre of the disk is also offsetted by this amount.

    """
    offset = np.multiply(offset, -1) if offset is not None else None
    return patterns_f.gaussian(
        *coordinate_range(shape, extent, offset=offset), waist=waist, truncation_radius=truncation_radius
    )


def binary_grating(
    shape: ShapeType,
    period: ScalarType,
    values: Sequence[float],
    extent: ExtentType = (2.0, 2.0),
    angle: ScalarType = 0.0,
    round_period: bool = False,
):
    """Constructs a binary grating pattern.

    Args:
        shape: Number of pixels of the returned pattern.
        extent: Extent of the return pattern. This value is used to compute the coordinates for the grating pattern. Changing the ratio of `extent` and `period` changes the returned pattern, but scaling both by the same factor does not change the returned pattern.
        period (ScalarType): period of the grating, should have the same unit as `extent`.
        values: tuple of two values (v0, v1) that are used for the two levels of the binary grating. For example, for a binary phase grating, these values could be (0, π).
        angle (ScalarType): angle of the grating in radians. For an angle of 0, the grating is oriented along the x-axis, and for an angle of π/2, the grating is oriented along the y-axis.
        round_period: if True, the period will be rounded to the nearest multiple of the two times pixel size, so that the width of the stripes is an integer number of pixels. If round_period is True, the angle must be either 0 or π/2 (i.e. the grating must be either vertical or horizontal). Default to False

        For a SLM in a pupil-conjugate configuration with an objective: If the extent and periodicity is defined in the normalised pupil coordinates, the image created by the first diffraction order of the grating is shifted in the focal plane by wavelength / period / na * (cos(angle), sin(angle)).

    Returns:
        An array of the same shape as the input `shape`, containing the phase values of the binary grating pattern.
    """

    if round_period:
        if not (np.isclose(angle, 0) or np.isclose(angle, np.pi / 2)):
            raise ValueError("Only angles of 0 and π/2 are supported for binary_grating with round_period=True")

        if np.isclose(angle, 0):
            axis = 0
        else:
            axis = 1

        pixel_size = extent / np.array(shape)

        if np.isscalar(pixel_size):
            pixel_size = (pixel_size, pixel_size)

        period_number_pixels_units = int(np.round(period / 2 / pixel_size[axis]))
        period = period_number_pixels_units * pixel_size[axis] * 2

    return patterns_f.binary_grating(*coordinate_range(shape, extent), period=period, values=values, angle=angle)


def airy_psf(shape: tuple, extent: Quantity, wavelength: Quantity, NA: float) -> np.ndarray:
    """
    Produces the theoretical Airy PSF for a given wavelength and numerical aperture.

    Args:
        extent (Quantity): extent of the PSF in physical units
        wavelength (Quantity): wavelength of light
        NA (float): numerical aperture of the system

    Returns:
        np.ndarray: normalized intensity PSF.
    """
    x, y = coordinate_range(shape, extent=extent)
    r = np.sqrt(x**2 + y**2)

    r_u = unitless(2 * np.pi * NA * r / wavelength)

    psfz = np.ones_like(r_u)
    mask = r_u != 0

    psfz[mask] = (2 * j1(r_u[mask]) / r_u[mask]) ** 2

    return set_extent(psfz, extent=extent)


def noll_to_nm(j: int) -> tuple[int, int]:
    """
    Convert a one-based Noll index j to radial degree n and
    non-negative azimuthal frequency m.

    The parity of j determines the angular component:
        even j: cos(m * phi)
        odd j:  sin(m * phi)

    Args:
        j: One-based Noll index.

    Returns:
        Tuple (n, m).

    References:
        K. Niu and C. Tian, "Zernike polynomials and their applications,"
        Journal of Optics 24, 123001 (2022).
        https://doi.org/10.1088/2040-8986/ac9e08
        Equation (8)
    """
    if not isinstance(j, (int, np.integer)) or j < 1:
        raise ValueError("Noll index j must be a positive integer.")

    n = int(np.floor(np.sqrt(2 * j - 1) + 0.5) - 1)

    if n % 2 == 0:
        m = 2 * int(np.floor((2 * j + 1 - n * (n + 1)) / 4))
    else:
        m = 2 * int(np.floor((2 * (j + 1) - n * (n + 1)) / 4)) - 1

    return n, m


def nm_to_noll(n: int, m: int) -> tuple[int, ...]:
    """
    Convert radial degree n and non-negative azimuthal frequency m
    to the corresponding one-based Noll index or indices.

    Returns:
        One index when m == 0.
        Two indices when m > 0, ordered as (odd j, even j), corresponding
        to (sin(m*phi), cos(m*phi)).
    """
    if (
        not isinstance(n, (int, np.integer))
        or not isinstance(m, (int, np.integer))
        or n < 0
        or m < 0
        or m > n
        or (n - m) % 2
    ):
        raise ValueError("Require integer n, m with n >= 0, 0 <= m <= n, " "and n - m even.")

    first = n * (n + 1) // 2 + m

    if m == 0:
        return (first + 1,)

    return (first, first + 1)


def zernike(
    shape: ShapeType,
    j: int,
    extent: ExtentType = (2.0, 2.0),
) -> np.ndarray:
    """
    Construct the real orthonormal Zernike mode with Noll index j.

    The unit pupil is defined by x² + y² <= 1. An extent of (2, 2)
    covers the complete pupil. Values outside the pupil are zero.

    The mode has unit RMS over the continuous unit disk.

    Args:
        shape: Number of output pixels as (y, x), or a scalar.
        j: One-based Noll index.
        extent: Extent in normalized pupil coordinates.

    Returns:
        A 2D array containing the orthonormal Zernike mode.

    References:
        K. Niu and C. Tian, "Zernike polynomials and their applications,"
        Journal of Optics 24, 123001 (2022).
        https://doi.org/10.1088/2040-8986/ac9e08
    """
    if not isinstance(j, (int, np.integer)) or j < 1:
        raise ValueError("Noll index j must be a positive integer.")

    # Convert Noll index j to n and m using Equation (8) of the reference.
    n, m = noll_to_nm(j)

    y, x = coordinate_range(shape, extent)
    rho = unitless(np.hypot(x, y))
    phi = np.arctan2(y, x).to_value(u.rad)
    pupil = rho <= 1

    # Radial polynomial R_n^m, Equation (4).
    radial = np.zeros_like(rho, dtype=float)
    for s in range((n - m) // 2 + 1):
        radial += (
            (-1) ** s
            * factorial(n - s)
            / (factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s))
            * rho ** (n - 2 * s)
        )

    # Angular part and normalization, Equation (3).
    if m == 0:
        result = np.sqrt(n + 1) * radial
    elif j % 2 == 0:
        result = np.sqrt(2 * (n + 1)) * radial * np.cos(m * phi)
    else:
        result = np.sqrt(2 * (n + 1)) * radial * np.sin(m * phi)

    return set_extent(np.where(pupil, result, 0.0), extent)


def random_zernike_rms(shape, n_modes, rms, extent, rng=None):
    """
    Generate a random Zernike phase screen with specified RMS value.
    The coefficients are sampled randomly from the n-sphere (n_modes-dimensional unit sphere)
    and then scaled to achieve the desired RMS value.

    Args:
        shape (tuple): The shape of the output phase screen (height, width).
        n_modes (int): The number of Zernike modes to include.
        rms (float): The desired RMS value of the phase screen.
        extent (tuple): Extent in pupil coordinates.
        rng (np.random.Generator, optional): A random number generator instance.
            If None, a new default_rng() will be created.

    Returns:
        np.ndarray: A 2D array representing the random Zernike phase screen.
    """
    rng = np.random.default_rng() if rng is None else rng

    # Sample a random point from the n-sphere
    coeffs = sample_random_n_sphere(n_modes, rng=rng)

    # Scale coefficients to achieve the desired RMS value
    coeffs *= rms

    # Generate the Zernike phase screen
    modes = np.zeros((n_modes, *shape))
    for j in range(1, n_modes + 1):
        modes[j - 1] = zernike(shape, j, extent)

    random_wavefront = np.sum(coeffs[:, np.newaxis, np.newaxis] * modes, axis=0)

    return random_wavefront


def sample_random_n_sphere(n, rng=None):
    """
    Sample a random point uniformly from the n-sphere
    (the unit sphere in n-dimensional space).

    Args:
        n (int): Dimension of the sphere.
        rng (np.random.Generator, optional): Random number generator.
            If None, a new default_rng() is created.

    Returns:
        np.ndarray: A random point on the unit n-sphere.

    References:
        Marsaglia, G. (1972).
        Choosing a Point from the Surface of a Sphere.
        Ann. Math. Statist. 43(2), 645-646.
        DOI: 10.1214/aoms/1177692644
    """
    rng = np.random.default_rng() if rng is None else rng

    point = rng.standard_normal(n)
    point /= np.linalg.norm(point)

    return point
