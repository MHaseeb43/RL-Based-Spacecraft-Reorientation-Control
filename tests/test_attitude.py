"""
Tests for the attitude math helpers (MRP, quaternion, DCM).
"""

import numpy as np
import pytest

from rl_reorientation import attitude as att


@pytest.fixture
def rng():
    """Random generator with a fixed seed, so the tests always draw the same attitudes"""
    return np.random.default_rng(42)


def test_quat_mrp_roundtrip(rng):
    """MRP -> quaternion -> MRP gives back the same MRP (short rotation, |sigma| <= 1)"""
    for _ in range(100):
        sigma = att.random_mrp(rng)
        assert np.linalg.norm(sigma) <= 1.0 + 1e-12
        np.testing.assert_allclose(att.quat_to_mrp(att.mrp_to_quat(sigma)), sigma, atol=1e-12)


def test_dcm_roundtrip_and_orthogonality(rng):
    """The DCM is a proper rotation matrix, and DCM -> MRP gives back the same MRP"""
    for _ in range(100):
        sigma = att.random_mrp(rng)
        C = att.mrp_to_dcm(sigma)
        np.testing.assert_allclose(C @ C.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(C) == pytest.approx(1.0)
        np.testing.assert_allclose(att.dcm_to_mrp(C), sigma, atol=1e-10)


def test_principal_angle(rng):
    """principal_angle gives back the rotation angle we asked for"""
    for angle in np.deg2rad([0.0, 1.0, 45.0, 90.0, 179.0]):
        sigma = att.random_mrp_with_angle(angle, rng)
        assert att.principal_angle(sigma) == pytest.approx(angle)


def test_error_and_add_are_inverse(rng):
    """mrp_add undoes mrp_error, and the error to yourself is zero"""
    for _ in range(50):
        sigma_RN = att.random_mrp(rng)
        sigma_BR = att.random_mrp(rng)
        sigma_BN = att.mrp_add(sigma_BR, sigma_RN)
        np.testing.assert_allclose(att.mrp_error(sigma_BN, sigma_RN), sigma_BR, atol=1e-10)
    np.testing.assert_allclose(att.mrp_error(sigma_RN, sigma_RN), np.zeros(3), atol=1e-12)


def test_shadow_set_same_rotation():
    """The shadow set is shorter but describes the same rotation"""
    sigma = np.array([0.9, 0.5, 0.3])  # |sigma| > 1
    shadow = att.mrp_shadow(sigma)
    assert np.linalg.norm(shadow) < 1.0
    np.testing.assert_allclose(att.mrp_to_dcm(shadow), att.mrp_to_dcm(sigma), atol=1e-12)
