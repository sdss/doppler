"""Tests of the cross-correlation peak fits in doppler.rv."""
import warnings

import numpy as np
import pytest
from dlnpyutils import utils as dln

from doppler import rv


def make_spectra(shift=7):
    """Make a normalized template with absorption lines and a shifted, noisy copy.

    Parameters
    ----------
    shift : int
       Shift of the observed spectrum in pixels.

    Returns
    -------
    wave, template, flux, err : numpy arrays
       Logarithmic wavelengths (A), template, observed flux and uncertainties.
    """
    rng = np.random.RandomState(1)
    npix = 3000
    x = np.arange(npix)
    wave = 10**(np.log10(15150.0)+6e-6*x)
    template = np.ones(npix)
    for center, depth in zip(rng.uniform(100, npix-100, 60), rng.uniform(0.1, 0.5, 60)):
        template -= depth*np.exp(-0.5*((x-center)/2.5)**2)
    template = np.clip(template, 0.1, None)
    err = np.full(npix, 0.01)
    flux = np.roll(template, shift)+rng.normal(size=npix)*err
    return wave, template, flux, err


def run_xcorr():
    """Run specxcorr() on the test spectra."""
    return rv.specxcorr(*make_spectra(), maxlag=np.array([-200, 200]))


@pytest.mark.parametrize('failed', [[1], [2], [3], [4], [1, 2, 3, 4]])
def test_specxcorr_survives_failed_peak_fits(monkeypatch, failed):
    """A fit that does not converge must not stop the RV measurement."""
    good = run_xcorr()
    gaussfit, ncalls = dln.gaussfit, [0]

    def flaky(*args, **kwargs):
        """Fail like curve_fit() on the chosen calls."""
        ncalls[0] += 1
        if ncalls[0] in failed:
            raise RuntimeError('Optimal parameters not found: The maximum number '
                               'of function evaluations is exceeded.')
        return gaussfit(*args, **kwargs)

    monkeypatch.setattr(rv.dln, 'gaussfit', flaky)
    with pytest.warns(UserWarning, match='did not converge'):
        out = run_xcorr()
    assert ncalls[0] >= max(failed)
    for name in ['xshift', 'xshifterr', 'vrel', 'vrelerr', 'ccpeak', 'ccpfwhm']:
        assert np.isfinite(out[name][0]), name
    assert out['vrelerr'][0] > 0
    # within one pixel (4 km/s) of the normal answer
    assert abs(out['xshift'][0]-good['xshift'][0]) < 1.0
    # the values used to choose the template don't depend on the fit
    assert out['ccp0'][0] == good['ccp0'][0]
    assert out['chisq'][0] == good['chisq'][0]


def test_other_errors_are_not_hidden(monkeypatch):
    """Only failures to converge are caught."""
    def bad(*args, **kwargs):
        """Raise the error that curve_fit() gives for NaNs."""
        raise ValueError('array must not contain infs or NaNs')

    monkeypatch.setattr(rv.dln, 'gaussfit', bad)
    with pytest.raises(ValueError):
        run_xcorr()
