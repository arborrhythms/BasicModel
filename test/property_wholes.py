"""Build a model with learned property wholes where a test's subject is the
property codebook (``architecture.propertySpace`` ``true``); the default
takes structural wholes from PartSpace and builds no PropertySpace."""
from contextlib import contextmanager


@contextmanager
def property_wholes():
    from util import TheXMLConfig
    from unittest import mock
    get = TheXMLConfig.get
    with mock.patch.object(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
            True if key == 'architecture.propertySpace' else get(key, *args, **kwargs))):
        yield
