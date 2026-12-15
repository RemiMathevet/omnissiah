"""Slides Omnissiah must refuse instead of reading them wrongly (OSError pointing to OpenSlide).

OMNISSIAH_TEST_MRXS_OVERLAP: a MIRAX 1.9 slide with overlapping camera images, e.g. CMU-1.mrxs
(https://openslide.cs.cmu.edu/download/openslide-testdata/Mirax/CMU-1.zip, CC0).
"""
import os

import pytest

om = pytest.importorskip("omnissiah")


@pytest.mark.skipif(not os.environ.get("OMNISSIAH_TEST_MRXS_OVERLAP"), reason="OMNISSIAH_TEST_MRXS_OVERLAP not set")
def test_mrxs_overlap_refused():
    with pytest.raises(OSError, match="overlapping camera images"):
        om.MrxsReader(os.environ["OMNISSIAH_TEST_MRXS_OVERLAP"])
