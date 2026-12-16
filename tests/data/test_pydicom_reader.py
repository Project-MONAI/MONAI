# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import inspect
import os
import tempfile
import unittest

import numpy as np
from parameterized import parameterized

from monai.data import PydicomReader
from monai.transforms import LoadImage
from monai.utils import MetaKeys, optional_import
from tests.test_utils import SkipIfNoModule

# orientation (ImageOrientationPatient) -> unit normal of the image plane (row cosines x column cosines)
SINGLE_SLICE_ORIENTATION_CASES = [
    ("axial", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ("coronal", [1.0, 0.0, 0.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
    ("sagittal", [0.0, 1.0, 0.0, 0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]),
    ("oblique", [0.6, 0.0, 0.8, 0.0, 1.0, 0.0], [-0.8, 0.0, 0.6]),
]


@SkipIfNoModule("pydicom")
class TestPydicomReaderAffine(unittest.TestCase):
    def test_missing_orientation_tags_warns_and_returns_identity(self):
        # Without ImageOrientationPatient (0020,0037) and ImagePositionPatient
        # (0020,0032) the affine cannot be derived. The reader falls back to the
        # identity matrix; regression test for #8468 ensures this is no longer
        # silent so users know orientation/spacing may be wrong.
        reader = PydicomReader()
        with self.assertWarns(UserWarning):
            affine = reader._get_affine({})
        np.testing.assert_array_equal(affine, np.eye(4))

    def test_partial_orientation_tags_warns(self):
        # Only one of the two required tags present is still insufficient.
        reader = PydicomReader()
        metadata = {"00200037": {"Value": [1, 0, 0, 0, 1, 0]}}  # orientation only
        with self.assertWarns(UserWarning):
            affine = reader._get_affine(metadata)
        np.testing.assert_array_equal(affine, np.eye(4))

    def test_non_finite_pixel_spacing_raises(self):
        reader = PydicomReader()
        metadata = {
            "00200037": {"Value": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]},
            "00200032": {"Value": [0.0, 0.0, 0.0]},
            "00280030": {"Value": [np.nan, 1.0]},
        }
        with self.assertRaisesRegex(ValueError, "PixelSpacing"):
            reader._get_affine(metadata, lps_to_ras=False)

    def test_non_finite_image_position_raises(self):
        reader = PydicomReader()
        metadata = {
            "00200037": {"Value": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]},
            "00200032": {"Value": [np.inf, 0.0, 0.0]},
            "00280030": {"Value": [1.0, 1.0]},
        }
        with self.assertRaisesRegex(ValueError, "ImagePositionPatient"):
            reader._get_affine(metadata, lps_to_ras=False)

    def test_finite_values_return_affine(self):
        reader = PydicomReader()
        metadata = {
            "00200037": {"Value": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]},
            "00200032": {"Value": [10.0, 20.0, 30.0]},
            "00280030": {"Value": [0.5, 0.25]},
        }
        affine = reader._get_affine(metadata, lps_to_ras=False)
        self.assertEqual(affine.shape, (4, 4))
        self.assertTrue(np.all(np.isfinite(affine)))
        np.testing.assert_allclose(affine[0, 3], 10.0)
        np.testing.assert_allclose(affine[1, 3], 20.0)
        np.testing.assert_allclose(affine[2, 3], 30.0)

    def test_non_finite_orientation_raises(self):
        reader = PydicomReader()
        metadata = {
            "00200037": {"Value": [np.nan, 0.0, 0.0, 0.0, 1.0, 0.0]},
            "00200032": {"Value": [0.0, 0.0, 0.0]},
            "00280030": {"Value": [1.0, 1.0]},
        }
        with self.assertRaisesRegex(ValueError, "ImageOrientationPatient"):
            reader._get_affine(metadata, lps_to_ras=False)

    def test_non_finite_last_image_position_raises(self):
        reader = PydicomReader()
        metadata = {
            "00200037": {"Value": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]},
            "00200032": {"Value": [0.0, 0.0, 0.0]},
            "00280030": {"Value": [1.0, 1.0]},
            "lastImagePositionPatient": [0.0, 0.0, np.inf],
            MetaKeys.SPATIAL_SHAPE: [1, 1, 2],
        }
        with self.assertRaisesRegex(ValueError, "lastImagePositionPatient"):
            reader._get_affine(metadata, lps_to_ras=False)

    def test_overflow_from_finite_inputs_raises(self):
        # Finite inputs whose product overflows produce a non-finite affine.
        reader = PydicomReader()
        metadata = {
            "00200037": {"Value": [1e308, 0.0, 0.0, 1e308, 0.0, 0.0]},
            "00200032": {"Value": [0.0, 0.0, 0.0]},
            "00280030": {"Value": [1e308, 1e308]},
        }
        with self.assertRaisesRegex(ValueError, "not finite"):
            reader._get_affine(metadata, lps_to_ras=False)

    @parameterized.expand(SINGLE_SLICE_ORIENTATION_CASES)
    def test_single_slice_affine_uses_plane_normal(self, _name, orientation, expected_normal):
        # regression test for #9392: the third column of a single-slice affine used to be fixed to
        # (0, 0, 1), which made coronal and sagittal slices singular and oblique slices non-orthogonal.
        reader = PydicomReader()
        metadata = {
            "00200037": {"Value": orientation},
            "00200032": {"Value": [10.0, 20.0, 30.0]},
            "00280030": {"Value": [0.5, 0.25]},
            "lastImagePositionPatient": [10.0, 20.0, 30.0],
            MetaKeys.SPATIAL_SHAPE: [64, 64, 1],
        }
        affine = reader._get_affine(metadata, lps_to_ras=False)
        np.testing.assert_allclose(affine[:3, 2], expected_normal)
        np.testing.assert_allclose(affine[:3, 3], [10.0, 20.0, 30.0])
        self.assertAlmostEqual(abs(float(np.linalg.det(affine[:3, :3]))), 0.5 * 0.25)

    def test_single_slice_coronal_affine_in_ras(self):
        reader = PydicomReader()
        metadata = {
            "00200037": {"Value": [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]},
            "00200032": {"Value": [10.0, 20.0, 30.0]},
            "00280030": {"Value": [1.0, 1.0]},
            MetaKeys.SPATIAL_SHAPE: [8, 8],
        }
        affine = reader._get_affine(metadata)
        np.testing.assert_allclose(affine[:3, 2], [0.0, -1.0, 0.0])
        self.assertAlmostEqual(abs(float(np.linalg.det(affine[:3, :3]))), 1.0)

    def test_single_coronal_slice_file_affine_is_nonsingular(self):
        # end-to-end check of the reported reproduction: a single coronal DICOM slice
        # loaded through LoadImage must keep an invertible affine.
        pydicom, _ = optional_import("pydicom")
        save_kwargs = (
            {"enforce_file_format": True}
            if "enforce_file_format" in inspect.signature(pydicom.dataset.Dataset.save_as).parameters
            else {"write_like_original": False}
        )
        file_meta = pydicom.dataset.FileMetaDataset()
        file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        ds = pydicom.dataset.Dataset()
        ds.file_meta = file_meta
        ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = pydicom.uid.generate_uid()
        ds.StudyInstanceUID = pydicom.uid.generate_uid()
        ds.Modality = "CT"
        ds.Rows, ds.Columns = (8, 8)
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelSpacing = ["1.0", "1.0"]
        ds.ImagePositionPatient = ["0.0", "0.0", "0.0"]
        ds.ImageOrientationPatient = ["1.0", "0.0", "0.0", "0.0", "0.0", "-1.0"]
        ds.PixelData = np.ones((8, 8), np.uint16).tobytes()
        with tempfile.TemporaryDirectory() as tempdir:
            filename = os.path.join(tempdir, "slice.dcm")
            ds.save_as(filename, **save_kwargs)
            image = LoadImage(image_only=True, reader="PydicomReader")(filename)
        affine = np.asarray(image.affine)
        np.testing.assert_allclose(affine[:3, 2], [0.0, -1.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(abs(float(np.linalg.det(affine[:3, :3]))), 1.0)


if __name__ == "__main__":
    unittest.main()
