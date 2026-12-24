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

import os
import tempfile
import unittest

import numpy as np
from parameterized import parameterized

from monai.data import MetaTensor, PydicomReader
from monai.transforms import Spacing
from monai.utils import MetaKeys
from tests.test_utils import SkipIfNoModule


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


@SkipIfNoModule("pydicom")
class TestPydicomReaderSegmentation(unittest.TestCase):
    @staticmethod
    def _write_seg(path, frames, bits, n_segments=1, orientation=(1, 0, 0, 0, 1, 0), slice_thickness=3.0):
        from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, SegmentationStorage, generate_uid

        # A frame spans 30 bits in the binary case, so the next frame starts inside a byte.
        pixels = np.arange(frames * 5 * 6, dtype=np.uint8).reshape(frames, 5, 6)
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = SegmentationStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
        ds.Modality = "SEG"
        ds.NumberOfFrames, ds.Rows, ds.Columns = pixels.shape
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = bits
        ds.HighBit = bits - 1
        ds.PixelRepresentation = 0
        if bits == 1:
            ds.SegmentationType = "BINARY"
            pixels = (pixels % 7 == 1).astype(np.uint8)
            ds.PixelData = np.packbits(pixels, bitorder="little").tobytes()
        else:
            ds.SegmentationType = "FRACTIONAL"
            ds.SegmentationFractionalType = "PROBABILITY"
            ds.MaximumFractionalValue = 255
            ds.PixelData = pixels.tobytes()

        segments = []
        for idx in range(1, n_segments + 1):
            segment = Dataset()
            segment.SegmentNumber = idx
            segment.SegmentLabel = "mask" if n_segments == 1 else f"mask_{idx}"
            segments.append(segment)
        ds.SegmentSequence = segments
        shared, orient_ds, measures = Dataset(), Dataset(), Dataset()
        orient_ds.ImageOrientationPatient = list(orientation)
        measures.PixelSpacing = [1.5, 2.0]
        if slice_thickness is not None:
            measures.SliceThickness = slice_thickness
        shared.PlaneOrientationSequence = [orient_ds]
        shared.PixelMeasuresSequence = [measures]
        ds.SharedFunctionalGroupsSequence = [shared]
        ds.PerFrameFunctionalGroupsSequence = []
        for i in range(frames):
            frame, reference, position = Dataset(), Dataset(), Dataset()
            reference.ReferencedSegmentNumber = 1
            position.ImagePositionPatient = [0, 0, 3 * i]
            frame.SegmentIdentificationSequence = [reference]
            frame.PlanePositionSequence = [position]
            ds.PerFrameFunctionalGroupsSequence.append(frame)
        ds.save_as(path)
        return pixels

    @parameterized.expand([(1, 1), (2, 1), (1, 8), (2, 8)])
    def test_frame_axis(self, frames, bits):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "seg.dcm")
            pixels = self._write_seg(path, frames, bits)
            reader = PydicomReader()
            data, metadata = reader.get_data(reader.read(path))

        # Default swap_ij gives (columns, rows, frames, segments).
        np.testing.assert_array_equal(data, pixels.transpose(2, 1, 0)[..., None])
        self.assertEqual(tuple(metadata[MetaKeys.SPATIAL_SHAPE]), (6, 5, frames))
        self.assertEqual(metadata[MetaKeys.ORIGINAL_CHANNEL_DIM], -1)
        self.assertEqual(metadata["labels"], {"mask": 0})

    def test_single_frame_multiple_segments_raises(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "seg_multi_class.dcm")
            self._write_seg(path, frames=1, bits=8, n_segments=2)
            reader = PydicomReader()
            with self.assertRaisesRegex(ValueError, "single frame.*2 declared segments"):
                reader.get_data(reader.read(path))

    @parameterized.expand([(3.0, [-3.0, 0.0, 0.0], 3.0), (None, [-1.0, 0.0, 0.0], 1.0)])
    def test_single_frame_sagittal_affine_and_spacing(self, slice_thickness, expected_col2, expected_z):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "seg_sagittal.dcm")
            self._write_seg(path, frames=1, bits=8, orientation=(0, 1, 0, 0, 0, 1), slice_thickness=slice_thickness)
            reader = PydicomReader()
            data, metadata = reader.get_data(reader.read(path))

        affine = metadata[MetaKeys.AFFINE]
        np.testing.assert_allclose(affine[:3, 2], expected_col2)
        np.testing.assert_allclose(metadata["spacing"], [2.0, 1.5, expected_z])
        self.assertGreater(abs(np.linalg.det(affine[:3, :3])), 0.0)
        resampled = Spacing(pixdim=(1.0, 1.0, 1.0))(MetaTensor(data.transpose(3, 0, 1, 2), affine=affine))
        self.assertEqual(resampled.ndim, 4)


if __name__ == "__main__":
    unittest.main()
