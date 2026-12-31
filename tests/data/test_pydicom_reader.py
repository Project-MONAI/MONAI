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
from copy import deepcopy

import numpy as np
from parameterized import parameterized

from monai.data import PydicomReader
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


# name, frames as (segment number, position along the slice normal in mm), number of segments, SpacingBetweenSlices,
# expected slice of each frame, expected number of slices
EVEN_AND_LAST = [*range(0, 120, 2), 119]
SEG_POSITION_CASES = [
    ["same_slices", [(1, 0), (1, 2.5), (2, 0), (2, 2.5)], 2, None, [0, 1, 0, 1], 2],
    ["different_slices", [(1, 2.5), (1, 0), (2, 10), (2, 7.5)], 2, None, [3, 4, 0, 1], 5],
    ["different_number_of_frames", [(1, 0), (1, 2.5), (1, 5), (2, 2.5)], 2, None, [0, 1, 2, 1], 3],
    ["frames_not_in_order", [(1, 2.5), (2, 7.5), (1, 0), (2, 10)], 2, None, [1, 3, 0, 4], 5],
    ["missing_slices", [(1, 0), (1, 2.5), (1, 10)], 1, None, [0, 1, 4], 5],
    ["segment_without_frames", [(1, 0), (1, 2.5)], 2, None, [0, 1], 2],
    ["missing_in_all_segments", [(1, 0), (1, 5), (2, 12.5)], 2, 2.5, [0, 2, 5], 6],
    ["rounded_positions", [(1, round(i / 3, 2)) for i in range(120)], 1, 0.33, list(range(120)), 120],
    ["rounded_missing", [(1, round(i / 3, 2)) for i in EVEN_AND_LAST], 1, 0.33, EVEN_AND_LAST, 120],
    ["wrong_spacing", [(1, 0), (1, 2.5), (1, 5)], 1, 0.0001, [0, 1, 2], 3],
    ["near_equal", [(1, 0), (1, 2.5), (1, 5), (2, 0.001), (2, 2.501), (2, 5.001)], 2, None, [0, 1, 2] * 2, 3],
    ["sparse_fine_spacing", [(1, 0), (1, 1), (2, 0.05), (2, 1.05)], 2, 0.05, [0, 20, 1, 21], 22],
    ["incompatible_spacing", [(1, 0), (1, 2.5), (1, 5)], 1, 1.0, [0, 1, 2], 3],
    ["incompatible_spacing_missing", [(1, 0), (1, 3), (1, 9)], 1, 2.0, [0, 1, 3], 4],
    ["fine_resolution", [(1, 0), (1, 0.005), (1, 0.01)], 1, None, [0, 1, 2], 3],
]
SEG_POSITION_ERRORS = [
    ["uneven_spacing", [(1, 0), (1, 2.5), (1, 6)], 0, "not evenly spaced"],
    ["uneven_large_gaps", [(1, 0), (1, 75), (1, 165)], 0, "not evenly spaced"],
    ["too_many_slices", [(1, 0), (1, 1), (1, 1000000)], 0, "more than 10000 slices"],
    ["same_position", [(1, 0), (1, 0), (1, 2.5)], 0, "at the same position"],
    ["not_stacked", [(1, 0), (1, 2.5)], 5, "not stacked"],
]


@SkipIfNoModule("pydicom")
class TestPydicomReaderSegmentationPosition(unittest.TestCase):
    """Each frame of a segmentation belongs to the slice given by its ImagePositionPatient."""

    ORIGIN = np.array([-20.0, 30.0, 40.0])

    def _load(self, frames, n_segments=1, spacing=None, orientation=(1, 0, 0, 0, 1, 0), shift=0, change=None):
        """Write a segmentation with a different mask in each frame, and load it."""
        from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, SegmentationStorage, generate_uid

        # the frame number as bits, so that no two frames are alike
        pixels = np.array([[(i + 1) >> bit & 1 for bit in range(30)] for i in range(len(frames))], dtype=np.uint8)
        pixels = pixels.reshape(-1, 5, 6)
        normal = np.cross(orientation[:3], orientation[3:])
        normal = normal / np.linalg.norm(normal)
        positions = [self.ORIGIN + z * normal + [shift * i, 0, 0] for i, (_, z) in enumerate(frames)]

        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = SegmentationStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset("", {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
        ds.NumberOfFrames, ds.Rows, ds.Columns = pixels.shape
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.SegmentationType = "BINARY"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 1, 1, 0, 0
        packed = np.packbits(pixels, bitorder="little").tobytes()
        ds.PixelData = packed + b"\0" * (len(packed) % 2)
        ds.SegmentSequence = [Dataset() for _ in range(n_segments)]
        for number, segment in enumerate(ds.SegmentSequence, 1):
            segment.SegmentNumber, segment.SegmentLabel = number, f"segment_{number}"
        shared, plane, measures = Dataset(), Dataset(), Dataset()
        plane.ImageOrientationPatient = list(orientation)
        measures.PixelSpacing = [1.5, 2.0]
        if spacing is not None:
            measures.SpacingBetweenSlices = spacing
        shared.PlaneOrientationSequence, shared.PixelMeasuresSequence = [plane], [measures]
        ds.SharedFunctionalGroupsSequence = [shared]
        groups = []
        for (number, _), position in zip(frames, positions):
            group, segment, plane = Dataset(), Dataset(), Dataset()
            segment.ReferencedSegmentNumber = number
            plane.ImagePositionPatient = [float(x) for x in position]
            group.SegmentIdentificationSequence, group.PlanePositionSequence = [segment], [plane]
            groups.append(group)
        ds.PerFrameFunctionalGroupsSequence = groups
        if change is not None:
            change(ds)

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "seg.dcm")
            ds.save_as(path)
            reader = PydicomReader(affine_lps_to_ras=False)
            data, metadata = reader.get_data(reader.read(path))
        return data, metadata, pixels, positions

    def _check(
        self, frames, n_segments, spacing, slices, n_slices, orientation=(1, 0, 0, 0, 1, 0), change=None, atol=0.01
    ):
        """
        Load a segmentation, and compare its voxels and affine matrix with the expected slices.

        Args:
            frames: the segment number and the position along the slice normal in mm, for each frame.
            n_segments: the number of segments.
            spacing: the value of `SpacingBetweenSlices`, or None to leave it out.
            slices: the expected slice of each frame.
            n_slices: the expected number of slices.
            orientation: the value of `ImageOrientationPatient`.
            change: a function that changes the dataset before it is saved.
            atol: the allowed difference in position in mm.
        """
        data, metadata, pixels, positions = self._load(frames, n_segments, spacing, orientation, change=change)
        self.assertEqual(data.shape, (6, 5, n_slices, n_segments))
        self.assertEqual(tuple(metadata[MetaKeys.SPATIAL_SHAPE]), (6, 5, n_slices))
        expected = np.zeros_like(data)
        for (number, _), pixel, position, k in zip(frames, pixels, positions, slices):
            expected[..., k, number - 1] = pixel.T
            # the first and the last pixel, with 1.5 mm between rows and 2 mm between columns
            last = position + 5 * 2.0 * np.array(orientation[:3]) + 4 * 1.5 * np.array(orientation[3:])
            np.testing.assert_allclose((metadata[MetaKeys.AFFINE] @ [0, 0, k, 1])[:3], position, atol=atol)
            np.testing.assert_allclose((metadata[MetaKeys.AFFINE] @ [5, 4, k, 1])[:3], last, atol=atol)
        np.testing.assert_array_equal(data, expected)

    def test_near_equal_single_frames(self):
        """Frames of different segments that are 0.05 mm apart share a slice."""
        self._check([(1, 0), (2, 0.05), (3, 5)], 3, None, [0, 0, 1], 2, atol=0.1)

    @parameterized.expand(SEG_POSITION_CASES)
    def test_position(self, _, frames, n_segments, spacing, slices, n_slices):
        """Frames are placed by position, also with missing slices and rounded values."""
        self._check(frames, n_segments, spacing, slices, n_slices)

    @parameterized.expand(
        [
            ["coronal", (1, 0, 0, 0, 0, -1)],
            ["oblique", (1, 0, 0, 0, 0.8, 0.6)],
            ["rounded_cosines", (1, 0, 0, 0, 0.71, 0.71)],
        ]
    )
    def test_orientation(self, _, orientation):
        """Positions are measured along the slice normal."""
        self._check([(1, 0), (1, 2.5), (2, 7.5)], 2, None, [0, 1, 3], 4, orientation)

    @staticmethod
    def _move_to_frames(ds):
        """Orientation and pixel spacing can be given for each frame instead of once for all frames."""
        shared = ds.SharedFunctionalGroupsSequence[0]
        for group in ds.PerFrameFunctionalGroupsSequence:
            group.PlaneOrientationSequence = deepcopy(shared.PlaneOrientationSequence)
            group.PixelMeasuresSequence = deepcopy(shared.PixelMeasuresSequence)
        del shared.PlaneOrientationSequence, shared.PixelMeasuresSequence

    def test_groups_per_frame(self):
        """Orientation and pixel spacing are also read from the groups of the frames."""
        frames, orientation = [(1, 0), (1, 5), (2, 12.5)], (1, 0, 0, 0, 0.8, 0.6)
        self._check(frames, 2, 2.5, [0, 2, 5], 6, orientation, change=self._move_to_frames)

    def test_different_orientations(self):
        """Frames with different orientations do not fit in one volume."""

        def change(ds):
            """Turn the second frame."""
            self._move_to_frames(ds)
            plane = ds.PerFrameFunctionalGroupsSequence[1].PlaneOrientationSequence[0]
            plane.ImageOrientationPatient = [0, 1, 0, 0, 0, 1]

        with self.assertRaisesRegex(ValueError, "different orientations"):
            self._load([(1, 0), (1, 2.5)], change=change)

    @parameterized.expand([["position"], ["orientation"]])
    def test_partly_missing_value(self, name):
        """A frame without a position or an orientation cannot be placed next to frames that have one."""

        def change(ds):
            """Remove the value from the second frame."""
            self._move_to_frames(ds)
            group = ds.PerFrameFunctionalGroupsSequence[1]
            if name == "position":
                del group.PlanePositionSequence[0].ImagePositionPatient
            else:
                del group.PlaneOrientationSequence[0].ImageOrientationPatient

        with self.assertRaisesRegex(ValueError, f"{name} of only some frames"):
            self._load([(1, 0), (1, 2.5)], change=change)

    def test_parallel_orientation(self):
        """Parallel row and column directions have no slice normal."""

        def change(ds):
            """Make the column direction equal to the row direction."""
            plane = ds.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0]
            plane.ImageOrientationPatient = [1, 0, 0, 1, 0, 0]

        with self.assertRaisesRegex(ValueError, "no valid orientation"):
            self._load([(1, 0), (1, 2.5)], change=change)

    def test_different_pixel_spacing(self):
        """Frames with different pixel spacing do not fit in one volume."""

        def change(ds):
            """Double the pixel spacing of the second frame."""
            self._move_to_frames(ds)
            ds.PerFrameFunctionalGroupsSequence[1].PixelMeasuresSequence[0].PixelSpacing = [3.0, 4.0]

        with self.assertRaisesRegex(ValueError, "different pixel spacing"):
            self._load([(1, 0), (1, 2.5)], change=change)

    @parameterized.expand([["position"], ["orientation"]])
    def test_missing_value(self, name):
        """The sequences can be present without the values, then frames stay in the order of the file."""

        def change(ds):
            """Remove the value from all frames."""
            if name == "position":
                for group in ds.PerFrameFunctionalGroupsSequence:
                    del group.PlanePositionSequence[0].ImagePositionPatient
            else:
                del ds.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient

        with self.assertWarnsRegex(UserWarning, "affine matrix cannot be derived"):
            data, _, pixels, _ = self._load([(1, 0), (1, 2.5), (2, 0), (2, 2.5)], 2, change=change)
        np.testing.assert_array_equal(data, pixels.reshape(2, 2, 5, 6).transpose(3, 2, 1, 0))

    @parameterized.expand(SEG_POSITION_ERRORS)
    def test_error(self, _, frames, shift, message):
        """Positions that do not form an even stack raise an error."""
        with self.assertRaisesRegex(ValueError, message):
            self._load(frames, shift=shift)


if __name__ == "__main__":
    unittest.main()
