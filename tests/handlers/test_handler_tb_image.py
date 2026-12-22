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

import glob
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np
import torch
from ignite.engine import Engine, Events
from parameterized import parameterized

from monai.data import decollate_batch
from monai.handlers import TensorBoardImageHandler
from monai.utils import optional_import

_, has_tb = optional_import("torch.utils.tensorboard", name="SummaryWriter")

TEST_CASES = [[[20, 20]], [[2, 20, 20]], [[3, 20, 20]], [[20, 20, 20]], [[2, 20, 20, 20]], [[2, 2, 20, 20, 20]]]

TEST_CASES_TAG_NAMES = [
    [{}, {"input_0_HW_0", "input_1_HW_0", "output_HW_0"}],
    [{"tag_names": ("image_np", "label_np", "pred_np")}, {"image_np_HW_0", "label_np_HW_0", "pred_np_HW_0"}],
]


@unittest.skipUnless(has_tb, "Requires SummaryWriter installation")
class TestHandlerTBImage(unittest.TestCase):
    @parameterized.expand(TEST_CASES)
    def test_tb_image_shape(self, shape):
        with tempfile.TemporaryDirectory() as tempdir:
            # set up engine
            def _train_func(engine, batch):
                engine.state.batch = decollate_batch(list(batch))
                return [torch.zeros((1, 10, 10))]

            engine = Engine(_train_func)

            # set up testing handler
            stats_handler = TensorBoardImageHandler(log_dir=tempdir)
            engine.add_event_handler(Events.ITERATION_COMPLETED, stats_handler)

            data = zip(
                torch.as_tensor(np.random.normal(size=(10, 4, *shape))),
                torch.as_tensor(np.random.normal(size=(10, 4, *shape))),
            )
            engine.run(data, epoch_length=10, max_epochs=1)
            stats_handler.close()

            self.assertTrue(len(glob.glob(tempdir)) > 0)

    @parameterized.expand(TEST_CASES_TAG_NAMES)
    def test_tag_names(self, handler_args, expected_tags):
        writer = MagicMock()
        engine = Engine(lambda engine, batch: [torch.zeros((1, 10, 10))])
        TensorBoardImageHandler(summary_writer=writer, **handler_args).attach(engine)
        data = [(torch.zeros((1, 1, 20, 20)), torch.ones((1, 1, 20, 20)))]
        engine.run(data, max_epochs=1)

        tags = {call.args[0] for call in writer.add_image.call_args_list}
        self.assertEqual(tags, expected_tags)

    @parameterized.expand([[("image", "label")], [("a", "b", "c", "d")], ["abc"]])
    def test_invalid_tag_names(self, tag_names):
        with self.assertRaises(ValueError):
            TensorBoardImageHandler(summary_writer=MagicMock(), tag_names=tag_names)


if __name__ == "__main__":
    unittest.main()
