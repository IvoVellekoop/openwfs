from ..core import Stage
import numpy as np
import astropy.units as u
from astropy.units import Quantity
from ..utilities import Transform


class MultiAxesStage(Stage):

    def __init__(
        self, stages: list[Stage], transform: Transform | None = None, backslash_distance: Quantity | None = None
    ):
        """
        Returns a MultiAxesStage which creates a multi-dimensional stage from a list of stages. A transformation matrix can be provided to map the position in the MultiAxesStage frame to the positions in the individual stages' frames.

        Args:
            stages: A list of Stage objects that make up the multi-dimensional
            transform: A affine matrix that maps the frame of the MultiAxesStage to the frames of the individual stages. If None, an identity matrix is used.
        """
        num_axis = np.sum([stage.num_axis for stage in stages])
        super().__init__(
            duration=np.inf * u.ms,
            latency=0 * u.ms,
            num_axis=num_axis,
            transform=transform,
            backslash_distance=backslash_distance,
        )
        self._stages = stages

    def _get_position(self) -> Quantity:
        """
        Returns the position of the MultiAxesStage in its own frame, computed from the positions of the individual stages.

        Setter: Sets the position of the MultiAxesStage in its own frame, which is then transformed to the individual stages' frames and applied to each stage.
        """
        return np.concatenate([np.atleast_1d(stage.position.to_value(u.um)) for stage in self._stages]) * u.um

    def _set_position(self, positions: Quantity):
        pos_for_stages = self._split_input_for_stages(positions)
        for stage_i, pos_i in zip(self._stages, pos_for_stages):
            stage_i.position = pos_i
        super()._start()

    def busy(self) -> bool:
        """
        Returns True if any of the stages are busy, False otherwise.
        """
        return np.any([stage.busy() for stage in self._stages]).item()

    def _split_input_for_stages(self, x):
        i = 0
        x_each_stage = []
        for stage in self._stages:
            num_axis = stage.num_axis
            x_for_stage = x[i : i + num_axis]
            if num_axis == 1 and x_for_stage.size == 1:
                x_for_stage = x_for_stage.ravel().item()
            x_each_stage.append(x_for_stage)
            i += num_axis
        return x_each_stage

    def home(self):
        [i.home() for i in stages]
