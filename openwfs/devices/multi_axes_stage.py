from openwfs.core import Actuator
import numpy as np
import astropy.units as u
from astropy.units import Quantity


class MultiAxesStage(Actuator):

    def __init__(self, stages: list[Actuator], transform: np.ndarray | None = None):
        """
        Returns a MultiAxesStage which creates a multi-dimensional stage from a list of stages. A transformation matrix can be provided to map the position in the MultiAxesStage frame to the positions in the individual stages' frames.

        Args:
            stages: A list of Stage objects that make up the multi-dimensional
            transform: A affine matrix that maps the frame of the MultiAxesStage to the frames of the individual stages. If None, an identity matrix is used.
        """

        if transform is None:
            transform = np.eye(sum(stage.num_axis for stage in stages))

        super().__init__(duration=np.inf * u.ms, latency=0 * u.ms)
        self._stages = stages
        self._transform = transform
        self._inv_transform = np.linalg.inv(transform)

    @property
    def position(self) -> Quantity:
        """
        Returns the position of the MultiAxesStage in its own frame, computed from the positions of the individual stages.

        Setter: Sets the position of the MultiAxesStage in its own frame, which is then transformed to the individual stages' frames and applied to each stage.
        """
        out = [np.array(stage.position.to_value(u.m)).ravel() for stage in self._stages]
        out = np.concatenate(out)
        return (self._inv_transform @ np.reshape(out, (-1, 1)) * u.m).ravel()

    @position.setter
    def position(self, position: Quantity):
        position_on_stages_frames = self._transform @ np.reshape(position.to_value(u.m), (-1, 1))
        i = 0
        for stage in self._stages:
            num_axis = stage.num_axis
            pos_for_stage = position_on_stages_frames[i : i + num_axis]
            if num_axis == 1:
                pos_for_stage = pos_for_stage.item()
            stage.position = pos_for_stage * u.m
            i += num_axis
        super()._start()

    @property
    def transform(self) -> np.ndarray:
        """
        Returns the transformation matrix that maps the position in the MultiAxesStage frame to the positions in the individual stages' frames.
        """
        return self._transform

    @transform.setter
    def transform(self, transform: np.ndarray):
        self._transform = transform
        self._inv_transform = np.linalg.inv(transform)

    def busy(self) -> bool:
        """
        Returns True if any of the stages are busy, False otherwise.
        """
        return np.any([stage.busy() for stage in self._stages]).item()

    @property
    def num_axis(self) -> int:
        """
        Returns the total number of axes across all stages in the MultiAxesStage.
        """
        return sum(stage.num_axis for stage in self._stages)
