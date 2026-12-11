from openwfs.core import Actuator
import numpy as np
import astropy.units as u


class StageTransform(Actuator):

    def __init__(self, stages, transform):
        super().__init__(duration=np.inf * u.ms, latency=0 * u.ms)
        self._stages = stages
        self._transform = transform
        self._inv_transform = np.linalg.inv(transform)

    @property
    def position(self):
        out = [np.array(stage.position.to_value(u.m)).ravel() for stage in self._stages]
        out = np.concatenate(out)
        return (self._inv_transform @ np.reshape(out, (-1, 1)) * u.m).ravel()

    @position.setter
    def position(self, position):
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

    def busy(self):
        return np.any([stage.busy() for stage in self._stages]).item()

    @property
    def num_axis(self):
        return sum(stage.num_axis for stage in self._stages)
