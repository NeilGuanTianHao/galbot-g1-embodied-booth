"""Offline analysis only. Uses logged positions and never opens robot interfaces."""
from dataclasses import dataclass

import numpy as np


def require(value, reason):
    if not value:
        raise ValueError(reason)


def first_open(values):
    samples = np.asarray(values, dtype=float)
    require(samples.ndim == 1 and samples.size and np.isfinite(samples).all(), "Invalid gripper data")
    indices = np.flatnonzero(samples >= 50)
    return int(indices[0]) if len(indices) else None


def compare_release(predicted, reference, tolerance=5):
    """Classify saved first crossings, in zero-based steps inside a 50-step window."""
    for value in (predicted, reference):
        require(value is None or (type(value) is int and 0 <= value < 50), "Bad crossing")
    if reference == 0:
        return "already_open"
    if reference is None:
        return "hold" if predicted is None else "premature"
    if predicted is None:
        return "missed"
    if predicted < reference - tolerance:
        return "early"
    return "late" if predicted > reference + tolerance else "on_time"


@dataclass
class ReleaseReference:
    # One vote per training trajectory, so a single slow episode cannot dominate.
    episodes: list

    @classmethod
    def fit(cls, demonstrations):
        episodes = []
        for split, state, target in demonstrations:
            require(split == "train", "Training references only")
            crossing = first_open(target[:, 7])
            require(crossing is not None and crossing > 0, "No opening event")
            positions = state[:crossing + 1, :7].astype(float)
            require(positions.shape == (crossing + 1, 7) and np.isfinite(positions).all(), "Bad pose")
            episodes.append(positions)
        require(len(episodes) >= 5, "Insufficient demonstrations")
        return cls(episodes)

    def estimate(self, pose):
        """Estimate steps to release using the five closest training episodes."""
        pose = np.asarray(pose, dtype=float)
        require(pose.shape == (7,) and np.isfinite(pose).all(), "Expected seven arm positions")
        neighbors = []
        for seq in self.episodes:
            delta = np.square(seq - pose).sum(axis=1)
            index = int(delta.argmin())
            neighbors.append((float(delta[index]), len(seq)-1-index))
        closest = sorted(neighbors)[:5]
        return int(np.median([remaining for _, remaining in closest]))

    def flag(self, pose, predicted):
        # Does not consume a validation opening time or future measured state.
        remaining = self.estimate(pose)
        return dict(remaining=remaining, warning=predicted is not None and predicted+5 < remaining)


def motion_features(state, gain):
    """Past and current feedback only. Four-frame mean absorbs encoder jitter."""
    arm = np.asarray(state[:, :7], dtype=float)
    require(arm.shape[1] == 7 and len(arm) > 0 and np.isfinite(arm).all(), "Invalid arm history")
    if gain == 0:
        return arm
    t = np.arange(len(arm))
    mean = sum(arm[np.maximum(0, t-k)] for k in range(4)) / 4
    return np.hstack([arm, gain*(mean-mean[np.maximum(t-8, 0)]),
                      gain*(mean-mean[np.maximum(t-20, 0)])])


def episode_votes(positions, library, gain, skip=None):
    from scipy.spatial import cKDTree

    query = motion_features(positions, gain)
    distances, steps = [], []
    for i, demo in enumerate(library.episodes):
        if i == skip:
            continue
        dist, match = cKDTree(motion_features(demo, gain)).query(query)
        distances.append(dist)
        steps.append(len(demo)-1-match)
    order = np.argsort(np.array(distances), axis=0, kind="stable")
    return np.take_along_axis(np.array(steps), order, axis=0)


def choose_reference(library):
    """Select weights by episode-held-out errors within the training split only."""
    scores = []
    for gain in (0, 0.5, 1, 2, 4):
        votes, expected = [], []
        for i, demo in enumerate(library.episodes):
            votes.append(episode_votes(demo[:-1], library, gain, skip=i))
            expected.append(np.arange(len(demo)-1, 0, -1))
        for k in (3, 5, 11):
            errors = [np.mean(abs(np.minimum(np.median(v[:k], axis=0), 55) - np.minimum(y, 55)))
                      for v, y in zip(votes, expected, strict=True)]
            scores.append(dict(gain=gain, k=k, mae=float(np.mean(errors))))
    return sorted(scores, key=lambda x: x["mae"])


def predict_warnings(positions, library, params):
    """Emit a warning estimate for each prefix without consuming future poses."""
    require(np.isfinite(positions[:, 7]).all(), "Invalid width")
    votes = episode_votes(positions, library, params["gain"])
    remaining = np.median(votes[:params["k"]], axis=0).astype(int)
    # PUT v1 has one opening per clip. Stop flagging after observed opening.
    remaining[np.maximum.accumulate(positions[:, 7]) >= 50] = 0
    return remaining


def _blend(anchor, previous_velocity, predicted, limits, blend_frames, fps):
    """Evaluate a tapered cross-fade on a sampled arm path."""
    anchor = np.asarray(anchor, dtype=float)
    previous_velocity = np.asarray(previous_velocity, dtype=float)
    path = np.asarray(predicted, dtype=float)
    limits = np.asarray(limits, dtype=float)
    require(anchor.shape == previous_velocity.shape == limits.shape == (7,) and path.shape == (50, 7),
            "Expected a seven-axis 50-step arm path")
    require(type(blend_frames) is int and np.isfinite(fps)
            and all(np.isfinite(x).all() for x in (anchor, previous_velocity, path, limits))
            and (limits > 0).all() and 2 <= blend_frames < len(path) and fps > 0, "Invalid replay")
    # Fade out the difference between extrapolated previous motion and the new path.
    t = np.arange(1, len(path)+1)[:, None]
    phase = np.minimum(1.0, t / blend_frames)
    weight = phase**2 * (3-2*phase)
    continuation = anchor + previous_velocity * t / fps
    blended = continuation + weight * (path-continuation)
    blended[blend_frames-1:] = path[blend_frames-1:]
    return blended


def stitch(anchor, previous_velocity, predicted, limits, *, blend_frames=8, fps=30):
    """Fixed-duration offline preview with a shared displacement scale."""
    blended = _blend(anchor, previous_velocity, predicted, limits, blend_frames, fps)
    limits = np.asarray(limits)
    # Scale the entire displacement vector, preserving direction across all seven axes.
    result = np.empty_like(blended)
    last = np.asarray(anchor, dtype=float).copy()
    for i, point in enumerate(blended):
        delta = point-last
        ratio = np.max(np.abs(delta)*fps/(0.9*limits))
        last = last + delta/max(1.0, ratio)
        result[i] = last
    return result


def replay_timing(anchor, previous_velocity, predicted, limits, fps=30):
    """Offline alternative: follow the blended geometry and measure extra time needed.

    Keep one shared time coordinate for the arm and the gripper. Report how much
    each waypoint would move in time. No robot commands are generated.
    """
    path = np.asarray(predicted, dtype=float)
    limits = np.asarray(limits, dtype=float)
    geometry = _blend(anchor, previous_velocity, path, limits, 8, fps)
    delta = np.diff(np.vstack([anchor, geometry]), axis=0)
    durations = np.maximum(1/fps, (abs(delta)/(0.9*limits)).max(axis=1))
    delay = np.cumsum(durations - 1/fps)
    return dict(peak=float((abs(delta)/durations[:, None]).max()),
                delay_ms=np.maximum(0, delay*1000),
                endpoint_error=float(abs(geometry[-1]-path[-1]).max()))
