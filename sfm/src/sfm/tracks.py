"""Feature tracks across images built from pairwise matches."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


class _ConsistentDSU:
    """Union-find where every component contains at most one node per image.

    Naively unioning pairwise matches can create a component with two different
    keypoints from the same image (conflicting matches). Here a union is only
    performed when the two components contain disjoint image sets, so every
    resulting track has at most one feature index per image.
    """

    def __init__(self) -> None:
        self.parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.members: Dict[Tuple[int, int], Dict[int, int]] = {}

    def add(self, node: Tuple[int, int]) -> None:
        if node not in self.parent:
            self.parent[node] = node
            self.members[node] = {node[0]: node[1]}

    def find(self, node: Tuple[int, int]) -> Tuple[int, int]:
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != root:
            nxt = self.parent[node]
            self.parent[node] = root
            node = nxt
        return root

    def union_if_consistent(self, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        self.add(a)
        self.add(b)
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        ma, mb = self.members[ra], self.members[rb]
        if any(img in mb for img in ma):
            return False
        # Union by size for shallow trees.
        if len(ma) < len(mb):
            ra, rb = rb, ra
            ma, mb = mb, ma
        self.parent[rb] = ra
        ma.update(mb)
        del self.members[rb]
        return True


def build_tracks(
    matches: Dict[Tuple[int, int], np.ndarray],
) -> Tuple[List[Dict[int, int]], Dict[str, Any]]:
    """Assemble feature tracks from pairwise match index arrays.

    Parameters
    ----------
    matches : ``{(i, j): array (M, 2)}`` matching feature indices from image
        ``i`` to image ``j``.

    Returns
    -------
    tracks : list of ``{image_index: feature_index}`` dictionaries. Each track
        has at most one feature per image and length >= 2.
    stats : basic track length statistics.
    """
    dsu = _ConsistentDSU()
    for (i, j) in sorted(matches.keys()):
        m = np.asarray(matches[(i, j)])
        for row in m:
            ki, kj = int(row[0]), int(row[1])
            dsu.union_if_consistent((int(i), ki), (int(j), kj))

    tracks = [dict(comp) for comp in dsu.members.values() if len(comp) >= 2]
    tracks.sort(key=lambda t: (min(t.keys()), t[min(t.keys())]))
    lengths = [len(t) for t in tracks]
    stats = {
        "n_tracks": len(tracks),
        "mean_track_length": float(np.mean(lengths)) if lengths else 0.0,
        "median_track_length": float(np.median(lengths)) if lengths else 0.0,
        "max_track_length": int(max(lengths)) if lengths else 0,
    }
    return tracks, stats


def tracks_by_image(
    tracks: List[Dict[int, int]]
) -> Dict[int, List[int]]:
    """Invert tracks into ``{image_idx: [track_id, ...]}``."""
    out: Dict[int, List[int]] = {}
    for tid, track in enumerate(tracks):
        for img in track:
            out.setdefault(int(img), []).append(tid)
    return out
