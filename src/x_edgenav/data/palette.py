"""Official RUGD 25-class color palette and O(1) RGB-to-index lookup mapper."""

from typing import Dict, List, Tuple
import numpy as np

RUGD_PALETTE: Dict[Tuple[int, int, int], int] = {
    (0, 0, 0): 0,         # void
    (108, 64, 20): 1,     # dirt
    (255, 229, 204): 2,   # sand
    (0, 102, 0): 3,       # grass
    (0, 255, 0): 4,       # tree
    (0, 153, 153): 5,     # pole
    (0, 128, 255): 6,     # water
    (0, 0, 255): 7,       # sky
    (255, 255, 0): 8,     # vehicle
    (255, 0, 127): 9,     # container/generic-object
    (64, 64, 64): 10,     # asphalt
    (255, 128, 0): 11,    # gravel
    (255, 0, 0): 12,      # building
    (153, 76, 0): 13,     # mulch
    (102, 102, 0): 14,    # rock-bed
    (102, 0, 0): 15,      # log
    (0, 255, 128): 16,    # bicycle
    (204, 153, 255): 17,  # person
    (102, 0, 204): 18,    # fence
    (255, 153, 204): 19,  # bush
    (0, 102, 102): 20,    # sign
    (153, 204, 255): 21,  # rock
    (102, 255, 255): 22,  # bridge
    (101, 101, 11): 23,   # concrete
    (114, 85, 47): 24,    # picnic-table
}

CLASS_NAMES: List[str] = [
    "Void", "Dirt", "Sand", "Grass", "Tree", "Pole", "Water", "Sky",
    "Vehicle", "Container", "Asphalt", "Gravel", "Building", "Mulch",
    "Rock-bed", "Log", "Bicycle", "Person", "Fence", "Bush", "Sign",
    "Rock", "Bridge", "Concrete", "Picnic-table",
]


class FastColorMapper:
    """Maps 3-channel RGB segmentation masks to class indices in O(1) via a 256^3 LUT."""

    def __init__(self, palette: Dict[Tuple[int, int, int], int] = RUGD_PALETTE):
        self.lut = np.zeros((256, 256, 256), dtype=np.uint8)
        for rgb, idx in palette.items():
            self.lut[rgb[0], rgb[1], rgb[2]] = idx

    def map_to_index(self, rgb_array: np.ndarray) -> np.ndarray:
        """Convert an (H, W, 3) uint8 RGB mask into an (H, W) class index array."""
        return self.lut[rgb_array[:, :, 0], rgb_array[:, :, 1], rgb_array[:, :, 2]]
