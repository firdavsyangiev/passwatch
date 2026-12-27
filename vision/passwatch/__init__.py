"""PassWatch: how long does a finished dish wait before someone takes it?"""

from .board import Detection, Dish, Event, PassBoard
from .config import Config

__all__ = ["Config", "Detection", "Dish", "Event", "PassBoard"]
