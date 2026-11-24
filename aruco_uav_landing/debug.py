"""Save full-resolution camera frames for comparison with the vision log."""
from pathlib import Path
from queue import Full, Queue
from threading import Thread
from uuid import uuid4

import cv2


def save_image(image, path):
    """Write a lossless PNG at path, creating the parent directory as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Could not write {path}")


class DebugFrameWriter:
    """One camera producer and one disk writer. Drain queued frames on shutdown."""

    def __init__(self, directory, logger):
        self.directory = Path(directory).expanduser() / uuid4().hex
        self.logger = logger
        self.queue = Queue(maxsize=4)
        self.worker = Thread(target=self._write, daemon=True)

    def submit(self, image, stamp, outcome, *, wait=False):
        path = self.directory / f"{stamp:.9f}_{outcome}.png"
        if not self.worker.is_alive():
            self.worker.start()
        try:
            # The camera can reuse its conversion buffer on the next grab.
            self.queue.put((image.copy(), path), block=wait)
        except Full:
            self.logger.warning(f"Debug image queue full, skipped {path}")

    def _write(self):
        while (item := self.queue.get()) is not None:
            image, path = item
            try:
                save_image(image, path)
            except (OSError, cv2.error) as exc:
                self.logger.error(f"Debug image write failed for {path}: {exc}")
            else:
                self.logger.info(f"Saved debug image {path}")

    def close(self):
        if self.worker.is_alive():
            self.queue.put(None)
            self.worker.join()
