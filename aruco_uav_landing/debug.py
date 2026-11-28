"""Save full-resolution camera frames on rejection or marker loss."""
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
        self.queue_full = False
        self.queue = Queue(maxsize=4)
        self.worker = Thread(target=self._write, daemon=True)

    def submit(self, image, stamp, outcome, *, subdir=""):
        path = self.directory / subdir / f"{stamp:.9f}_{outcome}.png"
        self._enqueue(image.copy(), path)

    def _enqueue(self, image, path):
        if not self.worker.is_alive():
            self.worker.start()
        try:
            self.queue.put_nowait((image, path))
        except Full:
            if not self.queue_full:
                self.logger.warning("Image queue full")
            self.queue_full = True
        else:
            self.queue_full = False

    def _write(self):
        write_failed = False
        while (item := self.queue.get()) is not None:
            image, path = item
            try:
                save_image(image, path)
            except (OSError, cv2.error) as exc:
                if not write_failed:
                    self.logger.error(f"Image write: {str(exc)[:120]}")
                write_failed = True
            else:
                write_failed = False

    def close(self):
        if self.worker.is_alive():
            self.queue.put(None)
            self.worker.join()


class MarkerLossWriter(DebugFrameWriter):
    """Keep one accepted image until the first frame without either target."""

    def __init__(self, directory, logger):
        super().__init__(directory, logger)
        self.last_accepted = None
        self.loss_directory = None
        self.misses = 0

    def observe(self, image, stamp, outcome):
        if outcome != "target_absent":
            self.loss_directory = None
            if outcome == "accepted":
                self.last_accepted = (stamp, image.copy())
            return

        if self.last_accepted is not None:
            accepted_stamp, accepted_image = self.last_accepted
            self.last_accepted = None
            self.loss_directory = f"loss_{stamp:.9f}"
            self.misses = 0
            self._enqueue(accepted_image, self.directory / self.loss_directory / f"{accepted_stamp:.9f}_accepted.png")
        if self.loss_directory is not None and self.misses < 3:
            self.misses += 1
            self.submit(image, stamp, f"target_absent_{self.misses}", subdir=self.loss_directory)
