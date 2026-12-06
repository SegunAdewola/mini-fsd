"""Labels real photos: floor masks with SAM 2.1, boxes by hand (P3, P4).

    pixi run -e cv python tools/label_real.py data/real/raw/floor-15

Floor mode (the default):
    left click      this is floor        SAM redraws the green mask
    right click     this is not floor    for spill onto counters or walls
    z / r           undo the last click / clear all clicks
Box mode (b toggles):
    click, click    one corner, then the opposite one; the box follows the
                    mouse in between
    1 2 3 4         door, sign, obstacle, person
    x               cancel a box half drawn, or delete the last box
Always:
    + (or =) / -    zoom in / out around the mouse; 0 shows the whole photo
    w a s d         pan up, left, down, right while zoomed in
    space           save and go to the next photo
    p               previous photo (shows its saved labels)
    q               quit; the next run starts at the first unlabelled photo

Labels are saved next to each photo (minifsd.data.real_labels). SAM encodes
each photo once, a few seconds, while it loads; each click then only reruns
SAM's small mask decoder. The window can be resized by dragging its corner;
OpenCV's window has no pinch zoom, hence the keys.

Boxes take two clicks, not a drag: OpenCV draws the window with Qt, whose
own zoom (switched on by a two-finger scroll) turns any left-button drag
into a pan of the view. With no button held, nothing pans.
"""

import argparse
import pathlib
import sys

import cv2
import numpy as np
import torch
from transformers import Sam2Model, Sam2Processor

from minifsd.data import real_labels
from minifsd.demo import overlay
from minifsd.eval import detection

SAM = "facebook/sam2.1-hiera-small"
WINDOW = "label"
MAX_SIZE = (1600, 1000)  # window width and height, pixels
ZOOM = 1.5  # per + or - press
# w a s d: a quarter of the window per press.
PAN = {
    ord("w"): (0.0, -0.25),
    ord("a"): (-0.25, 0.0),
    ord("s"): (0.0, 0.25),
    ord("d"): (0.25, 0.0),
}
CLASSES = {
    ord("1"): "door",
    ord("2"): "room_sign",
    ord("3"): "obstacle",
    ord("4"): "person",
}


class Floor:
    """SAM 2.1 on one photo: encode once, then decode per set of clicks."""

    def __init__(self) -> None:
        """Loads SAM (downloaded once to the Hugging Face cache)."""
        self._processor = Sam2Processor.from_pretrained(SAM)
        self._model = Sam2Model.from_pretrained(SAM).eval()
        self._embeddings = None
        self._sizes = None

    def encode(self, rgb: np.ndarray) -> None:
        """Runs SAM's image encoder on the photo."""
        inputs = self._processor(images=rgb, return_tensors="pt")
        self._sizes = inputs["original_sizes"]
        with torch.inference_mode():
            self._embeddings = self._model.get_image_embeddings(
                inputs["pixel_values"]
            )

    def mask(self, clicks: real_labels.Clicks) -> np.ndarray:
        """The floor mask for these clicks, at the photo's size."""
        inputs = self._processor(
            input_points=[[clicks.points.tolist()]],
            input_labels=[[clicks.labels.tolist()]],
            original_sizes=self._sizes,
            return_tensors="pt",
        )
        with torch.inference_mode():
            out = self._model(
                input_points=inputs["input_points"],
                input_labels=inputs["input_labels"],
                image_embeddings=self._embeddings,
                multimask_output=True,
            )
        logits = self._processor.post_process_masks(
            out.pred_masks, self._sizes, binarize=False
        )[0][0].numpy()
        return real_labels.best_mask(logits, out.iou_scores[0, 0].numpy())


class Session:
    """The photo on screen and what has been marked on it."""

    def __init__(self, photo: pathlib.Path, floor: Floor) -> None:
        """Loads the photo, its saved labels if any, and encodes it."""
        self.photo = photo
        bgr = cv2.imread(str(photo))
        self.rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = self.rgb.shape[:2]
        self.view = real_labels.View.fit(w, h, *MAX_SIZE)
        self.mouse = (self.view.width / 2, self.view.height / 2)
        saved = real_labels.load(photo)
        self.floor_mask = saved.floor if saved else np.zeros((h, w), bool)
        self.boxes = list(saved.boxes) if saved else []
        self.clicks = real_labels.Clicks()
        self.box_mode = False
        self.category = "door"
        self.drag: tuple[float, float] | None = None
        self._floor = floor
        print(f"{photo.name}: encoding...", end=" ", flush=True)
        floor.encode(self.rgb)
        print("ready", flush=True)

    def redraw_floor(self) -> None:
        """Asks SAM for the mask of the current clicks."""
        h, w = self.rgb.shape[:2]
        self.floor_mask = (
            np.zeros((h, w), bool)
            if self.clicks.empty
            else self._floor.mask(self.clicks)
        )

    def on_mouse(self, event: int, u: int, v: int, *_: object) -> None:
        """OpenCV's mouse callback: floor clicks, or box corners in box mode."""
        self.mouse = (u, v)  # where + and - zoom around
        x, y = self.view.to_photo(u, v)
        if self.box_mode:
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            if self.drag is None:
                self.drag = (x, y)  # first corner
            else:
                h, w = self.rgb.shape[:2]
                box = real_labels.box_from_drag(
                    *self.drag, x, y, w, h, self.category
                )
                if box is not None:
                    self.boxes.append(box)
                self.drag = None
            return
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.clicks.add(x, y, floor=event == cv2.EVENT_LBUTTONDOWN)
            self.redraw_floor()

    def frame(self, index: int, total: int) -> np.ndarray:
        """The window's image: photo, floor, boxes, clicks and status."""
        shown = overlay.draw_floor(self.rgb, self.floor_mask)
        shown = overlay.draw_boxes(
            shown,
            [
                detection.Detection(b.category, b.x, b.y, b.w, b.h, 1.0)
                for b in self.boxes
            ],
        )
        small = self.view.crop(shown)
        if self.box_mode and self.drag is not None:
            # The box so far: its first corner to the mouse.
            u, v = (round(c) for c in self.view.to_window(*self.drag))
            mu, mv = (round(c) for c in self.mouse)
            cv2.rectangle(small, (u, v), (mu, mv), (255, 255, 0), 2)
        for (x, y), label in zip(
            self.clicks.points, self.clicks.labels, strict=True
        ):
            u, v = (round(c) for c in self.view.to_window(x, y))
            colour = (0, 255, 0) if label else (255, 0, 0)
            cv2.circle(small, (u, v), 5, colour, -1)
        mode = f"BOX: {self.category}" if self.box_mode else "FLOOR"
        text = f"{index + 1}/{total} {self.photo.name}  [{mode}]"
        cv2.putText(
            small,
            text,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )
        return cv2.cvtColor(small, cv2.COLOR_RGB2BGR)

    def save(self) -> None:
        """Writes this photo's labels next to it."""
        real_labels.save(
            self.photo, real_labels.Labels(self.floor_mask, self.boxes)
        )
        print(
            f"  saved {len(self.boxes)} boxes, "
            f"floor {self.floor_mask.mean():.0%}",
            flush=True,
        )


def main() -> None:
    """Labels the folder's photos, starting at the first unlabelled one."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=pathlib.Path)
    args = parser.parse_args()
    photos = real_labels.photos(args.folder)
    todo = real_labels.unlabelled(args.folder)
    if not todo:
        print(f"all {len(photos)} photos in {args.folder} are labelled")
        return
    index = photos.index(todo[0])
    floor = Floor()
    # Resizable, keeping the photo's shape; OpenCV maps clicks back to the
    # image's own pixels.
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    session = Session(photos[index], floor)
    cv2.setMouseCallback(WINDOW, session.on_mouse)
    while True:
        cv2.imshow(WINDOW, session.frame(index, len(photos)))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            session.box_mode = not session.box_mode
        elif key in CLASSES:
            session.category = CLASSES[key]
        elif key == ord("z"):
            session.clicks.undo()
            session.redraw_floor()
        elif key == ord("r"):
            session.clicks.reset()
            session.redraw_floor()
        elif key == ord("x"):
            if session.drag is not None:
                session.drag = None  # cancel the box half drawn
            elif session.boxes:
                session.boxes.pop()
        elif key in (ord("+"), ord("="), ord("-")):
            factor = ZOOM if key != ord("-") else 1 / ZOOM
            session.view = session.view.zoomed(factor, *session.mouse)
        elif key == ord("0"):
            session.view = session.view.zoomed(0.0, 0, 0)
        elif key in PAN:
            du, dv = PAN[key]
            session.view = session.view.panned(
                du * session.view.width, dv * session.view.height
            )
        elif key in (ord(" "), ord("p")):
            if key == ord(" "):
                session.save()
            index += 1 if key == ord(" ") else -1
            if not 0 <= index < len(photos):
                print("done" if index >= len(photos) else "at the first photo")
                index = max(0, min(index, len(photos) - 1))
                if key == ord(" "):
                    break
                continue
            session = Session(photos[index], floor)
            cv2.setMouseCallback(WINDOW, session.on_mouse)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
