# Labelling guide

A one-page reference for labelling the real photos with `tools/label_real.py`
(plan steps P3 and P4). Floor 15 first, then floor 14.

```shell
pixi run -e cv python tools/label_real.py data/real/raw/floor-15
```

## What to label in each photo

1. **The floor mask** (floor mode, the default). 2 to 4 clicks.
1. **Boxes** (press `b` for box mode), one box per object:

| Key | Class       | Box it when                                              |
| --- | ----------- | -------------------------------------------------------- |
| `1` | `door`      | Any door or framed doorway, open or closed, glass or not |
| `2` | `room_sign` | A sign naming or numbering a room; not exit signs        |
| `3` | `obstacle`  | Furniture or an object standing on the floor (see below) |
| `4` | `person`    | Any person, whole or partly hidden                       |

Most photos only need doors, signs and a few obstacles. Few have people.

## Floor rules

- Floor is any surface the robot could drive on: tiles, carpet, rugs, mats.
- Shiny reflections on the floor are still floor.
- Floor under a desk or chair that you can see is floor, even in shadow.
- Not floor: stairs (every step, the bottom one too), walls, furniture and its
  legs, and floor seen through or reflected in glass.
- Behind a closed glass door or wall: not floor. Behind an open door: floor.
- Near enough is fine. Fix big missing or extra chunks; ignore thin edges and
  small gaps between chair legs.

## Box rules

- Draw the box tight around the part you can see. Two clicks, not a drag: click
  one corner, move the mouse, click the opposite corner. You can zoom or pan
  with the keys between the two clicks.
- Don't two-finger scroll in the window. That switches on a second zoom, from
  OpenCV's Qt window, which the tool can't control. If it happens, press `q` and
  restart; saved photos are kept.
- A door: the frame's opening, not the wall around it. A double door is one box
  per leaf. A doorway with a frame but no door in it is still a door, as in the
  sim. An opening with no frame (a corridor junction, an archway) is not.
- Exit signs are not room signs. The sim has none, so leave them unboxed.
- An obstacle is a thing on the floor the robot would have to drive around:
  chairs, tables, desks, bins, boxes, planters, sofas. A table with its legs is
  one box. Skip anything mostly hidden or too small to box comfortably.
- Skip a door or sign so far away that you can't tell what it is.

## Controls

| Key or mouse    | Mode  | Does                                         |
| --------------- | ----- | -------------------------------------------- |
| left click      | floor | This is floor; SAM redraws the green mask    |
| right click     | floor | This is not floor                            |
| `z`             | floor | Undo the last click                          |
| `r`             | floor | Clear all clicks (and the mask)              |
| `b`             | any   | Switch between floor mode and box mode       |
| `1` `2` `3` `4` | box   | Pick the class: door, sign, obstacle, person |
| click, click    | box   | Click one corner, then the opposite one      |
| `x`             | box   | Cancel a half-drawn box, or delete the last  |
| `+` or `=`, `-` | any   | Zoom in or out around the mouse              |
| `0`             | any   | Show the whole photo                         |
| `w` `a` `s` `d` | any   | Pan up, left, down, right                    |
| space           | any   | **Save** and go to the next photo            |
| `p`             | any   | Go back one photo, without saving this one   |
| `q`             | any   | Quit without saving this one                 |

Nothing is saved until you press space. On the next run the tool opens at the
first photo that has no labels.

## Going back to add boxes you missed

1. Press `p` until you reach the photo. Its saved mask and boxes show.
1. Press `b` for box mode, then draw the missing boxes.
1. Press space to save. The saved floor mask is kept.

Don't click, press `z` or press `r` in floor mode on a photo you go back to: any
of those redraws the mask from the new clicks only and throws the saved one
away. If that happens, don't press space: press `q` to quit, which saves
nothing, then start the tool again and press `p` back to the photo.
